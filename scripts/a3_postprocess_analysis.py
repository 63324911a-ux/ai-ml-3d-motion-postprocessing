"""
Assignment 3 - 3D Motion Data Post-Processing

For every keypoint file in data/raw_keypoints/<class>/*.npz:
  RAW   : MediaPipe world landmarks as extracted by p1 (only frames where a person was found)
  PROF  : professor's post-processing (p1_2: create_height_corrected_target, ground = feet)
  OURS  : bonus pipeline, then the same ground correction
            1) re-time onto the full video timeline + fill missing frames (linear interpolation)
            2) Hampel filter: replace single-frame spikes (outliers) and re-interpolate
            3) Savitzky-Golay smoothing (window ~0.3 s, cubic) to remove jitter
            4) bone-length normalisation: each limb bone keeps its median length
            5) professor's ground correction

Outputs (data/a3_results/):
  metrics.csv               per-video numbers (detection, jitter, bone-length CV, spikes, ...)
  fig1_detection.png        detection rate per video
  fig2_jitter.png           one joint over time, raw vs processed
  fig3_ground.png           lowest-foot height, raw vs professor ground correction
  fig4_bone_length.png      forearm length over time, raw vs processed
  fig5_summary.png          jitter and bone-length CV per class, before vs after
  fig6_skeletons.png        skeleton snapshot per class, raw vs processed
  unity_csv/<name>_prof.csv / <name>_ours.csv   for the Unity BlazePose CSV loader
  processed/<class>/<name>.npy                  OURS (T,33,3) - usable as final-project input

Usage (final_project folder):
    conda activate ai_ml_final
    python scripts/a3_postprocess_analysis.py
"""
import os
import sys
from glob import glob

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p1_2_post_processing import create_height_corrected_target, export_unity_csv  # professor's method

RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "data", "a3_results")

# ---- chart style (validated categorical palette, fixed order) ----
C_OURS, C_RAW, C_PROF = "#2a78d6", "#eb6834", "#1baf7a"   # slot 1 blue, 2 orange, 3 aqua
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "lines.linewidth": 2, "legend.frameon": False,
})

# limb bones as (parent, child), ordered from the torso outward
BONES = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
         (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
         (23, 25), (25, 27), (27, 29), (27, 31),
         (24, 26), (26, 28), (28, 30), (28, 32)]
MAIN_BONES = [(11, 13), (13, 15), (12, 14), (14, 16),      # upper arm, forearm
              (23, 25), (25, 27), (24, 26), (26, 28)]      # thigh, shin
SKELETON = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]


# ------------------------------------------------------------------ loading
def load_npz(path):
    """Return detected frame indices (N,), points (N,33,3)."""
    data = np.load(path, allow_pickle=True)["data"].astype(float)
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, pts = [], []
    for f, g in df.groupby("frame"):
        frames.append(int(f))
        pts.append(g.sort_values("landmark")[["x", "y", "z"]].values)
    return np.array(frames), np.array(pts)


def video_info(name):
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f"{name}.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return n, fps


# ------------------------------------------------------------------ bonus methods
def to_timeline(frames, pts):
    """Put detected frames on the real timeline (first..last detection); missing = NaN."""
    T = frames[-1] - frames[0] + 1
    seq = np.full((T, 33, 3), np.nan)
    seq[frames - frames[0]] = pts
    return seq


def interpolate_nan(seq):
    t = np.arange(len(seq))
    out = seq.copy()
    flat = out.reshape(len(seq), -1)
    for k in range(flat.shape[1]):
        ok = ~np.isnan(flat[:, k])
        if ok.sum() >= 2 and (~ok).any():
            flat[~ok, k] = np.interp(t[~ok], t[ok], flat[ok, k])
    return out


def hampel(seq, half_window=3, n_sigma=3.0):
    """Mark values far from the local median as outliers (NaN). Returns (seq_with_nan, n_spike_joint_frames)."""
    T = len(seq)
    out = seq.copy()
    flagged = np.zeros((T, 33), bool)
    for t in range(T):
        lo, hi = max(0, t - half_window), min(T, t + half_window + 1)
        win = seq[lo:hi]
        med = np.median(win, axis=0)
        mad = 1.4826 * np.median(np.abs(win - med), axis=0)
        bad = np.abs(seq[t] - med) > n_sigma * np.maximum(mad, 0.01)   # floor: 1 cm
        flagged[t] = bad.any(axis=1)
    out[flagged] = np.nan
    return out, int(flagged.sum())


def smooth(seq, fps):
    win = int(round(0.3 * fps)) | 1                  # ~0.3 s, forced odd
    if win > len(seq):
        win = len(seq) if len(seq) % 2 else len(seq) - 1
    if win < 5:
        return seq.copy()
    return savgol_filter(seq, window_length=win, polyorder=3, axis=0)


def fix_bone_lengths(seq):
    """Keep every limb bone at its median length; directions come from the data."""
    out = seq.copy()
    for p, c in BONES:
        L = np.median(np.linalg.norm(seq[:, c] - seq[:, p], axis=1))
        d = seq[:, c] - seq[:, p]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        out[:, c] = out[:, p] + d * L
    return out


def our_pipeline(frames, pts, fps):
    seq = interpolate_nan(to_timeline(frames, pts))
    seq, n_spikes = hampel(seq)
    seq = interpolate_nan(seq)
    smoothed = smooth(seq, fps)
    seq = fix_bone_lengths(smoothed)
    seq = create_height_corrected_target(seq)
    return seq, n_spikes, smoothed


# ------------------------------------------------------------------ metrics
def jitter_mm(seq, valid=None):
    """Mean |acceleration| per joint per frame, in mm/frame^2 (2nd difference)."""
    acc = np.linalg.norm(seq[2:] - 2 * seq[1:-1] + seq[:-2], axis=2)   # (T-2,33)
    if valid is not None:
        ok = valid[2:] & valid[1:-1] & valid[:-2]
        acc = acc[ok]
    return float(np.nanmean(acc) * 1000)


def bone_cv(seq):
    """Mean coefficient of variation (std/mean) of the 8 main limb bones, in %."""
    cvs = []
    for p, c in MAIN_BONES:
        L = np.linalg.norm(seq[:, c] - seq[:, p], axis=1)
        L = L[~np.isnan(L)]
        cvs.append(L.std() / L.mean())
    return float(np.mean(cvs) * 100)


def gaps(frames):
    d = np.diff(frames) - 1
    d = d[d > 0]
    return len(d), int(d.max()) if len(d) else 0


# ------------------------------------------------------------------ main
def main():
    os.makedirs(os.path.join(OUT_DIR, "unity_csv"), exist_ok=True)
    rows, store = [], {}

    for path in sorted(glob(os.path.join(RAW_DIR, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path))
        name = os.path.splitext(os.path.basename(path))[0]
        frames, pts = load_npz(path)
        n_video, fps = video_info(name)
        if len(frames) < 10:
            print(f"skip {name}: only {len(frames)} frames detected")
            continue

        raw_tl = to_timeline(frames, pts)                       # raw on real timeline (NaN gaps)
        valid = ~np.isnan(raw_tl[:, 0, 0])
        prof = create_height_corrected_target(pts)              # professor: detected frames only
        ours, n_spikes, smoothed = our_pipeline(frames, pts, fps)
        prof_tl = to_timeline(frames, prof)                     # same timeline as raw, for a fair jitter

        # how much of the real movement survives smoothing: per-joint motion range (std over time)
        ref = create_height_corrected_target(interpolate_nan(raw_tl))
        motion_kept = 100 * ours.std(axis=0).mean() / ref.std(axis=0).mean()

        n_gap, max_gap = gaps(frames)
        rows.append(dict(
            cls=cls, video=name, fps=round(fps, 1), video_frames=n_video,
            detected_frames=len(frames), detection_rate=100 * len(frames) / max(n_video, 1),
            n_gaps=n_gap, longest_gap=max_gap, spike_joint_frames=n_spikes,
            jitter_raw=jitter_mm(raw_tl, valid), jitter_prof=jitter_mm(prof_tl, valid), jitter_ours=jitter_mm(ours),
            bonecv_raw=bone_cv(pts), bonecv_ours=bone_cv(ours),
            motion_kept=motion_kept,
        ))
        store[name] = dict(cls=cls, fps=fps, frames=frames, pts=pts, raw_tl=raw_tl, prof=prof, ours=ours, smoothed=smoothed)

        export_unity_csv(prof, os.path.join(OUT_DIR, "unity_csv", f"{name}_prof.csv"))
        export_unity_csv(ours, os.path.join(OUT_DIR, "unity_csv", f"{name}_ours.csv"))
        os.makedirs(os.path.join(OUT_DIR, "processed", cls), exist_ok=True)
        np.save(os.path.join(OUT_DIR, "processed", cls, f"{name}.npy"), ours)

    m = pd.DataFrame(rows)
    m.round(2).to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
    print("\n", m.round(2).to_string(index=False))
    summary = m.groupby("cls")[["detection_rate", "jitter_raw", "jitter_prof", "jitter_ours",
                                "bonecv_raw", "bonecv_ours", "spike_joint_frames", "motion_kept"]].mean()
    print("\nper class mean\n", summary.round(2).to_string())
    print("\noverall mean\n", m[["detection_rate", "jitter_raw", "jitter_ours", "bonecv_raw",
                                 "bonecv_ours", "motion_kept"]].mean().round(2).to_string())
    make_figures(m, store)


# ------------------------------------------------------------------ figures
def save(fig, name, tight=False):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, name), dpi=200,
                bbox_inches="tight" if tight else None, pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


def make_figures(m, store):
    # fig1 detection rate per video
    d = m.sort_values(["cls", "video"])
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.2))
    ax.barh(d["video"], d["detection_rate"], color=C_OURS, height=0.6)
    for y, v in enumerate(d["detection_rate"]):
        ax.text(v + 0.5, y, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, 108); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Frames where a person was detected (%)")
    ax.set_title("Detection rate per video")
    save(fig, "fig1_detection.png")

    # fig2 jitter: noisiest video, left wrist depth (z), 4 s window
    name = m.sort_values("jitter_raw").iloc[-1]["video"]
    s = store[name]
    j = 15
    T = len(s["ours"]); w = min(T, int(4 * s["fps"]))
    t = np.arange(w) / s["fps"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, s["raw_tl"][:w, j, 2], color=C_RAW, label="Raw (MediaPipe)", linewidth=1.5)
    ax.plot(t, s["smoothed"][:w, j, 2], color=C_OURS, label="Gap fill + spike removal + smoothing")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Left wrist depth z (m)")
    ax.set_title(f"Jitter: left wrist depth over time ({name})")
    ax.legend(loc="upper right")
    save(fig, "fig2_jitter.png")

    # fig3 ground: lowest foot height, raw vs professor ground correction (a jumping-jack video if present)
    cand = m[m.cls == "jumping_jack"]["video"].tolist() or m["video"].tolist()
    name = cand[0]; s = store[name]
    raw_foot = np.minimum(s["pts"][:, 31, 1], s["pts"][:, 32, 1])
    prof_foot = np.minimum(s["prof"][:, 31, 1], s["prof"][:, 32, 1])
    prof_hip = s["prof"][:, [23, 24], 1].mean(1)
    t = np.arange(len(raw_foot)) / s["fps"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, raw_foot, color=C_RAW, label="Raw: lowest foot y (hip = 0)", linewidth=1.5)
    ax.plot(t, prof_foot, color=C_PROF, label="Ground-corrected: lowest foot y")
    ax.plot(t, prof_hip, color=C_OURS, label="Ground-corrected: hip height")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Height y (m)")
    ax.set_title(f"Ground correction ({name})")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.62), fontsize=9, ncol=1)
    save(fig, "fig3_ground.png")

    # fig4 bone length: left forearm (13-15), video with largest raw bone CV
    name = m.sort_values("bonecv_raw").iloc[-1]["video"]; s = store[name]
    t_raw = (s["frames"] - s["frames"][0]) / s["fps"]
    L_raw = np.linalg.norm(s["pts"][:, 15] - s["pts"][:, 13], axis=1)
    L_ours = np.linalg.norm(s["ours"][:, 15] - s["ours"][:, 13], axis=1)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t_raw, L_raw * 100, color=C_RAW, label="Raw", linewidth=1.5)
    ax.plot(np.arange(len(L_ours)) / s["fps"], L_ours * 100, color=C_OURS, label="Post-processed")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Left forearm length (cm)")
    ax.set_title(f"Bone length should be constant ({name})")
    ax.legend(loc="upper right")
    save(fig, "fig4_bone_length.png")

    # fig5 summary per class: two panels (different units -> no dual axis)
    g = m.groupby("cls").mean(numeric_only=True)
    x = np.arange(len(g)); bw = 0.26
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, cols, labels, title, unit in [
        (axs[0], ["jitter_raw", "jitter_prof", "jitter_ours"], ["Raw", "Ground correction only", "Full post-processing"],
         "Jitter (lower is better)", "mm / frame²"),
        (axs[1], ["bonecv_raw", "bonecv_ours"], ["Raw", "Full post-processing"],
         "Bone-length variation (lower is better)", "CV (%)")]:
        colors = [C_RAW, C_PROF, C_OURS] if len(cols) == 3 else [C_RAW, C_OURS]
        n = len(cols)
        for i, (c, lab, col) in enumerate(zip(cols, labels, colors)):
            ax.bar(x + (i - (n - 1) / 2) * bw, g[c], width=bw - 0.02, color=col, label=lab)
        ax.set_xticks(x, g.index); ax.set_ylabel(unit); ax.set_title(title)
        ax.grid(axis="x", visible=False); ax.legend(fontsize=9)
    save(fig, "fig5_summary.png")

    # fig6 skeleton snapshots: one video per class, frame in the middle, front view (x,y)
    classes = sorted(m.cls.unique())
    fig, axs = plt.subplots(1, len(classes), figsize=(4 * len(classes), 4.4))
    axs = np.atleast_1d(axs)
    for ax, cls in zip(axs, classes):
        name = m[m.cls == cls]["video"].iloc[0]; s = store[name]
        k = len(s["frames"]) // 2
        raw = create_height_corrected_target(s["pts"][k:k + 1])[0]
        ours = s["ours"][s["frames"][k] - s["frames"][0]]
        for P, col, dx, lab in [(raw, C_RAW, -0.8, "Raw"), (ours, C_OURS, 0.8, "Post-processed")]:
            for a, b in SKELETON:
                ax.plot([P[a, 0] + dx, P[b, 0] + dx], [P[a, 1], P[b, 1]], color=col)
            ax.scatter(P[11:, 0] + dx, P[11:, 1], s=10, color=col, zorder=3)
            ax.text(dx, -0.12, lab, ha="center", color=INK2, fontsize=9)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(cls)
    save(fig, "fig6_skeletons.png", tight=True)


if __name__ == "__main__":
    main()
