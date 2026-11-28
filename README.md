# Assignment 3 – 3D Motion Data Post-Processing

AI & Machine Learning (2026-2). 3D pose data for the final project (video-based human action recognition)
is extracted with MediaPipe, its problems are measured, and it is post-processed.

- **Actions:** `squat` (6 videos), `jumping_jack` (5), `lunge` (6) – YouTube links in [`data/video_links.txt`](data/video_links.txt)
- **Keypoints:** MediaPipe Pose (heavy) world landmarks, 33 joints × (x, y, z), 17,540 frames → [`data/raw_keypoints/<class>/*.npz`](data/raw_keypoints)

## Pipeline

| Step | Method | Source |
|---|---|---|
| 1 | Put detected frames back on the real timeline, fill missing frames (linear interpolation) | bonus |
| 2 | Hampel filter: values > 3σ from the 7-frame local median are removed and re-interpolated | bonus |
| 3 | Savitzky-Golay smoothing (≈0.3 s window, cubic) | bonus |
| 4 | Bone-length normalisation: each limb bone keeps its median length | bonus |
| 5 | Ground correction: lower foot → y = 0 every frame (`create_height_corrected_target`) | provided (`p1_2_post_processing.py`) |

## Results (mean over 17 videos)

| Metric | Raw | Provided method only | Provided + bonus |
|---|---|---|---|
| Jitter (mean joint acceleration, mm/frame²) | 19.9 | 23.5 | **8.6** |
| Bone-length variation (CV, %) | 9.9 | – | **0.4** |
| Motion range kept (%) | – | – | 98.5 |

- The provided ground correction alone *increases* jitter by 18 %: per-frame foot noise is applied to the whole body.
- Detection rate is 96.4 % on average (lowest: `squat_03`, 71 %). `p1` drops undetected frames, which compresses time; step 1 fixes this.
- Limitation: MediaPipe world landmarks are centred on the hips, so whole-body translation (e.g. the jump in a jumping jack) cannot be recovered.

Figures: [`data/a3_results/`](data/a3_results) · per-video numbers: [`metrics.csv`](data/a3_results/metrics.csv)

![summary](data/a3_results/fig5_summary.png)

## Reproduce

```bash
conda env create -f environment.yml
conda activate ai_ml_final
pip install -U pytubefix            # >= 11 needed: the pinned 10.2.1 is blocked by YouTube's bot check

python scripts/p1_extract_from_links.py      # download videos + extract keypoints (skips existing .npz)
python scripts/a3_postprocess_analysis.py    # post-process, metrics, figures, Unity CSVs
```

`a3_postprocess_analysis.py` also writes `data/a3_results/unity_csv/<video>_ours.csv` for the Unity BlazePose CSV loader
and `data/a3_results/processed/<class>/<video>.npy` (T, 33, 3). These and the raw videos are not committed.

## Files

| File | Role |
|---|---|
| `scripts/p1_create_raw_keypoints.py`, `scripts/p1_2_post_processing.py`, `utils/viser_test.py` | provided course code (unchanged) |
| `scripts/p1_extract_from_links.py` | batch download + extraction per class, using the provided `extract_3d_keypoints` |
| `scripts/a3_postprocess_analysis.py` | bonus post-processing, metrics and figures for this assignment |
| `scripts/p2_*`, `p3_*`, `p4_*` | provided final-project code (not used in this assignment) |
