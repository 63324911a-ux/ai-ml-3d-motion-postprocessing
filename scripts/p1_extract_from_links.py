"""
Read data/video_links.txt and, for each action class, download the YouTube
videos and extract 3D keypoints with the professor's p1 code.

Output: data/raw_keypoints/<class>/<video>.npz  (the folder layout p2_create_dataset.py expects)

Usage (final_project folder):
    conda activate ai_ml_final
    python scripts/p1_extract_from_links.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# Reuse the professor's functions as-is (download + MediaPipe extraction)
from p1_create_raw_keypoints import extract_3d_keypoints, RAW_KEYPOINT_DIR, RAW_VIDEO_DIR
from pytubefix import YouTube

LINKS_FILE = os.path.join(ROOT, "data", "video_links.txt")


def download_youtube(url, name):
    """Same as the professor's download_youtube, but uses the 'WEB' client.
    The default client is now blocked by YouTube's bot check
    (needs pytubefix >= 11)."""
    yt = YouTube(url, "WEB")
    yt.streams.filter(file_extension="mp4").first().download(
        output_path=RAW_VIDEO_DIR, filename=f"{name}.mp4")
    return os.path.join(RAW_VIDEO_DIR, f"{name}.mp4"), name


def read_links(path):
    """Parse '[class]' headers followed by one URL per line."""
    links, current = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line[1:-1].strip()
                links.setdefault(current, [])
            elif current:
                links[current].append(line)
    return links


def main():
    links = read_links(LINKS_FILE)
    for cls, urls in links.items():
        out_dir = os.path.join(RAW_KEYPOINT_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[{cls}] {len(urls)} videos")
        for i, url in enumerate(urls):
            name = f"{cls}_{i:02d}"              # short, stable file names
            if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"  skip (exists): {name}")
                continue
            try:
                video_path, _ = download_youtube(url, name)
                extract_3d_keypoints(video_path, out_dir, name)
            except Exception as e:           # one bad link should not stop the batch
                print(f"  FAILED {url}: {e}")


if __name__ == "__main__":
    main()
