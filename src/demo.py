"""Recreate the presentation edit from four local offline comparisons."""

import subprocess

import cv2

from shared7 import O

folder = O / "videos"
files = [next(folder.glob(f"{i:02}_*.mp4")) for i in range(1, 5)]
dest = folder / "VALORANT_Demo_40s.mp4"
args = []
filters = []
for i, (f, first) in enumerate(zip(files, [0, 0, 0, 30])):
    args.extend(["-i", str(f)])
    filters.append(
        f"[{i}:v]trim=start_frame={first}:end_frame={first + 300},setpts=PTS-STARTPTS[s{i}]"
    )
filters.append("[s0][s1][s2][s3]concat=n=4:v=1:a=0,setsar=1[v]")
credit = (
    "Markov AI, gaming-500-hours, revision 0e845170, https://huggingface.co/datasets/markov-ai/gaming-500-hours, "
    "CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/ . Edited excerpts with model predictions."
)
subprocess.run(
    [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *args,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[v]",
        "-an",
        "-map_metadata",
        "-1",
        "-metadata",
        "title=VALORANT | Comparing detectors on recorded gameplay",
        "-metadata",
        "comment=" + credit,
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(dest),
    ],
    check=True,
)
cap = cv2.VideoCapture(str(dest))
assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 0.001
frames = 0
while cap.grab():
    frames += 1
cap.release()
assert frames == 1200
print("Verified 1,200 frames at 30 fps", dest)
