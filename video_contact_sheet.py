"""
video_contact_sheet.py  -  Save a grid of frames from a video, each labelled
with its time in seconds, so you can choose the --segments for images_to_csv.py.

Usage:
    python video_contact_sheet.py banana.mp4            # one frame every 5 s
    python video_contact_sheet.py banana.mp4 --every 3

Output: banana_contact_sheet.jpg (next to the video)
"""
import argparse
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--every", type=float, default=5.0, help="seconds between frames")
ap.add_argument("--cols", type=int, default=8)
ap.add_argument("--width", type=int, default=240, help="width of each thumbnail")
args = ap.parse_args()

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open {args.video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

thumbs, t = [], 0.0
while t < duration:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    th = cv2.resize(frame, (args.width, int(h * args.width / w)))
    label = f"{int(t)}s ({int(t // 60)}:{int(t % 60):02d})"
    cv2.rectangle(th, (0, 0), (args.width, 26), (0, 0, 0), -1)
    cv2.putText(th, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    thumbs.append(th)
    t += args.every
cap.release()

rows = []
blank = np.zeros_like(thumbs[0])
for i in range(0, len(thumbs), args.cols):
    row = thumbs[i:i + args.cols]
    row += [blank] * (args.cols - len(row))
    rows.append(np.hstack(row))
sheet = np.vstack(rows)

out = os.path.splitext(args.video)[0] + "_contact_sheet.jpg"
cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"Saved {out}  ({len(thumbs)} frames, every {args.every:g} s, video {duration:.0f} s)")
