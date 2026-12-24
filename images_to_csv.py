"""
images_to_csv.py  -  Turn an ONLINE banana image dataset (or a downloaded
ripening video) into a CSV with exactly the same columns as collect_data.py,
so train_models.ipynb can use it directly.

------------------------------------------------------------------------
A) Image dataset (folders per class)  e.g. BananaImageBD, BananaID, Kaggle
------------------------------------------------------------------------
    online_data/
        Green/      img1.jpg img2.jpg ...
        Semi-ripe/  ...
        Ripe/       ...
        Overripe/   ...        <- skipped automatically (not one of our 3 classes)

    python images_to_csv.py --input online_data --source "BananaImageBD (Mendeley)"

  Folder names are mapped automatically:
     unripe / green / raw / immature           -> 0 Unripe
     semi / half / partial / turning / midripe -> 1 Semi-ripe
     ripe / yellow / mature                    -> 2 Ripe
     overripe / rotten / decay / spoiled       -> skipped
  Or give the mapping yourself:  --class-map "Green=0,Semi-ripe=1,Ripe=2"

------------------------------------------------------------------------
B) A ripening video you downloaded (e.g. a banana timelapse)
------------------------------------------------------------------------
    python images_to_csv.py --video banana.mp4 --segments "0-40=0,55-95=1,110-150=2" \
                            --every 1.0 --source "YouTube: <title>, <channel>"

  --segments gives time ranges in SECONDS and their class. Leave gaps
  between ranges (the transition parts are ambiguous). One frame is taken
  every --every seconds.

Output: data/online_dataset.csv  (+ mask previews in data/online_previews/
so you can check that the banana was separated from the background).

fruit_id: every image counts as its own fruit unless you pass --group-regex
to pull a banana ID out of the file name (e.g. --group-regex "(B\\d+)_day").
Every video segment counts as one fruit group.
"""

import argparse
import os
import re
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

import features as fx

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = -1   # folder is a class we deliberately leave out (e.g. Overripe)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLUMNS = ["sample_id", "fruit_id", "label", "label_name", "fruit_type", "timestamp",
           "lighting", "distance_cm", "fruit_fraction", "image_file"] + fx.FEATURE_COLUMNS


# ----------------------------------------------------------------------
def auto_label(folder_name):
    n = folder_name.lower().replace("_", "").replace("-", "").replace(" ", "")
    if any(k in n for k in ("overripe", "overrip", "rotten", "decay", "spoil", "rotted")):
        return SKIP
    if any(k in n for k in ("unripe", "green", "raw", "immature")):
        return 0
    if any(k in n for k in ("semi", "half", "partial", "turning", "midripe", "breaker")):
        return 1
    if any(k in n for k in ("ripe", "yellow", "mature")):
        return 2
    return None


def parse_class_map(text):
    out = {}
    for part in text.split(","):
        name, lab = part.rsplit("=", 1)
        out[name.strip().lower()] = int(lab)
    return out


# ----------------------------------------------------------------------
def segment_banana(img_bgr, method="auto"):
    """
    Boolean mask of the fruit in a whole photo with an unknown background.
      bgdiff  : colour differs from the background colour measured at the
                image border (ignores shadows; plain backgrounds)
      sat     : colourful pixels (works for white/grey/black backgrounds)
      grabcut : OpenCV GrabCut started from the central 90 % (any background)
      auto    : bgdiff, then sat, then grabcut if the previous one finds
                almost everything or almost nothing
    The largest connected region is kept.
    """
    h, w = img_bgr.shape[:2]

    def keep_largest(m):
        m = m.astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return m > 0
        # keep components bigger than 30 % of the largest (bananas in a bunch)
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.where(areas >= 0.3 * areas.max())[0] + 1
        return np.isin(lab, keep)

    def by_sat():
        return keep_largest(fx.fruit_mask(img_bgr))

    def by_bgdiff():
        # Colour of the paper/table = median of the image border.
        # Fruit = pixels whose COLOUR (Lab a*, b*) differs from it. Shadows only
        # change lightness, so they are not counted as fruit.
        blur = cv2.medianBlur(img_bgr, 5)                       # removes salt noise
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        v = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)[..., 2]
        b = 8
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        border = border[border[:, 0] > 60]                      # ignore black rotation corners
        if len(border) < 50:
            return np.zeros((h, w), bool)
        bg_a, bg_b = np.median(border[:, 1]), np.median(border[:, 2])
        dist = np.hypot(lab[..., 1] - bg_a, lab[..., 2] - bg_b)
        m = ((dist > 14) & (v >= 30)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        m = keep_largest(m).astype(np.uint8)
        # fill holes (dark spots inside the peel)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(m)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        return filled > 0

    def by_grabcut():
        mask = np.zeros((h, w), np.uint8)
        rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img_bgr, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return np.zeros((h, w), bool)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        return keep_largest(fg)

    if method == "sat":
        return by_sat()
    if method == "grabcut":
        return by_grabcut()
    if method == "bgdiff":
        return by_bgdiff()
    for fn in (by_bgdiff, by_sat):
        m = fn()
        if 0.03 <= m.mean() <= 0.85:
            return m
    return by_grabcut()


def resize_max(img, max_side=480):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def make_row(img, mask, label, fruit_id, image_ref, source, kept):
    feats, mask, frac = fx.extract_features(img, mask=mask, min_fraction=0.03)
    if feats is None:
        return None
    row = {"sample_id": f"O{len(kept) + 1:05d}", "fruit_id": fruit_id, "label": label,
           "label_name": fx.CLASS_NAMES[label], "fruit_type": "banana",
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "lighting": f"online: {source}", "distance_cm": np.nan,
           "fruit_fraction": round(frac, 4), "image_file": image_ref}
    row.update(feats)
    return row


def save_preview(img, mask, path):
    tint = img.copy()
    tint[mask] = (0.5 * tint[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    cv2.imwrite(path, np.hstack([img, tint]))


# ----------------------------------------------------------------------
def from_folders(args, rows, prev_dir):
    cmap = parse_class_map(args.class_map) if args.class_map else None
    per_class_preview = {}
    group_re = re.compile(args.group_regex) if args.group_regex else None
    skipped_folders = set()
    failed = 0

    for root, _, files in os.walk(args.input):
        imgs = sorted(f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT)
        if not imgs:
            continue
        rel = os.path.relpath(root, args.input)
        # use the deepest folder name that maps to a class
        label = None
        for part in reversed(rel.split(os.sep)):
            label = cmap.get(part.lower(), SKIP if cmap and part == rel.split(os.sep)[-1] else None) \
                if cmap else auto_label(part)
            if label is not None:
                break
        if label is None or label == SKIP:
            skipped_folders.add(rel)
            continue
        for f in imgs[: args.max_per_folder or None]:
            img = cv2.imread(os.path.join(root, f))
            if img is None:
                failed += 1
                continue
            img = resize_max(img)
            mask = segment_banana(img, args.mask)
            if group_re and group_re.search(f):
                fid = group_re.search(f).group(1)
            else:
                fid = os.path.splitext(f)[0] + "_" + rel.replace(os.sep, "_")
            row = make_row(img, mask, label, fid, os.path.join(rel, f), args.source, rows)
            if row is None:
                failed += 1
                continue
            rows.append(row)
            if per_class_preview.get(label, 0) < args.previews:
                per_class_preview[label] = per_class_preview.get(label, 0) + 1
                save_preview(img, mask, os.path.join(
                    prev_dir, f"{fx.CLASS_NAMES[label]}_{per_class_preview[label]}.jpg"))
        print(f"  {rel:40s} -> {fx.CLASS_NAMES[label]}")
    for s in sorted(skipped_folders):
        print(f"  {s:40s} -> skipped (not one of the 3 classes)")
    if failed:
        print(f"  {failed} images skipped (unreadable or no fruit found)")


def from_video(args, rows, prev_dir):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    segs = []
    for i, part in enumerate(args.segments.split(",")):
        rng, lab = part.split("=")
        a, b = (float(x) for x in rng.split("-"))
        segs.append((a, b, int(lab), f"VID_seg{i + 1}"))
    vid_name = os.path.basename(args.video)
    for a, b, lab, fid in segs:
        t, n = a, 0
        while t <= b:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if not ok:
                break
            img = resize_max(frame)
            mask = segment_banana(img, args.mask)
            row = make_row(img, mask, lab, fid, f"{vid_name}@{t:.1f}s", args.source, rows)
            if row is not None:
                rows.append(row)
                if n < args.previews:
                    save_preview(img, mask, os.path.join(prev_dir, f"{fid}_{fx.CLASS_NAMES[lab]}_{n + 1}.jpg"))
                n += 1
            t += args.every
        print(f"  {a:6.1f}-{b:6.1f}s -> {fx.CLASS_NAMES[lab]:9s} {n} frames")
    cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="folder with one sub-folder per class")
    src.add_argument("--video", help="video file of ripening bananas")
    ap.add_argument("--segments", help='video only: "start-end=label,..." in seconds')
    ap.add_argument("--every", type=float, default=1.0, help="video only: seconds between frames")
    ap.add_argument("--source", default="online dataset", help="dataset / video name for the report")
    ap.add_argument("--class-map", help='e.g. "Green=0,Semi-ripe=1,Ripe=2"')
    ap.add_argument("--group-regex", help="regex with one group that extracts a banana ID from file names")
    ap.add_argument("--mask", choices=["auto", "bgdiff", "sat", "grabcut"], default="auto")
    ap.add_argument("--max-per-folder", type=int, default=0, help="limit images per folder (0 = all)")
    ap.add_argument("--previews", type=int, default=5, help="mask preview images saved per class")
    ap.add_argument("--output", default=os.path.join(HERE, "data", "online_dataset.csv"))
    args = ap.parse_args()
    if args.video and not args.segments:
        ap.error("--video needs --segments")

    prev_dir = os.path.join(os.path.dirname(args.output), "online_previews")
    os.makedirs(prev_dir, exist_ok=True)
    rows = []
    print("Reading ...")
    if args.input:
        from_folders(args, rows, prev_dir)
    else:
        from_video(args, rows, prev_dir)

    if not rows:
        raise SystemExit("No usable images found. Check folder names / --class-map.")
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(df)} rows -> {args.output}")
    print(df["label_name"].value_counts().to_string())
    print(f"Check the mask previews in {prev_dir}: the magenta part should be the banana only.")


if __name__ == "__main__":
    main()
