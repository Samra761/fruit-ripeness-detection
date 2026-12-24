"""
augment_prints.py  -  Teach the model what PRINTED banana pictures look like
through a laptop webcam.

The online dataset contains real photos taken with a phone under good light.
When a banana picture is printed and held in front of the webcam, its colours
change: ink is duller, the room may be dim or too bright, the light has a
colour tint, and the camera adds blur and noise. This script simulates those
effects on the pictures in test_cards/ and measures each simulated view with
EXACTLY the same code as predict_live.py (white calibration -> 220 px box ->
fruit mask -> 19 features).

    test_cards/
        Unripe/     card_green_banana__darkgreen.jpg ...
        Semi-ripe/  ...
        Ripe/       ...

The part of the file name before "__" is the picture's group id (fruit_id),
so different files of the SAME picture stay together in the train/test split.
Pictures taken from the online dataset keep their dataset id (e.g. Green_66),
so they also stay together with their online copies.

    python augment_prints.py                 # -> data/print_augmented.csv
    python augment_prints.py --per-class 210 --seed 0

Each row is a simulated reading, so treat these results as a check of how
robust the model is, not as real webcam measurements. Real readings from
collect_data.py are still the best data for your own setup.
"""
import argparse
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

import features as fx
from images_to_csv import segment_banana

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"Unripe": 0, "Semi-ripe": 1, "Ripe": 2}
COLUMNS = ["sample_id", "fruit_id", "label", "label_name", "fruit_type", "timestamp",
           "lighting", "distance_cm", "fruit_fraction", "image_file"] + fx.FEATURE_COLUMNS


def banana_width(img):
    m = segment_banana(img)
    xs = np.where(m.any(axis=0))[0]
    return (xs.max() - xs.min()) if len(xs) else img.shape[1]


def simulate(card, rng):
    """One simulated webcam frame of the printed card, plus a white-paper frame
    under the same light (used for the 'w' calibration)."""
    # --- 1. print: duller ink, slightly different tone curve
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.55, 1.0)
    printed = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    gamma = rng.uniform(0.85, 1.25)
    printed = 255.0 * (printed / 255.0) ** gamma

    # --- 2. place on white paper, banana 100-210 px wide (box is 220 px)
    bw = banana_width(card)
    scale = rng.uniform(100, 210) / max(bw, 1)
    small = cv2.resize(printed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    angle = rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), angle, 1.0)
    small = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]),
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
    paper = np.full((480, 640, 3), 245.0, np.float32)
    frame = paper.copy()
    cx = 320 + int(rng.uniform(-15, 15)); cy = 240 + int(rng.uniform(-15, 15))
    h, w = small.shape[:2]
    x0, y0 = max(0, cx - w // 2), max(0, cy - h // 2)
    x1, y1 = min(640, x0 + w), min(480, y0 + h)
    frame[y0:y1, x0:x1] = small[:y1 - y0, :x1 - x0]

    # --- 3. room light: brightness (dim ... washed out), colour tint, uneven light
    light = rng.uniform(0.45, 1.35)
    tint = rng.uniform(0.88, 1.12, size=3)
    gx = np.linspace(1 - rng.uniform(0, 0.15), 1 + rng.uniform(0, 0.15), 640)[None, :, None]
    def lit(img):
        return img * light * tint * gx
    frame, paper = lit(frame), lit(paper)

    # --- 4. camera: blur, noise, JPEG
    def camera(img):
        img = np.clip(img, 0, 255).astype(np.uint8)
        k = int(rng.choice([1, 3, 5]))
        if k > 1:
            img = cv2.GaussianBlur(img, (k, k), 0)
        img = np.clip(img + rng.normal(0, rng.uniform(1, 6), img.shape), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(50, 90))])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return camera(frame), camera(paper)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default=os.path.join(HERE, "test_cards"))
    ap.add_argument("--per-class", type=int, default=210, help="simulated readings per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default=os.path.join(HERE, "data", "print_augmented.csv"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    for cls, label in LABELS.items():
        folder = os.path.join(args.cards, cls)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        per_file = int(np.ceil(args.per_class / len(files)))
        for f in files:
            card = cv2.imread(os.path.join(folder, f))
            group = f.split("__")[0]
            made = tries = 0
            while made < per_file and tries < per_file * 5:
                tries += 1
                frame, paper = simulate(card, rng)
                gains = fx.compute_white_gains(fx.crop_roi(paper)) if rng.random() < 0.85 else None
                roi = fx.crop_roi(fx.apply_white_balance(frame, gains))
                feats, _, frac = fx.extract_features(roi)
                if feats is None:
                    continue
                made += 1
                row = {"sample_id": f"P{len(rows) + 1:05d}", "fruit_id": group, "label": label,
                       "label_name": fx.CLASS_NAMES[label], "fruit_type": "banana",
                       "timestamp": datetime.now().isoformat(timespec="seconds"),
                       "lighting": "simulated print + webcam", "distance_cm": np.nan,
                       "fruit_fraction": round(frac, 4), "image_file": f"{cls}/{f}"}
                row.update(feats)
                rows.append(row)
            print(f"  {cls:10s} {f:42s} group={group:22s} {made} readings")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(df)} rows -> {args.output}")
    print(df["label_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
