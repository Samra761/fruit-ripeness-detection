"""
collect_data.py  -  Build your labelled CSV dataset with the laptop webcam.

Usage:
    python collect_data.py --fruit banana --lighting "desk LED lamp" --distance 25

Setup (keep it the SAME for every reading and later for prediction):
  * Put a plain WHITE sheet of paper as background.
  * Fix the laptop and lamp position; avoid windows / changing daylight.
  * Mark where the fruit goes so the distance to the camera stays constant.

Keys in the camera window:
    w        white calibration – fill the green box with white paper and press w
    0 / 1 / 2  choose the class of the CURRENT fruit (0 Unripe, 1 Semi-ripe, 2 Ripe)
    SPACE    save ONE reading of the current fruit
    b        burst: save 5 readings (rotate/move the fruit slightly in between)
    n        next fruit  (new fruit_id – do this every time you change the fruit!)
    p        previous fruit_id
    u        undo the last saved reading
    q / ESC  quit

Every physical fruit gets its own fruit_id (F001, F002 ...). All readings of
the same fruit share that id so the notebook can keep them together in the
train/test split (assignment section 7).
"""

import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import pandas as pd

import features as fx

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "data", "dataset.csv")
IMG_DIR = os.path.join(HERE, "data", "images")

META_COLUMNS = ["sample_id", "fruit_id", "label", "label_name", "fruit_type",
                "timestamp", "lighting", "distance_cm", "fruit_fraction", "image_file"]
ALL_COLUMNS = META_COLUMNS + fx.FEATURE_COLUMNS


def load_existing(csv_path):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return df
    return pd.DataFrame(columns=ALL_COLUMNS)


def next_fruit_number(df):
    if df.empty:
        return 1
    nums = df["fruit_id"].astype(str).str.extract(r"(\d+)")[0].dropna().astype(int)
    return int(nums.max()) + 1 if len(nums) else 1


def rewrite_csv(df, csv_path):
    df.to_csv(csv_path, index=False)


def append_row(row, csv_path):
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fruit", default="banana", help="fruit type (use ONE type)")
    ap.add_argument("--lighting", default="desk lamp", help="lighting description (metadata)")
    ap.add_argument("--distance", type=float, default=25, help="fruit-to-camera distance in cm")
    ap.add_argument("--no-lock", action="store_true", help="don't lock webcam auto exposure/white balance (use if image goes dark)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)

    df = load_existing(args.csv)
    fruit_no = next_fruit_number(df)
    label = None
    gains = fx.load_calibration()
    status = "Calibrate with white paper (w), choose class 0/1/2, then SPACE"
    status_time = time.time()

    cap = fx.open_camera(args.camera, lock_auto=not args.no_lock)
    print(__doc__)

    def save_reading(roi, feats, frac):
        nonlocal df
        fruit_id = f"F{fruit_no:03d}"
        sample_no = len(df) + 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_name = f"{fruit_id}_{fx.CLASS_NAMES[label].replace('-', '')}_{stamp}.jpg"
        cv2.imwrite(os.path.join(IMG_DIR, img_name), roi)
        row = {
            "sample_id": f"S{sample_no:04d}", "fruit_id": fruit_id,
            "label": label, "label_name": fx.CLASS_NAMES[label],
            "fruit_type": args.fruit, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "lighting": args.lighting, "distance_cm": args.distance,
            "fruit_fraction": round(frac, 4), "image_file": img_name,
        }
        row.update(feats)
        append_row(row, args.csv)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        return row

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received.")
            break
        frame = cv2.flip(frame, 1)
        frame_wb = fx.apply_white_balance(frame, gains)
        roi = fx.crop_roi(frame_wb)
        feats, mask, frac = fx.extract_features(roi)

        counts = df["label"].astype(int).value_counts().to_dict() if not df.empty else {}
        n_fruits = df["fruit_id"].nunique() if not df.empty else 0
        lines = [
            f"Fruit ID: F{fruit_no:03d}   Class: {fx.CLASS_NAMES.get(label, 'NOT SET (press 0/1/2)')}",
            f"Saved -> Unripe:{counts.get(0, 0)}  Semi:{counts.get(1, 0)}  Ripe:{counts.get(2, 0)}"
            f"   fruits:{n_fruits}",
            f"Fruit in box: {frac*100:.0f}%   WB: {'ON' if gains else 'OFF'}",
        ]
        if feats:
            lines.append(f"R{feats['R_mean']:.0f} G{feats['G_mean']:.0f} B{feats['B_mean']:.0f}"
                         f"  Hue {feats['hue_deg']:.0f}  a*{feats['a_mean']:.0f} b*{feats['b_mean']:.0f}")
        if time.time() - status_time < 4:
            lines.append(status)
        box_color = (0, 255, 0) if feats else (0, 0, 255)
        display = fx.draw_overlay(frame_wb.copy(), mask, lines, box_color)
        cv2.imshow("Collect data  (q = quit)", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("w"):
            gains = fx.compute_white_gains(fx.crop_roi(frame))
            fx.save_calibration(gains)
            status, status_time = "White calibration saved", time.time()
        elif key in (ord("0"), ord("1"), ord("2")):
            label = int(chr(key))
            status, status_time = f"Class set to {fx.CLASS_NAMES[label]}", time.time()
        elif key == ord("n"):
            fruit_no += 1
            status, status_time = f"Now F{fruit_no:03d} - set its class!", time.time()
            label = None
        elif key == ord("p"):
            fruit_no = max(1, fruit_no - 1)
            status, status_time = f"Back to F{fruit_no:03d}", time.time()
        elif key == ord("u"):
            if not df.empty:
                last = df.iloc[-1]
                img_path = os.path.join(IMG_DIR, str(last["image_file"]))
                if os.path.exists(img_path):
                    os.remove(img_path)
                df = df.iloc[:-1]
                rewrite_csv(df, args.csv)
                status, status_time = f"Removed {last['sample_id']}", time.time()
        elif key in (ord(" "), ord("b")):
            if label is None:
                status, status_time = "Set class first (0/1/2)!", time.time()
                continue
            if feats is None:
                status, status_time = "No fruit detected in box!", time.time()
                continue
            shots = 5 if key == ord("b") else 1
            for i in range(shots):
                if i > 0:  # wait ~0.8 s between burst shots so you can turn the fruit
                    t_end = time.time() + 0.8
                    while time.time() < t_end:
                        ok, frame = cap.read()
                        frame = cv2.flip(frame, 1)
                        frame_wb = fx.apply_white_balance(frame, gains)
                        cv2.imshow("Collect data  (q = quit)",
                                   fx.draw_overlay(frame_wb.copy(), None,
                                                   [f"Burst {i+1}/{shots} - turn the fruit"]))
                        cv2.waitKey(1)
                    roi = fx.crop_roi(frame_wb)
                    feats, mask, frac = fx.extract_features(roi)
                    if feats is None:
                        continue
                row = save_reading(roi, feats, frac)
            status, status_time = f"Saved {shots} reading(s) for F{fruit_no:03d}", time.time()

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDataset saved to: {args.csv}  ({len(df)} readings)")


if __name__ == "__main__":
    main()
