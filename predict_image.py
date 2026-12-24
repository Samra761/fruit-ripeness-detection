"""
predict_image.py  -  Predict ripeness from photo files (no webcam needed).

Usage:
    python predict_image.py banana1.jpg
    python predict_image.py photos\\*.jpg          (several files)
    python predict_image.py banana1.jpg --show     (also open a window with the result)

Works best with one banana on a plain, light background.
"""
import argparse
import glob
import os

import cv2
import joblib
import numpy as np
import pandas as pd

import features as fx
from images_to_csv import segment_banana, resize_max

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--model", default=os.path.join(HERE, "models", "best_model.joblib"))
ap.add_argument("--show", action="store_true", help="show each photo with the detected banana and result")
args = ap.parse_args()

bundle = joblib.load(args.model)
model, cols = bundle["model"], bundle["feature_columns"]
names = {int(k): v for k, v in bundle["class_names"].items()}

files = []
for pattern in args.images:
    files += glob.glob(pattern) or [pattern]

for path in files:
    img = cv2.imread(path)
    if img is None:
        print(f"{path}: cannot read file")
        continue
    img = resize_max(img)
    mask = segment_banana(img)
    feats, mask, frac = fx.extract_features(img, mask=mask, min_fraction=0.03)
    if feats is None:
        print(f"{path}: no banana found (fruit covers {frac:.0%} of the photo)")
        continue
    X = pd.DataFrame([[feats[c] for c in cols]], columns=cols)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    probs = "  ".join(f"{names[int(c)]} {p:.0%}" for c, p in zip(model.classes_, proba))
    print(f"{os.path.basename(path)}: {names[pred].upper():9s} ({probs})   hue {feats['hue_deg']:.0f} deg")

    if args.show:
        view = img.copy()
        view[mask] = (0.5 * view[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        out = np.hstack([img, view])
        cv2.putText(out, f"{names[pred]}  {max(proba):.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(out, f"{names[pred]}  {max(proba):.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("prediction (any key = next)", out)
        cv2.waitKey(0)
cv2.destroyAllWindows()
