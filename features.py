"""
features.py  -  Shared colour-feature extraction for the webcam version
of the Fruit Ripeness Detection project.

The webcam replaces the TCS3200 colour sensor. Instead of reading three
frequencies (R, G, B) from the sensor, we:
  1. take a fixed Region Of Interest (ROI) from the webcam frame,
  2. apply white-balance calibration (same idea as calibrating the TCS3200
     against a white card),
  3. separate the fruit pixels from the plain background (mask),
  4. compute colour statistics of the fruit pixels only.

This file is imported by collect_data.py, predict_live.py and the notebook,
so the SAME features are used for training and for live prediction.
"""

import json
import os

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Settings (change here and everything else follows)
# ----------------------------------------------------------------------
ROI_SIZE = 220                 # side of the square sampling box, in pixels
CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "calibration.json")

# Background removal: background should be a plain WHITE / light-grey sheet.
# Fruit pixels are coloured (saturation high) – background is not.
MIN_SATURATION = 40            # 0-255, pixels below this count as background
MIN_VALUE = 30                 # 0-255, ignore very dark pixels / shadows
MIN_FRUIT_FRACTION = 0.10      # need at least 10 % fruit pixels in the ROI

CLASS_NAMES = {0: "Unripe", 1: "Semi-ripe", 2: "Ripe"}

# Order of the feature columns written to the CSV and used by the model
FEATURE_COLUMNS = [
    "R_mean", "G_mean", "B_mean",          # like TCS3200 R, G, B readings
    "r_chroma", "g_chroma", "b_chroma",    # R/(R+G+B) etc. – brightness-independent
    "hue_sin", "hue_cos",                  # circular hue (red wraps 0/360)
    "hue_deg",                             # mean hue in degrees (0-360)
    "sat_mean", "val_mean",                # HSV saturation & brightness
    "hue_std",                             # how uniform the colour is
    "L_mean", "a_mean", "b_mean",          # CIE Lab: a = green(-)..red(+), b = blue(-)..yellow(+)
    "green_frac", "yellow_frac", "red_frac", "brown_frac",   # share of pixels in hue bands
]


# ----------------------------------------------------------------------
# Region of interest
# ----------------------------------------------------------------------
def roi_coords(frame, size=ROI_SIZE):
    """Return (x1, y1, x2, y2) of a centred square box."""
    h, w = frame.shape[:2]
    size = min(size, h, w)
    x1 = (w - size) // 2
    y1 = (h - size) // 2
    return x1, y1, x1 + size, y1 + size


def crop_roi(frame, size=ROI_SIZE):
    x1, y1, x2, y2 = roi_coords(frame, size)
    return frame[y1:y2, x1:x2].copy()


# ----------------------------------------------------------------------
# White-balance calibration  (replacement for TCS3200 white calibration)
# ----------------------------------------------------------------------
WHITE_TARGET = 230.0           # brightness the white paper is scaled to by calibration


def compute_white_gains(roi_bgr):
    """Place a white paper in the box and press w. The gains make the paper
    neutral (removes the colour tint of the light) AND bright white
    (WHITE_TARGET), so a dim room is brightened and an over-bright one toned
    down before the colours are measured."""
    means = roi_bgr.reshape(-1, 3).astype(np.float64).mean(axis=0)  # B, G, R
    means = np.maximum(means, 1.0)
    return (WHITE_TARGET / means).tolist()


def save_calibration(gains, path=CALIBRATION_FILE):
    with open(path, "w") as f:
        json.dump({"gains_bgr": gains}, f, indent=2)


def load_calibration(path=CALIBRATION_FILE):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["gains_bgr"]
    return None


def apply_white_balance(img_bgr, gains):
    if gains is None:
        return img_bgr
    out = img_bgr.astype(np.float32) * np.array(gains, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Fruit mask
# ----------------------------------------------------------------------
def fruit_mask(roi_bgr):
    """Boolean mask of fruit pixels (coloured, not too dark)."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    mask = ((s >= MIN_SATURATION) & (v >= MIN_VALUE)).astype(np.uint8) * 255
    # clean up small specks / holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask > 0


# ----------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------
def extract_features(roi_bgr, mask=None, min_fraction=MIN_FRUIT_FRACTION):
    """
    Returns (features_dict, mask, fruit_fraction).
    features_dict is None if not enough fruit is visible in the box.
    A ready-made boolean mask can be passed in (used by images_to_csv.py).
    """
    if mask is None:
        mask = fruit_mask(roi_bgr)
    fruit_fraction = float(mask.mean())
    if fruit_fraction < min_fraction:
        return None, mask, fruit_fraction

    bgr = roi_bgr[mask].astype(np.float64)                 # N x 3
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[mask].astype(np.float64)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[mask].astype(np.float64)

    B, G, R = bgr.mean(axis=0)
    total = R + G + B + 1e-9

    # OpenCV hue is 0-179 -> convert to degrees 0-358
    hue_deg = hsv[:, 0] * 2.0
    rad = np.deg2rad(hue_deg)
    hs, hc = np.sin(rad).mean(), np.cos(rad).mean()
    mean_hue = (np.rad2deg(np.arctan2(hs, hc)) + 360.0) % 360.0
    # circular standard deviation (degrees)
    Rbar = min(np.hypot(hs, hc), 1.0)
    hue_std = float(np.rad2deg(np.sqrt(-2.0 * np.log(max(Rbar, 1e-9)))))

    sat = hsv[:, 1]
    val = hsv[:, 2]

    # Hue bands (degrees). Brown = orange/red hue but dark.
    dark = val < 90
    red_band = ((hue_deg < 20) | (hue_deg >= 330)) & ~dark
    yellow_band = (hue_deg >= 20) & (hue_deg < 65) & ~dark
    green_band = (hue_deg >= 65) & (hue_deg < 170) & ~dark
    brown_band = ((hue_deg < 50) | (hue_deg >= 330)) & dark

    # OpenCV 8-bit Lab: L 0-255 -> 0-100, a/b offset by 128
    L = lab[:, 0].mean() * 100.0 / 255.0
    a = lab[:, 1].mean() - 128.0
    b = lab[:, 2].mean() - 128.0

    feats = {
        "R_mean": R, "G_mean": G, "B_mean": B,
        "r_chroma": R / total, "g_chroma": G / total, "b_chroma": B / total,
        "hue_sin": hs, "hue_cos": hc, "hue_deg": mean_hue,
        "sat_mean": sat.mean(), "val_mean": val.mean(),
        "hue_std": hue_std,
        "L_mean": L, "a_mean": a, "b_mean": b,
        "green_frac": green_band.mean(), "yellow_frac": yellow_band.mean(),
        "red_frac": red_band.mean(), "brown_frac": brown_band.mean(),
    }
    feats = {k: round(float(v), 5) for k, v in feats.items()}
    return feats, mask, fruit_fraction


def feature_vector(feats):
    """Dict -> list in the fixed FEATURE_COLUMNS order."""
    return [feats[c] for c in FEATURE_COLUMNS]


# ----------------------------------------------------------------------
# Camera helper
# ----------------------------------------------------------------------
def open_camera(index=0, lock_auto=True):
    """Open the laptop webcam. Tries to lock auto white-balance/exposure so
    readings are repeatable (not every webcam driver supports this)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam #{index}. Try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if lock_auto:
        # Let the camera settle for a moment, then freeze its automatic settings
        for _ in range(30):
            cap.read()
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if os.name == "nt" else 1)
    return cap


def draw_overlay(frame, mask=None, text_lines=(), color=(0, 255, 0)):
    """Draw the sampling box, highlight detected fruit pixels and write text."""
    x1, y1, x2, y2 = roi_coords(frame)
    if mask is not None:
        roi = frame[y1:y2, x1:x2]
        tint = roi.copy()
        tint[mask] = (0.6 * tint[mask] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
        frame[y1:y2, x1:x2] = tint
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    y = 25
    for line in text_lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return frame
