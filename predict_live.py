"""
predict_live.py  -  Real-time ripeness prediction from the laptop webcam,
optionally driving the servo sorter on an Arduino.

Usage:
    python predict_live.py                      # prediction only (servo simulated on screen)
    python predict_live.py --port COM5          # Windows, Arduino connected
    python predict_live.py --port /dev/ttyACM0  # Linux / macOS

How sorting works:
    When a fruit is placed in the green box and the prediction stays the same
    for --stable frames, the class (0/1/2) is sent ONCE to the Arduino, which
    turns the servo to the matching bin. Remove the fruit (box empty) to
    re-arm for the next one.

Keys:  s = force-send current prediction,  w = re-calibrate white,  q = quit
"""

import argparse
import os
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np
import pandas as pd

import features as fx

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "best_model.joblib")
SERVO_ANGLES = {0: 30, 1: 90, 2: 150}   # must match the Arduino sketch
COLORS = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 0, 255)}   # BGR


def open_serial(port, baud):
    if not port:
        return None
    try:
        import serial  # pyserial
    except ImportError:
        print("pyserial not installed:  pip install pyserial   (running without Arduino)")
        return None
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(2)            # Arduino resets when the port opens
        print(f"Connected to Arduino on {port}")
        return ser
    except Exception as e:
        print(f"Could not open {port}: {e}  (running without Arduino)")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-lock", action="store_true", help="don't lock webcam auto exposure/white balance (use if image goes dark)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--port", default=None, help="Arduino serial port, e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--stable", type=int, default=15, help="frames of identical prediction before sorting")
    ap.add_argument("--min-conf", type=float, default=0.70, help="minimum confidence before sorting")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    cols = bundle["feature_columns"]
    class_names = {int(k): v for k, v in bundle["class_names"].items()}
    print(f"Loaded model: {bundle['model_name']}  (test accuracy {bundle.get('test_accuracy', 0):.2%})")

    gains = fx.load_calibration()
    if gains is None:
        print("WARNING: no calibration.json found - press w with white paper in the box.")

    ser = open_serial(args.port, args.baud)
    cap = fx.open_camera(args.camera, lock_auto=not args.no_lock)

    history = deque(maxlen=args.stable)
    prob_hist = deque(maxlen=args.stable)
    sent_for_this_fruit = False
    last_action = ""
    sorted_count = Counter()

    WIN = "Fruit ripeness - live (q = quit)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame_wb = fx.apply_white_balance(frame, gains)
        roi = fx.crop_roi(frame_wb)
        feats, mask, frac = fx.extract_features(roi)

        lines = [f"Model: {bundle['model_name']}   Arduino: {'connected' if ser else 'simulated'}"]
        color = (180, 180, 180)
        if feats is None:
            history.clear(); prob_hist.clear()
            sent_for_this_fruit = False          # box empty -> ready for next fruit
            lines.append("Place fruit in the box")
        else:
            X = pd.DataFrame([[feats[c] for c in cols]], columns=cols)
            pred = int(model.predict(X)[0])
            history.append(pred)
            if hasattr(model, "predict_proba"):
                prob_hist.append(model.predict_proba(X)[0])
            vote, n = Counter(history).most_common(1)[0]
            conf = float(np.mean(prob_hist, axis=0)[list(model.classes_).index(vote)]) if prob_hist else n / len(history)
            color = COLORS.get(vote, (255, 255, 255))
            lines.append(f"Prediction: {class_names[vote]}   ({conf:.0%})")
            lines.append(f"Hue {feats['hue_deg']:.0f} deg  a*{feats['a_mean']:.0f}  b*{feats['b_mean']:.0f}"
                         f"  fruit {frac:.0%}")

            stable = len(history) == history.maxlen and n == len(history) and conf >= args.min_conf
            if stable and not sent_for_this_fruit:
                if ser:
                    ser.write(str(vote).encode())
                sorted_count[vote] += 1
                last_action = f"SORTED -> {class_names[vote]} bin (servo {SERVO_ANGLES[vote]} deg)"
                print(last_action)
                sent_for_this_fruit = True

        if last_action:
            lines.append(last_action)
        lines.append("Sorted: " + "  ".join(f"{class_names[k]}:{sorted_count[k]}" for k in sorted(class_names)))

        display = fx.draw_overlay(frame_wb.copy(), mask, lines, color)
        cv2.imshow("Fruit ripeness - live (q = quit)", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("w"):
            gains = fx.compute_white_gains(fx.crop_roi(frame))
            fx.save_calibration(gains)
            print("White calibration updated")
        elif key == ord("s") and history:
            vote = Counter(history).most_common(1)[0][0]
            if ser:
                ser.write(str(vote).encode())
            last_action = f"MANUAL -> {class_names[vote]} (servo {SERVO_ANGLES[vote]} deg)"
            print(last_action)

        if ser and ser.in_waiting:
            msg = ser.readline().decode(errors="ignore").strip()
            if msg:
                print("Arduino:", msg)

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()


if __name__ == "__main__":
    main()
