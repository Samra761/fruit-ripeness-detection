# Usage guide

Detailed instructions for collecting data, retraining and running the live demo. For an overview and results see the [README](../README.md). Run all commands from the project root.

## 1. Set up the scene (most important for good accuracy)

1. Put a **plain white A4 sheet** on the table as background.
2. Fix the laptop and a **desk lamp**; close curtains (daylight changes during the day).
3. Mark a spot (tape) for the fruit so the **distance stays the same** (e.g. 25 cm).
4. Use **one fruit type**, ideally one variety (e.g. bananas).
5. Make the fruit fill a good part of the green box. The magenta tint shows which pixels are detected as fruit.

## 2. Collect the dataset

```bash
python collect_data.py --fruit banana --lighting "white LED desk lamp" --distance 25
```

| Key | Action |
|---|---|
| `w` | White calibration: fill the box with white paper, press `w` (do this first, and redo if lighting changes) |
| `0` / `1` / `2` | Set class of the current fruit: Unripe / Semi-ripe / Ripe |
| `SPACE` | Save one reading |
| `b` | Burst: 5 readings ~0.8 s apart; turn the fruit between shots |
| `n` | **Next fruit** (new `fruit_id`). Press every time you put down a different fruit |
| `p` | Previous fruit_id |
| `u` | Undo last reading |
| `q` | Quit (data is saved after every reading, so you can resume later) |

**Target:** at least 30–50 readings per class, e.g. 8–10 different fruits per class × 5 readings (turn the fruit: front, back, both ends). More different fruits help more than more readings of the same fruit.

Tip: if you can't find enough fruits at each stage, buy green bananas and photograph the same batch over 5–7 days as they ripen, giving each banana a **new fruit_id at each stage**.

## 3. Use online images or video

`images_to_csv.py` turns an online banana **image dataset** or a **ripening video** into a CSV with the same columns (`data/online_dataset.csv`). It removes the background automatically and writes preview images to `data/online_previews/`. Open a few and check that the magenta area is only the banana.

**Image dataset.** Recommended: *BananaImageBD* on Mendeley Data (classes Green / Semi-ripe / Ripe / Overripe; Overripe is skipped automatically). Download it, unzip, and point the script at the folder containing the class folders:
```bash
python images_to_csv.py --input "BananaImageBD/Ripeness Stages" --source "BananaImageBD (Mendeley Data)"
```
If the folder names aren't recognised, map them yourself: `--class-map "Green=0,Semi-ripe=1,Ripe=2"`.

**Video.** Download the video yourself, watch it, note the time ranges (in seconds) for each stage, and leave gaps at the transitions:
```bash
python images_to_csv.py --video banana_timelapse.mp4 --segments "0-40=0,55-95=1,110-150=2" --every 1 --source "YouTube: <title> by <channel>"
```

In the first data cell of the notebook, `USE` selects the data: `"all"` (default) uses every CSV that exists, or pick one source (`"webcam"`, `"online"`, `"print"`). When webcam readings exist, section 8.1 also tests a model trained only on online data against them.

**Recommendation:** also collect some webcam readings. Online photos have different lighting and cameras than your desk, so the live demo is more reliable when the model has seen your own setup.

## 4. Teaching the model a new picture

1. Put the image in `test_cards/Unripe`, `test_cards/Semi-ripe` or `test_cards/Ripe`. Name it `<picture_name>__<anything>.jpg`; the part before `__` is its group id.
2. `python augment_prints.py` (about 2 minutes) → updates `data/print_augmented.csv`.
3. Open `train_models.ipynb` and click **Run All** → saves the new `models/best_model.joblib`.
4. `python predict_image.py yourpicture.jpg` checks it without the webcam.

Real webcam readings from `collect_data.py` (same scene as the demo) are still the best data; the notebook adds them automatically.

## 5. Train the models

The notebook is already run and saved with outputs. To re-run (e.g. after adding webcam data), open `train_models.ipynb` and run all cells. It:
- checks the data (missing values, duplicates, one label per fruit, outliers),
- plots class balance, boxplots, Lab/chromaticity scatter, correlations, sample images,
- splits train/test with **StratifiedGroupKFold** so that **all readings of one fruit stay on the same side**,
- tunes KNN, SVM, Random Forest, Logistic Regression and Decision Tree with grouped cross-validation,
- reports accuracy, precision, recall, F1 and confusion matrices, plus grouped 5-fold CV,
- compares random vs grouped split to show the data-leakage effect,
- saves `models/best_model.joblib` and all figures/tables in `results/`.

## 6. Live demo + servo sorting

```bash
python predict_live.py                 # no Arduino: sorting is simulated on screen
python predict_live.py --no-lock --port COM4   # Windows (check port in Arduino IDE → Tools → Port)
python predict_live.py --port /dev/ttyACM0   # Linux/macOS
```
Place a fruit in the box. When the prediction is stable for 15 frames, the class is sent **once** to the Arduino and the servo turns to that bin. Remove the fruit to arm for the next one. `s` = force send, `w` = re-calibrate, `q` = quit.
Close the Arduino IDE completely first, because only one program can use the port ("Access is denied" means it is still in use). The program sorts only when 15 frames agree **and** the confidence is at least 70 % (`--min-conf`).

### Servo wiring (Arduino Uno)

| Servo (SG90) wire | Arduino |
|---|---|
| Brown / black (GND) | GND |
| Red (+5 V) | 5V (use an external 5 V supply for big servos like MG996R; join the grounds) |
| Orange / yellow (signal) | Pin 9 |
| Optional LEDs (via 220 Ω) | Pin 4 Unripe, 5 Semi-ripe, 6 Ripe |

Servo angles: Unripe 30°, Semi-ripe 90°, Ripe 150° (change `ANGLES` in the sketch and `SERVO_ANGLES` in `predict_live.py` together). Upload with Arduino IDE (the `Servo` library is built in).

## Troubleshooting

| Problem | Fix |
|---|---|
| Box stays red / "No fruit detected" | Fruit too small in box, or background not white; move closer, or lower `MIN_SATURATION` in `features.py` |
| Background tinted as fruit | Coloured/wooden table: use white paper; raise `MIN_SATURATION` |
| Predictions jump around | Redo white calibration; keep lamp fixed; your webcam may ignore the auto-WB lock, so keep lighting identical to collection |
| Image very dark after start | Run with `--no-lock` (your webcam doesn't like manual exposure) |
| Camera won't open | Try `--camera 1`; close Zoom/Teams/browser tabs using the camera |
| Accuracy good in notebook, bad live | Collection and demo lighting differ. Collect some data in the demo location |
