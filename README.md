# Fruit Ripeness Detection & Quality Grading: Webcam Version

ML Lab OEL. This follows the original assignment, but the **TCS3200 colour sensor is replaced by the laptop webcam**. The Arduino is kept only for the servo sorting gate (optional; without it the sorting is shown on screen).

```
 Laptop webcam ──► Python (OpenCV)                    ──► ML model ──► class 0/1/2 ──► Arduino ──► Servo
                   white-balance → fruit mask →                         (PySerial)                  bins
                   colour features (R,G,B, HSV, Lab…)
```

## What's already done (results in this folder)

The project includes the data, a trained model and results, so it works right after unzipping.

**Training data (2,478 rows):**
1. *BananaImageBD v2*, ripeness-stage images (Mendeley Data, DOI [10.17632/ptfscwtnyz.2](https://data.mendeley.com/datasets/ptfscwtnyz/2)). Real photos of bananas on white/light paper. Green → Unripe, Semi-ripe, Ripe; Overripe not used. 616 original photos × 3 augmented copies = **1,848 rows**. Cite this dataset in your report.
2. **Printed test pictures** (`test_cards/`): 8 banana pictures (including the 3 demo print pages). `augment_prints.py` simulates how each one looks when **printed and seen through the laptop webcam** (duller ink, dim / bright / tinted light, blur, noise, different sizes in the box) and measures it with the same code as the live program: **630 simulated rows**. These are simulations, not real webcam readings.

Every photo/picture has one `fruit_id`, so all its readings stay on the same side of the train/test split.

**Results** (grouped test set: 161 photos/pictures the models never saw):

| Model | Test accuracy | Test macro-F1 | Grouped 5-fold CV accuracy |
|---|---|---|---|
| **SVM (RBF)** (selected, C = 10, γ = 0.01) | **91.0 %** | 0.911 | 90.2 % ± 1.5 |
| KNN | 90.5 % | 0.905 | 89.5 % ± 1.7 |
| Logistic Regression | 90.3 % | 0.904 | 89.2 % ± 2.1 |
| Random Forest | 88.9 % | 0.889 | 89.1 % ± 2.2 |
| Decision Tree | 87.7 % | 0.878 | 83.9 % ± 3.6 |

* The test set now mixes real photos and the harder simulated print readings. On the **real photos alone** the SVM still scores **94.4 %**, the same as before the print data was added (94.6 %).
* **Printed demo pages** (`Banana test pictures - normal bananas (print).pdf`): on 100 new simulated webcam views each, Unripe 100 %, Semi-ripe 89 %, Ripe 98 % correct, and all three are correct in bright, normal and dim light.
* Notebook section 8.2 tests each printed picture **without** training on it (leave-one-picture-out): 80 % on average. So the model is reliable on the pictures it was trained on; for completely new pictures, add them to `test_cards/` first (see below).
* A random split would give 93.9 % instead of the honest grouped 90.2 %: the data-leakage effect the assignment warns about.

**Important after unzipping:** white calibration now also **brightens** the image (`WHITE_TARGET = 230` in `features.py`). Press **w** with white paper once, so a new `calibration.json` is saved.

### Teaching the model a new picture

1. Put the image in `test_cards/Unripe`, `test_cards/Semi-ripe` or `test_cards/Ripe`. Name it `<picture_name>__<anything>.jpg`; the part before `__` is its group id.
2. `python augment_prints.py` (about 2 minutes) → updates `data/print_augmented.csv`.
3. Open `train_models.ipynb` and click **Run All** → saves the new `models/best_model.joblib`.
4. `python predict_image.py yourpicture.jpg` checks it without the webcam.

Real webcam readings from `collect_data.py` (same scene as the demo) are still the best data; the notebook adds them automatically.

## How the webcam replaces the TCS3200

| TCS3200 approach | Webcam approach (this project) |
|---|---|
| Sensor reads R, G, B frequency of a small spot | A fixed green box in the frame is the "sensor spot"; mean R, G, B of fruit pixels |
| Calibrate on white and black card | Press **w** with white paper in the box → per-channel gains saved in `calibration.json` |
| Fixed distance & covered enclosure | Fixed laptop/lamp/fruit position, plain white background, camera auto white-balance/exposure locked |
| 3 features (R, G, B) | 19 colour features: RGB, chromaticity, hue, saturation, CIE Lab a*/b*, colour uniformity, % green/yellow/red/brown pixels |
| Background not an issue (sensor touches fruit) | Background pixels removed with a saturation mask, so only fruit is measured |

## Files

| File | Purpose |
|---|---|
| `features.py` | Shared feature extraction, calibration, fruit mask (used by every other file) |
| `collect_data.py` | Webcam data collection & labelling → `data/dataset.csv` + crops in `data/images/` |
| `train_models.ipynb` | EDA, preprocessing, grouped train/test split, 5 models, evaluation, saves best model |
| `images_to_csv.py` | Converts an online image dataset or a ripening video into the same CSV format |
| `predict_live.py` | Live webcam prediction + sends class to Arduino for sorting |
| `arduino/servo_sorter/servo_sorter.ino` | Arduino sketch: receives '0'/'1'/'2' and moves the servo |
| `augment_prints.py` | Simulates printed pictures seen through the webcam → `data/print_augmented.csv` |
| `predict_image.py` | Predicts ripeness from photo files (no webcam needed) |
| `test_cards/` | The banana pictures used for print simulation (Unripe / Semi-ripe / Ripe folders) |
| `data/print_augmented.csv` | 630 simulated webcam readings of the printed pictures |
| `docs/` | Wiring diagram, technical report PDF |
| `video_contact_sheet.py` | Makes a labelled grid of video frames, to choose time ranges for `images_to_csv.py --video` |
| `data/online_dataset.csv` | **Ready dataset**: 1,848 rows of colour features from BananaImageBD (real banana photos) |
| `data/online_previews/` | Example photos with the detected banana pixels shown in magenta |
| `models/best_model.joblib` | Trained SVM model (online photos + print simulation), ready for `predict_live.py` |
| `results/` | All charts and tables produced by the notebook, ready for the report |

## 1. Install

```bash
pip install -r requirements.txt
```
(Python 3.9+. Jupyter Notebook or Google Colab for the notebook. On Colab, upload `features.py` and your `data/` folder next to the notebook. Data collection and live prediction must run on the laptop because they need the webcam.)

## 2. Set up the scene (most important for good accuracy)

1. Put a **plain white A4 sheet** on the table as background.
2. Fix the laptop and a **desk lamp**; close curtains (daylight changes during the day).
3. Mark a spot (tape) for the fruit so the **distance stays the same** (e.g. 25 cm).
4. Use **one fruit type**, ideally one variety (e.g. bananas).
5. Make the fruit fill a good part of the green box. The magenta tint shows which pixels are detected as fruit.

## 3. Collect the dataset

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

Tip: if you can't find enough fruits at each stage, buy green bananas and photograph the same batch over 5–7 days as they ripen, giving each banana a **new fruit_id at each stage**. Note in your report that this is how you did it.

## 3b. Using online data (allowed by your professor)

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

In the notebook, set `USE = "webcam"`, `"online"` or `"both"` in the first data cell. With `both`, section 8.1 also tests a model trained only on online data against your webcam readings. That's a good result for the report, because it shows how much lighting and camera matter.

**Strong recommendation:** even with online data, collect some webcam readings (a few bananas per class). Online photos have different lighting and cameras than your desk, and the live demo will be far more reliable if the model has seen your own setup. Cite the dataset or video in your report.

## 4. Train the models

The notebook is already run and saved with outputs. To re-run (e.g. after adding webcam data), open `train_models.ipynb` and run all cells. It:
- checks the data (missing values, duplicates, one label per fruit, outliers),
- plots class balance, boxplots, Lab/chromaticity scatter, correlations, sample images,
- splits train/test with **StratifiedGroupKFold** so that **all readings of one fruit stay on the same side** (section 7 of the assignment),
- tunes KNN, SVM, Random Forest, Logistic Regression and Decision Tree with grouped cross-validation,
- reports accuracy, precision, recall, F1 and confusion matrices, plus grouped 5-fold CV,
- compares random vs grouped split to show the data-leakage effect,
- saves `models/best_model.joblib` and all figures/tables in `results/` (use them in your report).

## 5. Live demo + servo sorting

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

## Deliverables checklist (from the assignment)

- [ ] Working prototype: webcam + Arduino servo, with wiring diagram (table above; draw it in Fritzing/Tinkercad)
- [ ] Arduino code (`servo_sorter.ino`) + Python code (`features.py`, `collect_data.py`, `predict_live.py`, notebook)
- [ ] Dataset CSV(s): `data/dataset.csv` (webcam) and/or `data/online_dataset.csv` (with source cited) + data dictionary (section 2 of the notebook)
- [ ] Preprocessing + train/test split explanation (notebook sections 4, 5, 8)
- [ ] Demo video (screen-record `predict_live.py` + phone video of the servo)
- [ ] Final technical report + individual contribution statement
