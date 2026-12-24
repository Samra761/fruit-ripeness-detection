# 🍌 Fruit Ripeness Detection and Quality Grading

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-Uno-00878F?logo=arduino&logoColor=white)

A laptop webcam grades bananas as **Unripe**, **Semi-ripe** or **Ripe**, and an Arduino-driven servo turns to the matching bin. The webcam does the job of a TCS3200 colour sensor: it is calibrated on white paper, the background is removed, and 19 colour features go to an SVM classifier.

**91.0% test accuracy** overall · **94.4%** on real banana photos · **90.2% ± 1.5%** in grouped 5-fold cross-validation

| Unripe → 30° bin | Semi-ripe → 90° bin |
|:---:|:---:|
| ![Live prediction: Unripe](docs/images/live_unripe.png) | ![Live prediction: Semi-ripe](docs/images/live_semiripe.png) |

*Live runs on printed test pictures. Magenta marks the pixels detected as fruit. These screenshots come from the first version of the model; see [Printed pictures](#printed-pictures) for what changed.*

## Contents

[How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [Hardware](#hardware) · [Dataset](#dataset) · [Project structure](#project-structure) · [Limitations](#limitations) · [Team](#team)

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[White calibration]
    B --> C[220 x 220 box]
    C --> D[Fruit mask]
    D --> E[19 colour features]
    E --> F[SVM]
    F -->|15 stable frames, 70% confidence| G[Arduino over USB]
    G --> H[Servo: 30 / 90 / 150 deg]
```

1. **Calibrate.** Pressing `w` on white paper scales each colour channel so the paper reads 230. This removes the lamp's tint and brightens a dim image.
2. **Find the fruit.** White paper has almost no saturation, so a saturation threshold separates the banana from the background.
3. **Measure colour.** RGB, chromaticity, hue, saturation, CIE Lab and the share of green, yellow, red and brown pixels.
4. **Classify and sort.** When 15 frames in a row agree, one character (`0`, `1` or `2`) is sent to the Arduino.

![Dataset photos and the detected banana pixels](results/sample_images.png)

## Results

All readings of one banana photo stay on the same side of the train/test split. The test set has 620 readings from 161 photos and pictures the models never saw.

| Model | Test accuracy | Macro F1 | Grouped 5-fold CV |
|---|:---:|:---:|:---:|
| **SVM (RBF, C = 10, γ = 0.01)** | **91.0%** | **0.911** | **90.2% ± 1.5** |
| KNN | 90.5% | 0.905 | 89.5% ± 1.7 |
| Logistic Regression | 90.3% | 0.904 | 89.2% ± 2.1 |
| Random Forest | 88.9% | 0.889 | 89.1% ± 2.2 |
| Decision Tree | 87.7% | 0.878 | 83.9% ± 3.6 |

![Model comparison](results/model_comparison.png)

**SVM by data source:** 94.4% on real photos and 79.3% on simulated prints, which are harder because of faded ink and extreme lighting.

**SVM confusion matrix** (564 of 620 correct):

| True ↓ / Predicted → | Unripe | Semi-ripe | Ripe | Recall |
|---|:---:|:---:|:---:|:---:|
| **Unripe** | **181** | 26 | 5 | 0.85 |
| **Semi-ripe** | 0 | **198** | 6 | 0.97 |
| **Ripe** | 0 | 19 | **185** | 0.91 |

Most errors are between neighbouring stages. [Confusion matrices for all five models](results/confusion_matrices.png)

### Ripening is a move from green to yellow

Mean hue falls from 79° (Unripe) to 55° (Semi-ripe) and 48° (Ripe), while Lab a* rises from −16.7 to +1.4. Hue and a* together carry about 55% of the Random Forest's feature importance.

![Classes in Lab and chromaticity space](results/scatter_colour_space.png)

<details>
<summary><b>More charts:</b> feature importance, feature distributions, class balance, correlation</summary>

![Feature importance](results/feature_importance.png)
![Feature distributions per class](results/feature_boxplots.png)
![Class balance](results/class_balance.png)
![Feature correlation](results/correlation.png)

</details>

### Why the split is grouped

Copies of one photo are nearly identical. A random split puts them in both train and test and reports 93.9%, which is 3.7 points too optimistic compared with the grouped 90.2%.

### Printed pictures

The first model graded a printed ripe banana as Semi-ripe, because prints look duller through a webcam. `augment_prints.py` simulates that effect, and the model was retrained with it. In the next live run, printed pictures were sorted to the Ripe bin as well.

![Simulated webcam views of the printed pages](docs/images/print_simulation.png)

## Quick start

```bash
git clone https://github.com/Samra761/fruit-ripeness-detection.git
cd fruit-ripeness-detection
pip install -r requirements.txt
```

A trained model is included, so you can run it straight away:

```bash
python predict_live.py                          # webcam only, sorting shown on screen
python predict_live.py --port COM4              # with the Arduino (Windows)
python predict_live.py --port /dev/ttyACM0      # with the Arduino (Linux)
python predict_image.py photo.jpg               # grade a photo, no webcam needed
```

Fill the box with white paper and press **`w`** first, then show a banana on a white background. Other keys: `s` sends the current class, `q` quits. If the image is very dark, add `--no-lock`.

Data collection, retraining and troubleshooting are covered in the **[usage guide](docs/USAGE.md)**.

## Hardware

| Prototype | Wiring |
|:---:|:---:|
| ![Prototype](docs/images/prototype.jpg) | ![Wiring diagram](docs/wiring_diagram.png) |

| Part | Arduino Uno pin |
|---|---|
| SG90 servo signal | 9 |
| Servo power / ground | 5V / GND |
| LEDs: Unripe, Semi-ripe, Ripe (220 Ω each) | 4, 5, 6 |

Upload [`servo_sorter.ino`](arduino/servo_sorter/servo_sorter.ino) with the Arduino IDE, then close the IDE so Python can use the port.

## Dataset

| Source | Rows | Notes |
|---|:---:|---|
| [BananaImageBD v2](https://data.mendeley.com/datasets/ptfscwtnyz/2) | 1,848 | 616 real photos × 3 augmented copies |
| Print simulation | 630 | Simulated webcam views of 8 pictures in `test_cards/`, not real measurements |
| **Total** | **2,478** | 846 Unripe, 819 Semi-ripe, 813 Ripe |

BananaImageBD: Mendeley Data, DOI [10.17632/ptfscwtnyz.2](https://doi.org/10.17632/ptfscwtnyz.2). Its Overripe class is not used.

## Project structure

```
├── features.py               calibration, fruit mask and the 19 features
├── predict_live.py           live webcam grading and servo sorting
├── predict_image.py          grade photo files
├── collect_data.py           record labelled webcam readings
├── images_to_csv.py          turn an image dataset or video into features
├── augment_prints.py         simulate printed pictures seen by a webcam
├── video_contact_sheet.py    frame grid for choosing video time ranges
├── train_models.ipynb        exploration, training and evaluation
├── arduino/servo_sorter/     Arduino sketch
├── data/                     feature CSVs and mask previews
├── models/                   trained SVM
├── results/                  charts and result tables
├── test_cards/               pictures used for the print simulation
└── docs/                     report, usage guide, wiring, printable test pages
```

## Limitations

- **New printed pictures are harder.** Pictures left out of training were graded correctly 79.9% of the time on average.
- **Live accuracy has not been measured.** The live runs show the pipeline working on printed pictures; the percentages above come from the test set.
- **Lighting matters.** Use a steady lamp and recalibrate each session.
- **One side only.** The camera cannot see spots on the back of the fruit.

## Team

Group 8, BEE 61-C, NUST Military College of Signals (Machine Learning Lab)

Samra Mehmood · M. Ali Razzaq · Hijab Fatima · Adan Aurangzeb · Faiza Rehman

Full write-up: [lab report (PDF)](docs/Group8_OEL_ML.pdf)
