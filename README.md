# KiRo — Find the Right Ride
All files are in kiro-ride-check/."
A height-check station for the entrance of the Children's Grand Park amusement area (Seoul). A child stands on the footprint mark, a webcam estimates their height from body segments, and a small TFT screen shows which rides they can take (green), which need a staff check (yellow) and which they cannot take (red). A separate LED guide map lights the route to a ride when its button is pressed.

ACDT 2026 Project 2 · Grand Project (STDT × ACDT) · Group A2-G7 · Track: Physical computing + AI

## How it works

```
Webcam ──► MediaPipe pose ──► 5 body segments (head, torso, thigh, shin, ankle)
                               │  cm scale from 4 ArUco markers on the backboard
                               ▼
                         raw_sum (non-ML baseline)
                               │
                               ▼
                 Model A: Gradient Boosting quantile regression
                 (correction = true height − raw_sum, 5/50/95%)
                               │  h, σ
                               ▼
          P(height ≥ limit) = Φ((h − L) / σ)
          green ≥ 0.999 · red ≤ 0.01 · otherwise yellow (staff check)
          HOLD if < 5 good frames, markers missing, camera moved, two people
                               │
                               ▼
            Laptop ──USB serial──► Arduino Uno + 2.4" TFT (result screen)

LED guide map (independent): button Uno ──serial──► LED Uno ──► route LEDs
```

Inference runs on a laptop (MediaPipe real-time pose estimation does not fit on the Uno). The Uno only displays.

## Repository layout

| Path | Contents |
|---|---|
| `python/station.py` | Main loop: capture, measure, AI correction, Φ decision, fail-safe HOLD, TFT output, shadow baseline, `log.csv` and `loop_log.csv` |
| `python/measure.py` | Pose landmarks, 5 segments, ArUco homography, perspective correction, posture rules |
| `python/view.py` | Analysis screen (segments, baseline vs AI height, probability bars, latency) |
| `python/dataset.py` | Data loading and feature table |
| `python/3_collect_data.py` | Data collection for S1/S2 (11 posture sets per person) |
| `python/4_train.py` | LOPO training (model A, model B), threshold selection, final evaluation on S3 |
| `python/config.json`, `rides.json`, `thresholds.json` | Camera/marker settings, ride height limits, chosen thresholds |
| `python/height_model.joblib`, `height_model_linear.joblib` | Final (GB) and first (linear) models |
| `python/data/` | S0 (pilot, excluded), S1, S2 (train/validation), S3 (locked test). Numeric features only, no images |
| `python/results/` | `train_1207_112344.txt` (LOPO), `final_1207_113606.txt` (locked test report), per-set results |
| `python/demo_logs/` | `log.csv` and `loop_log.csv` from development and the 8–9 Dec demo |
| `arduino/tft_display/` | TFT result screen (Uno + 2.4" MCUFRIEND shield), Korean font bitmaps |
| `arduino/map_led/`, `arduino/map_button/` | LED guide map: LED Uno and button Uno |
| `arduino/legacy/esp32_sensor/` | Ultrasonic node (ESP32 + HC-SR04). Removed from the final system on 4 Dec |
| `docs/setup_ko.md` | Full setup and run guide (Korean) |
| `docs/aruco_markers_A4.pdf` | Backboard markers (print at 100%) |

## Setup

Python 3.10+:

```
pip install -r requirements.txt
```

`pose_landmarker_full.task` (MediaPipe) is downloaded automatically on the first run of `measure.py`.

Arduino IDE libraries: MCUFRIEND_kbv, Adafruit GFX, Adafruit TouchScreen (TFT); Adafruit NeoPixel (LED map, if used).

Hardware:
- 1080p USB webcam on a tripod, portrait orientation
- Backboard with 4 ArUco markers (DICT_4X4_50, IDs 0–3, 9.6 cm) at (±30, 40) and (±30, 150) cm from the footprint centre
- Arduino Uno + 2.4" TFT shield on USB serial (115200)
- LED map: LED Uno (route lines on D5–D10) + button Uno (14 tact buttons on D2–D12, A0–A2), button Uno TX → LED Uno D11, common GND

Measure your own setup and update `config.json` (`markers`, `marker_size_cm`, `camera_height_cm`, `camera_distance_cm`, `camera_index`, `rotate`). See `docs/setup_ko.md`, sections 3–4.

## Run

```
cd python
python station.py --no-sonar            # space = measure, r = reset, q = quit
python station.py --no-sonar --auto     # auto-measure when someone stands still for 1 s
python station.py --tft-test            # TFT check
```

## Reproduce the results

```
cd python
python 4_train.py              # LOPO on S1+S2 → models, thresholds.json, results/train_*.txt
python 4_train.py --final      # locked test on S3 → results/final_*.txt (runs once; --again to rerun)
```

Headline result on the locked test set S3 (5 people, 55 sets, 33 sets where all methods gave a result):

| Metric | Target | Baseline (raw sum) | First model (linear) | Final model (GB) |
|---|---|---|---|---|
| Height MAE (cm) | ≤ 1.5 | 19.17 | 3.15 | 2.77 |
| Unsafe green (too short but green) | 0 | 132/220 | 5/220 | 0/220 |
| Yellow rate (\|height − limit\| ≥ 2 cm) | ≤ 20% | 40.0% | 94.5% | 95.0% |
| 90% interval coverage | 85–95% | 0% | 84.8% | 72.7% |

MAE difference (final − baseline): −16.4 cm, person-level bootstrap 95% CI [−18.4, −14.6]. Wilcoxon p = 0.0625 (n = 5, the smallest p possible for a two-sided test at this n).

## Known limits

- No data from children; training heights 115–186 cm (two short participants, both in training only)
- Test set is 5 team members who also appear in training sessions; S2 and S3 were recorded on the same day
- Indoor lab lighting only
- 95% of decisions are yellow: safe, but it does not yet reduce staff checks

## Privacy

No images or video are stored. Only numeric features (segment lengths, joint angles) and coded IDs (P01, E01) are saved. External participants gave consent.

