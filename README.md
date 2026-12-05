# AIML ZG540 - Video Analysis: EL Assignment (Action Recognition: Appearance vs Motion)

This repository hosts the implementation for the **BITS Pilani WILP AIML ZG540 (Video Analysis)** Experiential Learning assignment comparing frame-level appearance features (**ResNet-18** pretrained on ImageNet) against spatio-temporal motion features (**R3D-18** pretrained on Kinetics-400) using a frozen backbone and a shared logistic-regression classifier head.

## Repository Contents

- `RollNumber_VA_EL_ActionRecognition.ipynb` — Complete end-to-end Jupyter notebook covering:
  - Automated UCF101 subset download & verification (`50` clips per class, `3–30 s`, OpenCV-readable, with `sources.csv`)
  - **Part A**: `load_dataset`, `split_by_source`, `sample_frames`, `preprocess_frames`
  - **Part B**: `extract_frame_features`, `temporal_pool`, `extract_clip_features`, `l2_normalize`
  - **Part C**: `fit_head`, `evaluate_classifier`, `top_confusion`, `motion_gain`
  - **Part D**: Printed dataset table, model comparison table (`2D mean-pool`, `2D max-pool`, `3D CNN`), motion analysis (`top_confusion`, `gained`/`lost` clips), and visual plots
- `tests/test_pipeline.py` — Unit tests verifying exact function signatures, defaults, and core data/evaluation logic directly from the notebook cells.
- `.gitignore` — Excludes downloaded video datasets, cached feature arrays, and Jupyter checkpoints.

## Chosen Classes & Contrast Pair

- **Classes (3)**: `CricketBowling`, `CricketShot`, `SoccerPenalty` (`50` clips each, `150` clips total)
- **Contrast Pair**: `CricketBowling` vs `CricketShot` (*Similar sport*: same cricket pitch, stumps, turf, and player attire; motion trajectory distinguishes bowling vs batting)
- **Dataset Source**: UCF101 (Soomro et al., CRCV-TR-12-01, 2012), mirrored via `quchenyuan/UCF101-ZIP`

## Mandatory Submission Instructions (BITS Pilani Prayogshala)

> **Important:** Per assignment rules, final execution and PDF export **must** be performed on **BITS Pilani Prayogshala**.

1. Clone this repository inside your Prayogshala workspace:
   ```bash
   git clone https://github.com/NEURO009/Video-analysis-assignment.git
   cd Video-analysis-assignment
   ```
2. Rename `RollNumber_VA_EL_ActionRecognition.ipynb` to replace `RollNumber` with your actual BITS Pilani ID (e.g., `2024AB12345_VA_EL_ActionRecognition.ipynb`).
3. Open the notebook in Prayogshala and run **Kernel -> Restart & Run All**.
   - The notebook will download only the 3 selected classes (`~140 MB` via HTTP Range requests from UCF101), verify `50` clips of `3–30 s` per class, extract features, tune `C` on validation only, evaluate once on test, and print Part D outputs + plots.
4. Confirm all outputs are visible and export the executed notebook to PDF (`<RollNumber>_VA_EL_ActionRecognition.pdf`).
5. Package both files into `<RollNumber>_VA_EL_ActionRecognition.zip`:
   - `<RollNumber>_VA_EL_ActionRecognition.ipynb`
   - `<RollNumber>_VA_EL_ActionRecognition.pdf`
