# AIDA 2026 NSL Dual-Task Challenge — Project Writeup & Results

## 1. Dataset & Task Overview (`d:\AIDA Final`)
- **Task 1 (`translation`)**: `281` training sequences (`train_t1.csv`), `279` unique Nepali phrases (Devanagari script).
- **Task 2 (`recognition`)**: `1,737` training sequences (`train_t2.csv`) across `1,498` sign classes (`sign_to_prediction_index_map.json`).
- **Test Set (`test.csv`)**: `174` sequences (`sequence_id, task_type, path, participant_id`).
- **Landmarks**: `.npz` archives containing `pose (T, 33, 4)`, `left_hand (T, 21, 3)`, `right_hand (T, 21, 3)`, and `face (T, 468, 3)` in `float32`.
- **Official Metric (`metric.py`)**:
  - `S_final = 0.50 * S_T1 + 0.50 * S_T2`
  - `S_T1 = 0.40 * BLEU-4 + 0.30 * ROUGE-L + 0.30 * ChrF++`
  - `S_T2 = 0.40 * Accuracy + 0.60 * Macro F1`

---

## 2. Work Completed

### A. Exploratory Data Analysis & Dynamic Sign Visualization
- **`eda_task1_translation.ipynb`** & **`eda_task2_recognition.ipynb`**: Separate EDA notebooks analyzing phrase/class distributions, signer splits, sequence frame lengths, and landmark detection rates.
- **`mediapipe_connections.py`**: Default MediaPipe Pose (33 keypoints) and Hand (21 keypoints) connections with `animate_landmarks()` (`matplotlib.animation.FuncAnimation` → JS-HTML) embedded in both EDA notebooks.

### B. Sign Language Competition Analysis
- **`nsl_competition_analysis.md`**: Extracted winning patterns from **Google ASL Fingerspelling** (Squeezeformer + Transformer Decoder), **Google ISLR** (`Hoyso1stPlaceNet`: 1D-CNN + ECA + Transformer + Cosine Head), and **ChaLearn** (ST-GCN), plus low-resource adaptations for AIDA 2026 NSL.

### C. Per-Model Directory Structure
Every model is isolated under `models/<model_name>/` with `pipeline.py`, `submission.csv` (174 rows), and `model_info.tex`:
- **Pure-NumPy Baselines**: `baseline_knn_centroid`, `ridge_classifier`, `temporal_pyramid_knn`, `mlp_numpy`, `svd_prototype` (plus `final_winning_models.ipynb`).
- **GPU PyTorch SOTA Pipelines (`gpu_env`, NVIDIA GeForce GTX 1060)**:
  - `sota_hoyso_squeezeformer`: 126-keypoint 2D pruning + nose-centered global + wrist-centered local + `dx/dx2` (`1,008` channels), SSL Masked Pretraining + `Hoyso1stPlaceNet` (Cosine Head) for Task 2, and `PreLN_SqueezeformerSLT` (with cross-task stitching Stage 1 → Stage 2) for Task 1.
  - `sota_ensemble_mbr`: 30-epoch SSL + `Hoyso1stPlaceNet` + `PreLN_SqueezeformerCls` ensemble (`0.65 / 0.35`) with 5× TTA for Task 2, and Cross-Task `PreLN_SqueezeformerSLT` + `temporal_pyramid_knn` top-3 + **MBR consensus decoding** for Task 1.
  - `sota_v2_full`: Coordinate-level augmentations (horizontal flip + hand swap, spatial affine ±12°, temporal resample `0.75–1.25×`) before `dx/dx2`, 2-seed Task 2 ensemble with 100% full-data retraining, and `Beam(4)` + MBR for Task 1.

---

## 3. Observed Benchmark Metrics

| Model | Task 1 (`S_T1`) | Task 2 (`S_T2`) | Overall (`S_final`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `baseline_knn_centroid` | — | — | `0.0468` | 5-Fold CV, global stats |
| `ridge_classifier` | `0.0750` | `0.0007` | `0.0379` | 5-Fold CV, dual Ridge |
| `temporal_pyramid_knn` | **`0.0957`** | `0.0073` | `0.0515` | 5-Fold CV, 3-bin pyramid |
| `mlp_numpy` | `0.0907` | `0.0000` | `0.0453` | 5-Fold CV, 2-layer ReLU MLP |
| `svd_prototype` | `0.0923` | `0.0021` | `0.0472` | 5-Fold CV, Truncated SVD |
| `sota_hoyso_squeezeformer` (initial) | `0.0292` | `0.0837` | `0.0564` | Val split, GTX 1060 (`156.3s`) |
| `sota_hoyso_squeezeformer` (stitched) | `0.0566` | **`0.0862`** | `0.0714` | +Cross-task stitching (`243.3s`) |
| `sota_ensemble_mbr` | `0.0816` | `0.0858` | **`0.0837`** | +Ensemble, 5× TTA, MBR (`431.6s`) |
| `sota_stgcn_posestitch` | `0.0670` | `0.0049` | `0.0359` | Interp + ST-GCN+MSTA + Beam(4) (`2484.4s`) |

*(Combining the best per-task models—`temporal_pyramid_knn` for T1 at `0.0957` and `sota_hoyso_squeezeformer` for T2 at `0.0862`—gives `0.0910`.)*
