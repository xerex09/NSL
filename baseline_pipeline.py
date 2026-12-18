"""AIDA 2026 NSL Dual-Task Challenge -- Baseline Pipeline.

Pure NumPy + Pandas baseline using torso-normalized pose & hand landmark
statistics with cosine-similarity nearest-centroid (Task 2: Recognition)
and nearest-neighbor retrieval (Task 1: Translation).

Usage:
    python baseline_pipeline.py
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

DATA_DIR = Path("final-public") if Path("final-public").is_dir() else Path(".")
OUTPUT_PATH = Path("submission.csv")

# Load official metric.py
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("metric", DATA_DIR / "metric.py")
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)


def extract_sequence_features(npz_path: Path) -> np.ndarray:
    """Extract a fixed-length, torso-normalized feature vector from an .npz file."""
    with np.load(npz_path) as d:
        pose = d["pose"][:, :, :3].astype(np.float32)  # (T, 33, 3)
        lh = d["left_hand"].astype(np.float32)  # (T, 21, 3)
        rh = d["right_hand"].astype(np.float32)  # (T, 21, 3)

    # Concatenate pose + left_hand + right_hand -> (T, 75, 3)
    kpts = np.concatenate([pose, lh, rh], axis=1)

    # Torso normalization: center on mid-shoulder (pose 11 & 12), scale by shoulder width
    left_sh = pose[:, 11:12, :]
    right_sh = pose[:, 12:13, :]
    center = 0.5 * (left_sh + right_sh)
    scale = np.linalg.norm(left_sh - right_sh, axis=-1, keepdims=True)
    scale = np.where(scale > 1e-4, scale, 1.0)

    valid_mask = (kpts != 0).any(axis=-1, keepdims=True)
    norm_kpts = np.where(valid_mask, (kpts - center) / scale, 0.0)
    flat = norm_kpts.reshape(len(norm_kpts), -1)  # (T, 225)

    # Temporal statistics: mean, std, min, max
    feat_mean = flat.mean(axis=0)
    feat_std = flat.std(axis=0)
    feat_min = flat.min(axis=0)
    feat_max = flat.max(axis=0)

    # Temporal velocity (first-order difference)
    if len(flat) > 1:
        vel = np.diff(flat, axis=0)
        vel_mean = vel.mean(axis=0)
        vel_std = vel.std(axis=0)
    else:
        vel_mean = np.zeros_like(feat_mean)
        vel_std = np.zeros_like(feat_std)

    feat = np.concatenate([feat_mean, feat_std, feat_min, feat_max, vel_mean, vel_std])
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 1e-8 else feat


def build_feature_matrix(df: pd.DataFrame, data_dir: Path) -> np.ndarray:
    return np.vstack([extract_sequence_features(data_dir / p) for p in df["path"]])


def predict_nearest_neighbor(
    X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray
) -> list[str]:
    """Cosine-similarity 1-NN prediction (rows of X are L2-normalized)."""
    sims = X_query @ X_train.T
    best_idx = np.argmax(sims, axis=1)
    return y_train[best_idx].tolist()


def predict_nearest_centroid(
    X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray
) -> list[str]:
    """Cosine-similarity nearest-centroid prediction for few-shot recognition."""
    classes = np.unique(y_train)
    centroids = []
    for c in classes:
        c_vec = X_train[y_train == c].mean(axis=0)
        norm = np.linalg.norm(c_vec)
        centroids.append(c_vec / norm if norm > 1e-8 else c_vec)
    C = np.vstack(centroids)
    sims = X_query @ C.T
    best_idx = np.argmax(sims, axis=1)
    return classes[best_idx].tolist()


def evaluate_cv(
    train_t1: pd.DataFrame,
    X_t1: np.ndarray,
    train_t2: pd.DataFrame,
    X_t2: np.ndarray,
    n_folds: int = 5,
) -> None:
    """Run simple K-fold CV and score with official metric.score."""
    rng = np.random.default_rng(42)
    idx1 = rng.permutation(len(train_t1))
    idx2 = rng.permutation(len(train_t2))

    preds_t1 = np.empty(len(train_t1), dtype=object)
    preds_t2 = np.empty(len(train_t2), dtype=object)

    for fold in range(n_folds):
        val1 = idx1[fold::n_folds]
        tr1 = np.setdiff1d(idx1, val1)
        preds_t1[val1] = predict_nearest_neighbor(
            X_t1[tr1], train_t1["phrase"].to_numpy()[tr1], X_t1[val1]
        )

        val2 = idx2[fold::n_folds]
        tr2 = np.setdiff1d(idx2, val2)
        preds_t2[val2] = predict_nearest_centroid(
            X_t2[tr2], train_t2["sign"].to_numpy()[tr2], X_t2[val2]
        )

    truth = pd.concat(
        [
            pd.DataFrame(
                {
                    "sequence_id": train_t1["sequence_id"],
                    "task_type": "translation",
                    "prediction": train_t1["phrase"],
                }
            ),
            pd.DataFrame(
                {
                    "sequence_id": train_t2["sequence_id"],
                    "task_type": "recognition",
                    "prediction": train_t2["sign"],
                }
            ),
        ],
        ignore_index=True,
    )

    sub = pd.concat(
        [
            pd.DataFrame(
                {
                    "sequence_id": train_t1["sequence_id"],
                    "task_type": "translation",
                    "prediction": preds_t1,
                }
            ),
            pd.DataFrame(
                {
                    "sequence_id": train_t2["sequence_id"],
                    "task_type": "recognition",
                    "prediction": preds_t2,
                }
            ),
        ],
        ignore_index=True,
    )

    cv_score = metric.score(truth, sub, "sequence_id")
    print(f"5-Fold CV Overall Score (metric.score): {cv_score:.4f}")


def main() -> None:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    print("Extracting features...")
    X_t1 = build_feature_matrix(train_t1, DATA_DIR)
    X_t2 = build_feature_matrix(train_t2, DATA_DIR)
    X_test = build_feature_matrix(test_df, DATA_DIR)

    evaluate_cv(train_t1, X_t1, train_t2, X_t2)

    # Predict on test set
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()

    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        test_preds[t1_mask] = predict_nearest_neighbor(
            X_t1, train_t1["phrase"].to_numpy(), X_test[t1_mask]
        )
    if t2_mask.any():
        test_preds[t2_mask] = predict_nearest_centroid(
            X_t2, train_t2["sign"].to_numpy(), X_test[t2_mask]
        )

    submission = pd.DataFrame(
        {
            "sequence_id": test_df["sequence_id"],
            "task_type": test_df["task_type"],
            "prediction": test_preds,
        }
    )
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH} ({len(submission)} rows).")


if __name__ == "__main__":
    main()
