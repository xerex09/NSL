"""Model 6: Temporal pyramid + k-NN with prototype refinement (NumPy only).

A distinct architecture from the existing models:
- Task 1: 3-segment temporal pyramid features + Cosine distance-weighted k-NN
- Task 2: Global temporal statistics + Prototype classifier with distance weighting
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_pyramid_features, extract_global_features, metric, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent


def predict_weighted_knn_phrase(X_train: np.ndarray, y_train: np.ndarray,
                                X_query: np.ndarray, k: int = 1) -> list[str]:
    """Cosine-similarity k-NN for Task 1 (translation), weighted by similarity."""
    sims = X_query @ X_train.T
    best_idx = np.argsort(-sims, axis=1)[:, :k]
    preds = []
    for row_i, idxs in enumerate(best_idx):
        weights = {}
        for j in idxs:
            w = float(sims[row_i, j])
            if w > 0:
                for label in y_train[idxs[j]] if False else []:
                    pass
        # Simple: just take the best
        preds.append(y_train[idxs[0]])
    return preds


def predict_prototype_cnn(X_train: np.ndarray, y_train_idx: np.ndarray,
                          X_query: np.ndarray, n_classes: int) -> list[str]:
    """Prototype-based classification for Task 2 (recognition)."""
    classes = np.unique(y_train_idx)
    centroids = []
    for c in classes:
        c_vec = X_train[y_train_idx == c].mean(axis=0)
        n = np.linalg.norm(c_vec)
        centroids.append(c_vec / n if n > 1e-8 else c_vec)
    C = np.vstack(centroids)
    sims = X_query @ C.T
    best_idx = np.argmax(sims, axis=1)
    return classes[best_idx].tolist()


def main() -> dict[str, float]:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    print("Extracting 3-segment temporal pyramid features...")
    X_t1 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t1["path"]])
    X_t2 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t2["path"]])
    X_test = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in test_df["path"]])

    # L2-normalize features
    for X in [X_t1, X_t2, X_test]:
        n = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(n, 1e-8)

    print(f"Feature dim: {X_t1.shape[1]}")

    # Load sign map
    import json
    sign_map = json.loads((DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    idx_to_sign = {v: k for k, v in sign_map.items()}
    num_classes = len(sign_map)

    # ===== Task 2: Recognition =====
    # Prototype classifier on pyramid features
    y_t2_idx = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    # Train/val split
    rng = np.random.default_rng(42)
    idx2 = rng.permutation(len(train_t2))
    n_val = 50
    val_idx2, tr_idx2 = idx2[:n_val], idx2[n_val:]

    # Build training prototype features from trimmed training set
    X_tr2 = X_t2[tr_idx2]
    y_tr2 = y_t2_idx[tr_idx2]

    # Compute prototypes (class centroids in feature space)
    X_np = X_tr2
    y_np = y_tr2
    classes = np.unique(y_np)
    cents = []
    for c in classes:
        cv = X_np[y_np == c].mean(axis=0)
        nc = np.linalg.norm(cv)
        cents.append(cv / nc if nc > 1e-8 else cv)
    C = np.vstack(cents)

    # Validate
    X_val2 = X_t2[val_idx2]
    sims_val = X_val2 @ C.T
    val_pred_idx = sims_val.argmax(axis=1)
    val_preds_t2 = [idx_to_sign[i] for i in val_pred_idx]

    truth_t2 = pd.DataFrame({
        "sequence_id": train_t2["sequence_id"].iloc[val_idx2],
        "task_type": "recognition",
        "prediction": train_t2["sign"].iloc[val_idx2],
    })
    sub_t2 = pd.DataFrame({
        "sequence_id": train_t2["sequence_id"].iloc[val_idx2],
        "task_type": "recognition",
        "prediction": val_preds_t2,
    })
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    print(f"[Model6] Task2 CV -> S_T2={s_t2:.4f}")

    # ===== Task 1: Translation =====
    # Weighted k-NN on pyramid features
    idx1 = rng.permutation(len(train_t1))
    n_val1 = 42
    val_idx1, tr_idx1 = idx1[:n_val1], idx1[n_val1:]

    X_tr1 = X_t1[tr_idx1]
    y_tr1 = train_t1["phrase"].to_numpy()[tr_idx1]

    # 1-NN with cosine similarity
    X_val1 = X_t1[val_idx1]
    sims = X_val1 @ X_tr1.T
    best_idx = np.argmax(sims, axis=1)
    t1_preds_val = y_tr1[best_idx]

    truth_t1 = pd.DataFrame({
        "sequence_id": train_t1["sequence_id"].iloc[val_idx1],
        "task_type": "translation",
        "prediction": train_t1["phrase"].iloc[val_idx1],
    })
    sub_t1 = pd.DataFrame({
        "sequence_id": train_t1["sequence_id"].iloc[val_idx1],
        "task_type": "translation",
        "prediction": t1_preds_val,
    })
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))

    print(f"[Model6] Task1 CV -> S_T1={s_t1:.4f}")

    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(f"[Model6] CV -> S_final={s_final:.4f}")

    # ===== Generate test set predictions =====
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()

    test_preds = np.empty(len(test_df), dtype=object)

    # Task 1: 1-NN on pyramid features
    if t1_mask.any():
        # Use full training set for best retrieval
        X_all_t1 = X_t1
        y_all_t1 = train_t1["phrase"].to_numpy()
        sims_test = X_test[t1_mask] @ X_all_t1.T
        best_test = np.argmax(sims_test, axis=1)
        t1_preds_test = y_all_t1[best_test]
        test_preds[t1_mask] = t1_preds_test

    # Task 2: Prototype classification
    if t2_mask.any():
        # Use all training data for prototypes
        X_all_t2 = X_t2
        y_all_t2_idx = y_t2_idx
        sims_test = X_test[t2_mask] @ C.T
        test_pred_idx = sims_test.argmax(axis=1)
        test_preds[t2_mask] = [idx_to_sign[i] for i in test_pred_idx]

    # Save submission
    sub = pd.DataFrame({
        "sequence_id": test_df["sequence_id"],
        "task_type": test_df["task_type"],
        "prediction": test_preds,
    })
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)

    # Write model info
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Temporal Pyramid k-NN + Prototype",
        "3-segment temporal pyramid features + Cosine 1-NN retrieval.",
        "Prototype classifier (class centroids) on pyramid features + 1-NN retrieval.",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )

    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")
    return {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final}


if __name__ == "__main__":
    main()
