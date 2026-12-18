"""Model 3: Temporal-Pyramid Features + Distance-Weighted k-NN."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_pyramid_features, score_predictions, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent


def predict_weighted_knn(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, k: int = 5) -> list[str]:
    sims = X_val @ X_tr.T
    top_idx = np.argsort(-sims, axis=1)[:, :k]
    preds = []
    for row_i, idxs in enumerate(top_idx):
        weights = defaultdict(float)
        for j in idxs:
            weights[y_tr[j]] += max(0.0, float(sims[row_i, j]))
        preds.append(max(weights.items(), key=lambda x: x[1])[0])
    return preds


def main() -> dict[str, float]:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_t1 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t1["path"]])
    X_t2 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t2["path"]])
    X_test = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in test_df["path"]])

    rng = np.random.default_rng(42)
    idx1, idx2 = rng.permutation(len(train_t1)), rng.permutation(len(train_t2))
    preds_t1 = np.empty(len(train_t1), dtype=object)
    preds_t2 = np.empty(len(train_t2), dtype=object)

    for fold in range(5):
        v1 = idx1[fold::5]
        tr1 = np.setdiff1d(idx1, v1)
        preds_t1[v1] = predict_weighted_knn(X_t1[tr1], train_t1["phrase"].to_numpy()[tr1], X_t1[v1], k=1)

        v2 = idx2[fold::5]
        tr2 = np.setdiff1d(idx2, v2)
        preds_t2[v2] = predict_weighted_knn(X_t2[tr2], train_t2["sign"].to_numpy()[tr2], X_t2[v2], k=5)

    scores = score_predictions(train_t1, preds_t1, train_t2, preds_t2)
    print(f"[temporal_pyramid_knn] CV -> S_T1={scores['S_T1']:.4f}, S_T2={scores['S_T2']:.4f}, S_final={scores['S_final']:.4f}")

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        test_preds[t1_mask] = predict_weighted_knn(X_t1, train_t1["phrase"].to_numpy(), X_test[t1_mask], k=1)
    if t2_mask.any():
        test_preds[t2_mask] = predict_weighted_knn(X_t2, train_t2["sign"].to_numpy(), X_test[t2_mask], k=5)

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Temporal-Pyramid Weighted k-NN",
        "3-segment temporal pyramid features + Cosine 1-NN retrieval.",
        "3-segment temporal pyramid features + Cosine distance-weighted 5-NN.",
        scores,
        len(sub),
    )
    return scores


if __name__ == "__main__":
    main()
