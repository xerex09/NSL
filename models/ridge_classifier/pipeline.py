"""Model 2: Ridge Regression Classifier (T2) + Ridge-Projected Retrieval (T1)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_global_features, score_predictions, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent


def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, alpha: float = 1.0) -> list[str]:
    classes = np.unique(y_tr)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(y_tr), len(classes)), dtype=np.float32)
    for i, c in enumerate(y_tr):
        Y[i, cls_to_idx[c]] = 1.0

    # Dual ridge: W = X^T (X X^T + alpha I)^-1 Y (fast when N < D)
    K = X_tr @ X_tr.T + alpha * np.eye(len(X_tr), dtype=np.float32)
    A = np.linalg.solve(K, Y)
    scores = (X_val @ X_tr.T) @ A
    return classes[np.argmax(scores, axis=1)].tolist()


def main() -> dict[str, float]:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_t1 = np.vstack([extract_global_features(DATA_DIR / p) for p in train_t1["path"]])
    X_t2 = np.vstack([extract_global_features(DATA_DIR / p) for p in train_t2["path"]])
    X_test = np.vstack([extract_global_features(DATA_DIR / p) for p in test_df["path"]])

    rng = np.random.default_rng(42)
    idx1, idx2 = rng.permutation(len(train_t1)), rng.permutation(len(train_t2))
    preds_t1 = np.empty(len(train_t1), dtype=object)
    preds_t2 = np.empty(len(train_t2), dtype=object)

    for fold in range(5):
        v1 = idx1[fold::5]
        tr1 = np.setdiff1d(idx1, v1)
        preds_t1[v1] = fit_predict_ridge(X_t1[tr1], train_t1["phrase"].to_numpy()[tr1], X_t1[v1], alpha=0.5)

        v2 = idx2[fold::5]
        tr2 = np.setdiff1d(idx2, v2)
        preds_t2[v2] = fit_predict_ridge(X_t2[tr2], train_t2["sign"].to_numpy()[tr2], X_t2[v2], alpha=1.0)

    scores = score_predictions(train_t1, preds_t1, train_t2, preds_t2)
    print(f"[ridge_classifier] CV -> S_T1={scores['S_T1']:.4f}, S_T2={scores['S_T2']:.4f}, S_final={scores['S_final']:.4f}")

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        test_preds[t1_mask] = fit_predict_ridge(X_t1, train_t1["phrase"].to_numpy(), X_test[t1_mask], alpha=0.5)
    if t2_mask.any():
        test_preds[t2_mask] = fit_predict_ridge(X_t2, train_t2["sign"].to_numpy(), X_test[t2_mask], alpha=1.0)

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Ridge Regression Classifier",
        "Dual Ridge Regression ($\\alpha=0.5$) over global landmark statistics.",
        "Dual Ridge Regression ($\\alpha=1.0$) over global landmark statistics.",
        scores,
        len(sub),
    )
    return scores


if __name__ == "__main__":
    main()
