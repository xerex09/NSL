"""Model 5: Truncated SVD (PCA) + Cosine Prototype / 1-NN."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_global_features, score_predictions, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent


def svd_project(X_tr: np.ndarray, X_val: np.ndarray, n_components: int = 128) -> tuple[np.ndarray, np.ndarray]:
    mean = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mean
    Xc_val = X_val - mean
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    W = Vt[:k].T
    Z_tr = Xc_tr @ W
    Z_val = Xc_val @ W
    Z_tr /= np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-8)
    Z_val /= np.maximum(np.linalg.norm(Z_val, axis=1, keepdims=True), 1e-8)
    return Z_tr, Z_val


def predict_prototype(Z_tr: np.ndarray, y_tr: np.ndarray, Z_val: np.ndarray) -> list[str]:
    classes = np.unique(y_tr)
    cents = []
    for c in classes:
        v = Z_tr[y_tr == c].mean(axis=0)
        n = np.linalg.norm(v)
        cents.append(v / n if n > 1e-8 else v)
    C = np.vstack(cents)
    return classes[np.argmax(Z_val @ C.T, axis=1)].tolist()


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
        Z_tr1, Z_v1 = svd_project(X_t1[tr1], X_t1[v1], n_components=64)
        preds_t1[v1] = train_t1["phrase"].to_numpy()[tr1][np.argmax(Z_v1 @ Z_tr1.T, axis=1)]

        v2 = idx2[fold::5]
        tr2 = np.setdiff1d(idx2, v2)
        Z_tr2, Z_v2 = svd_project(X_t2[tr2], X_t2[v2], n_components=128)
        preds_t2[v2] = predict_prototype(Z_tr2, train_t2["sign"].to_numpy()[tr2], Z_v2)

    scores = score_predictions(train_t1, preds_t1, train_t2, preds_t2)
    print(f"[svd_prototype] CV -> S_T1={scores['S_T1']:.4f}, S_T2={scores['S_T2']:.4f}, S_final={scores['S_final']:.4f}")

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        Z_tr1, Z_te1 = svd_project(X_t1, X_test[t1_mask], n_components=64)
        test_preds[t1_mask] = train_t1["phrase"].to_numpy()[np.argmax(Z_te1 @ Z_tr1.T, axis=1)]
    if t2_mask.any():
        Z_tr2, Z_te2 = svd_project(X_t2, X_test[t2_mask], n_components=128)
        test_preds[t2_mask] = predict_prototype(Z_tr2, train_t2["sign"].to_numpy(), Z_te2)

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Truncated SVD + Cosine Prototype",
        "64-dim SVD projection + Cosine 1-NN retrieval.",
        "128-dim SVD projection + Cosine Prototype classifier.",
        scores,
        len(sub),
    )
    return scores


if __name__ == "__main__":
    main()
