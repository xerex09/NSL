"""Model 4: 2-Layer ReLU MLP (NumPy) for T2 + Standardized Cosine 1-NN for T1."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_global_features, score_predictions, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent


def train_predict_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray,
                      hidden: int = 128, epochs: int = 25, lr: float = 0.05, wd: float = 1e-4) -> list[str]:
    rng = np.random.default_rng(42)
    classes = np.unique(y_tr)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_tr])

    D, C = X_tr.shape[1], len(classes)
    W1 = rng.normal(0, np.sqrt(2.0 / D), size=(D, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    batch_size = 128
    N = len(X_tr)
    for _ in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            b = perm[s:s + batch_size]
            xb, yb = X_tr[b], y_idx[b]
            h = np.maximum(0, xb @ W1 + b1)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(len(yb)), yb] -= 1.0
            dlogits /= len(yb)

            dW2 = h.T @ dlogits + wd * W2
            db2 = dlogits.sum(axis=0)
            dh = (dlogits @ W2.T) * (h > 0)
            dW1 = xb.T @ dh + wd * W1
            db1 = dh.sum(axis=0)

            W2 -= lr * dW2
            b2 -= lr * db2
            W1 -= lr * dW1
            b1 -= lr * db1

    h_val = np.maximum(0, X_val @ W1 + b1)
    val_logits = h_val @ W2 + b2
    return classes[np.argmax(val_logits, axis=1)].tolist()


def predict_1nn(X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray) -> list[str]:
    sims = X_val @ X_tr.T
    return y_tr[np.argmax(sims, axis=1)].tolist()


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
        preds_t1[v1] = predict_1nn(X_t1[tr1], train_t1["phrase"].to_numpy()[tr1], X_t1[v1])

        v2 = idx2[fold::5]
        tr2 = np.setdiff1d(idx2, v2)
        preds_t2[v2] = train_predict_mlp(X_t2[tr2], train_t2["sign"].to_numpy()[tr2], X_t2[v2])

    scores = score_predictions(train_t1, preds_t1, train_t2, preds_t2)
    print(f"[mlp_numpy] CV -> S_T1={scores['S_T1']:.4f}, S_T2={scores['S_T2']:.4f}, S_final={scores['S_final']:.4f}")

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        test_preds[t1_mask] = predict_1nn(X_t1, train_t1["phrase"].to_numpy(), X_test[t1_mask])
    if t2_mask.any():
        test_preds[t2_mask] = train_predict_mlp(X_t2, train_t2["sign"].to_numpy(), X_test[t2_mask])

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "2-Layer ReLU MLP (NumPy)",
        "Cosine 1-NN retrieval over global landmark statistics.",
        "2-Layer ReLU MLP (128 hidden, 25 epochs, SGD + L2) over global landmark statistics.",
        scores,
        len(sub),
    )
    return scores


if __name__ == "__main__":
    main()
