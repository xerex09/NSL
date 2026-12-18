"""CNN-BiLSTM recognition with encoder-space retrieval for AIDA NSL.

Usage:
    python models/cnn_bilstm/pipeline.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, metric

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_MAX = 64
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 5
SEED = 42


def load_sequence(npz_path: Path, t_max: int = T_MAX) -> np.ndarray:
    """Load torso-normalized pose and hands as a fixed-length (T, 225) array."""
    with np.load(npz_path) as data:
        pose = data["pose"][:, :, :3].astype(np.float32)
        left_hand = data["left_hand"].astype(np.float32)
        right_hand = data["right_hand"].astype(np.float32)

    keypoints = np.concatenate([pose, left_hand, right_hand], axis=1)
    left_shoulder = pose[:, 11:12, :]
    right_shoulder = pose[:, 12:13, :]
    center = 0.5 * (left_shoulder + right_shoulder)
    scale = np.linalg.norm(left_shoulder - right_shoulder, axis=-1, keepdims=True)
    scale = np.where(scale > 1e-4, scale, 1.0)
    valid = (keypoints != 0).any(axis=-1, keepdims=True)
    normalized = np.where(valid, (keypoints - center) / scale, 0.0)
    normalized = normalized.reshape(len(normalized), -1)

    if not len(normalized):
        return np.zeros((t_max, 225), dtype=np.float32)
    sample_idx = np.linspace(0, len(normalized) - 1, t_max).astype(np.int64)
    return np.nan_to_num(normalized[sample_idx], copy=False)


def load_sequences(frame: pd.DataFrame) -> np.ndarray:
    return np.stack([load_sequence(DATA_DIR / path) for path in frame["path"]])


class CNNBiLSTM(nn.Module):
    """Temporal CNN blocks followed by the notebook's two BiLSTM layers."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)
        self.lstm1 = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(128, 32, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.embedding = nn.Linear(64, 64)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, sequences: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = sequences.transpose(1, 2)
        x = self.pool1(self.bn1(torch.relu(self.conv1(x))))
        x = self.pool2(self.bn2(torch.relu(self.conv2(x))))
        x = x.transpose(1, 2)
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        _, (hidden, _) = self.lstm2(x)
        x = torch.cat([hidden[-2], hidden[-1]], dim=1)
        embedding = torch.relu(self.embedding(self.dropout(x)))
        logits = self.classifier(self.dropout(embedding))
        return logits, embedding


def train_model(
    sequences: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    epochs: int,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[CNNBiLSTM, int]:
    torch.manual_seed(SEED)
    model = CNNBiLSTM(sequences.shape[-1], num_classes).to(DEVICE)
    dataset = TensorDataset(torch.from_numpy(sequences), torch.from_numpy(labels))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters())
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = epochs
    stale_epochs = 0

    if validation is not None:
        val_sequences = torch.from_numpy(validation[0]).to(DEVICE)
        val_labels = torch.from_numpy(validation[1]).to(DEVICE)

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_sequences, batch_labels in loader:
            batch_sequences = batch_sequences.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(batch_sequences)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()

        if validation is None:
            continue
        model.eval()
        with torch.no_grad():
            val_logits, _ = model(val_sequences)
            val_loss = float(loss_fn(val_logits, val_labels).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def encode(model: CNNBiLSTM, sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_parts = []
    embedding_parts = []
    with torch.no_grad():
        for start in range(0, len(sequences), BATCH_SIZE):
            batch = torch.from_numpy(sequences[start:start + BATCH_SIZE]).to(DEVICE)
            logits, embeddings = model(batch)
            logits_parts.append(logits.cpu().numpy())
            embedding_parts.append(embeddings.cpu().numpy())
    return np.concatenate(logits_parts), np.concatenate(embedding_parts)


def retrieve_phrases(
    train_embeddings: np.ndarray,
    train_phrases: np.ndarray,
    query_embeddings: np.ndarray,
) -> np.ndarray:
    train_norm = train_embeddings / np.maximum(
        np.linalg.norm(train_embeddings, axis=1, keepdims=True), 1e-8
    )
    query_norm = query_embeddings / np.maximum(
        np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-8
    )
    nearest = np.argmax(query_norm @ train_norm.T, axis=1)
    return train_phrases[nearest]


def make_score_frames(
    train_t1: pd.DataFrame,
    val_idx_t1: np.ndarray,
    pred_t1: np.ndarray,
    train_t2: pd.DataFrame,
    val_idx_t2: np.ndarray,
    pred_t2: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = pd.concat([
        pd.DataFrame({
            "sequence_id": train_t1["sequence_id"].iloc[val_idx_t1],
            "task_type": "translation",
            "prediction": train_t1["phrase"].iloc[val_idx_t1].to_numpy(),
        }),
        pd.DataFrame({
            "sequence_id": train_t2["sequence_id"].iloc[val_idx_t2],
            "task_type": "recognition",
            "prediction": train_t2["sign"].iloc[val_idx_t2].to_numpy(),
        }),
    ], ignore_index=True)
    submission = pd.concat([
        pd.DataFrame({
            "sequence_id": train_t1["sequence_id"].iloc[val_idx_t1],
            "task_type": "translation",
            "prediction": pred_t1,
        }),
        pd.DataFrame({
            "sequence_id": train_t2["sequence_id"].iloc[val_idx_t2],
            "task_type": "recognition",
            "prediction": pred_t2,
        }),
    ], ignore_index=True)
    return truth, submission


def write_model_info(scores: dict[str, float], n_test: int, best_epoch: int) -> None:
    content = rf"""\section*{{Model Summary: CNN-BiLSTM Landmark Encoder}}
\begin{{itemize}}
    \item \textbf{{Model Directory}}: \texttt{{cnn_bilstm}}
    \item \textbf{{Task 1 (Translation)}}: Cosine 1-NN retrieval over 64-frame embeddings from the Task 2 CNN-BiLSTM encoder.
    \item \textbf{{Task 2 (Recognition)}}: Two Conv1D blocks, two BiLSTM layers, and a 1,498-class softmax head.
    \item \textbf{{Held-out Validation}}: $S_{{T1}} = \mathbf{{{scores['t1']:.4f}}}$, $S_{{T2}} = \mathbf{{{scores['t2']:.4f}}}$, $S_{{final}} = \mathbf{{{scores['final']:.4f}}}$; best epoch = {best_epoch}.
    \item \textbf{{Submission}}: \texttt{{submission.csv}} ({n_test} test sequences)
\end{{itemize}}
"""
    (MODEL_DIR / "model_info.tex").write_text(content, encoding="utf-8")


def main() -> dict[str, float]:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads(
        (DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8")
    )
    idx_to_sign = {index: sign for sign, index in sign_map.items()}
    labels_t2 = np.array([sign_map[sign] for sign in train_t2["sign"]], dtype=np.int64)

    print("Loading fixed-length landmark sequences...")
    sequences_t1 = load_sequences(train_t1)
    sequences_t2 = load_sequences(train_t2)
    sequences_test = load_sequences(test_df)

    rng = np.random.default_rng(SEED)
    idx_t1 = rng.permutation(len(train_t1))
    idx_t2 = rng.permutation(len(train_t2))
    n_val_t1 = max(1, int(round(0.2 * len(train_t1))))
    n_val_t2 = max(1, int(round(0.2 * len(train_t2))))
    val_idx_t1, fit_idx_t1 = idx_t1[:n_val_t1], idx_t1[n_val_t1:]
    val_idx_t2, fit_idx_t2 = idx_t2[:n_val_t2], idx_t2[n_val_t2:]

    validation_model, best_epoch = train_model(
        sequences_t2[fit_idx_t2],
        labels_t2[fit_idx_t2],
        len(sign_map),
        MAX_EPOCHS,
        validation=(sequences_t2[val_idx_t2], labels_t2[val_idx_t2]),
    )
    val_logits_t2, _ = encode(validation_model, sequences_t2[val_idx_t2])
    pred_t2 = np.array([
        idx_to_sign[index] for index in val_logits_t2.argmax(axis=1)
    ])
    _, fit_embeddings_t1 = encode(validation_model, sequences_t1[fit_idx_t1])
    _, val_embeddings_t1 = encode(validation_model, sequences_t1[val_idx_t1])
    pred_t1 = retrieve_phrases(
        fit_embeddings_t1,
        train_t1["phrase"].to_numpy()[fit_idx_t1],
        val_embeddings_t1,
    )

    truth, validation_submission = make_score_frames(
        train_t1, val_idx_t1, pred_t1, train_t2, val_idx_t2, pred_t2
    )
    scores = metric.compute_components(truth, validation_submission, "sequence_id")
    print(
        f"[cnn_bilstm] Holdout -> S_T1={scores['t1']:.4f}, "
        f"S_T2={scores['t2']:.4f}, S_final={scores['final']:.4f}"
    )

    final_model, _ = train_model(
        sequences_t2,
        labels_t2,
        len(sign_map),
        best_epoch,
    )
    logits_test, embeddings_test = encode(final_model, sequences_test)
    test_predictions = np.empty(len(test_df), dtype=object)
    t1_mask = test_df["task_type"].eq("translation").to_numpy()
    t2_mask = test_df["task_type"].eq("recognition").to_numpy()

    if t1_mask.any():
        _, all_t1_embeddings = encode(final_model, sequences_t1)
        test_predictions[t1_mask] = retrieve_phrases(
            all_t1_embeddings,
            train_t1["phrase"].to_numpy(),
            embeddings_test[t1_mask],
        )
    if t2_mask.any():
        test_predictions[t2_mask] = [
            idx_to_sign[index] for index in logits_test[t2_mask].argmax(axis=1)
        ]

    submission = pd.DataFrame({
        "sequence_id": test_df["sequence_id"],
        "task_type": test_df["task_type"],
        "prediction": test_predictions,
    })
    submission.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_info(scores, len(submission), best_epoch)
    print(f"Saved {MODEL_DIR / 'submission.csv'} and model_info.tex")
    return {"S_T1": scores["t1"], "S_T2": scores["t2"], "S_final": scores["final"]}


if __name__ == "__main__":
    main()