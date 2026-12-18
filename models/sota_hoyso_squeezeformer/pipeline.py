"""AIDA 2026 NSL Dual-Task Challenge -- SOTA Pipeline.

Implements:
  - 126-keypoint 2D landmark pruning + Dual Global/Local + Kinematics (1,008 channels)
  - Task 2: SSL Masked Pretraining + Hoyso1stPlaceNet (1D-CNN + ECA + Transformer + Cosine Head)
  - Task 1: PreLN_Squeezeformer Encoder + 2-Layer Transformer Decoder (Char-level)
  - Generates models/sota_hoyso_squeezeformer/submission.csv and model_info.tex

Usage:
    C:\\Users\\Saugat\\.conda\\envs\\gpu_env\\python.exe models/sota_hoyso_squeezeformer/pipeline.py
"""

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, metric, write_model_tex

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T_MAX = 96

# 76 face (lips + eyes + nose) + 8 upper pose + 21 LH + 21 RH = 126 keypoints
FACE_IDX = np.array([
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    1, 2, 98, 327,
], dtype=np.int64)
POSE_IDX = np.array([11, 12, 13, 14, 15, 16, 23, 24], dtype=np.int64)


def load_sequence_1008(npz_path: Path, t_max: int = T_MAX) -> np.ndarray:
    """Load .npz, prune to 126 2D keypoints, compute global+local+kinematics -> (t_max, 1008)."""
    with np.load(npz_path) as d:
        pose = d["pose"][:, POSE_IDX, :2].astype(np.float32)
        face = d["face"][:, FACE_IDX, :2].astype(np.float32)
        lh = d["left_hand"][:, :, :2].astype(np.float32)
        rh = d["right_hand"][:, :, :2].astype(np.float32)

    kpts = np.concatenate([face, pose, lh, rh], axis=1)  # (T, 126, 2)
    T = len(kpts)

    # Resample / pad to t_max
    if T > t_max:
        idx = np.linspace(0, T - 1, t_max).astype(np.int64)
        kpts = kpts[idx]
    elif T < t_max:
        pad = np.zeros((t_max - T, 126, 2), dtype=np.float32)
        kpts = np.concatenate([kpts, pad], axis=0)

    valid = (kpts != 0).any(axis=-1, keepdims=True)
    # Global nose-centered normalization (face index 72 is nose tip)
    nose = kpts[:, 72:73, :]
    nose_valid = valid[:, 72:73, :]
    ref = nose[nose_valid[:, 0, 0]].mean(axis=0, keepdims=True) if nose_valid.any() else np.array([[0.5, 0.5]], dtype=np.float32)
    std = kpts[valid[:, :, 0]].std() if valid.any() else 1.0
    std = max(float(std), 1e-4)
    glob = np.where(valid, (kpts - ref) / std, 0.0)  # (t_max, 126, 2)

    # Local wrist-centered hand coordinates (lh: 84..105, rh: 105..126)
    lh_loc = glob[:, 84:105, :] - glob[:, 84:85, :]
    rh_loc = glob[:, 105:126, :] - glob[:, 105:106, :]
    base = np.concatenate([glob.reshape(t_max, -1), lh_loc.reshape(t_max, -1), rh_loc.reshape(t_max, -1)], axis=-1)  # (t_max, 336)

    dx = np.zeros_like(base)
    dx[1:] = base[1:] - base[:-1]
    dx2 = np.zeros_like(base)
    dx2[1:] = dx[1:] - dx[:-1]
    return np.concatenate([base, dx, dx2], axis=-1).astype(np.float32)  # (t_max, 1008)


def gpu_augment(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized temporal mask + landmark dropout + Gaussian noise."""
    B, T, C = x.shape
    if torch.rand(1).item() < 0.5:
        t0 = torch.randint(0, T - 8, (1,)).item()
        x[:, t0:t0 + 8, :] = 0.0
    if torch.rand(1).item() < 0.5:
        mask = (torch.rand(B, 1, C, device=x.device) > 0.1).float()
        x = x * mask
    x = x + 0.01 * torch.randn_like(x)
    return x


class ECA(nn.Module):
    def __init__(self, channels: int, k_size: int = 5):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean(dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, C)
        y = torch.sigmoid(self.conv(y)).transpose(1, 2)
        return x * y


class Conv1DBlock(nn.Module):
    def __init__(self, dim: int, k_size: int = 5, drop: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k_size, padding=k_size // 2, groups=dim)
        self.bn = nn.BatchNorm1d(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.pw2 = nn.Conv1d(dim * 2, dim, 1)
        self.eca = ECA(dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.bn(self.dw(x))
        x = F.gelu(self.pw1(x))
        x = self.drop(self.pw2(x))
        x = self.eca(x)
        return res + x


class Hoyso1stPlaceNet(nn.Module):
    def __init__(self, in_dim: int = 1008, dim: int = 192, num_classes: int = 1498):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, dim, bias=False),
            nn.LayerNorm(dim),
        )
        self.convs = nn.Sequential(Conv1DBlock(dim, 5), Conv1DBlock(dim, 5), Conv1DBlock(dim, 3))
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(dim, 1)
        self.ssl_head = nn.Linear(dim, in_dim)
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = 16.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        h = self.convs(h).transpose(1, 2)
        h = self.transformer(h)
        return h

    def forward_ssl(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssl_head(self.encode(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        w = F.softmax(self.attn_pool(h), dim=1)
        emb = F.normalize((h * w).sum(dim=1), dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * (emb @ wn.T)


class PreLNSqueezeformerSLT(nn.Module):
    def __init__(self, in_dim: int = 1008, dim: int = 192, vocab_size: int = 80):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.LayerNorm(dim),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1) if False else nn.Identity(),
        )
        self.conv_ds = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.15, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.emb = nn.Embedding(vocab_size, dim)
        dec_layer = nn.TransformerDecoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.15, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.head = nn.Linear(dim, vocab_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        h = F.gelu(self.conv_ds(h)).transpose(1, 2)
        return self.encoder(h)

    def forward(self, x: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        mem = self.encode(x)
        T_tgt = tgt_in.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T_tgt, device=x.device)
        out = self.decoder(self.emb(tgt_in), mem, tgt_mask=tgt_mask)
        return self.head(out)

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 64) -> list[list[int]]:
        mem = self.encode(x)
        B = x.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=x.device)
        for _ in range(max_len):
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(ys.size(1), device=x.device)
            out = self.decoder(self.emb(ys), mem, tgt_mask=tgt_mask)
            next_tok = self.head(out[:, -1, :]).argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_tok], dim=1)
        results = []
        for row in ys[:, 1:].tolist():
            if eos_id in row:
                row = row[:row.index(eos_id)]
            results.append(row)
        return results


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads((DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    idx_to_sign = {v: k for k, v in sign_map.items()}

    print(f"Loading 1008-ch features on {DEVICE}...")
    X_t1 = np.stack([load_sequence_1008(DATA_DIR / p) for p in train_t1["path"]])
    X_t2 = np.stack([load_sequence_1008(DATA_DIR / p) for p in train_t2["path"]])
    X_test = np.stack([load_sequence_1008(DATA_DIR / p) for p in test_df["path"]])
    y_t2 = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    # Validation split for Task 2: 1 sample from each multi-sample class
    counts = pd.Series(y_t2).value_counts()
    multi_cls = counts[counts >= 2].index.to_numpy()
    val_idx2 = [np.where(y_t2 == c)[0][0] for c in multi_cls]
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    # 1. SSL Pretraining on tr_t2 + X_t1
    ssl_data = torch.tensor(np.concatenate([X_t2[tr_idx2], X_t1], axis=0))
    ssl_loader = DataLoader(TensorDataset(ssl_data), batch_size=32, shuffle=True)
    model_t2 = Hoyso1stPlaceNet(1008, 192, len(sign_map)).to(DEVICE)
    opt_ssl = torch.optim.AdamW(model_t2.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(15):
        model_t2.train()
        for (bx,) in ssl_loader:
            bx = bx.to(DEVICE)
            mask = (torch.rand(bx.shape[0], bx.shape[1], 1, device=DEVICE) > 0.2).float()
            pred = model_t2.forward_ssl(bx * mask)
            loss = F.mse_loss(pred * (1 - mask), bx * (1 - mask))
            opt_ssl.zero_grad()
            loss.backward()
            opt_ssl.step()

    # 2. Task 2 Fine-Tuning
    tr_loader2 = DataLoader(TensorDataset(torch.tensor(X_t2[tr_idx2]), torch.tensor(y_t2[tr_idx2])), batch_size=32, shuffle=True)
    opt2 = torch.optim.AdamW(model_t2.parameters(), lr=8e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50)
    for ep in range(50):
        model_t2.train()
        for bx, by in tr_loader2:
            bx, by = gpu_augment(bx.to(DEVICE)), by.to(DEVICE)
            loss = F.cross_entropy(model_t2(bx), by)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
        sched2.step()

    model_t2.eval()
    with torch.no_grad():
        val_logits = model_t2(torch.tensor(X_t2[val_idx2], device=DEVICE))
        val_preds_t2 = [idx_to_sign[i] for i in val_logits.argmax(dim=-1).cpu().tolist()]
    truth_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": train_t2["sign"].iloc[val_idx2]})
    sub_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": val_preds_t2})
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    # 3. Task 1 Char-level PreLN_Squeezeformer with Cross-Task Stitching (Stage 1 -> Stage 2)
    all_texts = list(train_t1["phrase"].astype(str)) + list(train_t2["sign"].astype(str))
    chars = sorted(set("".join(all_texts)))
    PAD, BOS, EOS = 0, 1, 2
    c2i = {c: i + 3 for i, c in enumerate(chars)}
    i2c = {i + 3: c for i, c in enumerate(chars)}
    max_len = 64

    def encode_phrase(p: str) -> np.ndarray:
        ids = [BOS] + [c2i[c] for c in p[:max_len - 2]] + [EOS]
        arr = np.zeros(max_len, dtype=np.int64)
        arr[:len(ids)] = ids
        return arr

    rng = np.random.default_rng(42)
    perm1 = rng.permutation(len(train_t1))
    val_idx1, tr_idx1 = perm1[:42], perm1[42:]

    # Build Stage 1 cross-task dataset: T2 single signs + 600 stitched T2 + 3x tr_t1
    s1_X = [X_t2]
    s1_Y = [np.stack([encode_phrase(s) for s in train_t2["sign"].astype(str)])]

    # Signer-consistent stitched multi-sign sequences (2-3 clips)
    stitched_X, stitched_Y = [], []
    for signer, grp in train_t2.groupby("participant_id"):
        idxs = grp.index.to_numpy()
        if len(idxs) < 2:
            continue
        for _ in range(min(80, len(idxs) * 2)):
            k = int(rng.integers(2, 4))
            chosen = rng.choice(idxs, size=k, replace=True)
            cat = np.concatenate([X_t2[c] for c in chosen], axis=0)
            res_idx = np.linspace(0, len(cat) - 1, T_MAX).astype(np.int64)
            stitched_X.append(cat[res_idx])
            stitched_Y.append(encode_phrase(" ".join(train_t2["sign"].iloc[c] for c in chosen)))
    if stitched_X:
        s1_X.append(np.stack(stitched_X))
        s1_Y.append(np.stack(stitched_Y))

    tr_Y1 = np.stack([encode_phrase(p) for p in train_t1["phrase"].iloc[tr_idx1].astype(str)])
    for _ in range(3):
        s1_X.append(X_t1[tr_idx1])
        s1_Y.append(tr_Y1)

    S1_X = np.concatenate(s1_X, axis=0)
    S1_Y = np.concatenate(s1_Y, axis=0)

    model_t1 = PreLNSqueezeformerSLT(1008, 192, len(chars) + 3).to(DEVICE)
    opt1 = torch.optim.AdamW(model_t1.parameters(), lr=1e-3, weight_decay=1e-4)
    s1_loader = DataLoader(TensorDataset(torch.tensor(S1_X), torch.tensor(S1_Y)), batch_size=32, shuffle=True)
    for ep in range(20):
        model_t1.train()
        for bx, by in s1_loader:
            bx, by = gpu_augment(bx.to(DEVICE)), by.to(DEVICE)
            logits = model_t1(bx, by[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by[:, 1:].reshape(-1), ignore_index=PAD)
            opt1.zero_grad()
            loss.backward()
            opt1.step()

    # Stage 2: Fine-tune on tr_t1 only
    opt1_s2 = torch.optim.AdamW(model_t1.parameters(), lr=5e-4, weight_decay=1e-4)
    tr_loader1 = DataLoader(TensorDataset(torch.tensor(X_t1[tr_idx1]), torch.tensor(tr_Y1)), batch_size=16, shuffle=True)
    for ep in range(40):
        model_t1.train()
        for bx, by in tr_loader1:
            bx, by = gpu_augment(bx.to(DEVICE)), by.to(DEVICE)
            logits = model_t1(bx, by[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by[:, 1:].reshape(-1), ignore_index=PAD)
            opt1_s2.zero_grad()
            loss.backward()
            opt1_s2.step()

    model_t1.eval()
    toks = model_t1.greedy_decode(torch.tensor(X_t1[val_idx1], device=DEVICE), BOS, EOS, max_len)
    val_preds_t1 = ["".join(i2c.get(t, "") for t in row) for row in toks]
    truth_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": train_t1["phrase"].iloc[val_idx1]})
    sub_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": val_preds_t1})
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))

    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(f"[SOTA] Val -> S_T1={s_t1:.4f}, S_T2={s_t2:.4f}, S_final={s_final:.4f} ({time.time() - t0:.1f}s)")

    # Predict on test set
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        toks_te = model_t1.greedy_decode(torch.tensor(X_test[t1_mask], device=DEVICE), BOS, EOS, max_len)
        test_preds[t1_mask] = ["".join(i2c.get(t, "") for t in row) for row in toks_te]
    if t2_mask.any():
        with torch.no_grad():
            te_logits = model_t2(torch.tensor(X_test[t2_mask], device=DEVICE))
        test_preds[t2_mask] = [idx_to_sign[i] for i in te_logits.argmax(dim=-1).cpu().tolist()]

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "SOTA: SSL+Hoyso1stPlaceNet (T2) \\& PreLN-Squeezeformer (T1)",
        "PreLN-Squeezeformer encoder + 2-layer Transformer decoder (1,008-ch 126-kpt kinematics).",
        "SSL Masked Pretraining + Hoyso1stPlaceNet (1D-CNN + ECA + Transformer + Cosine Head).",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")


if __name__ == "__main__":
    main()
