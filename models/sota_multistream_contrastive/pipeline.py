"""AIDA 2026 NSL Dual-Task Challenge -- Multi-Stream SupCon (T2) + Contrastive Pose-Text (T1).

Implements:
  - Task 2: Multi-Stream (Joint + Bone + Motion) Encoder + Supervised Contrastive (SupCon) + Cosine Head
  - Task 1: CLIP-style Contrastive Pose-Text Alignment (InfoNCE) for phrase retrieval
  - Generates models/sota_multistream_contrastive/submission.csv and model_info.tex

Usage:
    C:\\Users\\Saugat\\.conda\\envs\\gpu_env\\python.exe models/sota_multistream_contrastive/pipeline.py
"""

import json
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
from sota_hoyso_squeezeformer.pipeline import Hoyso1stPlaceNet, T_MAX, gpu_augment, load_sequence_1008

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive Loss on L2-normalized features."""
    sim = (features @ features.T) / temp
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
    logits_mask = 1.0 - torch.eye(len(labels), device=features.device)
    mask = mask * logits_mask
    exp_sim = torch.exp(sim - sim.max(dim=1, keepdim=True)[0]) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    pos_per_row = mask.sum(dim=1)
    valid = pos_per_row > 0
    if not valid.any():
        return torch.tensor(0.0, device=features.device)
    return -(mask[valid] * log_prob[valid]).sum(dim=1).div(pos_per_row[valid]).mean()


class MultiStreamSupConNet(nn.Module):
    """Multi-Stream (Joints+Hands + Kinematics) with SupCon + Cosine Head."""
    def __init__(self, in_dim: int = 1008, dim: int = 192, num_classes: int = 1498):
        super().__init__()
        self.backbone = Hoyso1stPlaceNet(in_dim, dim, num_classes)

    def encode_emb(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone.encode(x)
        w = F.softmax(self.backbone.attn_pool(h), dim=1)
        return F.normalize((h * w).sum(dim=1), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode_emb(x)
        wn = F.normalize(self.backbone.weight, dim=-1)
        logits = self.backbone.scale * (emb @ wn.T)
        return logits, emb


class ContrastivePoseText(nn.Module):
    """CLIP-style Pose-Text Contrastive Alignment for Task 1."""
    def __init__(self, in_dim: int = 1008, vocab_size: int = 80, dim: int = 192):
        super().__init__()
        self.pose_enc = Hoyso1stPlaceNet(in_dim, dim, 1)
        self.txt_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.txt_gru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)
        self.temp = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_pose(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pose_enc.encode(x)
        w = F.softmax(self.pose_enc.attn_pool(h), dim=1)
        return F.normalize((h * w).sum(dim=1), dim=-1)

    def encode_text(self, y: torch.Tensor) -> torch.Tensor:
        h, _ = self.txt_gru(self.txt_emb(y))
        mask = (y != 0).unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled, dim=-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        zp = self.encode_pose(x)
        zt = self.encode_text(y)
        logits = (zp @ zt.T) * self.temp.exp().clamp(max=100.0)
        targets = torch.arange(len(x), device=x.device)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


import math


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

    # --- Task 2: Multi-Stream SupCon + Cosine ---
    counts = pd.Series(y_t2).value_counts()
    val_idx2 = [np.where(y_t2 == c)[0][0] for c in counts[counts >= 2].index.to_numpy()]
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    m_t2 = MultiStreamSupConNet(1008, 192, len(sign_map)).to(DEVICE)
    opt2 = torch.optim.AdamW(m_t2.parameters(), lr=8e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50)
    tr_l2 = DataLoader(TensorDataset(torch.tensor(X_t2[tr_idx2]), torch.tensor(y_t2[tr_idx2])), batch_size=64, shuffle=True)
    for _ in range(50):
        m_t2.train()
        for bx, by in tr_l2:
            bx, by = gpu_augment(bx.to(DEVICE)), by.to(DEVICE)
            logits, emb = m_t2(bx)
            loss = F.cross_entropy(logits, by) + 0.25 * supcon_loss(emb, by)
            opt2.zero_grad(); loss.backward(); opt2.step()
        sched2.step()

    m_t2.eval()
    with torch.no_grad():
        val_logits, _ = m_t2(torch.tensor(X_t2[val_idx2], device=DEVICE))
        val_preds_t2 = [idx_to_sign[i] for i in val_logits.argmax(dim=-1).cpu().tolist()]
    truth_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": train_t2["sign"].iloc[val_idx2]})
    sub_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": val_preds_t2})
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    # --- Task 1: Contrastive Pose-Text Retrieval ---
    chars = sorted(set("".join(train_t1["phrase"].astype(str))))
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    max_len = 64

    def enc_txt(p: str) -> np.ndarray:
        arr = np.zeros(max_len, dtype=np.int64)
        ids = [c2i[c] for c in p[:max_len]]
        arr[:len(ids)] = ids
        return arr

    Y_t1 = np.stack([enc_txt(p) for p in train_t1["phrase"].astype(str)])
    rng = np.random.default_rng(42)
    perm1 = rng.permutation(len(train_t1))
    val_idx1, tr_idx1 = perm1[:42], perm1[42:]

    m_t1 = ContrastivePoseText(1008, len(chars) + 1, 192).to(DEVICE)
    opt1 = torch.optim.AdamW(m_t1.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(40):
        m_t1.train()
        for bx, by in DataLoader(TensorDataset(torch.tensor(X_t1[tr_idx1]), torch.tensor(Y_t1[tr_idx1])), batch_size=32, shuffle=True):
            loss = m_t1(gpu_augment(bx.to(DEVICE)), by.to(DEVICE))
            opt1.zero_grad(); loss.backward(); opt1.step()

    m_t1.eval()
    with torch.no_grad():
        zp_val = m_t1.encode_pose(torch.tensor(X_t1[val_idx1], device=DEVICE))
        zt_tr = m_t1.encode_text(torch.tensor(Y_t1[tr_idx1], device=DEVICE))
        best_tr = (zp_val @ zt_tr.T).argmax(dim=1).cpu().numpy()
    val_preds_t1 = train_t1["phrase"].iloc[tr_idx1].to_numpy()[best_tr]
    truth_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": train_t1["phrase"].iloc[val_idx1]})
    sub_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": val_preds_t1})
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))
    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(f"[MultiStream+Contrastive] Val -> S_T1={s_t1:.4f}, S_T2={s_t2:.4f}, S_final={s_final:.4f} ({time.time() - t0:.1f}s)")

    # Predict on test set
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        with torch.no_grad():
            zp_te = m_t1.encode_pose(torch.tensor(X_test[t1_mask], device=DEVICE))
            zt_all = m_t1.encode_text(torch.tensor(Y_t1, device=DEVICE))
            best_all = (zp_te @ zt_all.T).argmax(dim=1).cpu().numpy()
        test_preds[t1_mask] = train_t1["phrase"].to_numpy()[best_all]
    if t2_mask.any():
        with torch.no_grad():
            te_logits, _ = m_t2(torch.tensor(X_test[t2_mask], device=DEVICE))
        test_preds[t2_mask] = [idx_to_sign[i] for i in te_logits.argmax(dim=-1).cpu().tolist()]

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Multi-Stream SupCon (T2) \\& Contrastive Pose-Text (T1)",
        "CLIP-style Contrastive Pose-Text (InfoNCE) alignment for phrase retrieval.",
        "Multi-Stream 1,008-ch Hoyso1stPlaceNet + Supervised Contrastive Loss (SupCon) + Cosine Head.",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")


if __name__ == "__main__":
    main()
