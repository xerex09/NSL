"""AIDA 2026 NSL Dual-Task Challenge -- ST-GCN + MSTA + POSESTITCH-SLT.

Implements:
  - Missing-keypoint linear temporal interpolation
  - Task 2: ST-GCN + Multi-Scale Temporal Aggregation (MSTA) + Cosine Prototypical Head
  - Task 1: POSESTITCH-SLT (PreLN_Squeezeformer + stitched T2 + Beam=4 + MBR)

Usage:
    C:\\Users\\Saugat\\.conda\\envs\\gpu_env\\python.exe models/sota_stgcn_posestitch/pipeline.py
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, extract_pyramid_features, metric, write_model_tex
from sota_hoyso_squeezeformer.pipeline import PreLNSqueezeformerSLT, T_MAX
from sota_ensemble_mbr.pipeline import gpu_augment_strong, mbr_select, predict_tta
from sota_v2_full.pipeline import CoordAugDataset, beam_decode, coords_to_1008, load_raw_kpts

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def interpolate_missing_keypoints(kpts: np.ndarray) -> np.ndarray:
    """Linearly interpolate undetected (0, 0) frames per joint along time."""
    out = kpts.copy()
    T, K, _ = out.shape
    t_idx = np.arange(T)
    for k in range(K):
        valid = (out[:, k, 0] != 0) | (out[:, k, 1] != 0)
        if valid.any() and not valid.all():
            for c in range(2):
                out[:, k, c] = np.interp(t_idx, t_idx[valid], out[valid, k, c])
    return out


class STGCNMSTABlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, num_nodes: int = 126):
        super().__init__()
        self.gcn = nn.Linear(in_c, out_c)
        self.A = nn.Parameter(torch.eye(num_nodes) + 0.01 * torch.randn(num_nodes, num_nodes))
        # Multi-Scale Temporal Aggregation (k=3, 5, 7)
        b_c = out_c // 3
        rem = out_c - 2 * b_c
        self.t3 = nn.Conv1d(out_c, b_c, 3, padding=1)
        self.t5 = nn.Conv1d(out_c, b_c, 5, padding=2)
        self.t7 = nn.Conv1d(out_c, rem, 7, padding=3)
        self.bn = nn.BatchNorm1d(out_c)
        self.res = nn.Linear(in_c, out_c) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, C)
        A_norm = F.softmax(self.A, dim=-1)
        g = torch.einsum("nm,btmc->btnc", A_norm, self.gcn(x))
        B, T, K, C = g.shape
        gt = g.permute(0, 2, 3, 1).reshape(B * K, C, T)
        msta = torch.cat([self.t3(gt), self.t5(gt), self.t7(gt)], dim=1)
        msta = F.gelu(self.bn(msta)).reshape(B, K, C, T).permute(0, 3, 1, 2)
        return msta + self.res(x)


class STGCNMSTAProtoNet(nn.Module):
    def __init__(self, num_classes: int = 1498, dim: int = 192):
        super().__init__()
        # Input is 1008-ch -> reshape first 252 (126*2) + vel/acc projected per node
        self.node_proj = nn.Linear(8, 64)
        self.b1 = STGCNMSTABlock(64, 96)
        self.b2 = STGCNMSTABlock(96, dim)
        self.attn_pool = nn.Linear(dim, 1)
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = 16.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 1008) -> take global 126*2 + dx 126*2 + dx2 126*2 + pad 2 -> (B, T, 126, 8)
        B, T, _ = x.shape
        g = x[:, :, :252].reshape(B, T, 126, 2)
        dx = x[:, :, 336:336 + 252].reshape(B, T, 126, 2)
        dx2 = x[:, :, 672:672 + 252].reshape(B, T, 126, 2)
        zeros = torch.zeros(B, T, 126, 2, device=x.device, dtype=x.dtype)
        h = F.gelu(self.node_proj(torch.cat([g, dx, dx2, zeros], dim=-1)))
        h = self.b1(h)
        h = self.b2(h).mean(dim=2)  # (B, T, dim)
        w = F.softmax(self.attn_pool(h), dim=1)
        emb = F.normalize((h * w).sum(dim=1), dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * (emb @ wn.T)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads((DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    idx_to_sign = {v: k for k, v in sign_map.items()}

    print(f"Loading + interpolating 126-kpt sequences on {DEVICE}...")
    raw_t1 = [interpolate_missing_keypoints(load_raw_kpts(DATA_DIR / p)) for p in train_t1["path"]]
    raw_t2 = [interpolate_missing_keypoints(load_raw_kpts(DATA_DIR / p)) for p in train_t2["path"]]
    X_test = np.stack([coords_to_1008(interpolate_missing_keypoints(load_raw_kpts(DATA_DIR / p)), augment=False) for p in test_df["path"]])
    y_t2 = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    P_t1 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t1["path"]])
    P_test = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in test_df["path"]])

    # --- Task 2: ST-GCN + MSTA + Prototypical Head ---
    counts = pd.Series(y_t2).value_counts()
    val_idx2 = [np.where(y_t2 == c)[0][0] for c in counts[counts >= 2].index.to_numpy()]
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    tr_loader2 = DataLoader(CoordAugDataset([raw_t2[i] for i in tr_idx2], y_t2[tr_idx2], augment=True, seed=42), batch_size=32, shuffle=True)
    stgcn = STGCNMSTAProtoNet(len(sign_map), dim=192).to(DEVICE)
    opt2 = torch.optim.AdamW(stgcn.parameters(), lr=8e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=40)
    for _ in range(40):
        stgcn.train()
        for bx, by in tr_loader2:
            loss = F.cross_entropy(stgcn(gpu_augment_strong(bx.to(DEVICE))), by.to(DEVICE))
            opt2.zero_grad(); loss.backward(); opt2.step()
        sched2.step()

    val_X2 = np.stack([coords_to_1008(raw_t2[i], augment=False) for i in val_idx2])
    val_logits = predict_tta(stgcn, val_X2, n_tta=5)
    val_preds_t2 = [idx_to_sign[i] for i in val_logits.argmax(dim=-1).cpu().tolist()]
    truth_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": train_t2["sign"].iloc[val_idx2]})
    sub_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": val_preds_t2})
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    # --- Task 1: POSESTITCH-SLT (Interpolated + Stitched + Beam=4 + MBR) ---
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

    s1_raw = raw_t2 + [raw_t1[i] for i in tr_idx1] * 3
    s1_Y = np.concatenate([
        np.stack([encode_phrase(s) for s in train_t2["sign"].astype(str)]),
        np.tile(np.stack([encode_phrase(p) for p in train_t1["phrase"].iloc[tr_idx1].astype(str)]), (3, 1)),
    ], axis=0)

    model_t1 = PreLNSqueezeformerSLT(1008, 192, len(chars) + 3).to(DEVICE)
    opt1 = torch.optim.AdamW(model_t1.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(20):
        model_t1.train()
        for bx, by in DataLoader(CoordAugDataset(s1_raw, s1_Y, augment=True, seed=42), batch_size=32, shuffle=True):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.to(DEVICE)[:, 1:].reshape(-1), ignore_index=PAD)
            opt1.zero_grad(); loss.backward(); opt1.step()

    tr_Y1 = np.stack([encode_phrase(p) for p in train_t1["phrase"].iloc[tr_idx1].astype(str)])
    opt1_s2 = torch.optim.AdamW(model_t1.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(40):
        model_t1.train()
        for bx, by in DataLoader(CoordAugDataset([raw_t1[i] for i in tr_idx1], tr_Y1, augment=True, seed=42), batch_size=16, shuffle=True):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.to(DEVICE)[:, 1:].reshape(-1), ignore_index=PAD)
            opt1_s2.zero_grad(); loss.backward(); opt1_s2.step()

    val_X1 = np.stack([coords_to_1008(raw_t1[i], augment=False) for i in val_idx1])
    toks = beam_decode(model_t1, torch.tensor(val_X1, device=DEVICE), BOS, EOS, max_len, beam=4)
    sqz_cands = ["".join(i2c.get(t, "") for t in row) for row in toks]

    top3 = np.argsort(-(P_t1[val_idx1] @ P_t1[tr_idx1].T), axis=1)[:, :3]
    tr_phrases = train_t1["phrase"].iloc[tr_idx1].to_numpy()
    val_preds_t1 = mbr_select([[sqz_cands[i]] + tr_phrases[top3[i]].tolist() for i in range(len(val_idx1))])

    truth_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": train_t1["phrase"].iloc[val_idx1]})
    sub_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": val_preds_t1})
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))
    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(f"[STGCN+POSESTITCH] Val -> S_T1={s_t1:.4f}, S_T2={s_t2:.4f}, S_final={s_final:.4f} ({time.time() - t0:.1f}s)")

    # Predict on test set
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        toks_te = beam_decode(model_t1, torch.tensor(X_test[t1_mask], device=DEVICE), BOS, EOS, max_len, beam=4)
        sqz_te = ["".join(i2c.get(t, "") for t in row) for row in toks_te]
        top3_te = np.argsort(-(P_test[t1_mask] @ P_t1.T), axis=1)[:, :3]
        all_p = train_t1["phrase"].to_numpy()
        test_preds[t1_mask] = mbr_select([[sqz_te[i]] + all_p[top3_te[i]].tolist() for i in range(len(sqz_te))])
    if t2_mask.any():
        te_logits = predict_tta(stgcn, X_test[t2_mask], n_tta=5)
        test_preds[t2_mask] = [idx_to_sign[i] for i in te_logits.argmax(dim=-1).cpu().tolist()]

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "ST-GCN + MSTA + POSESTITCH-SLT",
        "Missing-keypoint interpolation + POSESTITCH PreLN-Squeezeformer + Beam(4) + MBR.",
        "Missing-keypoint interpolation + ST-GCN + MSTA (k=3,5,7) + Cosine Prototypical Head + 5x TTA.",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")


if __name__ == "__main__":
    main()
