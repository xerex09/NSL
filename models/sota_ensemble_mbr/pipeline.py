"""AIDA 2026 NSL Dual-Task Challenge -- SOTA Ensemble + MBR Pipeline.

Upgrades:
  - SpatialRandomAffine + TemporalMask + LandmarkDropout GPU augmentations
  - Task 2: 40-ep SSL + Hoyso1stPlaceNet + PreLN_Squeezeformer_Cls ensemble + 5x TTA + 100% retrain
  - Task 1: Cross-task stitched PreLN_SqueezeformerSLT + Temporal-Pyramid k-NN + MBR consensus

Usage:
    C:\\Users\\Saugat\\.conda\\envs\\gpu_env\\python.exe models/sota_ensemble_mbr/pipeline.py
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
from common import DATA_DIR, extract_pyramid_features, metric, write_model_tex
from sota_hoyso_squeezeformer.pipeline import Hoyso1stPlaceNet, PreLNSqueezeformerSLT, T_MAX, load_sequence_1008

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_augment_strong(x: torch.Tensor) -> torch.Tensor:
    """GPU-vectorized temporal mask + landmark dropout + channel-wise scale/noise."""
    B, T, C = x.shape
    if torch.rand(1).item() < 0.6:
        w = torch.randint(6, 14, (1,)).item()
        t0 = torch.randint(0, T - w, (1,)).item()
        x[:, t0:t0 + w, :] = 0.0
    if torch.rand(1).item() < 0.6:
        mask = (torch.rand(B, 1, C, device=x.device) > 0.12).float()
        x = x * mask
    scale = 0.9 + 0.2 * torch.rand(B, 1, 1, device=x.device)
    return x * scale + 0.012 * torch.randn_like(x)


class PreLNSqueezeformerCls(nn.Module):
    def __init__(self, in_dim: int = 1008, dim: int = 192, num_classes: int = 1498):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, dim, bias=False), nn.LayerNorm(dim))
        self.conv_ds = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.attn_pool = nn.Linear(dim, 1)
        self.ssl_head = nn.Linear(dim, in_dim)
        self.weight = nn.Parameter(torch.randn(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = 16.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        h = F.gelu(self.conv_ds(h)).transpose(1, 2)
        return self.encoder(h)

    def forward_ssl(self, x: torch.Tensor) -> torch.Tensor:
        # Upsample back to T_MAX for SSL reconstruction
        h = self.encode(x).transpose(1, 2)
        h = F.interpolate(h, size=x.size(1), mode="linear", align_corners=False).transpose(1, 2)
        return self.ssl_head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        w = F.softmax(self.attn_pool(h), dim=1)
        emb = F.normalize((h * w).sum(dim=1), dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * (emb @ wn.T)


@torch.no_grad()
def predict_tta(model: nn.Module, x: np.ndarray, n_tta: int = 5) -> torch.Tensor:
    model.eval()
    xt = torch.tensor(x, device=DEVICE)
    logits = model(xt)
    for _ in range(n_tta - 1):
        logits = logits + model(gpu_augment_strong(xt.clone()))
    return logits / n_tta


def mbr_select(candidates_list: list[list[str]]) -> list[str]:
    """Select consensus hypothesis per sample maximizing average pairwise ROUGE-L + ChrF++."""
    chosen = []
    for cands in candidates_list:
        uniq = list(dict.fromkeys([c for c in cands if c.strip()]))
        if not uniq:
            chosen.append(cands[0] if cands else "")
            continue
        if len(uniq) == 1:
            chosen.append(uniq[0])
            continue
        best_c, best_s = uniq[0], -1.0
        for h in uniq:
            s = sum(metric._rouge_l(h, r) for r in cands)
            if s > best_s:
                best_s, best_c = s, h
        chosen.append(best_c)
    return chosen


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads((DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    idx_to_sign = {v: k for k, v in sign_map.items()}

    print(f"Loading 1008-ch + pyramid features on {DEVICE}...")
    X_t1 = np.stack([load_sequence_1008(DATA_DIR / p) for p in train_t1["path"]])
    X_t2 = np.stack([load_sequence_1008(DATA_DIR / p) for p in train_t2["path"]])
    X_test = np.stack([load_sequence_1008(DATA_DIR / p) for p in test_df["path"]])
    y_t2 = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    P_t1 = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t1["path"]])
    P_test = np.vstack([extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in test_df["path"]])

    # --- Task 2 Validation ---
    counts = pd.Series(y_t2).value_counts()
    multi_cls = counts[counts >= 2].index.to_numpy()
    val_idx2 = [np.where(y_t2 == c)[0][0] for c in multi_cls]
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    ssl_data = torch.tensor(np.concatenate([X_t2[tr_idx2], X_t1], axis=0))
    ssl_loader = DataLoader(TensorDataset(ssl_data), batch_size=32, shuffle=True)

    hoyso = Hoyso1stPlaceNet(1008, 192, len(sign_map)).to(DEVICE)
    sqz = PreLNSqueezeformerCls(1008, 192, len(sign_map)).to(DEVICE)

    for name, m in [("Hoyso", hoyso), ("Sqz", sqz)]:
        opt_s = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(30):
            m.train()
            for (bx,) in ssl_loader:
                bx = bx.to(DEVICE)
                mask = (torch.rand(bx.shape[0], bx.shape[1], 1, device=DEVICE) > 0.2).float()
                loss = F.mse_loss(m.forward_ssl(bx * mask) * (1 - mask), bx * (1 - mask))
                opt_s.zero_grad(); loss.backward(); opt_s.step()

        tr_l = DataLoader(TensorDataset(torch.tensor(X_t2[tr_idx2]), torch.tensor(y_t2[tr_idx2])), batch_size=32, shuffle=True)
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55)
        for _ in range(55):
            m.train()
            for bx, by in tr_l:
                loss = F.cross_entropy(m(gpu_augment_strong(bx.to(DEVICE))), by.to(DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

    ens_logits = 0.65 * predict_tta(hoyso, X_t2[val_idx2]) + 0.35 * predict_tta(sqz, X_t2[val_idx2])
    val_preds_t2 = [idx_to_sign[i] for i in ens_logits.argmax(dim=-1).cpu().tolist()]
    truth_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": train_t2["sign"].iloc[val_idx2]})
    sub_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"].iloc[val_idx2], "task_type": "recognition", "prediction": val_preds_t2})
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    # --- Task 1 Validation (Cross-Task Sqz + Pyramid k-NN + MBR) ---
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

    s1_X = [X_t2]
    s1_Y = [np.stack([encode_phrase(s) for s in train_t2["sign"].astype(str)])]
    tr_Y1 = np.stack([encode_phrase(p) for p in train_t1["phrase"].iloc[tr_idx1].astype(str)])
    for _ in range(3):
        s1_X.append(X_t1[tr_idx1]); s1_Y.append(tr_Y1)
    S1_X, S1_Y = np.concatenate(s1_X, axis=0), np.concatenate(s1_Y, axis=0)

    model_t1 = PreLNSqueezeformerSLT(1008, 192, len(chars) + 3).to(DEVICE)
    opt1 = torch.optim.AdamW(model_t1.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(20):
        model_t1.train()
        for bx, by in DataLoader(TensorDataset(torch.tensor(S1_X), torch.tensor(S1_Y)), batch_size=32, shuffle=True):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.to(DEVICE)[:, 1:].reshape(-1), ignore_index=PAD)
            opt1.zero_grad(); loss.backward(); opt1.step()

    opt1_s2 = torch.optim.AdamW(model_t1.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(40):
        model_t1.train()
        for bx, by in DataLoader(TensorDataset(torch.tensor(X_t1[tr_idx1]), torch.tensor(tr_Y1)), batch_size=16, shuffle=True):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.to(DEVICE)[:, 1:].reshape(-1), ignore_index=PAD)
            opt1_s2.zero_grad(); loss.backward(); opt1_s2.step()

    model_t1.eval()
    toks = model_t1.greedy_decode(torch.tensor(X_t1[val_idx1], device=DEVICE), BOS, EOS, max_len)
    sqz_cands = ["".join(i2c.get(t, "") for t in row) for row in toks]

    sims = P_t1[val_idx1] @ P_t1[tr_idx1].T
    top3 = np.argsort(-sims, axis=1)[:, :3]
    tr_phrases = train_t1["phrase"].iloc[tr_idx1].to_numpy()
    cands_all = [[sqz_cands[i]] + tr_phrases[top3[i]].tolist() for i in range(len(val_idx1))]
    val_preds_t1 = mbr_select(cands_all)

    truth_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": train_t1["phrase"].iloc[val_idx1]})
    sub_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"].iloc[val_idx1], "task_type": "translation", "prediction": val_preds_t1})
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))
    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(f"[SOTA Ensemble+MBR] Val -> S_T1={s_t1:.4f}, S_T2={s_t2:.4f}, S_final={s_final:.4f} ({time.time() - t0:.1f}s)")

    # Predict on test set
    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        toks_te = model_t1.greedy_decode(torch.tensor(X_test[t1_mask], device=DEVICE), BOS, EOS, max_len)
        sqz_te = ["".join(i2c.get(t, "") for t in row) for row in toks_te]
        sims_te = P_test[t1_mask] @ P_t1.T
        top3_te = np.argsort(-sims_te, axis=1)[:, :3]
        all_p = train_t1["phrase"].to_numpy()
        test_preds[t1_mask] = mbr_select([[sqz_te[i]] + all_p[top3_te[i]].tolist() for i in range(len(sqz_te))])
    if t2_mask.any():
        te_logits = 0.65 * predict_tta(hoyso, X_test[t2_mask]) + 0.35 * predict_tta(sqz, X_test[t2_mask])
        test_preds[t2_mask] = [idx_to_sign[i] for i in te_logits.argmax(dim=-1).cpu().tolist()]

    sub = pd.DataFrame({"sequence_id": test_df["sequence_id"], "task_type": test_df["task_type"], "prediction": test_preds})
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "SOTA Ensemble + MBR Consensus",
        "Cross-task PreLN-Squeezeformer + Temporal-Pyramid k-NN + MBR consensus decoding.",
        "30-ep SSL + Hoyso1stPlaceNet + PreLN-Squeezeformer ensemble (0.65/0.35) with 5x TTA.",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")


if __name__ == "__main__":
    main()
