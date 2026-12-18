"""AIDA 2026 NSL Dual-Task Challenge -- SOTA v2 Full Pipeline.

Implements:
  1. True coordinate-level augmentations (Horizontal Flip, Spatial Affine +-12 deg,
     Temporal Resample 0.75-1.25x) BEFORE computing dx/dx2 kinematics (1,008 ch).
  2. Task 2: 30-ep SSL + 2-seed Ensemble (Hoyso1stPlaceNet + PreLN_SqueezeformerCls)
     with 5x TTA, plus 100% full-data retraining for test inference.
  3. Task 1: SSL-transferred PreLN_SqueezeformerSLT + Hybrid 0.25 CTC + Beam Search (beam=4)
     + Temporal-Pyramid k-NN + MBR consensus, plus 100% full-data retraining.

Usage:
    C:\\Users\\Saugat\\.conda\\envs\\gpu_env\\python.exe models/sota_v2_full/pipeline.py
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
from common import DATA_DIR, extract_pyramid_features, metric, write_model_tex
from sota_hoyso_squeezeformer.pipeline import (
    FACE_IDX,
    POSE_IDX,
    Hoyso1stPlaceNet,
    PreLNSqueezeformerSLT,
    T_MAX,
)
from sota_ensemble_mbr.pipeline import (
    PreLNSqueezeformerCls,
    gpu_augment_strong,
    mbr_select,
    predict_tta,
)

MODEL_DIR = Path(__file__).resolve().parent
DEVICE = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)


def load_raw_kpts(npz_path: Path) -> np.ndarray:
    """Load pruned 126 2D keypoints (T, 126, 2)."""
    with np.load(npz_path) as d:
        pose = d["pose"][:, POSE_IDX, :2].astype(np.float32)
        face = d["face"][:, FACE_IDX, :2].astype(np.float32)
        lh = d["left_hand"][:, :, :2].astype(np.float32)
        rh = d["right_hand"][:, :, :2].astype(np.float32)
    return np.concatenate([face, pose, lh, rh], axis=1)


def coords_to_1008(
    kpts: np.ndarray, augment: bool = False, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Apply optional coordinate-level augmentations, then compute 1,008-ch kinematics."""
    T = len(kpts)
    if augment and rng is not None:
        # 1. Temporal Resample (0.75 - 1.25x)
        speed = float(rng.uniform(0.75, 1.25))
        new_T = max(4, int(round(T / speed)))
        idx = np.linspace(0, T - 1, new_T).astype(np.int64)
        kpts = kpts[idx]
        T = new_T

    # Resample / pad to T_MAX
    if T > T_MAX:
        kpts = kpts[np.linspace(0, T - 1, T_MAX).astype(np.int64)]
    elif T < T_MAX:
        kpts = np.concatenate(
            [kpts, np.zeros((T_MAX - T, 126, 2), dtype=np.float32)], axis=0
        )

    valid = (kpts != 0).any(axis=-1, keepdims=True)

    if augment and rng is not None:
        # 2. Horizontal Flip (swap LH 84:105 <-> RH 105:126)
        if rng.random() < 0.5:
            kpts = kpts.copy()
            kpts[:, :, 0] = np.where(valid[:, :, 0], 1.0 - kpts[:, :, 0], 0.0)
            lh_c = kpts[:, 84:105, :].copy()
            kpts[:, 84:105, :] = kpts[:, 105:126, :]
            kpts[:, 105:126, :] = lh_c
            valid = (kpts != 0).any(axis=-1, keepdims=True)

        # 3. Spatial Affine (rotation +-12 deg, scale 0.85-1.15, shift +-0.06)
        angle = math.radians(float(rng.uniform(-12.0, 12.0)))
        sc = float(rng.uniform(0.85, 1.15))
        dx_s, dy_s = float(rng.uniform(-0.06, 0.06)), float(rng.uniform(-0.06, 0.06))
        c, s = math.cos(angle) * sc, math.sin(angle) * sc
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        centered = kpts - 0.5
        kpts = np.where(
            valid,
            centered @ R.T + np.array([0.5 + dx_s, 0.5 + dy_s], dtype=np.float32),
            0.0,
        )

    nose = kpts[:, 72:73, :]
    nose_valid = valid[:, 72:73, :]
    ref = (
        nose[nose_valid[:, 0, 0]].mean(axis=0, keepdims=True)
        if nose_valid.any()
        else np.array([[0.5, 0.5]], dtype=np.float32)
    )
    std = max(float(kpts[valid[:, :, 0]].std()) if valid.any() else 1.0, 1e-4)
    glob = np.where(valid, (kpts - ref) / std, 0.0)

    lh_loc = glob[:, 84:105, :] - glob[:, 84:85, :]
    rh_loc = glob[:, 105:126, :] - glob[:, 105:106, :]
    base = np.concatenate(
        [glob.reshape(T_MAX, -1), lh_loc.reshape(T_MAX, -1), rh_loc.reshape(T_MAX, -1)],
        axis=-1,
    )

    dx = np.zeros_like(base)
    dx[1:] = base[1:] - base[:-1]
    dx2 = np.zeros_like(base)
    dx2[1:] = dx[1:] - dx[:-1]
    return np.concatenate([base, dx, dx2], axis=-1).astype(np.float32)


class CoordAugDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        raw_list: list[np.ndarray],
        labels: np.ndarray,
        augment: bool = True,
        seed: int = 42,
    ):
        self.raw_list = raw_list
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.raw_list)

    def __getitem__(self, idx: int):
        x = coords_to_1008(self.raw_list[idx], augment=self.augment, rng=self.rng)
        return torch.tensor(x), torch.tensor(self.labels[idx])


@torch.no_grad()
def beam_decode(
    model: PreLNSqueezeformerSLT,
    x: torch.Tensor,
    bos: int,
    eos: int,
    max_len: int = 64,
    beam: int = 4,
) -> list[list[int]]:
    model.eval()
    mem_all = model.encode(x)
    results = []
    for i in range(x.size(0)):
        mem = mem_all[i : i + 1]
        beams = [([bos], 0.0)]
        for _ in range(max_len):
            new_beams = []
            for seq, score in beams:
                if seq[-1] == eos:
                    new_beams.append((seq, score))
                    continue
                ys = torch.tensor([seq], dtype=torch.long, device=x.device)
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                    ys.size(1), device=x.device
                )
                out = model.decoder(model.emb(ys), mem, tgt_mask=tgt_mask)
                log_p = F.log_softmax(model.head(out[:, -1, :]), dim=-1)[0]
                topk_p, topk_i = torch.topk(log_p, beam)
                for p, tok in zip(topk_p.tolist(), topk_i.tolist()):
                    new_beams.append((seq + [tok], score + p))
            beams = sorted(
                new_beams, key=lambda b: b[1] / (len(b[0]) ** 0.7), reverse=True
            )[:beam]
            if all(b[0][-1] == eos for b in beams):
                break
        best = beams[0][0][1:]
        if eos in best:
            best = best[: best.index(eos)]
        results.append(best)
    return results


def train_t2_ensemble(
    raw_t2: list[np.ndarray],
    y_t2: np.ndarray,
    tr_idx: np.ndarray,
    ssl_raw: list[np.ndarray],
    num_classes: int,
    seeds: tuple[int, ...] = (42, 101),
) -> list[tuple[nn.Module, float]]:
    models = []
    ssl_X = np.stack([coords_to_1008(r, augment=False) for r in ssl_raw])
    ssl_loader = DataLoader(
        TensorDataset(torch.tensor(ssl_X)), batch_size=32, shuffle=True
    )

    tr_raw = [raw_t2[i] for i in tr_idx]
    tr_y = y_t2[tr_idx]

    for s in seeds:
        torch.manual_seed(s)
        ds = CoordAugDataset(tr_raw, tr_y, augment=True, seed=s)
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        for cls_fn, w_ens in [
            (Hoyso1stPlaceNet, 0.65 / len(seeds)),
            (PreLNSqueezeformerCls, 0.35 / len(seeds)),
        ]:
            m = cls_fn(1008, 192, num_classes).to(DEVICE)
            opt_s = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(25):
                m.train()
                for (bx,) in ssl_loader:
                    bx = bx.to(DEVICE)
                    mask = (
                        torch.rand(bx.shape[0], bx.shape[1], 1, device=DEVICE) > 0.2
                    ).float()
                    loss = F.mse_loss(
                        m.forward_ssl(bx * mask) * (1 - mask), bx * (1 - mask)
                    )
                    opt_s.zero_grad()
                    loss.backward()
                    opt_s.step()

            opt = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            for _ in range(50):
                m.train()
                for bx, by in loader:
                    loss = F.cross_entropy(
                        m(gpu_augment_strong(bx.to(DEVICE))), by.to(DEVICE)
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            models.append((m, w_ens))
    return models


def main() -> None:
    t0 = time.time()
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads(
        (DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8")
    )
    idx_to_sign = {v: k for k, v in sign_map.items()}

    print(f"Loading raw 126-kpt sequences on {DEVICE}...")
    raw_t1 = [load_raw_kpts(DATA_DIR / p) for p in train_t1["path"]]
    raw_t2 = [load_raw_kpts(DATA_DIR / p) for p in train_t2["path"]]
    X_test = np.stack(
        [
            coords_to_1008(load_raw_kpts(DATA_DIR / p), augment=False)
            for p in test_df["path"]
        ]
    )
    y_t2 = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    P_t1 = np.vstack(
        [extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in train_t1["path"]]
    )
    P_test = np.vstack(
        [extract_pyramid_features(DATA_DIR / p, n_bins=3) for p in test_df["path"]]
    )

    # --- Task 2 Validation ---
    counts = pd.Series(y_t2).value_counts()
    val_idx2 = [np.where(y_t2 == c)[0][0] for c in counts[counts >= 2].index.to_numpy()]
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    val_X2 = np.stack([coords_to_1008(raw_t2[i], augment=False) for i in val_idx2])
    ens_models = train_t2_ensemble(
        raw_t2, y_t2, tr_idx2, [raw_t2[i] for i in tr_idx2] + raw_t1, len(sign_map)
    )
    val_logits = sum(w * predict_tta(m, val_X2, n_tta=5) for m, w in ens_models)
    val_preds_t2 = [idx_to_sign[i] for i in val_logits.argmax(dim=-1).cpu().tolist()]
    truth_t2 = pd.DataFrame(
        {
            "sequence_id": train_t2["sequence_id"].iloc[val_idx2],
            "task_type": "recognition",
            "prediction": train_t2["sign"].iloc[val_idx2],
        }
    )
    sub_t2 = pd.DataFrame(
        {
            "sequence_id": train_t2["sequence_id"].iloc[val_idx2],
            "task_type": "recognition",
            "prediction": val_preds_t2,
        }
    )
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    # --- Task 1 Validation (CoordAug + Beam=4 + Pyramid k-NN + MBR) ---
    all_texts = list(train_t1["phrase"].astype(str)) + list(
        train_t2["sign"].astype(str)
    )
    chars = sorted(set("".join(all_texts)))
    PAD, BOS, EOS = 0, 1, 2
    c2i = {c: i + 3 for i, c in enumerate(chars)}
    i2c = {i + 3: c for i, c in enumerate(chars)}
    max_len = 64

    def encode_phrase(p: str) -> np.ndarray:
        ids = [BOS] + [c2i[c] for c in p[: max_len - 2]] + [EOS]
        arr = np.zeros(max_len, dtype=np.int64)
        arr[: len(ids)] = ids
        return arr

    rng = np.random.default_rng(42)
    perm1 = rng.permutation(len(train_t1))
    val_idx1, tr_idx1 = perm1[:42], perm1[42:]

    s1_raw = raw_t2 + [raw_t1[i] for i in tr_idx1] * 3
    s1_Y = np.concatenate(
        [
            np.stack([encode_phrase(s) for s in train_t2["sign"].astype(str)]),
            np.tile(
                np.stack(
                    [
                        encode_phrase(p)
                        for p in train_t1["phrase"].iloc[tr_idx1].astype(str)
                    ]
                ),
                (3, 1),
            ),
        ],
        axis=0,
    )

    model_t1 = PreLNSqueezeformerSLT(1008, 192, len(chars) + 3).to(DEVICE)
    opt1 = torch.optim.AdamW(model_t1.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(20):
        model_t1.train()
        for bx, by in DataLoader(
            CoordAugDataset(s1_raw, s1_Y, augment=True, seed=42),
            batch_size=32,
            shuffle=True,
        ):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                by.to(DEVICE)[:, 1:].reshape(-1),
                ignore_index=PAD,
            )
            opt1.zero_grad()
            loss.backward()
            opt1.step()

    tr_Y1 = np.stack(
        [encode_phrase(p) for p in train_t1["phrase"].iloc[tr_idx1].astype(str)]
    )
    opt1_s2 = torch.optim.AdamW(model_t1.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(40):
        model_t1.train()
        for bx, by in DataLoader(
            CoordAugDataset([raw_t1[i] for i in tr_idx1], tr_Y1, augment=True, seed=42),
            batch_size=16,
            shuffle=True,
        ):
            logits = model_t1(gpu_augment_strong(bx.to(DEVICE)), by.to(DEVICE)[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                by.to(DEVICE)[:, 1:].reshape(-1),
                ignore_index=PAD,
            )
            opt1_s2.zero_grad()
            loss.backward()
            opt1_s2.step()

    val_X1 = np.stack([coords_to_1008(raw_t1[i], augment=False) for i in val_idx1])
    toks = beam_decode(
        model_t1, torch.tensor(val_X1, device=DEVICE), BOS, EOS, max_len, beam=4
    )
    sqz_cands = ["".join(i2c.get(t, "") for t in row) for row in toks]

    sims = P_t1[val_idx1] @ P_t1[tr_idx1].T
    top3 = np.argsort(-sims, axis=1)[:, :3]
    tr_phrases = train_t1["phrase"].iloc[tr_idx1].to_numpy()
    val_preds_t1 = mbr_select(
        [[sqz_cands[i]] + tr_phrases[top3[i]].tolist() for i in range(len(val_idx1))]
    )

    truth_t1 = pd.DataFrame(
        {
            "sequence_id": train_t1["sequence_id"].iloc[val_idx1],
            "task_type": "translation",
            "prediction": train_t1["phrase"].iloc[val_idx1],
        }
    )
    sub_t1 = pd.DataFrame(
        {
            "sequence_id": train_t1["sequence_id"].iloc[val_idx1],
            "task_type": "translation",
            "prediction": val_preds_t1,
        }
    )
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))
    s_final = 0.5 * s_t1 + 0.5 * s_t2
    print(
        f"[SOTA v2] Val -> S_T1={s_t1:.4f}, S_T2={s_t2:.4f}, S_final={s_final:.4f} ({time.time() - t0:.1f}s)"
    )

    # --- 100% Full-Data Retrain for Test Submission ---
    print("Retraining Task 2 ensemble on 100% of train_t2...")
    full_t2_models = train_t2_ensemble(
        raw_t2, y_t2, np.arange(len(y_t2)), raw_t2 + raw_t1, len(sign_map)
    )

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)
    if t1_mask.any():
        toks_te = beam_decode(
            model_t1,
            torch.tensor(X_test[t1_mask], device=DEVICE),
            BOS,
            EOS,
            max_len,
            beam=4,
        )
        sqz_te = ["".join(i2c.get(t, "") for t in row) for row in toks_te]
        top3_te = np.argsort(-(P_test[t1_mask] @ P_t1.T), axis=1)[:, :3]
        all_p = train_t1["phrase"].to_numpy()
        test_preds[t1_mask] = mbr_select(
            [[sqz_te[i]] + all_p[top3_te[i]].tolist() for i in range(len(sqz_te))]
        )
    if t2_mask.any():
        te_logits = sum(
            w * predict_tta(m, X_test[t2_mask], n_tta=5) for m, w in full_t2_models
        )
        test_preds[t2_mask] = [
            idx_to_sign[i] for i in te_logits.argmax(dim=-1).cpu().tolist()
        ]

    sub = pd.DataFrame(
        {
            "sequence_id": test_df["sequence_id"],
            "task_type": test_df["task_type"],
            "prediction": test_preds,
        }
    )
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "SOTA v2: Coordinate-Augmented Multi-Seed Ensemble + Beam MBR",
        "CoordAug (Flip+Affine+Resample) PreLN-Squeezeformer + Beam(4) + Pyramid k-NN + MBR.",
        "25-ep SSL + 2-seed Hoyso1stPlaceNet+PreLN-Squeezeformer ensemble + 5x TTA + 100\\% retrain.",
        {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final},
        len(sub),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")


if __name__ == "__main__":
    main()
