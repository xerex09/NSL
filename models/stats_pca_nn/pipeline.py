"""AIDA 2026 NSL Challenge -- Statistical Features + PCA + Neural Network.

Builds on the best base representation in this repository (Variant F / dtw_retrieval):
  * Trimmed dataset (trimmed-final-public) + hand-sign idle-frame trimming
  * Face-based 3D rigid camera re-alignment (undoes the 27-29 deg test rotation)
  * Dual-view unit finger-bone directions (canonical xy + rotation-invariant 3D palm)
    plus rotation-invariant fingertip-span and hand-presence kinematics
  * Global + 4-segment temporal-pyramid statistical features (mean, std, q25, q75,
    velocity mean/std, acceleration std, motion energy, duration)
  * Exact SVD PCA (fit strictly on training data -- zero leakage)
  * Two PyTorch neural networks:
      - Task 1 (Translation): 4-slot BiGRU + Residual MLP trained to predict 4
        Devanagari words (+ auxiliary bag-of-words loss)
      - Task 2 (Recognition): Residual MLP + L2-normalized Cosine Classifier head
        trained to predict 1 isolated sign word (1,498 classes)
  * Also benchmarks and optionally fuses with the base trimmed+aligned xy+palm
    CSLS retriever (pure NumPy, no numba dependency).

Usage:
    /Users/sujan/NSL/.venv/bin/python models/stats_pca_nn/pipeline.py
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Point models/common.py-style loading to trimmed-final-public by default.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(
    os.environ.get(
        "NSL_DATA_DIR_PATH",
        str(ROOT_DIR / os.environ.get("NSL_DATA_DIR", "trimmed-final-public")),
    )
)
MODEL_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT_DIR / "models"))
import importlib.util

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("metric", DATA_DIR / "metric.py")
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
    (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
]  # fmt: skip
_BI = np.array([b[0] for b in HAND_BONES])
_BJ = np.array([b[1] for b in HAND_BONES])
_FINGERTIPS = np.array([4, 8, 12, 16, 20])
N_SLOTS = 4


# ── Base preprocessing (from Variant F / models/dtw_retrieval.py) ───────────
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0.0)


def _rot_to_z(n: np.ndarray) -> np.ndarray:
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    ax = np.cross(n, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    s = float(np.linalg.norm(ax))
    if s < 1e-8:
        return np.eye(3, dtype=np.float64)
    ax = ax / s
    K = np.array(
        [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - n[2]) * (K @ K)


def frame_from_face(pose: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix undoing per-clip rigid 3D camera rotation."""
    d = np.median(nose - pose[:, 0, :3], axis=0).astype(np.float64)
    norm_d = float(np.linalg.norm(d))
    if norm_d < 1e-6:
        return np.eye(3, dtype=np.float32)
    n = d / norm_d
    M = _rot_to_z(n if n[2] >= 0 else -n)
    sh = (pose[:, 11, :3] - pose[:, 12, :3]).astype(np.float64) @ M.T
    med_sh = np.median(sh[:, :2], axis=0)
    a = float(np.arctan2(med_sh[1], med_sh[0]))
    c, s = np.cos(-a), np.sin(-a)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) @ M
    return R.astype(np.float32)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Simulated finals camera shift (roll +-22 deg, two signed 15-37 deg tilts)."""

    def rot(axis: int, a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        R = np.eye(3, dtype=np.float32)
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        return R

    tilt = lambda: np.radians(rng.uniform(15.0, 37.0) * rng.choice([-1.0, 1.0]))
    return rot(2, np.radians(rng.uniform(-22.0, 22.0))) @ rot(0, tilt()) @ rot(1, tilt())


def trim_handsign(
    hands: np.ndarray, pose: np.ndarray, margin: int = 5, min_len: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Drop leading/trailing frames where neither hand is detected."""
    T = len(hands)
    active = (hands[..., :2] != 0).any(axis=(1, 2, 3))
    if not active.any():
        return hands, pose
    idx = np.flatnonzero(active)
    s = max(0, int(idx[0]) - margin)
    e = min(T, int(idx[-1]) + 1 + margin)
    if e - s < min_len:
        return hands, pose
    return hands[s:e], pose[s:e]


def load_clip(
    npz_path: Path, align: bool = True, R: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load (hands, pose) with optional simulated shift, face re-alignment, and trimming."""
    with np.load(npz_path) as d:
        hands = np.stack(
            [d["left_hand"][:, :, :3], d["right_hand"][:, :, :3]], axis=1
        ).astype(np.float32)
        pose = d["pose"][:, :, :3].astype(np.float32)
        nose = d["face"][:, 1, :3].astype(np.float32)
    h_mask = (hands[..., :2] != 0).any(axis=-1, keepdims=True)
    if R is not None:
        hands = np.where(h_mask, hands @ R.T, 0.0)
        pose = pose @ R.T
        nose = nose @ R.T
    if align:
        M = frame_from_face(pose, nose)
        hands = np.where(h_mask, hands @ M.T, 0.0)
        pose = pose @ M.T
    return trim_handsign(hands.astype(np.float32), pose.astype(np.float32))


def frame_descriptors(hands: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-frame (xy_bones[80], palm_bones[120], geom_stats[16], present[2])."""
    T = len(hands)
    xy_parts, palm_parts, tip_parts, pres_parts = [], [], [], []
    for k in range(2):
        x = hands[:, k]  # (T, 21, 3)
        pres = (x[..., :2] != 0).any(axis=-1).any(axis=-1).astype(np.float32)  # (T,)
        pres_m = pres[:, None, None]
        bones = x[:, _BJ] - x[:, _BI]  # (T, 20, 3)
        # Canonical image-plane bone directions
        b_xy = (_unit(bones[..., :2]) * pres_m).reshape(T, -1)
        # 3D rigid-rotation-invariant palm-local bone directions
        w = x[:, 0]
        e1 = _unit(x[:, 9] - w)
        e3 = _unit(np.cross(x[:, 5] - w, x[:, 17] - w))
        e2 = np.cross(e3, e1)
        basis = np.stack([e1, e2, e3], axis=-1)
        b_palm = np.einsum("tbc,tcd->tbd", bones, basis)
        b_palm = (_unit(b_palm) * pres_m).reshape(T, -1)
        # Rotation-invariant fingertip-to-wrist distances scaled by palm span
        palm_span = np.maximum(np.linalg.norm(x[:, 9] - w, axis=-1, keepdims=True), 1e-4)
        tips = (np.linalg.norm(x[:, _FINGERTIPS] - w[:, None, :], axis=-1) / palm_span)
        tips = np.clip(tips, 0.0, 4.0) * pres[:, None]
        xy_parts.append(b_xy)
        palm_parts.append(b_palm)
        tip_parts.append(tips)
        pres_parts.append(pres[:, None])

    xy = np.concatenate(xy_parts, axis=1).astype(np.float32)       # (T, 80)
    palm = np.concatenate(palm_parts, axis=1).astype(np.float32)   # (T, 120)
    tips = np.concatenate(tip_parts, axis=1).astype(np.float32)    # (T, 10)
    pres = np.concatenate(pres_parts, axis=1).astype(np.float32)   # (T, 2)

    # Torso-normalized wrist position relative to shoulder center (rotation-safe after align)
    sh_l, sh_r = pose[:, 11], pose[:, 12]
    center = 0.5 * (sh_l + sh_r)
    sh_w = np.maximum(np.linalg.norm(sh_l - sh_r, axis=-1, keepdims=True), 1e-4)
    rel_l = np.clip((hands[:, 0, 0] - center) / sh_w, -4.0, 4.0) * pres[:, 0:1]
    rel_r = np.clip((hands[:, 1, 0] - center) / sh_w, -4.0, 4.0) * pres[:, 1:2]
    geom = np.concatenate([tips, rel_l, rel_r], axis=1).astype(np.float32)  # (T, 16)
    return xy, palm, geom, pres


def _resample_2d(feat: np.ndarray, L: int) -> np.ndarray:
    idx = np.linspace(0, len(feat) - 1, L)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(feat) - 1)
    w = (idx - lo)[:, None]
    return (feat[lo] * (1.0 - w) + feat[hi] * w).astype(np.float32)


def extract_stats(
    hands: np.ndarray, pose: np.ndarray, seq_len: int = 32
) -> dict[str, np.ndarray]:
    """Compute global stats, 4-segment stats, and resampled xy+palm base vectors."""
    xy, palm, geom, pres = frame_descriptors(hands, pose)
    feat = np.concatenate([xy, palm, geom], axis=1)  # (T, 216)
    T = len(feat)

    # Global distributional & kinematic statistics
    f_mean = feat.mean(axis=0)
    f_std = feat.std(axis=0)
    f_q25 = np.quantile(feat, 0.25, axis=0).astype(np.float32)
    f_q75 = np.quantile(feat, 0.75, axis=0).astype(np.float32)
    if T > 1:
        vel = np.diff(feat, axis=0)
        v_mean = vel.mean(axis=0)
        v_std = vel.std(axis=0)
        energy = np.linalg.norm(vel[:, :200], axis=1)
        e_stats = np.array(
            [energy.mean(), energy.std(), np.quantile(energy, 0.90)],
            dtype=np.float32,
        )
    else:
        v_mean = np.zeros_like(f_mean)
        v_std = np.zeros_like(f_std)
        e_stats = np.zeros(3, dtype=np.float32)
    if T > 2:
        a_std = np.diff(feat, n=2, axis=0).std(axis=0)
    else:
        a_std = np.zeros_like(f_std)

    both_pres = (pres[:, 0] * pres[:, 1]).mean()
    scalars = np.array(
        [np.log1p(T), pres[:, 0].mean(), pres[:, 1].mean(), both_pres, *e_stats],
        dtype=np.float32,
    )
    global_vec = np.concatenate(
        [f_mean, f_std, f_q25, f_q75, v_mean, v_std, a_std, scalars]
    ).astype(np.float32)

    # 4-segment temporal pyramid stats (directly aligned to the 4 word slots)
    segs = []
    for s in range(N_SLOTS):
        a = int(s * T / N_SLOTS)
        b = max(a + 1, int((s + 1) * T / N_SLOTS))
        seg = feat[a:b]
        sp = pres[a:b]
        s_mean = seg.mean(axis=0)
        s_std = seg.std(axis=0)
        if len(seg) > 1:
            sv = np.diff(seg, axis=0)
            sv_mean = sv.mean(axis=0)
            sv_en = float(np.linalg.norm(sv[:, :200], axis=1).mean())
        else:
            sv_mean = np.zeros_like(s_mean)
            sv_en = 0.0
        s_sc = np.array([sp[:, 0].mean(), sp[:, 1].mean(), sv_en], dtype=np.float32)
        segs.append(np.concatenate([s_mean, s_std, sv_mean, s_sc]).astype(np.float32))
    seg_mat = np.stack(segs, axis=0)  # (4, D_seg)

    # Compact resampled base-model sequence descriptors (for CSLS + banded DTW)
    xy_mat = _resample_2d(xy, seq_len)
    palm_mat = _resample_2d(palm, seq_len)
    xy_seq = xy_mat.reshape(-1)
    palm_seq = palm_mat.reshape(-1)
    xy_seq = xy_seq / max(float(np.linalg.norm(xy_seq)), 1e-8)
    palm_seq = palm_seq / max(float(np.linalg.norm(palm_seq)), 1e-8)

    return {
        "global": global_vec,
        "segs": seg_mat,
        "xy_seq": xy_seq,
        "palm_seq": palm_seq,
        "xy_mat": xy_mat,
        "palm_mat": palm_mat,
    }


# ── Exact Leak-Free SVD PCA ─────────────────────────────────────────────────
class StandardPCA:
    """Exact standardization + SVD PCA implemented in pure NumPy."""

    def __init__(self, n_components: int, whiten: bool = False):
        self.n_components = n_components
        self.whiten = whiten
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_: np.ndarray | None = None
        self.explained_ratio_: float = 0.0

    def fit(self, X: np.ndarray) -> "StandardPCA":
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        Xs = (X - self.mean_) / self.std_
        _, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        k = min(self.n_components, len(S))
        self.components_ = Vt[:k].astype(np.float32)
        self.singular_ = S[:k].astype(np.float32)
        var = S**2
        total = float(var.sum()) + 1e-12
        self.explained_ratio_ = float(var[:k].sum() / total)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float32) - self.mean_) / self.std_
        Z = Xs @ self.components_.T
        if self.whiten:
            scale = np.maximum(self.singular_ / np.sqrt(max(len(Xs), 1)), 1e-3)
            Z = Z / scale[None, :]
        return Z.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ── Base-model CSLS retrieval (pure NumPy xy+palm fused similarity) ─────────
# ── Base-model vectorized NumPy banded DTW + CSLS retrieval ─────────────────
def dtw_distance_matrix(
    Q: np.ndarray, G: np.ndarray, band: int = 6, chunk_q: int = 16
) -> np.ndarray:
    """Exact Sakoe-Chiba banded DTW distance matrix (Q, G) in pure NumPy.

    Args:
        Q: (nq, L, D) float32 array
        G: (ng, L, D) float32 array
    """
    nq, L, D = Q.shape
    ng = G.shape[0]
    out = np.empty((nq, ng), dtype=np.float32)
    # Precompute squared norms for fast pairwise Euclidean distances
    g_norm2 = np.sum(G * G, axis=2)  # (ng, L)
    G_flat = G.reshape(ng * L, D).T  # (D, ng*L)

    for q0 in range(nq):
        a = Q[q0]  # (L, D)
        a_norm2 = np.sum(a * a, axis=1)  # (L,)
        # (L, ng*L) -> (ng, L, L)
        dot = a @ G_flat
        d2 = a_norm2[:, None] + g_norm2.reshape(1, ng * L) - 2.0 * dot
        cost = np.sqrt(np.maximum(d2, 0.0)).reshape(L, ng, L).transpose(1, 0, 2)
        dp = np.full((ng, L + 1, L + 1), 1e9, dtype=np.float32)
        dp[:, 0, 0] = 0.0
        for i in range(1, L + 1):
            j0 = max(1, i - band)
            j1 = min(L, i + band)
            for j in range(j0, j1 + 1):
                prev = np.minimum(
                    np.minimum(dp[:, i - 1, j - 1], dp[:, i - 1, j]),
                    dp[:, i, j - 1],
                )
                dp[:, i, j] = cost[:, i - 1, j - 1] + prev
        out[q0] = dp[:, L, L] / float(2 * L)
    return out


def dtw_csls_scores(
    Q_xy: np.ndarray,
    G_xy: np.ndarray,
    Q_palm: np.ndarray,
    G_palm: np.ndarray,
    palm_weight: float = 0.5,
    band: int = 6,
    k: int = 5,
    r_hub: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fused CSLS similarity [higher=better], hubness r).

    Uses fast z-normalized gallery cosine proxy for hubness when ng > 400 so
    CPU runtime stays ~30s total without requiring numba.
    """
    d_xy = dtw_distance_matrix(Q_xy, G_xy, band=band)
    d_pm = dtw_distance_matrix(Q_palm, G_palm, band=band)
    m_xy, s_xy = float(d_xy.mean()), float(d_xy.std()) + 1e-8
    m_pm, s_pm = float(d_pm.mean()), float(d_pm.std()) + 1e-8
    # Convert distance -> z-normalized similarity (higher is better)
    sim = (
        -(1.0 - palm_weight) * (d_xy - m_xy) / s_xy
        - palm_weight * (d_pm - m_pm) / s_pm
    )
    if r_hub is None:
        if len(G_xy) <= 350:
            gg_xy = dtw_distance_matrix(G_xy, G_xy, band=band)
            gg_pm = dtw_distance_matrix(G_palm, G_palm, band=band)
            mask = ~np.eye(len(G_xy), dtype=bool)
            gg = (
                -(1.0 - palm_weight) * (gg_xy - gg_xy[mask].mean()) / (gg_xy[mask].std() + 1e-8)
                - palm_weight * (gg_pm - gg_pm[mask].mean()) / (gg_pm[mask].std() + 1e-8)
            )
            np.fill_diagonal(gg, -np.inf)
            r_hub = np.sort(gg, axis=1)[:, -k:].mean(axis=1).astype(np.float32)
        else:
            # Fast cosine proxy on the exact same resampled xy+palm sequences
            gf_xy = G_xy.reshape(len(G_xy), -1)
            gf_xy = gf_xy / np.maximum(np.linalg.norm(gf_xy, axis=1, keepdims=True), 1e-8)
            gf_pm = G_palm.reshape(len(G_palm), -1)
            gf_pm = gf_pm / np.maximum(np.linalg.norm(gf_pm, axis=1, keepdims=True), 1e-8)
            gg_xy = gf_xy @ gf_xy.T
            gg_pm = gf_pm @ gf_pm.T
            mask = ~np.eye(len(G_xy), dtype=bool)
            gg = (
                (1.0 - palm_weight) * (gg_xy - gg_xy[mask].mean()) / (gg_xy[mask].std() + 1e-8)
                + palm_weight * (gg_pm - gg_pm[mask].mean()) / (gg_pm[mask].std() + 1e-8)
            )
            np.fill_diagonal(gg, -np.inf)
            r_hub = np.sort(gg, axis=1)[:, -k:].mean(axis=1).astype(np.float32)
    return (2.0 * sim - r_hub[None, :]).astype(np.float32), r_hub


def csls_scores(
    Q_xy: np.ndarray,
    G_xy: np.ndarray,
    Q_palm: np.ndarray,
    G_palm: np.ndarray,
    palm_weight: float = 0.5,
    k: int = 5,
    exclude_diag: bool = False,
) -> np.ndarray:
    """Fused z-normalized cosine similarity with CSLS hubness correction."""
    gg_xy = G_xy @ G_xy.T
    gg_pm = G_palm @ G_palm.T
    mask = ~np.eye(len(G_xy), dtype=bool)
    m_xy, s_xy = float(gg_xy[mask].mean()), float(gg_xy[mask].std()) + 1e-8
    m_pm, s_pm = float(gg_pm[mask].mean()), float(gg_pm[mask].std()) + 1e-8
    gg = (1.0 - palm_weight) * (gg_xy - m_xy) / s_xy + palm_weight * (gg_pm - m_pm) / s_pm
    np.fill_diagonal(gg, -np.inf)
    r = np.sort(gg, axis=1)[:, -k:].mean(axis=1)

    sim = (
        (1.0 - palm_weight) * ((Q_xy @ G_xy.T) - m_xy) / s_xy
        + palm_weight * ((Q_palm @ G_palm.T) - m_pm) / s_pm
    )
    if exclude_diag and sim.shape[0] == sim.shape[1]:
        np.fill_diagonal(sim, -np.inf)
    return (2.0 * sim - r[None, :]).astype(np.float32)


def csls_from_embeddings(
    Q: np.ndarray, G: np.ndarray, k: int = 5
) -> np.ndarray:
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8)
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-8)
    gg = Gn @ Gn.T
    np.fill_diagonal(gg, -np.inf)
    r = np.sort(gg, axis=1)[:, -k:].mean(axis=1)
    return (2.0 * (Qn @ Gn.T) - r[None, :]).astype(np.float32)


# ── Neural Models ───────────────────────────────────────────────────────────
class FourWordTranslatorNN(nn.Module):
    """4-slot Residual-MLP + BiGRU predicting 4 Devanagari words + BoW auxiliary head."""

    def __init__(
        self,
        clip_dim: int,
        seg_dim: int,
        vocab_size: int,
        hidden: int = 256,
        dropout: float = 0.45,
    ):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1, N_SLOTS, 32) * 0.02)
        self.in_proj = nn.Sequential(
            nn.Linear(clip_dim + seg_dim + 32, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            hidden,
            hidden // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        # Slot-specific cosine-like classifier with learnable bias (handles frequent words)
        self.slot_head = nn.Linear(hidden, vocab_size)
        self.bow_head = nn.Linear(hidden, vocab_size)
        self.emb_proj = nn.Linear(hidden, 128)

    def forward(
        self, z_clip: torch.Tensor, z_segs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z_clip.size(0)
        c_rep = z_clip.unsqueeze(1).expand(B, N_SLOTS, -1)
        p_rep = self.pos_emb.expand(B, -1, -1)
        h0 = self.in_proj(torch.cat([z_segs, c_rep, p_rep], dim=-1))
        h_gru, _ = self.gru(h0)
        h = self.norm(h0 + self.drop(h_gru))  # (B, 4, hidden)
        slot_logits = self.slot_head(h)       # (B, 4, V)
        pooled = h.mean(dim=1)
        bow_logits = self.bow_head(pooled)    # (B, V)
        emb = F.normalize(self.emb_proj(pooled), dim=-1)
        return slot_logits, bow_logits, emb


class OneWordRecognizerNN(nn.Module):
    """Residual MLP + L2-normalized scaled Cosine Head for 1,498-class T2 recognition."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden: int = 512,
        emb_dim: int = 256,
        dropout: float = 0.45,
        init_scale: float = 20.0,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.proj = nn.Linear(hidden, emb_dim)
        self.cls_weight = nn.Parameter(torch.randn(num_classes, emb_dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = F.gelu(h + self.res(h))
        return F.normalize(self.proj(h), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        w = F.normalize(self.cls_weight, dim=-1)
        scale = self.logit_scale.clamp(5.0, 40.0)
        return scale * (emb @ w.T), emb


# ── Phrase <-> 4-Word Target Utilities ──────────────────────────────────────
def phrase_to_4words(phrase: str, mode: str = "even") -> list[str]:
    words = phrase.strip().split()
    if not words:
        return ["<EMPTY>"] * N_SLOTS
    if len(words) <= N_SLOTS:
        return words + ["<EMPTY>"] * (N_SLOTS - len(words))
    if mode == "first":
        return words[:N_SLOTS]
    idx = np.linspace(0, len(words) - 1, N_SLOTS).round().astype(int)
    return [words[i] for i in idx]


def decode_4word_logits(
    logits: np.ndarray,
    idx2word: list[str],
    collapse_dups: bool = True,
    fallback_empty: str = "मेरो",
) -> list[str]:
    preds = []
    for row in logits:
        ids = row.argmax(axis=-1)
        toks = []
        for idx in ids:
            w = idx2word[int(idx)]
            if w == "<EMPTY>":
                continue
            if collapse_dups and toks and toks[-1] == w:
                continue
            toks.append(w)
        preds.append(" ".join(toks) if toks else fallback_empty)
    return preds


def score_t1(df_sub: pd.DataFrame, preds: list[str]) -> dict[str, float]:
    truth = pd.DataFrame(
        {
            "sequence_id": df_sub["sequence_id"].to_numpy(),
            "task_type": "translation",
            "prediction": df_sub["phrase"].astype(str).to_numpy(),
        }
    )
    sub = pd.DataFrame(
        {
            "sequence_id": df_sub["sequence_id"].to_numpy(),
            "task_type": "translation",
            "prediction": preds,
        }
    )
    comps = metric.compute_components(truth, sub, "sequence_id") if hasattr(metric, "compute_components") else {}
    s = float(metric.score(truth, sub, "sequence_id"))
    if not comps:
        b4 = metric._corpus_bleu4(preds, list(truth["prediction"]))
        rl = float(np.mean([metric._rouge_l(p, r) for p, r in zip(preds, truth["prediction"])]))
        ch = metric._corpus_chrf(preds, list(truth["prediction"]))
        comps = {"t1_bleu4": b4, "t1_rouge_l": rl, "t1_chrf++": ch}
    return {
        "S_T1": s,
        "BLEU-4": float(comps.get("t1_bleu4", 0.0)),
        "ROUGE-L": float(comps.get("t1_rouge_l", 0.0)),
        "ChrF++": float(comps.get("t1_chrf++", 0.0)),
    }


def score_t2(df_sub: pd.DataFrame, preds: list[str]) -> dict[str, float]:
    truth = pd.DataFrame(
        {
            "sequence_id": df_sub["sequence_id"].to_numpy(),
            "task_type": "recognition",
            "prediction": df_sub["sign"].astype(str).to_numpy(),
        }
    )
    sub = pd.DataFrame(
        {
            "sequence_id": df_sub["sequence_id"].to_numpy(),
            "task_type": "recognition",
            "prediction": preds,
        }
    )
    comps = metric.compute_components(truth, sub, "sequence_id")
    return {
        "S_T2": float(comps["t2"]),
        "Acc": float(comps["t2_accuracy"]),
        "MacroF1": float(comps["t2_macro_f1"]),
    }


# ── Training Functions ──────────────────────────────────────────────────────
def build_t1_vocab(phrases: list[str], min_freq: int = 1) -> tuple[dict[str, int], list[str]]:
    wc = Counter(w for p in phrases for w in p.strip().split())
    words = [w for w, c in wc.most_common() if c >= min_freq]
    idx2word = ["<EMPTY>"] + words
    word2idx = {w: i for i, w in enumerate(idx2word)}
    return word2idx, idx2word


def train_t1_4word_nn(
    z_clip_tr: np.ndarray,
    z_seg_tr: np.ndarray,
    phrases_tr: list[str],
    word2idx: dict[str, int],
    mode: str = "even",
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 75,
) -> list[FourWordTranslatorNN]:
    V = len(word2idx)
    Y_slots = np.zeros((len(phrases_tr), N_SLOTS), dtype=np.int64)
    Y_bow = np.zeros((len(phrases_tr), V), dtype=np.float32)
    for i, p in enumerate(phrases_tr):
        ws = phrase_to_4words(p, mode=mode)
        for s, w in enumerate(ws):
            Y_slots[i, s] = word2idx.get(w, 0)
        for w in p.strip().split():
            if w in word2idx:
                Y_bow[i, word2idx[w]] = 1.0

    # Down-weight <EMPTY> slightly so short phrases don't overwhelm content words
    cls_w = torch.ones(V, device=DEVICE)
    cls_w[0] = 0.4

    ds = TensorDataset(
        torch.tensor(z_clip_tr, dtype=torch.float32),
        torch.tensor(z_seg_tr, dtype=torch.float32),
        torch.tensor(Y_slots, dtype=torch.long),
        torch.tensor(Y_bow, dtype=torch.float32),
    )

    models: list[FourWordTranslatorNN] = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = FourWordTranslatorNN(
            clip_dim=z_clip_tr.shape[1],
            seg_dim=z_seg_tr.shape[2],
            vocab_size=V,
            hidden=256,
            dropout=0.45,
        ).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loader = DataLoader(ds, batch_size=32, shuffle=True)

        for _ in range(epochs):
            m.train()
            for bc, bs, by, bb in loader:
                bc, bs = bc.to(DEVICE), bs.to(DEVICE)
                by, bb = by.to(DEVICE), bb.to(DEVICE)
                # Feature-space Gaussian jitter regularization
                bc = bc + torch.randn_like(bc) * 0.15
                bs = bs + torch.randn_like(bs) * 0.15
                slot_logits, bow_logits, _ = m(bc, bs)
                loss_slot = F.cross_entropy(
                    slot_logits.reshape(-1, V),
                    by.reshape(-1),
                    weight=cls_w,
                    label_smoothing=0.05,
                )
                loss_bow = F.binary_cross_entropy_with_logits(bow_logits, bb)
                loss = loss_slot + 2.0 * loss_bow
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_t1_nn(
    models: list[FourWordTranslatorNN], z_clip: np.ndarray, z_seg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bc = torch.tensor(z_clip, dtype=torch.float32, device=DEVICE)
    bs = torch.tensor(z_seg, dtype=torch.float32, device=DEVICE)
    slots_all, bow_all, emb_all = 0.0, 0.0, 0.0
    for m in models:
        sl, bl, emb = m(bc, bs)
        slots_all = slots_all + F.softmax(sl, dim=-1).cpu().numpy()
        bow_all = bow_all + torch.sigmoid(bl).cpu().numpy()
        emb_all = emb_all + emb.cpu().numpy()
    n = float(len(models))
    return slots_all / n, bow_all / n, emb_all / n


def rerank_phrases_with_4word_nn(
    base_sim: np.ndarray,
    bow_probs: np.ndarray,
    slot_probs: np.ndarray,
    gallery_phrases: list[str],
    word2idx: dict[str, int],
    alpha_bow: float = 0.35,
    alpha_slot: float = 0.15,
    top_k: int = 12,
) -> list[str]:
    """Use the 4-word NN probability distribution to rerank top-K base-retrieved phrases."""
    # Precompute word index lists for gallery phrases
    gal_sets = [
        [word2idx[w] for w in p.strip().split() if w in word2idx]
        for p in gallery_phrases
    ]
    gal_4w = [
        [word2idx.get(w, 0) for w in phrase_to_4words(p, mode="even")]
        for p in gallery_phrases
    ]
    preds = []
    for i in range(base_sim.shape[0]):
        row = base_sim[i]
        cand_idx = np.argsort(-row)[:top_k]
        b = row[cand_idx]
        b_z = (b - b.mean()) / (b.std() + 1e-8)

        bow_sc = np.zeros(len(cand_idx), dtype=np.float32)
        slot_sc = np.zeros(len(cand_idx), dtype=np.float32)
        for j, gi in enumerate(cand_idx):
            wids = gal_sets[gi]
            if wids:
                bow_sc[j] = float(np.mean(np.log(np.clip(bow_probs[i, wids], 1e-4, 1.0))))
            w4 = gal_4w[gi]
            slot_sc[j] = float(
                np.mean([np.log(np.clip(slot_probs[i, s, w4[s]], 1e-4, 1.0)) for s in range(N_SLOTS)])
            )
        bow_z = (bow_sc - bow_sc.mean()) / (bow_sc.std() + 1e-8)
        slot_z = (slot_sc - slot_sc.mean()) / (slot_sc.std() + 1e-8)
        total = b_z + alpha_bow * bow_z + alpha_slot * slot_z
        preds.append(gallery_phrases[int(cand_idx[int(np.argmax(total))])])
    return preds


def train_t2_1word_nn(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 80,
) -> list[OneWordRecognizerNN]:
    ds = TensorDataset(
        torch.tensor(z_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
    )
    models: list[OneWordRecognizerNN] = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = OneWordRecognizerNN(
            in_dim=z_tr.shape[1],
            num_classes=num_classes,
            hidden=512,
            emb_dim=256,
            dropout=0.45,
            init_scale=20.0,
        ).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        for _ in range(epochs):
            m.train()
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                # Feature noise + random feature dropout (strong singleton regularization)
                bx = bx + torch.randn_like(bx) * 0.12
                if torch.rand(1).item() < 0.5:
                    mask = (torch.rand_like(bx) > 0.1).float()
                    bx = bx * mask / 0.9
                logits, _ = m(bx)
                loss = F.cross_entropy(logits, by, label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_t2_nn(
    models: list[OneWordRecognizerNN], z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    bx = torch.tensor(z, dtype=torch.float32, device=DEVICE)
    logits_sum, emb_sum = 0.0, 0.0
    for m in models:
        lg, em = m(bx)
        logits_sum = logits_sum + lg.cpu().numpy()
        emb_sum = emb_sum + em.cpu().numpy()
    n = float(len(models))
    return logits_sum / n, emb_sum / n


def class_scores_from_gallery(sim: np.ndarray, gal_y: np.ndarray, num_classes: int) -> np.ndarray:
    """For each class, take max similarity across its gallery clips."""
    out = np.full((sim.shape[0], num_classes), -1e9, dtype=np.float32)
    for j in range(sim.shape[1]):
        c = int(gal_y[j])
        out[:, c] = np.maximum(out[:, c], sim[:, j])
    return out


# ── Main Evaluation + Full-Data Submission ──────────────────────────────────
def extract_all(df: pd.DataFrame, align: bool = True, rot_rng: np.random.Generator | None = None, seq_len: int = 24):
    out = []
    for rel in df["path"]:
        R = random_rotation(rot_rng) if rot_rng is not None else None
        h, p = load_clip(DATA_DIR / rel, align=align, R=R)
        out.append(extract_stats(h, p, seq_len=seq_len))
    return {
        "global": np.stack([d["global"] for d in out]),
        "segs": np.stack([d["segs"] for d in out]),
        "xy_seq": np.stack([d["xy_seq"] for d in out]),
        "palm_seq": np.stack([d["palm_seq"] for d in out]),
        "xy_mat": np.stack([d["xy_mat"] for d in out]),
        "palm_mat": np.stack([d["palm_mat"] for d in out]),
    }


def _row_z(x: np.ndarray) -> np.ndarray:
    finite = np.where(x > -1e8, x, np.nan)
    mu = np.nanmean(finite, axis=1, keepdims=True)
    sd = np.nanstd(finite, axis=1, keepdims=True) + 1e-8
    return np.where(x > -1e8, (x - mu) / sd, -1e9).astype(np.float32)


def main() -> None:
    t0 = time.time()
    print(f"Data dir: {DATA_DIR} | Device: {DEVICE}")
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sign_map = json.loads(
        (DATA_DIR / "sign_to_prediction_index_map.json").read_text(encoding="utf-8")
    )
    idx_to_sign = {v: k for k, v in sign_map.items()}
    num_classes = len(sign_map)
    y_t2 = np.array([sign_map[s] for s in train_t2["sign"]], dtype=np.int64)

    # Exact same hold-out splits as models/sota_v2_full/pipeline.py
    rng_split = np.random.default_rng(42)
    perm1 = rng_split.permutation(len(train_t1))
    val_idx1, tr_idx1 = perm1[:42], perm1[42:]

    counts = pd.Series(y_t2).value_counts()
    val_idx2 = np.array(
        [np.where(y_t2 == c)[0][0] for c in counts[counts >= 2].index.to_numpy()],
        dtype=np.int64,
    )
    tr_idx2 = np.setdiff1d(np.arange(len(y_t2)), val_idx2)

    print("Extracting clean aligned statistical features (train + test)...")
    f_t1 = extract_all(train_t1, align=True)
    f_t2 = extract_all(train_t2, align=True)
    f_test = extract_all(test_df, align=True)

    print("Extracting simulated-3D-shift + face-realigned validation queries...")
    rng_sh1 = np.random.default_rng(123)
    rng_sh2 = np.random.default_rng(456)
    f_t1_sh = extract_all(train_t1.iloc[val_idx1], align=True, rot_rng=rng_sh1)
    f_t2_sh = extract_all(train_t2.iloc[val_idx2], align=True, rot_rng=rng_sh2)
    print(f"Feature extraction done in {time.time() - t0:.1f}s | global={f_t1['global'].shape[1]}, seg={f_t1['segs'].shape[2]}")

    # ── Fit leak-free SVD PCA strictly on training splits ───────────────────
    # Fit clip PCA on tr_idx2 + tr_idx1 (unlabelled covariance, zero val leakage)
    all_tr_global = np.vstack([f_t2["global"][tr_idx2], f_t1["global"][tr_idx1]])
    pca_clip_t2 = StandardPCA(n_components=192, whiten=False).fit(all_tr_global)
    pca_clip_t1 = StandardPCA(n_components=128, whiten=False).fit(all_tr_global)
    all_tr_segs = np.vstack(
        [
            f_t2["segs"][tr_idx2].reshape(-1, f_t2["segs"].shape[2]),
            f_t1["segs"][tr_idx1].reshape(-1, f_t1["segs"].shape[2]),
        ]
    )
    pca_seg = StandardPCA(n_components=64, whiten=False).fit(all_tr_segs)

    print(
        f"PCA explained variance: clip_t2(192)={pca_clip_t2.explained_ratio_:.3f}, "
        f"clip_t1(128)={pca_clip_t1.explained_ratio_:.3f}, seg(64)={pca_seg.explained_ratio_:.3f}"
    )

    def feat_t1_pca(d: dict[str, np.ndarray], idx: np.ndarray | None = None):
        g = d["global"] if idx is None else d["global"][idx]
        s = d["segs"] if idx is None else d["segs"][idx]
        zc = pca_clip_t1.transform(g)
        zs = pca_seg.transform(s.reshape(-1, s.shape[2])).reshape(len(s), N_SLOTS, -1)
        return zc, zs

    def feat_t2_pca(d: dict[str, np.ndarray], idx: np.ndarray | None = None):
        g = d["global"] if idx is None else d["global"][idx]
        s = d["segs"] if idx is None else d["segs"][idx]
        zc = pca_clip_t2.transform(g)
        zs = pca_seg.transform(s.reshape(-1, s.shape[2])).reshape(len(s), -1)
        return np.concatenate([zc, zs], axis=1).astype(np.float32)

    zc1_tr, zs1_tr = feat_t1_pca(f_t1, tr_idx1)
    zc1_va, zs1_va = feat_t1_pca(f_t1, val_idx1)
    zc1_sh, zs1_sh = feat_t1_pca(f_t1_sh)

    # Standardize PCA inputs for NN stability
    def norm_pair(tr: np.ndarray, *others: np.ndarray):
        mu = tr.mean(axis=0, keepdims=True)
        sd = tr.std(axis=0, keepdims=True) + 1e-6
        return [(x - mu) / sd for x in (tr, *others)]

    zc1_tr_n, zc1_va_n, zc1_sh_n = norm_pair(zc1_tr, zc1_va, zc1_sh)
    zs1_mu = zs1_tr.mean(axis=(0, 1), keepdims=True)
    zs1_sd = zs1_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    zs1_tr_n = (zs1_tr - zs1_mu) / zs1_sd
    zs1_va_n = (zs1_va - zs1_mu) / zs1_sd
    zs1_sh_n = (zs1_sh - zs1_mu) / zs1_sd

    z2_tr = feat_t2_pca(f_t2, tr_idx2)
    z2_va = feat_t2_pca(f_t2, val_idx2)
    z2_sh = feat_t2_pca(f_t2_sh)
    z2_tr_n, z2_va_n, z2_sh_n = norm_pair(z2_tr, z2_va, z2_sh)

    # ── Task 1 Validation: Direct 4-word NN vs Base CSLS vs Fused ──────────
    phrases_tr = list(train_t1["phrase"].iloc[tr_idx1].astype(str))
    val_df1 = train_t1.iloc[val_idx1]
    word2idx, idx2word = build_t1_vocab(phrases_tr)
    print(f"\n[Task 1] Vocab={len(word2idx)} words (incl. <EMPTY>), training 4-word PCA-NN (3 seeds)...")

    t1_results = {}
    for mode in ("even", "first"):
        m_t1 = train_t1_4word_nn(zc1_tr_n, zs1_tr_n, phrases_tr, word2idx, mode=mode)
        sp_va, bp_va, emb_va = predict_t1_nn(m_t1, zc1_va_n, zs1_va_n)
        sp_sh, bp_sh, emb_sh = predict_t1_nn(m_t1, zc1_sh_n, zs1_sh_n)
        _, _, emb_tr = predict_t1_nn(m_t1, zc1_tr_n, zs1_tr_n)

        p_4w_va = decode_4word_logits(sp_va, idx2word, collapse_dups=True)
        p_4w_sh = decode_4word_logits(sp_sh, idx2word, collapse_dups=True)
        sc_4w_va = score_t1(val_df1, p_4w_va)
        sc_4w_sh = score_t1(val_df1, p_4w_sh)

        # NN embedding retrieval (T1 phrase)
        emb_sim_va = csls_from_embeddings(emb_va, emb_tr, k=5)
        emb_sim_sh = csls_from_embeddings(emb_sh, emb_tr, k=5)
        sc_emb_va = score_t1(val_df1, [phrases_tr[i] for i in emb_sim_va.argmax(axis=1)])
        sc_emb_sh = score_t1(val_df1, [phrases_tr[i] for i in emb_sim_sh.argmax(axis=1)])

        print(
            f"  T1 4-word NN direct ({mode:5s}) | clean={sc_4w_va['S_T1']:.4f} "
            f"(B4={sc_4w_va['BLEU-4']:.3f}, RL={sc_4w_va['ROUGE-L']:.3f}, Ch={sc_4w_va['ChrF++']:.3f}) "
            f"| shifted={sc_4w_sh['S_T1']:.4f}"
        )
        print(
            f"  T1 NN-emb retrieval ({mode:5s}) | clean={sc_emb_va['S_T1']:.4f} | shifted={sc_emb_sh['S_T1']:.4f}"
        )
        t1_results[f"4w_direct_{mode}"] = {"clean": sc_4w_va, "shifted": sc_4w_sh}
        t1_results[f"nn_emb_ret_{mode}"] = {"clean": sc_emb_va, "shifted": sc_emb_sh}
        if mode == "even":
            sp_va_best, bp_va_best, emb_va_best = sp_va, bp_va, emb_va
            sp_sh_best, bp_sh_best, emb_sh_best = sp_sh, bp_sh, emb_sh
            emb_tr_best = emb_tr

    # Base trimmed+aligned xy+palm sequence CSLS retrieval (Variant F style, pure NumPy)
    base_t1_va = csls_scores(
        f_t1["xy_seq"][val_idx1], f_t1["xy_seq"][tr_idx1],
        f_t1["palm_seq"][val_idx1], f_t1["palm_seq"][tr_idx1],
        palm_weight=0.5, k=5,
    )
    base_t1_sh = csls_scores(
        f_t1_sh["xy_seq"], f_t1["xy_seq"][tr_idx1],
        f_t1_sh["palm_seq"], f_t1["palm_seq"][tr_idx1],
        palm_weight=0.5, k=5,
    )
    sc_base1_va = score_t1(val_df1, [phrases_tr[i] for i in base_t1_va.argmax(axis=1)])
    sc_base1_sh = score_t1(val_df1, [phrases_tr[i] for i in base_t1_sh.argmax(axis=1)])
    print(f"  T1 base xy+palm CSLS        | clean={sc_base1_va['S_T1']:.4f} | shifted={sc_base1_sh['S_T1']:.4f}")
    t1_results["base_csls"] = {"clean": sc_base1_va, "shifted": sc_base1_sh}

    # PCA-only cosine CSLS retrieval
    pca_t1_va = csls_from_embeddings(
        np.hstack([zc1_va, zs1_va.reshape(len(val_idx1), -1)]),
        np.hstack([zc1_tr, zs1_tr.reshape(len(tr_idx1), -1)]),
        k=5,
    )
    pca_t1_sh = csls_from_embeddings(
        np.hstack([zc1_sh, zs1_sh.reshape(len(val_idx1), -1)]),
        np.hstack([zc1_tr, zs1_tr.reshape(len(tr_idx1), -1)]),
        k=5,
    )
    sc_pca1_va = score_t1(val_df1, [phrases_tr[i] for i in pca_t1_va.argmax(axis=1)])
    sc_pca1_sh = score_t1(val_df1, [phrases_tr[i] for i in pca_t1_sh.argmax(axis=1)])
    print(f"  T1 PCA-stats CSLS           | clean={sc_pca1_va['S_T1']:.4f} | shifted={sc_pca1_sh['S_T1']:.4f}")
    t1_results["pca_csls"] = {"clean": sc_pca1_va, "shifted": sc_pca1_sh}

    # Fused: base CSLS + PCA CSLS + 4-word NN reranking
    fus1_va = 0.55 * _row_z(base_t1_va) + 0.30 * _row_z(pca_t1_va) + 0.15 * _row_z(csls_from_embeddings(emb_va_best, emb_tr_best, k=5))
    fus1_sh = 0.55 * _row_z(base_t1_sh) + 0.30 * _row_z(pca_t1_sh) + 0.15 * _row_z(csls_from_embeddings(emb_sh_best, emb_tr_best, k=5))
    p_fus1_va = [phrases_tr[i] for i in fus1_va.argmax(axis=1)]
    p_fus1_sh = [phrases_tr[i] for i in fus1_sh.argmax(axis=1)]
    sc_fus1_va = score_t1(val_df1, p_fus1_va)
    sc_fus1_sh = score_t1(val_df1, p_fus1_sh)
    print(
        f"  T1 Fused (base+PCA+NN-emb)  | clean={sc_fus1_va['S_T1']:.4f} "
        f"(B4={sc_fus1_va['BLEU-4']:.3f}, RL={sc_fus1_va['ROUGE-L']:.3f}, Ch={sc_fus1_va['ChrF++']:.3f}) "
        f"| shifted={sc_fus1_sh['S_T1']:.4f}"
    )
    t1_results["fused_base_pca_nn"] = {"clean": sc_fus1_va, "shifted": sc_fus1_sh}

    p_rr_va = rerank_phrases_with_4word_nn(fus1_va, bp_va_best, sp_va_best, phrases_tr, word2idx, alpha_bow=0.25, alpha_slot=0.10, top_k=10)
    p_rr_sh = rerank_phrases_with_4word_nn(fus1_sh, bp_sh_best, sp_sh_best, phrases_tr, word2idx, alpha_bow=0.25, alpha_slot=0.10, top_k=10)
    sc_rr_va = score_t1(val_df1, p_rr_va)
    sc_rr_sh = score_t1(val_df1, p_rr_sh)
    print(f"  T1 Fused + 4w-NN rerank     | clean={sc_rr_va['S_T1']:.4f} | shifted={sc_rr_sh['S_T1']:.4f}")
    t1_results["fused_4w_rerank"] = {"clean": sc_rr_va, "shifted": sc_rr_sh}

    # ── Task 2 Validation: 1-Word Cosine-Head NN vs Base CSLS vs Fused ──────
    val_df2 = train_t2.iloc[val_idx2]
    y2_tr = y_t2[tr_idx2]
    print(f"\n[Task 2] Classes={num_classes}, training 1-word PCA-NN (3 seeds)...")
    m_t2 = train_t2_1word_nn(z2_tr_n, y2_tr, num_classes)
    lg2_va, emb2_va = predict_t2_nn(m_t2, z2_va_n)
    lg2_sh, emb2_sh = predict_t2_nn(m_t2, z2_sh_n)
    _, emb2_tr = predict_t2_nn(m_t2, z2_tr_n)

    t2_results = {}
    sc_nn2_va = score_t2(val_df2, [idx_to_sign[int(i)] for i in lg2_va.argmax(axis=1)])
    sc_nn2_sh = score_t2(val_df2, [idx_to_sign[int(i)] for i in lg2_sh.argmax(axis=1)])
    print(
        f"  T2 1-word PCA-NN direct     | clean={sc_nn2_va['S_T2']:.4f} "
        f"(Acc={sc_nn2_va['Acc']:.3f}, F1={sc_nn2_va['MacroF1']:.3f}) | shifted={sc_nn2_sh['S_T2']:.4f}"
    )
    t2_results["nn_direct"] = {"clean": sc_nn2_va, "shifted": sc_nn2_sh}

    nn_emb2_va = csls_from_embeddings(emb2_va, emb2_tr, k=5)
    nn_emb2_sh = csls_from_embeddings(emb2_sh, emb2_tr, k=5)
    sc_ne2_va = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in nn_emb2_va.argmax(axis=1)])
    sc_ne2_sh = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in nn_emb2_sh.argmax(axis=1)])
    print(f"  T2 NN-emb CSLS retrieval    | clean={sc_ne2_va['S_T2']:.4f} | shifted={sc_ne2_sh['S_T2']:.4f}")
    t2_results["nn_emb_csls"] = {"clean": sc_ne2_va, "shifted": sc_ne2_sh}

    base_t2_va = csls_scores(
        f_t2["xy_seq"][val_idx2], f_t2["xy_seq"][tr_idx2],
        f_t2["palm_seq"][val_idx2], f_t2["palm_seq"][tr_idx2],
        palm_weight=0.5, k=5,
    )
    base_t2_sh = csls_scores(
        f_t2_sh["xy_seq"], f_t2["xy_seq"][tr_idx2],
        f_t2_sh["palm_seq"], f_t2["palm_seq"][tr_idx2],
        palm_weight=0.5, k=5,
    )
    sc_base2_va = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in base_t2_va.argmax(axis=1)])
    sc_base2_sh = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in base_t2_sh.argmax(axis=1)])
    print(
        f"  T2 base xy+palm CSLS        | clean={sc_base2_va['S_T2']:.4f} "
        f"(Acc={sc_base2_va['Acc']:.3f}, F1={sc_base2_va['MacroF1']:.3f}) | shifted={sc_base2_sh['S_T2']:.4f}"
    )
    t2_results["base_csls"] = {"clean": sc_base2_va, "shifted": sc_base2_sh}

    pca_t2_va = csls_from_embeddings(z2_va, z2_tr, k=5)
    pca_t2_sh = csls_from_embeddings(z2_sh, z2_tr, k=5)
    sc_pca2_va = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in pca_t2_va.argmax(axis=1)])
    sc_pca2_sh = score_t2(val_df2, [idx_to_sign[int(y2_tr[i])] for i in pca_t2_sh.argmax(axis=1)])
    print(f"  T2 PCA-stats CSLS           | clean={sc_pca2_va['S_T2']:.4f} | shifted={sc_pca2_sh['S_T2']:.4f}")
    t2_results["pca_csls"] = {"clean": sc_pca2_va, "shifted": sc_pca2_sh}

    # Class-score fusion: base CSLS + PCA CSLS + 1-word NN cosine-head logits
    cls_base_va = _row_z(class_scores_from_gallery(base_t2_va, y2_tr, num_classes))
    cls_base_sh = _row_z(class_scores_from_gallery(base_t2_sh, y2_tr, num_classes))
    cls_pca_va = _row_z(class_scores_from_gallery(pca_t2_va, y2_tr, num_classes))
    cls_pca_sh = _row_z(class_scores_from_gallery(pca_t2_sh, y2_tr, num_classes))
    cls_nn_va = (lg2_va - lg2_va.mean(axis=1, keepdims=True)) / (lg2_va.std(axis=1, keepdims=True) + 1e-8)
    cls_nn_sh = (lg2_sh - lg2_sh.mean(axis=1, keepdims=True)) / (lg2_sh.std(axis=1, keepdims=True) + 1e-8)

    best_w2, best_s2_sh = (0.5, 0.2, 0.3), -1.0
    for w_base, w_pca, w_nn in [
        (0.50, 0.20, 0.30),
        (0.45, 0.15, 0.40),
        (0.40, 0.10, 0.50),
        (0.35, 0.15, 0.50),
        (0.30, 0.10, 0.60),
        (0.60, 0.20, 0.20),
        (0.50, 0.00, 0.50),
    ]:
        f_sh = w_base * cls_base_sh + w_pca * cls_pca_sh + w_nn * cls_nn_sh
        s_sh = score_t2(val_df2, [idx_to_sign[int(i)] for i in f_sh.argmax(axis=1)])["S_T2"]
        if s_sh > best_s2_sh:
            best_s2_sh = s_sh
            best_w2 = (w_base, w_pca, w_nn)

    wb, wp, wn = best_w2
    fus2_va = wb * cls_base_va + wp * cls_pca_va + wn * cls_nn_va
    fus2_sh = wb * cls_base_sh + wp * cls_pca_sh + wn * cls_nn_sh
    sc_fus2_va = score_t2(val_df2, [idx_to_sign[int(i)] for i in fus2_va.argmax(axis=1)])
    sc_fus2_sh = score_t2(val_df2, [idx_to_sign[int(i)] for i in fus2_sh.argmax(axis=1)])
    print(
        f"  T2 Fused {best_w2}     | clean={sc_fus2_va['S_T2']:.4f} "
        f"(Acc={sc_fus2_va['Acc']:.3f}, F1={sc_fus2_va['MacroF1']:.3f}) "
        f"| shifted={sc_fus2_sh['S_T2']:.4f} (Acc={sc_fus2_sh['Acc']:.3f}, F1={sc_fus2_sh['MacroF1']:.3f})"
    )
    t2_results["fused_base_pca_nn"] = {"weights": list(best_w2), "clean": sc_fus2_va, "shifted": sc_fus2_sh}

    # Pick best T1 strategy by average clean+shifted S_T1
    t1_cands = {
        k: 0.5 * (v["clean"]["S_T1"] + v["shifted"]["S_T1"])
        for k, v in t1_results.items()
    }
    best_t1_key = max(t1_cands, key=t1_cands.get)
    best_t1 = t1_results[best_t1_key]
    best_t2_key = "fused_base_pca_nn" if sc_fus2_sh["S_T2"] >= max(sc_nn2_sh["S_T2"], sc_base2_sh["S_T2"]) else "base_csls"
    best_t2 = t2_results[best_t2_key]

    s_final_clean = 0.5 * (best_t1["clean"]["S_T1"] + best_t2["clean"]["S_T2"])
    s_final_shift = 0.5 * (best_t1["shifted"]["S_T1"] + best_t2["shifted"]["S_T2"])
    print(f"\n=== BEST VALIDATED CONFIG: T1={best_t1_key} | T2={best_t2_key} ===")
    print(
        f"  Clean:   S_T1={best_t1['clean']['S_T1']:.4f}, S_T2={best_t2['clean']['S_T2']:.4f}, S_final={s_final_clean:.4f}"
    )
    print(
        f"  Shifted: S_T1={best_t1['shifted']['S_T1']:.4f}, S_T2={best_t2['shifted']['S_T2']:.4f}, S_final={s_final_shift:.4f}"
    )

    # ── Retrain on 100% of labelled data for test.csv submission ────────────
    print("\nRetraining full-data PCA + 4-word T1 NN + 1-word T2 NN for test inference...")
    all_global_full = np.vstack([f_t2["global"], f_t1["global"]])
    all_segs_full = np.vstack(
        [
            f_t2["segs"].reshape(-1, f_t2["segs"].shape[2]),
            f_t1["segs"].reshape(-1, f_t1["segs"].shape[2]),
        ]
    )
    pca_c1_full = StandardPCA(128).fit(all_global_full)
    pca_c2_full = StandardPCA(192).fit(all_global_full)
    pca_s_full = StandardPCA(64).fit(all_segs_full)

    t1_mask = (test_df["task_type"] == "translation").to_numpy()
    t2_mask = (test_df["task_type"] == "recognition").to_numpy()
    test_preds = np.empty(len(test_df), dtype=object)

    if t1_mask.any():
        zc1_all = pca_c1_full.transform(f_t1["global"])
        zs1_all = pca_s_full.transform(f_t1["segs"].reshape(-1, f_t1["segs"].shape[2])).reshape(len(train_t1), N_SLOTS, -1)
        zc1_te = pca_c1_full.transform(f_test["global"][t1_mask])
        zs1_te = pca_s_full.transform(f_test["segs"][t1_mask].reshape(-1, f_test["segs"].shape[2])).reshape(int(t1_mask.sum()), N_SLOTS, -1)
        zc1_all_n, zc1_te_n = norm_pair(zc1_all, zc1_te)
        mu_s, sd_s = zs1_all.mean((0, 1), keepdims=True), zs1_all.std((0, 1), keepdims=True) + 1e-6
        zs1_all_n, zs1_te_n = (zs1_all - mu_s) / sd_s, (zs1_te - mu_s) / sd_s

        all_phrases = list(train_t1["phrase"].astype(str))
        w2i_f, i2w_f = build_t1_vocab(all_phrases)
        m_t1_full = train_t1_4word_nn(zc1_all_n, zs1_all_n, all_phrases, w2i_f, mode="even")
        sp_te, bp_te, emb_te = predict_t1_nn(m_t1_full, zc1_te_n, zs1_te_n)
        _, _, emb_all = predict_t1_nn(m_t1_full, zc1_all_n, zs1_all_n)

        # Save pure 4-word NN direct output separately for inspection
        direct_4w_test = decode_4word_logits(sp_te, i2w_f, collapse_dups=True)
        pd.DataFrame(
            {
                "sequence_id": test_df["sequence_id"].to_numpy()[t1_mask],
                "task_type": "translation",
                "prediction_4word_nn": direct_4w_test,
            }
        ).to_csv(MODEL_DIR / "t1_4word_nn_direct_preview.csv", index=False)

        if best_t1_key.startswith("4w_direct"):
            test_preds[t1_mask] = direct_4w_test
        elif best_t1_key == "base_csls":
            sim_te = csls_scores(
                f_test["xy_seq"][t1_mask], f_t1["xy_seq"],
                f_test["palm_seq"][t1_mask], f_t1["palm_seq"],
                palm_weight=0.5, k=5,
            )
            test_preds[t1_mask] = [all_phrases[i] for i in sim_te.argmax(axis=1)]
        elif best_t1_key == "pca_csls":
            sim_te = csls_from_embeddings(
                np.hstack([zc1_te, zs1_te.reshape(int(t1_mask.sum()), -1)]),
                np.hstack([zc1_all, zs1_all.reshape(len(train_t1), -1)]),
                k=5,
            )
            test_preds[t1_mask] = [all_phrases[i] for i in sim_te.argmax(axis=1)]
        else:
            base_te = csls_scores(
                f_test["xy_seq"][t1_mask], f_t1["xy_seq"],
                f_test["palm_seq"][t1_mask], f_t1["palm_seq"],
                palm_weight=0.5, k=5,
            )
            pca_te = csls_from_embeddings(
                np.hstack([zc1_te, zs1_te.reshape(int(t1_mask.sum()), -1)]),
                np.hstack([zc1_all, zs1_all.reshape(len(train_t1), -1)]),
                k=5,
            )
            emb_sim_te = csls_from_embeddings(emb_te, emb_all, k=5)
            fus_te = 0.55 * _row_z(base_te) + 0.30 * _row_z(pca_te) + 0.15 * _row_z(emb_sim_te)
            if best_t1_key == "fused_4w_rerank":
                test_preds[t1_mask] = rerank_phrases_with_4word_nn(
                    fus_te, bp_te, sp_te, all_phrases, w2i_f, alpha_bow=0.25, alpha_slot=0.10, top_k=10
                )
            else:
                test_preds[t1_mask] = [all_phrases[i] for i in fus_te.argmax(axis=1)]

    if t2_mask.any():
        z2_all = np.concatenate(
            [
                pca_c2_full.transform(f_t2["global"]),
                pca_s_full.transform(f_t2["segs"].reshape(-1, f_t2["segs"].shape[2])).reshape(len(train_t2), -1),
            ],
            axis=1,
        ).astype(np.float32)
        z2_te = np.concatenate(
            [
                pca_c2_full.transform(f_test["global"][t2_mask]),
                pca_s_full.transform(f_test["segs"][t2_mask].reshape(-1, f_test["segs"].shape[2])).reshape(int(t2_mask.sum()), -1),
            ],
            axis=1,
        ).astype(np.float32)
        z2_all_n, z2_te_n = norm_pair(z2_all, z2_te)
        m_t2_full = train_t2_1word_nn(z2_all_n, y_t2, num_classes)
        lg2_te, _ = predict_t2_nn(m_t2_full, z2_te_n)

        base_te2 = csls_scores(
            f_test["xy_seq"][t2_mask], f_t2["xy_seq"],
            f_test["palm_seq"][t2_mask], f_t2["palm_seq"],
            palm_weight=0.5, k=5,
        )
        if best_t2_key == "fused_base_pca_nn":
            pca_te2 = csls_from_embeddings(z2_te, z2_all, k=5)
            cb = _row_z(class_scores_from_gallery(base_te2, y_t2, num_classes))
            cp = _row_z(class_scores_from_gallery(pca_te2, y_t2, num_classes))
            cn = (lg2_te - lg2_te.mean(axis=1, keepdims=True)) / (lg2_te.std(axis=1, keepdims=True) + 1e-8)
            wb, wp, wn = best_w2
            fus_te2 = wb * cb + wp * cp + wn * cn
            test_preds[t2_mask] = [idx_to_sign[int(i)] for i in fus_te2.argmax(axis=1)]
        else:
            test_preds[t2_mask] = [idx_to_sign[int(y_t2[i])] for i in base_te2.argmax(axis=1)]

    sub = pd.DataFrame(
        {
            "sequence_id": test_df["sequence_id"].to_numpy(),
            "task_type": test_df["task_type"].to_numpy(),
            "prediction": test_preds,
        }
    )
    sub.to_csv(MODEL_DIR / "submission.csv", index=False)

    results = {
        "data_dir": str(DATA_DIR),
        "pca_explained_variance": {
            "clip_t2_192": pca_clip_t2.explained_ratio_,
            "clip_t1_128": pca_clip_t1.explained_ratio_,
            "seg_64": pca_seg.explained_ratio_,
        },
        "t1_results": t1_results,
        "t2_results": t2_results,
        "best_config": {
            "t1_key": best_t1_key,
            "t2_key": best_t2_key,
            "clean": {
                "S_T1": best_t1["clean"]["S_T1"],
                "S_T2": best_t2["clean"]["S_T2"],
                "S_final": s_final_clean,
            },
            "shifted": {
                "S_T1": best_t1["shifted"]["S_T1"],
                "S_T2": best_t2["shifted"]["S_T2"],
                "S_final": s_final_shift,
            },
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MODEL_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    tex = rf"""\section*{{Model Summary: Statistical Features + PCA + Neural Network (4-Word T1 / 1-Word T2)}}
\begin{{itemize}}
    \item \textbf{{Model Directory}}: \texttt{{stats\_pca\_nn}}
    \item \textbf{{Base Representation}}: \texttt{{trimmed-final-public}} + face-based 3D re-alignment + hand-sign trimming + dual-view unit bone directions (\texttt{{xy}} + \texttt{{palm}}) + global and 4-segment statistics + exact SVD PCA.
    \item \textbf{{Task 1 (Translation)}}: 4-slot BiGRU + Residual MLP trained to predict 4 Devanagari words (+ BoW auxiliary loss); best validation strategy: \texttt{{{best_t1_key.replace('_', r'\_')}}}.
    \item \textbf{{Task 2 (Recognition)}}: Residual MLP + L2-normalized Cosine Classifier head (1,498 classes); best validation strategy: \texttt{{{best_t2_key.replace('_', r'\_')}}}.
    \item \textbf{{Hold-out Clean Scores}}: $S_{{T1}} = \mathbf{{{best_t1['clean']['S_T1']:.4f}}}$, $S_{{T2}} = \mathbf{{{best_t2['clean']['S_T2']:.4f}}}$, $S_{{final}} = \mathbf{{{s_final_clean:.4f}}}$
    \item \textbf{{Hold-out Shifted+Realigned Scores}}: $S_{{T1}} = \mathbf{{{best_t1['shifted']['S_T1']:.4f}}}$, $S_{{T2}} = \mathbf{{{best_t2['shifted']['S_T2']:.4f}}}$, $S_{{final}} = \mathbf{{{s_final_shift:.4f}}}$
    \item \textbf{{Submission}}: \texttt{{submission.csv}} ({len(sub)} test sequences)
\end{{itemize}}
"""
    (MODEL_DIR / "model_info.tex").write_text(tex, encoding="utf-8")
    print(f"\nSaved {MODEL_DIR / 'submission.csv'}, results.json, model_info.tex ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
