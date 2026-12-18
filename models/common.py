"""Shared utilities for AIDA 2026 NSL model pipelines."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "final-public" if (ROOT_DIR / "final-public").is_dir() else ROOT_DIR

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("metric", DATA_DIR / "metric.py")
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)


def _load_normalized_kpts(npz_path: Path) -> np.ndarray:
    """Load pose (33), left_hand (21), right_hand (21) and torso-normalize."""
    with np.load(npz_path) as d:
        pose = d["pose"][:, :, :3].astype(np.float32)
        lh = d["left_hand"].astype(np.float32)
        rh = d["right_hand"].astype(np.float32)

    kpts = np.concatenate([pose, lh, rh], axis=1)  # (T, 75, 3)
    left_sh = pose[:, 11:12, :]
    right_sh = pose[:, 12:13, :]
    center = 0.5 * (left_sh + right_sh)
    scale = np.linalg.norm(left_sh - right_sh, axis=-1, keepdims=True)
    scale = np.where(scale > 1e-4, scale, 1.0)

    valid = (kpts != 0).any(axis=-1, keepdims=True)
    norm_kpts = np.where(valid, (kpts - center) / scale, 0.0)
    return norm_kpts.reshape(len(norm_kpts), -1)  # (T, 225)


def extract_global_features(npz_path: Path) -> np.ndarray:
    """Global temporal stats (mean, std, min, max, vel_mean, vel_std), L2-normalized."""
    flat = _load_normalized_kpts(npz_path)
    f_mean = flat.mean(axis=0)
    f_std = flat.std(axis=0)
    f_min = flat.min(axis=0)
    f_max = flat.max(axis=0)
    if len(flat) > 1:
        vel = np.diff(flat, axis=0)
        v_mean, v_std = vel.mean(axis=0), vel.std(axis=0)
    else:
        v_mean = np.zeros_like(f_mean)
        v_std = np.zeros_like(f_std)
    feat = np.concatenate([f_mean, f_std, f_min, f_max, v_mean, v_std])
    n = np.linalg.norm(feat)
    return feat / n if n > 1e-8 else feat


def extract_pyramid_features(npz_path: Path, n_bins: int = 3) -> np.ndarray:
    """Temporal-pyramid (start/mid/end) mean+std + global velocity, L2-normalized."""
    flat = _load_normalized_kpts(npz_path)
    T = len(flat)
    parts = []
    for b in range(n_bins):
        s = int(b * T / n_bins)
        e = max(s + 1, int((b + 1) * T / n_bins))
        seg = flat[s:e]
        parts.extend([seg.mean(axis=0), seg.std(axis=0)])
    if T > 1:
        vel = np.diff(flat, axis=0)
        parts.extend([vel.mean(axis=0), vel.std(axis=0)])
    else:
        parts.extend([np.zeros(flat.shape[1], dtype=np.float32)] * 2)
    feat = np.concatenate(parts)
    n = np.linalg.norm(feat)
    return feat / n if n > 1e-8 else feat


def score_predictions(train_t1: pd.DataFrame, preds_t1: np.ndarray,
                      train_t2: pd.DataFrame, preds_t2: np.ndarray) -> dict[str, float]:
    """Compute S_T1, S_T2, and S_final using official metric.py."""
    truth_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"], "task_type": "translation", "prediction": train_t1["phrase"]})
    sub_t1 = pd.DataFrame({"sequence_id": train_t1["sequence_id"], "task_type": "translation", "prediction": preds_t1})
    s_t1 = float(metric.score(truth_t1, sub_t1, "sequence_id"))

    truth_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"], "task_type": "recognition", "prediction": train_t2["sign"]})
    sub_t2 = pd.DataFrame({"sequence_id": train_t2["sequence_id"], "task_type": "recognition", "prediction": preds_t2})
    s_t2 = float(metric.score(truth_t2, sub_t2, "sequence_id"))

    s_final = 0.5 * s_t1 + 0.5 * s_t2
    return {"S_T1": s_t1, "S_T2": s_t2, "S_final": s_final}


def write_model_tex(tex_path: Path, model_name: str, t1_desc: str, t2_desc: str,
                    scores: dict[str, float], n_test: int) -> None:
    tex = rf"""\section*{{Model Summary: {model_name}}}
\begin{{itemize}}
    \item \textbf{{Model Directory}}: \texttt{{{tex_path.parent.name}}}
    \item \textbf{{Task 1 (Translation)}}: {t1_desc}
    \item \textbf{{Task 2 (Recognition)}}: {t2_desc}
    \item \textbf{{5-Fold CV Scores}}: $S_{{T1}} = \mathbf{{{scores['S_T1']:.4f}}}$, $S_{{T2}} = \mathbf{{{scores['S_T2']:.4f}}}$, $S_{{final}} = \mathbf{{{scores['S_final']:.4f}}}$
    \item \textbf{{Submission}}: \texttt{{submission.csv}} ({n_test} test sequences)
\end{{itemize}}
"""
    tex_path.write_text(tex, encoding="utf-8")
