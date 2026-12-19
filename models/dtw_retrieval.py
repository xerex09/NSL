"""Hand-sign trimming + rotation-robust DTW retrieval on the 3D hand landmarks.

Hands are (T, 2, 21, 3) arrays (left, right). Two feature views are fused:
  * xy  : unit finger-bone directions in image x,y (best on clean data, not rotation invariant)
  * palm: unit finger-bone directions in a palm-local 3D frame (invariant to any rigid 3D
          rotation of the hand, which is what the finals test clips are subject to).
"""

import numpy as np
from numba import njit, prange

HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
    (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
    (18, 19), (19, 20),
]  # fmt: skip
_BI = np.array([b[0] for b in HAND_BONES])
_BJ = np.array([b[1] for b in HAND_BONES])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Per-clip 3D rotation mimicking the finals camera shift (roll +-22 deg, two signed 15-37 deg tilts)."""

    def rot(axis: int, a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        R = np.eye(3)
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        return R

    tilt = lambda: np.radians(rng.uniform(15, 37) * rng.choice([-1, 1]))
    return rot(2, np.radians(rng.uniform(-22, 22))) @ rot(0, tilt()) @ rot(1, tilt())


def _rot_to_z(n: np.ndarray) -> np.ndarray:
    n = n / np.linalg.norm(n)
    ax = np.cross(n, [0.0, 0.0, 1.0])
    s = np.linalg.norm(ax)
    if s < 1e-8:
        return np.eye(3)
    ax = ax / s
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + s * K + (1 - n[2]) * K @ K


def frame_from_face(pose: np.ndarray, nose: np.ndarray) -> np.ndarray:
    """3x3 matrix undoing a per-clip rigid rotation.

    Face-mesh nose tip and pose nose coincide (offset ~0) in the canonical frame, so their
    median 3D offset is the rotated z axis; the shoulder line then fixes the in-plane roll.
    """
    d = np.median(nose - pose[:, 0, :3], axis=0)
    n = d / max(np.linalg.norm(d), 1e-9)
    M = _rot_to_z(n if n[2] >= 0 else -n)
    sh = (pose[:, 11, :3] - pose[:, 12, :3]) @ M.T
    a = np.arctan2(*np.median(sh[:, :2], axis=0)[::-1])
    c, s = np.cos(-a), np.sin(-a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ M


def load_hands3d(npz_path, align: bool = True, R: np.ndarray | None = None) -> np.ndarray:
    """(T, 2, 21, 3) left/right hands, optionally rotated by R (simulated shift), then
    re-aligned to the canonical camera frame (align) and with idle lead/tail frames trimmed."""
    with np.load(npz_path) as d:
        hands = np.stack([d["left_hand"][:, :, :3], d["right_hand"][:, :, :3]], axis=1).astype(np.float32)
        pose = d["pose"][:, :, :3].astype(np.float32)
        nose = d["face"][:, 1, :3].astype(np.float32)
    if R is not None:
        hands, pose, nose = hands @ R.T, pose @ R.T, nose @ R.T
    if align:
        hands = hands @ frame_from_face(pose, nose).T
    hands = hands.astype(np.float32)
    return trim_handsign(hands)


def hand_window(hands: np.ndarray, margin: int = 5) -> tuple[int, int]:
    """[start, end) of frames where at least one hand is detected, padded by margin."""
    T = len(hands)
    active = (hands[..., :2] != 0).any(axis=(1, 2, 3))
    if not active.any():
        return 0, T
    idx = np.flatnonzero(active)
    return max(0, int(idx[0]) - margin), min(T, int(idx[-1]) + 1 + margin)


def trim_handsign(arr: np.ndarray, margin: int = 5, min_len: int = 8) -> np.ndarray:
    """Drop idle leading/trailing frames (no hand visible); keep original if too short.

    Accepts hands (T, 2, 21, C) or pruned keypoints (T, 126, C) (hands = 84:126).
    """
    if arr.ndim == 3:
        h = arr[:, 84:126][:, None]
        s, e = hand_window(h, margin)
    else:
        s, e = hand_window(arr, margin)
    return arr[s:e] if e - s >= min_len else arr


def _resample(feat: np.ndarray, L: int) -> np.ndarray:
    idx = np.linspace(0, len(feat) - 1, L)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(feat) - 1)
    w = (idx - lo)[:, None]
    return feat[lo] * (1 - w) + feat[hi] * w


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0.0)


def dtw_features(hands: np.ndarray, kind: str, L: int = 32) -> np.ndarray:
    """Unit bone directions of both hands for kind in {'xy', 'palm'}, resampled to L frames."""
    parts = []
    for k in range(2):
        x = hands[:, k]
        present = (x[..., :2] != 0).any(-1)[:, :1, None]
        bones = x[:, _BJ] - x[:, _BI]
        if kind == "xy":
            b = bones[..., :2]
        else:
            w = x[:, 0]
            e1 = _unit(x[:, 9] - w)
            e3 = _unit(np.cross(x[:, 5] - w, x[:, 17] - w))
            e2 = np.cross(e3, e1)
            b = np.einsum("tbc,tcd->tbd", bones, np.stack([e1, e2, e3], -1))
        parts.append((_unit(b) * present).reshape(len(x), -1))
    return _resample(np.concatenate(parts, axis=1).astype(np.float32), L)


@njit(cache=True)
def _dtw(a, b, band):
    n, m = a.shape[0], b.shape[0]
    D = np.full((n + 1, m + 1), 1e18)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            s = 0.0
            for k in range(a.shape[1]):
                d = a[i - 1, k] - b[j - 1, k]
                s += d * d
            D[i, j] = np.sqrt(s) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[n, m] / (n + m)


@njit(parallel=True, cache=True)
def _dtw_matrix(A, B, band):
    out = np.zeros((A.shape[0], B.shape[0]), np.float32)
    for i in prange(A.shape[0]):
        for j in range(B.shape[0]):
            out[i, j] = _dtw(A[i], B[j], band)
    return out


def dtw_matrix(A: np.ndarray, B: np.ndarray, band: int = 8) -> np.ndarray:
    return _dtw_matrix(np.ascontiguousarray(A), np.ascontiguousarray(B), band)


class DTWRetriever:
    """Nearest-neighbour over a labelled gallery: fused xy+palm DTW with CSLS hubness correction."""

    def __init__(
        self,
        hands_list: list[np.ndarray],
        labels,
        L: int = 32,
        band: int = 8,
        k: int = 5,
        palm_weight: float = 0.5,
    ):
        self.L, self.band, self.pw = L, band, palm_weight
        self.labels = np.asarray(labels)
        kinds = [("xy", 1 - palm_weight), ("palm", palm_weight)]
        self.kinds = [(kd, w) for kd, w in kinds if w > 0]
        self.feats, self.stats = {}, {}
        gg = 0.0
        for kd, w in self.kinds:
            self.feats[kd] = np.stack([dtw_features(h, kd, L) for h in hands_list])
            d = dtw_matrix(self.feats[kd], self.feats[kd], band)
            off = d[~np.eye(len(d), dtype=bool)]
            self.stats[kd] = (float(off.mean()), float(off.std()) + 1e-9)
            gg = gg + w * (d - self.stats[kd][0]) / self.stats[kd][1]
        np.fill_diagonal(gg, np.inf)
        self.r = np.sort(gg, axis=1)[:, :k].mean(axis=1)

    def distances(self, hands_list: list[np.ndarray]) -> np.ndarray:
        d = 0.0
        for kd, w in self.kinds:
            q = np.stack([dtw_features(h, kd, self.L) for h in hands_list])
            m, s = self.stats[kd]
            d = d + w * (dtw_matrix(q, self.feats[kd], self.band) - m) / s
        return 2 * d - self.r[None, :]  # query-side CSLS term is constant per row

    def predict(self, d: np.ndarray) -> np.ndarray:
        return self.labels[d.argmin(axis=1)]

    def class_logits(self, d: np.ndarray, classes: np.ndarray, tau: float = 0.5) -> np.ndarray:
        """(Q, len(classes)) logits = -min distance of each class's gallery members / tau."""
        pos = {c: i for i, c in enumerate(classes)}
        best = np.full((d.shape[0], len(classes)), np.inf, dtype=np.float32)
        col = np.array([pos[c] for c in self.labels])
        for j in range(d.shape[1]):
            best[:, col[j]] = np.minimum(best[:, col[j]], d[:, j])
        return -best / tau


def simulate_camera_shift(hands: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random per-clip 3D rotation of the hand landmarks (roll +-22 deg, tilts 15-37 deg, signed)."""

    def rot(axis: int, a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        R = np.eye(3)
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        return R

    tilt = lambda: np.radians(rng.uniform(15, 37) * rng.choice([-1, 1]))
    R = rot(2, np.radians(rng.uniform(-22, 22))) @ rot(0, tilt()) @ rot(1, tilt())
    out = hands @ R.T
    out[(hands[..., :2] == 0).all(-1)] = 0
    return out.astype(np.float32)
