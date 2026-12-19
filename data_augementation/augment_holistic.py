"""Create a mask-aware, augmented copy of the AIDA Holistic landmark dataset.

Run from the repository root:
    python3 augment_holistic.py --input-dir final-public \
        --output-dir augmented-final-public --copies 1 --t-fixed 64

Training CSVs retain their original rows and gain ``copies`` augmented rows per
example. Test landmarks and labels are copied without augmentation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Mapping

import numpy as np
import pandas as pd

LANDMARK_KEYS = ("pose", "left_hand", "right_hand", "face")
POSE_LANDMARKS = 33
HAND_LANDMARKS = 21
BASE_LANDMARKS = POSE_LANDMARKS + 2 * HAND_LANDMARKS
POSE_LEFT_RIGHT_PAIRS = (
    (11, 12),
    (13, 14),
    (15, 16),
    (17, 18),
    (19, 20),
    (21, 22),
    (23, 24),
    (25, 26),
    (27, 28),
    (29, 30),
    (31, 32),
)


def _is_valid(points: np.ndarray) -> np.ndarray:
    return np.isfinite(points).all(axis=-1) & (np.nan_to_num(points) != 0).any(axis=-1)


def _fill_missing(
    points: np.ndarray, valid: np.ndarray, nan_style: np.ndarray
) -> np.ndarray:
    result = points.copy()
    result[~valid] = 0.0
    nan_joints = nan_style & ~valid.any(axis=0)
    if nan_joints.any():
        result[:, nan_joints] = np.nan
    return result


def _interp_time(points: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Interpolate valid landmarks at arbitrary frame positions; preserve gaps."""
    frame_count = len(points)
    if frame_count == 0:
        return np.zeros((len(positions), points.shape[1], 3), dtype=np.float32)
    positions = np.clip(positions, 0, frame_count - 1)
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, frame_count - 1)
    fraction = (positions - left).astype(np.float32)[:, None, None]
    valid = _is_valid(points)
    valid_out = valid[left] & valid[right]
    at_left = fraction[:, 0, 0] <= 1e-6
    at_right = fraction[:, 0, 0] >= 1.0 - 1e-6
    valid_out[at_left] = valid[left[at_left]]
    valid_out[at_right] = valid[right[at_right]]

    left_values = np.nan_to_num(points[left], nan=0.0, posinf=0.0, neginf=0.0)
    right_values = np.nan_to_num(points[right], nan=0.0, posinf=0.0, neginf=0.0)
    sampled = left_values * (1.0 - fraction) + right_values * fraction
    nan_style = np.isnan(points).any(axis=(0, 2))
    return _fill_missing(sampled, valid_out, nan_style)


def _interp_visibility(visibility: np.ndarray, positions: np.ndarray) -> np.ndarray:
    if len(visibility) == 0:
        return np.zeros((len(positions), visibility.shape[1]), dtype=np.float32)
    source = np.arange(len(visibility), dtype=np.float32)
    return np.stack(
        [
            np.interp(positions, source, visibility[:, column])
            for column in range(visibility.shape[1])
        ],
        axis=1,
    ).astype(np.float32)


def temporal_speed_warp(
    points: np.ndarray,
    visibility: np.ndarray,
    rng: np.random.Generator,
    speed_range: tuple[float, float] = (0.8, 1.2),
    p: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a smooth monotonic time warp before fixed-length resampling."""
    if len(points) < 3 or rng.random() >= p:
        return points, visibility
    speed = rng.uniform(*speed_range)
    normalized_time = np.linspace(0.0, 1.0, len(points), dtype=np.float32)
    exponent = 1.0 / speed
    positions = np.power(normalized_time, exponent) * (len(points) - 1)
    return _interp_time(points, positions), _interp_visibility(visibility, positions)


def temporal_crop(
    points: np.ndarray,
    visibility: np.ndarray,
    rng: np.random.Generator,
    max_trim: float = 0.10,
    p: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim independently sampled idle frames from the sequence boundaries."""
    if len(points) < 3 or rng.random() >= p:
        return points, visibility
    max_frames = int(len(points) * max_trim)
    if max_frames == 0:
        return points, visibility
    start = int(rng.integers(0, max_frames + 1))
    end = int(rng.integers(0, max_frames + 1))
    stop = max(start + 2, len(points) - end)
    return points[start:stop], visibility[start:stop]


def temporal_frame_dropout(
    points: np.ndarray,
    visibility: np.ndarray,
    rng: np.random.Generator,
    drop_range: tuple[float, float] = (0.05, 0.15),
    p: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop whole frames then interpolate dropped landmark tracks across gaps."""
    frame_count = len(points)
    if frame_count < 3 or rng.random() >= p:
        return points, visibility
    fraction = rng.uniform(*drop_range)
    dropped = rng.choice(
        frame_count, size=max(1, round(frame_count * fraction)), replace=False
    )
    valid = _is_valid(points)
    available = valid.copy()
    available[dropped] = False
    frame_ids = np.arange(frame_count)[:, None]
    previous = np.maximum.accumulate(np.where(available, frame_ids, -1), axis=0)
    following = np.minimum.accumulate(
        np.where(available, frame_ids, frame_count)[::-1], axis=0
    )[::-1]
    result = points.copy()
    result_valid = valid.copy()
    result[dropped] = 0.0
    result_valid[dropped] = False

    left_ids = previous[dropped]
    right_ids = following[dropped]
    can_interpolate = (left_ids >= 0) & (right_ids < frame_count)
    drop_times = dropped[:, None]
    weights = np.divide(
        drop_times - left_ids,
        right_ids - left_ids,
        out=np.zeros_like(left_ids, dtype=np.float32),
        where=right_ids != left_ids,
    )
    landmark_ids = np.arange(points.shape[1])[None, :]
    left_values = np.nan_to_num(points[np.maximum(left_ids, 0), landmark_ids], nan=0.0)
    right_values = np.nan_to_num(
        points[np.minimum(right_ids, frame_count - 1), landmark_ids], nan=0.0
    )
    interpolated = (
        left_values * (1.0 - weights[..., None]) + right_values * weights[..., None]
    )
    result[dropped] = np.where(can_interpolate[..., None], interpolated, 0.0)
    result_valid[dropped] = can_interpolate
    result[:, :, :] = _fill_missing(
        result, result_valid, np.isnan(points).any(axis=(0, 2))
    )
    result_visibility = visibility.copy()
    result_visibility[dropped] = 0.0
    return result, result_visibility


def _body_anchor(points: np.ndarray) -> np.ndarray:
    valid = _is_valid(points)
    pose = points[:, :POSE_LANDMARKS]
    pose_valid = valid[:, :POSE_LANDMARKS]
    for pair in ((11, 12), (23, 24)):
        pair_valid = pose_valid[:, pair[0]] & pose_valid[:, pair[1]]
        if pair_valid.any():
            anchors = 0.5 * (pose[:, pair[0]] + pose[:, pair[1]])
            return anchors[pair_valid].mean(axis=0)
    valid_points = points[valid]
    return (
        valid_points.mean(axis=0)
        if len(valid_points)
        else np.zeros(3, dtype=np.float32)
    )


def spatial_transform(
    points: np.ndarray,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.90, 1.10),
    translation_std: float = 0.02,
    rotation_degrees: float = 12.0,
    p: float = 0.8,
) -> np.ndarray:
    """Apply one shared scale, shift, and in-plane rotation around the torso."""
    if rng.random() >= p:
        return points
    result = points.copy()
    valid = _is_valid(points)
    anchor = _body_anchor(points)
    scale = rng.uniform(*scale_range)
    angle = np.deg2rad(rng.uniform(-rotation_degrees, rotation_degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    shift = rng.normal(0.0, translation_std, size=3).astype(np.float32)
    centered = (points[valid] - anchor) * scale
    centered[:, :2] = centered[:, :2] @ rotation.T
    result[valid] = centered + anchor + shift
    return result


def horizontal_flip(
    points: np.ndarray,
    rng: np.random.Generator,
    p: float = 0.0,
) -> np.ndarray:
    """Mirror x and swap known left/right pose and hand landmark indices."""
    if rng.random() >= p:
        return points
    result = points.copy()
    valid = _is_valid(points)
    anchor = _body_anchor(points)
    result[..., 0] = np.where(valid, 2.0 * anchor[0] - points[..., 0], points[..., 0])
    for left, right in POSE_LEFT_RIGHT_PAIRS:
        result[:, [left, right]] = result[:, [right, left]]
    left_hand = slice(POSE_LANDMARKS, BASE_LANDMARKS - HAND_LANDMARKS)
    right_hand = slice(BASE_LANDMARKS - HAND_LANDMARKS, BASE_LANDMARKS)
    result[:, left_hand], result[:, right_hand] = (
        result[:, right_hand].copy(),
        result[:, left_hand].copy(),
    )
    return result


def gaussian_jitter(
    points: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 0.005,
    p: float = 0.8,
) -> np.ndarray:
    """Add coordinate noise only to detected landmarks."""
    if rng.random() >= p:
        return points
    result = points.copy()
    valid = _is_valid(points)
    noise = rng.normal(0.0, sigma, size=points.shape).astype(np.float32)
    result[valid] += noise[valid]
    return result


def joint_dropout(
    points: np.ndarray,
    rng: np.random.Generator,
    max_fraction: float = 0.03,
    p: float = 0.25,
) -> np.ndarray:
    """Mask a small random subset of joints for the complete sequence."""
    if rng.random() >= p:
        return points
    result = points.copy()
    valid_joints = _is_valid(points).any(axis=0)
    candidates = np.flatnonzero(valid_joints)
    if not len(candidates):
        return result
    count = min(len(candidates), max(1, round(len(candidates) * max_fraction)))
    selected = rng.choice(candidates, size=count, replace=False)
    result[:, selected] = 0.0
    return result


def hand_occlusion(
    points: np.ndarray,
    visibility: np.ndarray,
    rng: np.random.Generator,
    max_fraction: float = 0.12,
    p: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask one hand for a short contiguous interval to simulate tracking loss."""
    if len(points) < 2 or rng.random() >= p:
        return points, visibility
    result = points.copy()
    result_visibility = visibility.copy()
    hand_start = POSE_LANDMARKS + (HAND_LANDMARKS if rng.integers(0, 2) else 0)
    hand_slice = slice(hand_start, hand_start + HAND_LANDMARKS)
    length = max(1, round(len(points) * rng.uniform(0.03, max_fraction)))
    start = int(rng.integers(0, max(1, len(points) - length + 1)))
    result[start : start + length, hand_slice] = 0.0
    return result, result_visibility


@dataclass
class AugmentHolisticSequence:
    """Augment separate Holistic arrays and emit a fixed-length landmark tensor."""

    t_fixed: int = 64
    speed_range: tuple[float, float] = (0.8, 1.2)
    crop_fraction: float = 0.10
    frame_drop_range: tuple[float, float] = (0.05, 0.15)
    scale_range: tuple[float, float] = (0.90, 1.10)
    translation_std: float = 0.02
    rotation_degrees: float = 12.0
    jitter_sigma: float = 0.005
    p_speed: float = 0.8
    p_crop: float = 0.35
    p_frame_dropout: float = 0.5
    p_spatial: float = 0.8
    p_flip: float = 0.0
    p_jitter: float = 0.8
    p_joint_dropout: float = 0.25
    p_hand_occlusion: float = 0.20

    def __call__(
        self,
        arrays: Mapping[str, np.ndarray],
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        rng = rng or np.random.default_rng()
        missing_keys = set(LANDMARK_KEYS) - set(arrays)
        if missing_keys:
            raise ValueError(f"Missing landmark arrays: {sorted(missing_keys)}")

        pose = np.asarray(arrays["pose"], dtype=np.float32)
        if pose.ndim != 3 or pose.shape[1] != POSE_LANDMARKS or pose.shape[2] < 3:
            raise ValueError(f"Expected pose shape (T, 33, >=3), got {pose.shape}")
        visibility = (
            pose[:, :, 3].copy()
            if pose.shape[2] > 3
            else np.ones(pose.shape[:2], dtype=np.float32)
        )
        parts = [pose[:, :, :3]]
        for key in ("left_hand", "right_hand", "face"):
            part = np.asarray(arrays[key], dtype=np.float32)
            if part.ndim != 3 or part.shape[0] != len(pose) or part.shape[2] < 3:
                raise ValueError(f"Expected {key} shape (T, N, >=3), got {part.shape}")
            parts.append(part[:, :, :3])
        points = np.concatenate(parts, axis=1)
        if points.shape[1] < BASE_LANDMARKS:
            raise ValueError("Pose and both 21-point hands are required")
        nan_style = np.isnan(points).any(axis=(0, 2))

        points, visibility = temporal_speed_warp(
            points, visibility, rng, self.speed_range, self.p_speed
        )
        points, visibility = temporal_crop(
            points, visibility, rng, self.crop_fraction, self.p_crop
        )
        points, visibility = temporal_frame_dropout(
            points, visibility, rng, self.frame_drop_range, self.p_frame_dropout
        )
        points = spatial_transform(
            points,
            rng,
            self.scale_range,
            self.translation_std,
            self.rotation_degrees,
            self.p_spatial,
        )
        points = horizontal_flip(points, rng, self.p_flip)
        points = gaussian_jitter(points, rng, self.jitter_sigma, self.p_jitter)
        points = joint_dropout(points, rng, p=self.p_joint_dropout)
        points, visibility = hand_occlusion(
            points, visibility, rng, p=self.p_hand_occlusion
        )

        target_positions = np.linspace(
            0, len(points) - 1, self.t_fixed, dtype=np.float32
        )
        fixed_points = _interp_time(points, target_positions)
        fixed_visibility = _interp_visibility(visibility, target_positions)
        fixed_visibility[~_is_valid(fixed_points[:, :POSE_LANDMARKS])] = 0.0

        n_pose = POSE_LANDMARKS
        n_left = n_pose + HAND_LANDMARKS
        n_right = n_left + HAND_LANDMARKS
        pose_out = np.concatenate(
            [fixed_points[:, :n_pose], fixed_visibility[:, :, None]], axis=2
        )
        output = {
            "pose": pose_out.astype(np.float32),
            "left_hand": fixed_points[:, n_pose:n_left].astype(np.float32),
            "right_hand": fixed_points[:, n_left:n_right].astype(np.float32),
            "face": fixed_points[:, n_right:].astype(np.float32),
        }
        return fixed_points.astype(np.float32), output


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in LANDMARK_KEYS}


def _save_augmented(
    source_path: Path,
    destination_path: Path,
    augmenter: AugmentHolisticSequence,
    rng: np.random.Generator,
) -> None:
    _, arrays = augmenter(_load_npz(source_path), rng)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination_path,
        **arrays,
        landmarks=np.concatenate(
            [
                arrays["pose"][:, :, :3],
                arrays["left_hand"],
                arrays["right_hand"],
                arrays["face"],
            ],
            axis=1,
        ),
    )


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    copies: int = 1,
    t_fixed: int = 64,
    seed: int = 42,
) -> None:
    """Clone dataset metadata, hard-link originals, and append augmented train rows."""
    if copies < 1:
        raise ValueError("copies must be at least 1")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_t1 = pd.read_csv(input_dir / "train_t1.csv")
    train_t2 = pd.read_csv(input_dir / "train_t2.csv")
    test_df = pd.read_csv(input_dir / "test.csv")
    all_paths = set(train_t1["path"]) | set(train_t2["path"]) | set(test_df["path"])
    for relative_path in all_paths:
        _link_or_copy(input_dir / relative_path, output_dir / relative_path)

    for filename in (
        "metric.py",
        "sample_submission.csv",
        "sign_to_prediction_index_map.json",
    ):
        source = input_dir / filename
        if source.exists():
            shutil.copy2(source, output_dir / filename)

    augmenter = AugmentHolisticSequence(t_fixed=t_fixed)
    rng = np.random.default_rng(seed)
    numeric_ids = pd.to_numeric(
        pd.concat([train_t1["sequence_id"], train_t2["sequence_id"]]), errors="coerce"
    ).dropna()
    next_id = int(numeric_ids.max()) + 1 if len(numeric_ids) else 1

    for name, frame, label_column in (
        ("train_t1", train_t1, "phrase"),
        ("train_t2", train_t2, "sign"),
    ):
        augmented_rows = []
        for row in frame.itertuples(index=False):
            row_data = row._asdict()
            source_path = input_dir / row_data["path"]
            source_relative = Path(row_data["path"])
            signer = source_relative.parent.name
            for copy_index in range(copies):
                augmented_id = next_id
                next_id += 1
                augmented_relative = (
                    Path("landmark_files_aug") / signer / f"{augmented_id}.npz"
                )
                _save_augmented(
                    source_path,
                    output_dir / augmented_relative,
                    augmenter,
                    rng,
                )
                augmented_row = dict(row_data)
                augmented_row["sequence_id"] = augmented_id
                augmented_row["path"] = augmented_relative.as_posix()
                augmented_rows.append(augmented_row)
        combined = pd.concat([frame, pd.DataFrame(augmented_rows)], ignore_index=True)
        combined.to_csv(output_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} originals + {len(augmented_rows)} augmented")

    test_df.to_csv(output_dir / "test.csv", index=False)
    print(f"test.csv: {len(test_df)} unchanged rows")
    print(f"Wrote augmented dataset to {output_dir.resolve()} (T_fixed={t_fixed})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("final-public"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("augmented-final-public")
    )
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--t-fixed", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(
        args.input_dir, args.output_dir, args.copies, args.t_fixed, args.seed
    )


if __name__ == "__main__":
    main()
