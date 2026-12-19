"""Create fixed camera-roll landmark variants for the AIDA NSL dataset.

By default this creates +5, -5, +7, and -7 degree variants of every training
sequence in ``camera-angle-final-public``. Source sequences are left untouched,
original landmarks are hard-linked into the output when possible, and test rows
are copied without augmentation.

Run from the repository root:
    python3 augment_camera_angle.py --input-dir final-public \
        --output-dir camera-angle-final-public --angles 5 7
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import pandas as pd
import numpy as np

LANDMARK_KEYS = ("pose", "left_hand", "right_hand", "face")
POSE_LANDMARKS = 33


def _valid_mask(points: np.ndarray) -> np.ndarray:
    return np.isfinite(points).all(axis=-1) & (np.nan_to_num(points) != 0).any(axis=-1)


def _camera_anchor(pose: np.ndarray) -> np.ndarray:
    """Use the sequence-wide mean shoulder midpoint, falling back to hips."""
    pose_xyz = pose[:, :, :3]
    valid = _valid_mask(pose_xyz)
    for left, right in ((11, 12), (23, 24)):
        pair_valid = valid[:, left] & valid[:, right]
        if pair_valid.any():
            midpoints = 0.5 * (pose_xyz[:, left] + pose_xyz[:, right])
            return midpoints[pair_valid].mean(axis=0)
    valid_points = pose_xyz[valid]
    if len(valid_points):
        return valid_points.mean(axis=0)
    return np.zeros(3, dtype=np.float32)


def rotate_camera_roll(
    arrays: dict[str, np.ndarray],
    angle_degrees: float,
) -> dict[str, np.ndarray]:
    """Rotate valid x/y landmark coordinates around a shared torso anchor.

    This models a small in-plane camera roll. The z coordinate and pose
    visibility are retained. NaN and all-zero missing landmarks are unchanged.
    """
    if not np.isfinite(angle_degrees):
        raise ValueError("angle_degrees must be finite")
    missing = set(LANDMARK_KEYS) - set(arrays)
    if missing:
        raise ValueError(f"Missing landmark arrays: {sorted(missing)}")

    pose = np.asarray(arrays["pose"], dtype=np.float32)
    if pose.ndim != 3 or pose.shape[1] != POSE_LANDMARKS or pose.shape[2] < 3:
        raise ValueError(f"Expected pose shape (T, 33, >=3), got {pose.shape}")
    parts = []
    for key in LANDMARK_KEYS:
        value = np.asarray(arrays[key], dtype=np.float32)
        if value.ndim != 3 or value.shape[0] != len(pose) or value.shape[2] < 3:
            raise ValueError(f"Expected {key} shape (T, N, >=3), got {value.shape}")
        parts.append(value[:, :, :3])

    points = np.concatenate(parts, axis=1)
    valid = _valid_mask(points)
    anchor = _camera_anchor(pose)
    angle = np.deg2rad(angle_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)

    transformed = points.copy()
    centered_xy = points[valid, :2] - anchor[:2]
    transformed[valid, :2] = centered_xy @ rotation.T + anchor[:2]

    lengths = [value.shape[1] for value in parts]
    boundaries = np.cumsum([0, *lengths])
    output = {
        key: transformed[:, boundaries[index] : boundaries[index + 1]].copy()
        for index, key in enumerate(LANDMARK_KEYS)
    }
    if pose.shape[2] > 3:
        output["pose"] = np.concatenate([output["pose"], pose[:, :, 3:]], axis=2)
    return output


def _read_archive(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {key: archive[key] for key in LANDMARK_KEYS}


def _write_archive(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = [arrays[key][:, :, :3] for key in LANDMARK_KEYS]
    np.savez_compressed(
        path,
        pose=arrays["pose"],
        left_hand=arrays["left_hand"],
        right_hand=arrays["right_hand"],
        face=arrays["face"],
        landmarks=np.concatenate(xyz, axis=1),
    )


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def _angle_variants(magnitudes: list[float], both_directions: bool) -> list[float]:
    if not magnitudes or any(
        not np.isfinite(angle) or angle <= 0 for angle in magnitudes
    ):
        raise ValueError("Specify one or more positive finite angle magnitudes")
    angles = []
    for magnitude in magnitudes:
        angles.extend((magnitude, -magnitude) if both_directions else (magnitude,))
    if len(set(angles)) != len(angles):
        raise ValueError("Angle magnitudes must be unique")
    return angles


def generate_dataset(
    input_dir: Path,
    output_dir: Path,
    angle_magnitudes: list[float],
    both_directions: bool = True,
) -> None:
    """Copy the dataset and append one deterministic row per angle variant."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    angles = _angle_variants(angle_magnitudes, both_directions)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frames = {
        "train_t1": pd.read_csv(input_dir / "train_t1.csv"),
        "train_t2": pd.read_csv(input_dir / "train_t2.csv"),
    }
    test_df = pd.read_csv(input_dir / "test.csv")
    all_paths = set(test_df["path"])
    for frame in train_frames.values():
        all_paths.update(frame["path"])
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

    combined_ids = pd.concat(
        [frame["sequence_id"] for frame in train_frames.values()], ignore_index=True
    )
    numeric_ids = pd.to_numeric(combined_ids, errors="coerce").dropna()
    next_id = int(numeric_ids.max()) + 1 if len(numeric_ids) else 1

    for name, frame in train_frames.items():
        augmented_rows = []
        for row in frame.to_dict(orient="records"):
            source = input_dir / row["path"]
            signer = Path(row["path"]).parent.name
            original_arrays = _read_archive(source)
            for angle in angles:
                augmented_id = next_id
                next_id += 1
                angle_tag = f"{angle:+g}deg".replace("+", "p").replace("-", "m")
                relative_path = (
                    Path("landmark_files_camera_angle")
                    / signer
                    / f"{augmented_id}_{angle_tag}.npz"
                )
                transformed = rotate_camera_roll(original_arrays, angle)
                _write_archive(output_dir / relative_path, transformed)
                augmented_row = dict(row)
                augmented_row["sequence_id"] = augmented_id
                augmented_row["path"] = relative_path.as_posix()
                augmented_rows.append(augmented_row)

        result = pd.concat([frame, pd.DataFrame(augmented_rows)], ignore_index=True)
        result.to_csv(output_dir / f"{name}.csv", index=False)
        print(
            f"{name}: {len(frame)} original + {len(augmented_rows)} rotated "
            f"({', '.join(f'{angle:+g} deg' for angle in angles)})"
        )

    test_df.to_csv(output_dir / "test.csv", index=False)
    print(f"test.csv: {len(test_df)} unchanged rows")
    print(f"Wrote camera-roll variants to {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("final-public"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("camera-angle-final-public")
    )
    parser.add_argument("--angles", type=float, nargs="+", default=[5.0, 7.0])
    parser.add_argument(
        "--positive-only",
        action="store_true",
        help="Create only +angle variants; default creates positive and negative variants.",
    )
    args = parser.parse_args()
    generate_dataset(
        args.input_dir,
        args.output_dir,
        args.angles,
        both_directions=not args.positive_only,
    )


if __name__ == "__main__":
    main()
