"""Default MediaPipe landmark connections and matplotlib animation helper."""

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# Standard MediaPipe Pose (33 landmarks) connections
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# Standard MediaPipe Hand (21 landmarks) connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]


def animate_landmarks(npz_path, title="NSL Dynamic Sign", step=2, interval=80):
    """Create a matplotlib FuncAnimation of pose, left_hand, and right_hand."""
    with np.load(npz_path) as d:
        pose = d["pose"][::step, :, :2]
        lh = d["left_hand"][::step, :, :2]
        rh = d["right_hand"][::step, :, :2]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.0, 0.0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")

    pose_lines = [ax.plot([], [], "b-", lw=1.5)[0] for _ in POSE_CONNECTIONS]
    lh_lines = [ax.plot([], [], "g-", lw=1.2)[0] for _ in HAND_CONNECTIONS]
    rh_lines = [ax.plot([], [], "r-", lw=1.2)[0] for _ in HAND_CONNECTIONS]
    pose_pts = ax.scatter([], [], c="blue", s=15)
    lh_pts = ax.scatter([], [], c="green", s=10)
    rh_pts = ax.scatter([], [], c="red", s=10)

    def _update_skeleton(pts, lines, connections):
        if not np.any(pts != 0):
            for line in lines:
                line.set_data([], [])
            return np.empty((0, 2))
        for line, (i, j) in zip(lines, connections):
            if np.any(pts[i] != 0) and np.any(pts[j] != 0):
                line.set_data([pts[i, 0], pts[j, 0]], [-pts[i, 1], -pts[j, 1]])
            else:
                line.set_data([], [])
        valid = np.any(pts != 0, axis=1)
        return np.column_stack([pts[valid, 0], -pts[valid, 1]])

    def update(frame):
        p_xy = _update_skeleton(pose[frame], pose_lines, POSE_CONNECTIONS)
        l_xy = _update_skeleton(lh[frame], lh_lines, HAND_CONNECTIONS)
        r_xy = _update_skeleton(rh[frame], rh_lines, HAND_CONNECTIONS)
        pose_pts.set_offsets(p_xy)
        lh_pts.set_offsets(l_xy)
        rh_pts.set_offsets(r_xy)
        return [*pose_lines, *lh_lines, *rh_lines, pose_pts, lh_pts, rh_pts]

    anim = FuncAnimation(fig, update, frames=len(pose), interval=interval, blit=True)
    plt.close(fig)
    return anim
