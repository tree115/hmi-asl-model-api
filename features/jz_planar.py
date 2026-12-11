"""Image-plane measurements shared by reference building and learner feedback."""
import numpy as np


def median_tip_path(tip):
    padded = np.pad(tip, ((1, 1), (0, 0)), mode="edge")
    return np.median(np.stack((padded[:-2], padded[1:-1], padded[2:])), axis=0)


def j_geometry(track):
    low = int(track[:, 1].argmax())
    descent = float(track[low, 1] - track[0, 1])
    hook = float(abs(track[-1, 0] - track[low, 0]))
    return low, descent, hook


def measure(points, times, frames):
    points = points.copy()
    points[1:-1] = (points[:-2] + 2 * points[1:-1] + points[2:]) / 4
    local = points - points[:, :1]
    width = np.linalg.norm(points[:, 5] - points[:, 17], axis=1)
    length = np.linalg.norm(local[:, 9], axis=1)
    scale = max(np.median(width), np.median(length), 1e-6)
    bases = local[:, [2, 5, 9, 13, 17]]
    tips = local[:, [4, 8, 12, 16, 20]]
    ratios = np.linalg.norm(tips, axis=2) / np.maximum(np.linalg.norm(bases, axis=2), 1e-6)
    area = local[:, 5, 0] * local[:, 17, 1] - local[:, 5, 1] * local[:, 17, 0]
    sample = np.linspace(times[0], times[-1], frames)
    tracks = (points[:, [20, 8]] - points[:1, [20, 8]]) / scale
    columns = np.column_stack((tracks.reshape(len(times), 4), ratios, np.sign(area)))
    return {
        "sequence": np.column_stack([np.interp(sample, times, col) for col in columns.T]),
        "aspect": width / np.maximum(length, 1e-6),
    }
