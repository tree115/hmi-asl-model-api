"""Location features for error detection, built on feature_extraction helpers."""

import numpy as np

from features.feature_extraction_dynamic import calc_location_feats

_POINTS = ("wrist", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")
_AXES = ("x", "y")

LOCATION_FEATURES = {
    point_index * 2 + axis_index: {
        "feature": f"{point}_{axis}",
        "point": point,
        "axis": axis,
        "unit": "shoulder_width",
        "scale": 1.0,
    }
    for point_index, point in enumerate(_POINTS)
    for axis_index, axis in enumerate(_AXES)
}
N_LOCATION_FEATURES = len(LOCATION_FEATURES)


def location_features_per_frame(hand_data, pose):
    """Return [T, 12] wrist/tip locations in shoulder-relative coordinates."""
    return calc_location_feats(hand_data, pose)


def get_location_features(hand_data, pose):
    """Return the per-point median location vector [12] for a whole sign clip."""
    per_frame = location_features_per_frame(hand_data, pose)
    if per_frame.shape[0] == 0:
        return np.full(N_LOCATION_FEATURES, np.nan, dtype=float)

    summary = np.full(N_LOCATION_FEATURES, np.nan, dtype=float)
    for index in range(N_LOCATION_FEATURES):
        valid = per_frame[:, index][np.isfinite(per_frame[:, index])]
        if valid.size:
            summary[index] = np.median(valid)
    return summary