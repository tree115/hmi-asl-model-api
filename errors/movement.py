"""Movement features for error detection, built on feature_extraction helpers."""

import numpy as np

from features.feature_extraction_dynamic import (
    _scale_landmarks_to_pixels,
    calc_location_feats,
    calc_wrist_movement_feats,
)

MOVEMENT_FEATURES = {
    0: {
        "feature": "mean_wrist_speed",
        "unit": "shoulder_widths_per_frame",
        "scale": 1.0,
    },
    1: {"feature": "wrist_path_length", "unit": "shoulder_widths", "scale": 1.0},
    2: {
        "feature": "wrist_displacement_x",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
    3: {
        "feature": "wrist_displacement_y",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
}
N_MOVEMENT_FEATURES = len(MOVEMENT_FEATURES)


def movement_features_per_frame(
    hand_data, pose, *, image_width=None, image_height=None
):
    """Return [T, 3]: wrist speed, x delta, and y delta per frame."""
    if (image_width is None) != (image_height is None):
        raise ValueError("image_width and image_height must be provided together")
    if image_width is not None:
        hand_data, pose = _scale_landmarks_to_pixels(
            hand_data, pose, image_width, image_height
        )
    location = calc_location_feats(hand_data, pose)
    location = location.reshape(location.shape[0], 6, 2)
    wrist = location[:, 0, :]
    movement = calc_wrist_movement_feats(wrist)
    if len(movement) and not np.isfinite(wrist[0]).all():
        movement[0] = np.nan
    return movement


def get_movement_features(
    hand_data, pose, *, image_width=None, image_height=None
):
    """Return [4] mean speed, path length, and net x/y displacement per clip."""
    if (image_width is None) != (image_height is None):
        raise ValueError("image_width and image_height must be provided together")
    if image_width is not None:
        hand_data, pose = _scale_landmarks_to_pixels(
            hand_data, pose, image_width, image_height
        )
    movement = movement_features_per_frame(hand_data, pose)
    if movement.shape[0] == 0:
        return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)

    location = calc_location_feats(hand_data, pose).reshape(
        movement.shape[0], 6, 2
    )
    wrist = location[:, 0, :]
    valid_wrist = np.flatnonzero(np.isfinite(wrist).all(axis=1))
    if valid_wrist.size == 0:
        return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)

    transitions = movement[1:] if len(movement) > 1 else movement
    valid = np.isfinite(transitions).all(axis=1)
    if not valid.any():
        return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)

    valid_movement = transitions[valid]
    net_displacement = wrist[valid_wrist[-1]] - wrist[valid_wrist[0]]
    return np.array(
        [
            valid_movement[:, 0].mean(),
            valid_movement[:, 0].sum(),
            net_displacement[0],
            net_displacement[1],
        ],
        dtype=float,
    )