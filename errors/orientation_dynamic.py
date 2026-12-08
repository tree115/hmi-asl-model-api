"""Names and units for the orientation features from feature_extraction.py."""

ORIENTATION_FEATURES = {
    0: {"feature": "finger_dir_cos", "unit": "unitless", "scale": 1.0},
    1: {"feature": "finger_dir_sin", "unit": "unitless", "scale": 1.0},
    2: {"feature": "palm_axis_cos", "unit": "unitless", "scale": 1.0},
    3: {"feature": "palm_axis_sin", "unit": "unitless", "scale": 1.0},
    4: {"feature": "palm_width_ratio", "unit": "ratio", "scale": 1.0},
    5: {"feature": "palm_facing_sign", "unit": "sign", "scale": 1.0},
}

N_ORIENTATION_FEATURES = len(ORIENTATION_FEATURES)

if tuple(ORIENTATION_FEATURES) != tuple(range(N_ORIENTATION_FEATURES)):
    raise RuntimeError(
        f"Orientation feature metadata must describe indices 0..{N_ORIENTATION_FEATURES - 1}"
    )
