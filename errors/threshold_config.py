"""Starting tolerances for V2 measurements in their native feature units."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasurementThreshold:
    minimum_delta: float
    spread_multiplier: float = 3.0
    minimum_seconds: float = 0.08
    maximum_delta: float = float("inf")
    bad_multiplier: float = 2.5


THRESHOLD_CONFIG = {
    "location": {
        # Sequence anchor units, with face-adjusted scaling on Y.
        "shoulder_relative_x": MeasurementThreshold(0.05, 2.0, maximum_delta=0.40),
        "shoulder_relative_y": MeasurementThreshold(0.05, 2.0, maximum_delta=0.32),
        # Per-frame shoulder-width units.
        "face_relative_x": MeasurementThreshold(0.05, 2.0, minimum_seconds=0.16, maximum_delta=0.20),
        "face_relative_y": MeasurementThreshold(
            0.05, 2.0, minimum_seconds=0.24, maximum_delta=0.11, bad_multiplier=2.0
        ),
        "inter_hand_offset_x": MeasurementThreshold(0.20, 2.0, maximum_delta=0.40),
        "inter_hand_offset_y": MeasurementThreshold(0.20, 2.0, maximum_delta=0.40),
    },
    "distance": {
        # Per-frame shoulder-width units.
        "inter_wrist_distance": MeasurementThreshold(0.05, maximum_delta=0.35),
        "inter_middle_tip_distance": MeasurementThreshold(0.05, maximum_delta=0.35),
    },
    "orientation": {
        # V2 stores elbow angle divided by pi; 0.10 is 18 degrees.
        "elbow_angle": MeasurementThreshold(0.10, maximum_delta=0.25),
    },
    "velocity": {
        # Sequence anchor units per second.
        "wrist_velocity_x": MeasurementThreshold(1.50, maximum_delta=4.0),
        "wrist_velocity_y": MeasurementThreshold(1.50, maximum_delta=4.0),
    },
    "trajectory": {
        # Displacement from the starting point, in sequence anchor units.
        "displacement_x": MeasurementThreshold(0.25, maximum_delta=0.55),
        "displacement_y": MeasurementThreshold(0.25, maximum_delta=0.55),
    },
    "handshape": {
        # Finger chain length divided by the straight-line base-to-tip distance.
        "finger_curvature": MeasurementThreshold(0.15, maximum_delta=0.75),
        # Thumb tip to finger MCP distance, in palm-size units.
        "thumb_distance": MeasurementThreshold(
            0.20, minimum_seconds=0.20, maximum_delta=0.75
        ),
    },
}

# Limit hand-to-face comparisons to nearby phases in the reference.
FACE_REFERENCE_MAX_DISTANCE = 0.20

# The scoring sidecar stores native-unit residual statistics from this version.
SCORING_CACHE_VERSION = 10

@dataclass(frozen=True)
class MeasurementFamily:
    component: str
    operation: str
    unit: str
    threshold: MeasurementThreshold
    references: str = ""


SHOULDER_UNITS = "shoulder_widths"
GENERATED_FAMILIES = {
    "face_offset": MeasurementFamily(
        "location", "offset", SHOULDER_UNITS,
        MeasurementThreshold(0.05, 2, minimum_seconds=0.24, maximum_delta=0.11, bad_multiplier=2), "face",
    ),
    "face_distance": MeasurementFamily(
        "location", "distance", SHOULDER_UNITS,
        MeasurementThreshold(0.06, 2, minimum_seconds=0.24, maximum_delta=0.16), "face",
    ),
    "shoulder_offset": MeasurementFamily(
        "location", "offset", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.16, maximum_delta=0.27), "shoulder",
    ),
    "shoulder_distance": MeasurementFamily(
        "location", "distance", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.16, maximum_delta=0.27), "shoulder",
    ),
    "torso_offset": MeasurementFamily(
        "location", "offset", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.16, maximum_delta=0.27), "torso",
    ),
    "torso_distance": MeasurementFamily(
        "location", "distance", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.16, maximum_delta=0.27), "torso",
    ),
    "other_hand_offset": MeasurementFamily(
        "location", "offset", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.18, maximum_delta=0.25), "other_hand",
    ),
    "other_hand_distance": MeasurementFamily(
        "location", "distance", SHOULDER_UNITS,
        MeasurementThreshold(0.08, 2, minimum_seconds=0.18, maximum_delta=0.25), "other_hand",
    ),
    "path_length": MeasurementFamily(
        "trajectory", "path_length", SHOULDER_UNITS,
        MeasurementThreshold(0.20, 2, maximum_delta=0.65),
    ),
    "amplitude": MeasurementFamily(
        "trajectory", "amplitude", SHOULDER_UNITS,
        MeasurementThreshold(0.12, 2, maximum_delta=0.30),
    ),
    "phase_time": MeasurementFamily(
        "movement", "phase_time", "seconds",
        MeasurementThreshold(0.18, 2, maximum_delta=0.45),
    ),
    "phase_order": MeasurementFamily(
        "trajectory", "phase_order", "fraction_of_sequence",
        MeasurementThreshold(0.20, 2, maximum_delta=0.40),
    ),
    "handshape_median": MeasurementFamily(
        "handshape", "median", "native_ratio",
        MeasurementThreshold(0.18, 2, maximum_delta=0.50),
    ),
    "elbow_median": MeasurementFamily(
        "orientation", "median", "degrees",
        MeasurementThreshold(15.0, 2, maximum_delta=35.0),
    ),
    "velocity_median": MeasurementFamily(
        "movement", "median", "normalized_per_second",
        MeasurementThreshold(1.0, 2, maximum_delta=2.8),
    ),
}


# Spatial corroboration for V2. Anchor units follow the base feature coordinates.
SPATIAL_PEER_RATIO = 0.40
SPATIAL_PEER_MINIMUM = 0.13
SPATIAL_PEER_SECONDS = 0.12
TIP_ONLY_TOLERANCE_FACTOR = 1.15
TIP_ONLY_SECONDS = 0.16
MOTION_TIMING_TOTAL_MINIMUM_SECONDS = 0.45
MOTION_TIMING_TOTAL_MINIMUM_RATIO = 0.50

# V2 scoring for confirmed errors. Confidence already discounts weak calibration.
SCORE_ERROR_MIN_CONFIDENCE = 0.40
SCORE_ERROR_Z_START = 2.0
SCORE_ERROR_Z_FULL = 6.0
SCORE_ERROR_PENALTY_SCALE = 45.0
SCORE_ERROR_TOTAL_PENALTY_CAP = 45.0
SCORE_ERROR_COMPONENT_CAP_DROP = 60.0
SCORE_ERROR_OVERALL_MARGIN = 25.0


# Cross-check only these families until signer-held-out validation supports others.
CROSS_FACE_MIN_PAIRS = 4
CROSS_THUMB_MIN_PAIRS = 2
CROSS_ERROR_CONFIDENCE = 0.50
CROSS_FACE_MIN_DELTA = 0.24
CROSS_THUMB_MIN_DELTA = 0.45
CROSS_FACE_MIN_SECONDS = 0.56
