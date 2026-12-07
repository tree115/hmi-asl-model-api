"""Starting tolerances for V2 measurements in their native feature units."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MeasurementThreshold:
    minimum_delta: float
    spread_multiplier: float = 3.0
    minimum_seconds: float = 0.08
    maximum_delta: float = float("inf")
    bad_multiplier: float = 2.5


# Limit hand-to-face comparisons to nearby phases in the reference.
FACE_REFERENCE_MAX_DISTANCE = 0.20

# The scoring sidecar stores native-unit residual statistics from this version.
SCORING_CACHE_VERSION = 20
GEOMETRIC_THRESHOLD_PERCENTILES = (95.0, 99.5)
GEOMETRIC_THRESHOLD_MIN_SIGNERS = 5
GEOMETRIC_OUTLIER_MAD_MULTIPLIER = 6.0
GEOMETRIC_SEVERE_MIN_RATIO = 1.75

HAND_VERTICAL_LANDMARKS = (
    "wrist",
    "pinky_mcp",
    "thumb_cmc",
    "middle_tip",
)
HAND_VERTICAL_MIN_LANDMARKS = 2

@dataclass(frozen=True)
class MeasurementFamily:
    component: str
    operation: str | None
    unit: str
    threshold: MeasurementThreshold
    references: str = ""


SHOULDER_UNITS = "shoulder_widths"
FACE_HEIGHT_UNITS = "face_heights"
_FACE_VERTICAL_THRESHOLD = MeasurementThreshold(
    0.05, 2.0, minimum_seconds=0.24, maximum_delta=0.11, bad_multiplier=2.0
)
_INTER_HAND_OFFSET = MeasurementFamily(
    "location", None, SHOULDER_UNITS, MeasurementThreshold(0.20, 2.0, maximum_delta=0.40)
)
_INTER_HAND_DISTANCE = MeasurementFamily(
    "location", None, SHOULDER_UNITS, MeasurementThreshold(0.05, maximum_delta=0.35)
)
_WRIST_VELOCITY = MeasurementFamily(
    "movement", None, "normalized_per_second", MeasurementThreshold(1.50, minimum_seconds=0.16, maximum_delta=4.0)
)
_DISPLACEMENT = MeasurementFamily(
    "trajectory", None, "normalized", MeasurementThreshold(0.25, minimum_seconds=0.16, maximum_delta=0.55)
)

# Entries with no operation use existing feature columns.
GENERATED_FAMILIES = {
    "shoulder_relative_x": MeasurementFamily(
        "location", None, "normalized", MeasurementThreshold(0.05, 2.0, maximum_delta=0.40)
    ),
    "shoulder_relative_y": MeasurementFamily(
        "location", None, "normalized", MeasurementThreshold(0.05, 2.0, maximum_delta=0.32)
    ),
    "raised_height": MeasurementFamily(
        "location", None, "normalized",
        MeasurementThreshold(0.13, 2.0, minimum_seconds=0.20, maximum_delta=0.30, bad_multiplier=2.0),
    ),
    "face_relative_x": MeasurementFamily(
        "location", None, SHOULDER_UNITS,
        MeasurementThreshold(0.05, 2.0, minimum_seconds=0.16, maximum_delta=0.20),
    ),
    "face_relative_y": MeasurementFamily("location", None, SHOULDER_UNITS, _FACE_VERTICAL_THRESHOLD),
    "inter_hand_offset_x": _INTER_HAND_OFFSET,
    "inter_hand_offset_y": _INTER_HAND_OFFSET,
    "inter_wrist_distance": _INTER_HAND_DISTANCE,
    "inter_middle_tip_distance": _INTER_HAND_DISTANCE,
    # V2 represents elbow angle as a fraction of 180 degrees.
    "elbow_angle": MeasurementFamily(
        "orientation", None, "normalized", MeasurementThreshold(0.10, maximum_delta=0.25)
    ),
    "forearm_orientation": MeasurementFamily(
        "orientation", None, "normalized", MeasurementThreshold(0.25, minimum_seconds=0.20, maximum_delta=0.80)
    ),
    "wrist_velocity_x": _WRIST_VELOCITY,
    "wrist_velocity_y": _WRIST_VELOCITY,
    "tip_velocity_x": _WRIST_VELOCITY,
    "tip_velocity_y": _WRIST_VELOCITY,
    "displacement_x": _DISPLACEMENT,
    "displacement_y": _DISPLACEMENT,
    "finger_curvature": MeasurementFamily(
        "handshape", None, "native_ratio", MeasurementThreshold(0.15, maximum_delta=0.75)
    ),
    "thumb_distance": MeasurementFamily(
        "handshape", None, "palm_sizes",
        MeasurementThreshold(0.20, minimum_seconds=0.20, maximum_delta=0.75),
    ),
    "face_offset": MeasurementFamily(
        "location", "offset", FACE_HEIGHT_UNITS, _FACE_VERTICAL_THRESHOLD, "face"
    ),
    "face_distance": MeasurementFamily(
        "location", "distance", FACE_HEIGHT_UNITS,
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
SCORE_ERROR_COMPONENT_CAP_DROP = 60.0
SCORE_ERROR_OVERALL_MARGIN = 25.0
HIGH_OUTLIER_RATE_THRESHOLD = 0.25
CONFIRMED_COMPONENT_SCORE_CAPS = (100.0, 85.0, 70.0, 60.0)
HANDSHAPE_CORROBORATION_FINGERS = 3
HANDSHAPE_CORROBORATION_SECONDS = 0.20
HANDSHAPE_CORROBORATION_RATIO = 0.30


# Cross-check only these families until signer-held-out validation supports others.
CROSS_FACE_MIN_PAIRS = 4
CROSS_THUMB_MIN_PAIRS = 2
CROSS_ERROR_CONFIDENCE = 0.50
CROSS_FACE_MIN_DELTA = 0.24
CROSS_THUMB_MIN_DELTA = 0.45
CROSS_FACE_MIN_SECONDS = 0.56
