"""Dynamic, time-aligned feature templates for sign error detection."""

import hashlib
import json
from collections.abc import Mapping
from itertools import combinations
from os import PathLike
from pathlib import Path

import numpy as np

from errors.handshape import HANDSHAPE_FEATURES
from errors.location import LOCATION_FEATURES, N_LOCATION_FEATURES
from errors.movement import MOVEMENT_FEATURES, N_MOVEMENT_FEATURES
from errors.orientation_dynamic import (
    N_ORIENTATION_FEATURES,
    ORIENTATION_FEATURES,
)
from errors.measurement_families import generated_observations, measurement_layers
from errors.threshold_config import (
    FACE_REFERENCE_MAX_DISTANCE,
    CONFIRMED_COMPONENT_SCORE_CAPS,
    CROSS_ERROR_CONFIDENCE,
    CROSS_FACE_MIN_PAIRS,
    CROSS_FACE_MIN_DELTA,
    CROSS_FACE_MIN_SECONDS,
    CROSS_THUMB_MIN_PAIRS,
    CROSS_THUMB_MIN_DELTA,
    GENERATED_FAMILIES,
    GEOMETRIC_THRESHOLD_MIN_SIGNERS,
    HIGH_OUTLIER_RATE_THRESHOLD,
    HAND_VERTICAL_LANDMARKS,
    HAND_VERTICAL_MIN_LANDMARKS,
    HANDSHAPE_CORROBORATION_FINGERS,
    HANDSHAPE_CORROBORATION_SECONDS,
    HANDSHAPE_CORROBORATION_RATIO,
    SCORE_ERROR_COMPONENT_CAP_DROP,
    SCORE_ERROR_MIN_CONFIDENCE,
    MOTION_TIMING_TOTAL_MINIMUM_RATIO,
    MOTION_TIMING_TOTAL_MINIMUM_SECONDS,
    SPATIAL_PEER_MINIMUM,
    SPATIAL_PEER_RATIO,
    SPATIAL_PEER_SECONDS,
    TIP_ONLY_SECONDS,
    TIP_ONLY_TOLERANCE_FACTOR,
    SCORING_CACHE_VERSION,
)
from features.feature_extraction_dynamic import (
    FEATURE_COUNT_V2,
    FINGER_CURVATURE_MAX,
    FINGER_CURVATURE_MIN,
    V2_ARM_START,
    V2_CURVATURE_COLUMNS,
    bound_v2_curvature,
    V2_BILATERAL_START,
    V2_FACE_START,
    V2_HANDSHAPE_START,
    V2_LOCAL_TIPS_START,
    V2_MASK_START,
)
from ai.gesturesign_features.features import feature_layout

HANDSHAPE_COUNT = len(HANDSHAPE_FEATURES)
LOCATION_START = HANDSHAPE_COUNT + N_ORIENTATION_FEATURES
MOVEMENT_START = LOCATION_START + N_LOCATION_FEATURES
FEATURE_COUNT = MOVEMENT_START + 3
SCHEMA_VERSION = 1
SCHEMA_VERSION_V2 = 2
HANDEDNESS_CLASSES = ("left", "right", "unknown")

GROUPS = {
    "handshape": np.arange(0, HANDSHAPE_COUNT),
    "orientation": np.arange(HANDSHAPE_COUNT, HANDSHAPE_COUNT + N_ORIENTATION_FEATURES),
    "location": np.arange(LOCATION_START, MOVEMENT_START),
    "movement": np.arange(MOVEMENT_START, FEATURE_COUNT),
}
GROUPS_WITH_DURATION = (*GROUPS, "duration")
_V2_LAYOUT = feature_layout("hands_pose_lips")
WEIGHTS = {
    "handshape": 0.35,
    "orientation": 0.15,
    "location": 0.2,
    "movement": 0.2,
    "duration": 0.1,
}

STD_MIN = np.full(FEATURE_COUNT, 0.05, dtype=float)
STD_MIN[:25] = 0.02
STD_MIN[LOCATION_START:MOVEMENT_START] = 0.02
STD_MIN[MOVEMENT_START:] = 0.01
STD_MIN_V2 = np.full(FEATURE_COUNT_V2, 0.05, dtype=float)
STD_MIN_V2[: _V2_LAYOUT.positions.stop] = 0.02
STD_MIN_V2[_V2_LAYOUT.velocity] = 0.01
DURATION_STD_MIN = 0.05
MOVEMENT_GLOBAL_STD_MIN = np.array([0.01, 0.02, 0.02, 0.02], dtype=float)
MOVEMENT_FEATURES_V2 = {
    0: {
        "feature": "mean_wrist_speed",
        "unit": "shoulder_widths_per_second",
        "scale": 1.0,
    },
    1: {"feature": "wrist_path_length", "unit": "shoulder_widths", "scale": 1.0},
    2: {"feature": "wrist_displacement_x", "unit": "shoulder_widths", "scale": 1.0},
    3: {"feature": "wrist_displacement_y", "unit": "shoulder_widths", "scale": 1.0},
}

FEATURES = {
    **HANDSHAPE_FEATURES,
    **{
        index + HANDSHAPE_COUNT: metadata
        for index, metadata in ORIENTATION_FEATURES.items()
    },
    **{
        index + LOCATION_START: metadata
        for index, metadata in LOCATION_FEATURES.items()
    },
    MOVEMENT_START: {
        "feature": "wrist_speed",
        "unit": "shoulder_widths_per_frame",
        "scale": 1.0,
    },
    MOVEMENT_START
    + 1: {
        "feature": "wrist_delta_x",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
    MOVEMENT_START
    + 2: {
        "feature": "wrist_delta_y",
        "unit": "shoulder_widths",
        "scale": 1.0,
    },
}
FEATURES_V2 = {
    index: {"feature": f"sequence_feature_{index}", "unit": "normalized"}
    for index in range(FEATURE_COUNT_V2)
}
_HAND_POINTS = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)
_POSE_POINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
_TRAJECTORY_POINTS = (
    "wrist",
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "pinky_tip",
)
_trajectory_offsets = []
for _hand_index in range(2):
    for _point in _TRAJECTORY_POINTS:
        _point_offset = 2 * (
            _hand_index * len(_HAND_POINTS) + _HAND_POINTS.index(_point)
        )
        _trajectory_offsets.extend((_point_offset, _point_offset + 1))
V2_TRAJECTORY_INDICES = _V2_LAYOUT.positions.start + np.asarray(
    _trajectory_offsets, dtype=int
)
# Trajectory reuses hand-position features but compares displacement from the start.
GROUPS_V2 = {
    "handshape": np.concatenate(
        [
            np.arange(_V2_LAYOUT.dominant_local.start, _V2_LAYOUT.dominant_local.stop),
            np.arange(_V2_LAYOUT.other_local.start, _V2_LAYOUT.other_local.stop),
            np.arange(V2_HANDSHAPE_START, V2_HANDSHAPE_START + 16),
            np.arange(V2_LOCAL_TIPS_START, V2_LOCAL_TIPS_START + 20),
        ]
    ),
    "orientation": np.arange(V2_ARM_START, V2_ARM_START + 6),
    "location": np.concatenate(
        [
            np.arange(_V2_LAYOUT.positions.start, _V2_LAYOUT.positions.stop),
            np.arange(V2_BILATERAL_START, V2_BILATERAL_START + 4),
            np.arange(V2_FACE_START, V2_FACE_START + 40),
        ]
    ),
    "trajectory": V2_TRAJECTORY_INDICES,
    "movement": np.arange(_V2_LAYOUT.velocity.start, _V2_LAYOUT.velocity.stop),
}
GROUPS_WITH_DURATION_V2 = (*GROUPS_V2, "duration")
WEIGHTS_V2 = {
    "handshape": 0.3,
    "orientation": 0.15,
    "location": 0.2,
    "trajectory": 0.15,
    "movement": 0.1,
    "duration": 0.1,
}
_position_names = []
for _side in ("dominant", "other"):
    _position_names.extend(
        f"{_side}_{point}_{axis}" for point in _HAND_POINTS for axis in ("x", "y")
    )
_position_names.extend(
    f"pose_{point}_{axis}" for point in _POSE_POINTS for axis in ("x", "y")
)
_position_names.extend(
    f"lip_{point}_{axis}" for point in range(40) for axis in ("x", "y")
)
for _index, _name in enumerate(_position_names):
    FEATURES_V2[_index] = {"feature": _name, "unit": "normalized"}
for _side, _block in (
    ("dominant", _V2_LAYOUT.dominant_local),
    ("other", _V2_LAYOUT.other_local),
):
    for _offset, _name in enumerate(
        f"{_side}_{point}_{axis}_local" for point in _HAND_POINTS for axis in ("x", "y")
    ):
        FEATURES_V2[_block.start + _offset] = {"feature": _name, "unit": "normalized"}
for _offset, _name in enumerate(_position_names):
    FEATURES_V2[_V2_LAYOUT.velocity.start + _offset] = {
        "feature": f"velocity_{_name}",
        "unit": "normalized_per_second",
    }
for _index, _name in enumerate(
    (
        "dominant_elbow_angle",
        "dominant_forearm_x",
        "dominant_forearm_y",
        "other_elbow_angle",
        "other_forearm_x",
        "other_forearm_y",
    ),
    start=V2_ARM_START,
):
    FEATURES_V2[_index] = {"feature": _name, "unit": "normalized"}
_presence_names = (
    "dominant_hand_present",
    "other_hand_present",
    "pose_present",
    "lips_present",
)
for _offset, _name in enumerate(_presence_names):
    FEATURES_V2[_V2_LAYOUT.presence.start + _offset] = {
        "feature": _name,
        "unit": "boolean",
    }
_V2_EXTRA_NAMES = (
    *(
        f"{side}_{feature}"
        for side in ("dominant", "other")
        for feature in (
            "elbow_angle",
            "forearm_x",
            "forearm_y",
        )
    ),
    *(
        f"{side}_{feature}"
        for side in ("dominant", "other")
        for feature in (
            "thumb_curvature",
            "index_curvature",
            "middle_curvature",
            "ring_curvature",
            "pinky_curvature",
            "thumb_to_index_mcp",
            "thumb_to_middle_mcp",
            "thumb_to_pinky_mcp",
        )
    ),
    *(
        f"{side}_{point}_{axis}_local"
        for side in ("dominant", "other")
        for point in ("thumb", "index", "middle", "ring", "pinky")
        for axis in ("x", "y")
    ),
    "dominant_other_wrist_x",
    "dominant_other_wrist_y",
    "dominant_other_wrist_distance",
    "dominant_other_middle_tip_distance",
    *(
        f"{side}_{point}_{anchor}_{axis}"
        for side in ("dominant", "other")
        for point in ("wrist", "middle_tip")
        for anchor in ("forehead", "nose", "eyes", "mouth", "chin")
        for axis in ("x", "y")
    ),
    "dominant_local_frame_valid",
    "other_local_frame_valid",
    "dominant_arm_present",
    "other_arm_present",
    "both_hands_present",
    "face_anchors_present",
)
for index, name in enumerate(_V2_EXTRA_NAMES, start=_V2_LAYOUT.sequence_dim):
    FEATURES_V2[index] = {"feature": name, "unit": "normalized"}
if len(_V2_EXTRA_NAMES) != FEATURE_COUNT_V2 - _V2_LAYOUT.sequence_dim:
    raise RuntimeError("v2 feature metadata does not match the feature layout")
_v2_group_indices, _v2_group_counts = np.unique(
    np.concatenate(tuple(GROUPS_V2.values())), return_counts=True
)
if not np.array_equal(
    _v2_group_indices[_v2_group_counts > 1], np.sort(V2_TRAJECTORY_INDICES)
):
    raise RuntimeError("v2 feature groups have unexpected overlapping features")
if (
    len(_v2_group_indices) + (_V2_LAYOUT.presence.stop - _V2_LAYOUT.presence.start) + 6
    != FEATURE_COUNT_V2
):
    raise RuntimeError(
        "v2 feature groups and quality features do not cover the feature layout"
    )

QUALITY_INDICES_V2 = np.concatenate(
    (
        np.arange(_V2_LAYOUT.presence.start, _V2_LAYOUT.presence.stop),
        np.arange(V2_MASK_START, V2_MASK_START + 6),
    )
)

_FEATURE_COUNTS = {
    SCHEMA_VERSION: FEATURE_COUNT,
    SCHEMA_VERSION_V2: FEATURE_COUNT_V2,
}
_STD_MINS = {SCHEMA_VERSION: STD_MIN, SCHEMA_VERSION_V2: STD_MIN_V2}
_GROUPS = {SCHEMA_VERSION: GROUPS, SCHEMA_VERSION_V2: GROUPS_V2}
_GROUPS_WITH_DURATION = {
    SCHEMA_VERSION: GROUPS_WITH_DURATION,
    SCHEMA_VERSION_V2: GROUPS_WITH_DURATION_V2,
}
_FEATURES = {SCHEMA_VERSION: FEATURES, SCHEMA_VERSION_V2: FEATURES_V2}
_CURVATURE_FEATURES_V2 = frozenset(int(index) for index in V2_CURVATURE_COLUMNS)
_WEIGHTS = {SCHEMA_VERSION: WEIGHTS, SCHEMA_VERSION_V2: WEIGHTS_V2}
_MOVEMENT_FEATURES = {
    SCHEMA_VERSION: MOVEMENT_FEATURES,
    SCHEMA_VERSION_V2: MOVEMENT_FEATURES_V2,
}


# kiểm tra tính hợp lệ của dữ liệu template trước khi đưa vào hệ thống nhận diện chữ ký hiệu động

"""
Có đúng kích thước (shape).
Không bị thiếu dữ liệu hoặc chứa giá trị lỗi.
Không có độ lệch chuẩn âm.
Có giá trị hợp lý để sử dụng trong quá trình so sánh đặc trưng chuyển động.
"""


def _validate_template_arrays(
    labels,
    means,
    stds,
    duration_means,
    duration_stds,
    movement_means,
    movement_stds,
    *,
    feature_count=FEATURE_COUNT,
    std_min=STD_MIN,
):
    labels = np.asarray(labels)
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    duration_means = np.asarray(duration_means, dtype=float)
    duration_stds = np.asarray(duration_stds, dtype=float)
    movement_means = np.asarray(movement_means, dtype=float)
    movement_stds = np.asarray(movement_stds, dtype=float)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels trong template phải là vector không rỗng")
    label_names = [str(label) for label in labels.tolist()]
    if any(not label for label in label_names) or len(set(label_names)) != len(labels):
        raise ValueError("labels trong template phải không rỗng và không trùng")
    if (
        means.ndim != 3
        or means.shape[0] != len(labels)
        or means.shape[2] != feature_count
    ):
        raise ValueError(f"means phải có dạng (số_nhãn, T, {feature_count})")
    if means.shape[1] < 1 or stds.shape != means.shape:
        raise ValueError("stds phải cùng shape với means và T phải dương")
    n_labels = len(labels)
    if duration_means.shape != (n_labels,) or duration_stds.shape != (n_labels,):
        raise ValueError("duration_means/stds phải có shape (số_nhãn,)")
    if (
        movement_means.shape != (n_labels, N_MOVEMENT_FEATURES)
        or movement_stds.shape != movement_means.shape
    ):
        raise ValueError(
            f"movement_means/stds phải có shape (số_nhãn, {N_MOVEMENT_FEATURES})"
        )
    arrays = (
        means,
        stds,
        duration_means,
        duration_stds,
        movement_means,
        movement_stds,
    )
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("Template chứa NaN hoặc infinity")
    if (stds < 0).any() or (duration_stds < 0).any() or (movement_stds < 0).any():
        raise ValueError("Các độ lệch chuẩn trong template không được âm")
    if (duration_means < 0).any():
        raise ValueError("duration_means không được âm")

    return {
        "labels": np.asarray(label_names),
        "means": means,
        "stds": np.maximum(stds, std_min[None, None, :]),
        "duration_means": duration_means,
        "duration_stds": np.maximum(duration_stds, DURATION_STD_MIN),
        "movement_means": movement_means,
        "movement_stds": np.maximum(movement_stds, MOVEMENT_GLOBAL_STD_MIN[None, :]),
    }


# tải lên template động (tạm chưa có)
def file_digest(path):
    """SHA-256 of a file's bytes; stable across git checkouts, unlike mtime."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_scoring_sidecar(template_path, *, fingerprint=None):
    """Read calibration metadata for the exact template revision.

    The sidecar is tied to the template by content hash: an mtime check
    silently dropped the calibration after every clone or checkout.
    """
    template_path = Path(template_path)
    scoring_path = template_path.with_suffix(".scoring.json")
    try:
        cache = json.loads(scoring_path.read_text(encoding="utf-8"))
        template_hash = file_digest(template_path)
    except (OSError, ValueError):
        return None
    if (
        not isinstance(cache, dict)
        or cache.get("version") != SCORING_CACHE_VERSION
        or cache.get("template_sha256") != template_hash
        or not isinstance(cache.get("geometric_spread"), dict)
        or (fingerprint is not None and cache.get("sources") != fingerprint)
    ):
        return None
    return cache


def load_templates(path):
    """Load dynamic templates with per-step and whole-sequence statistics."""
    with np.load(path, allow_pickle=False) as data:
        required = {
            "schema_version",
            "labels",
            "means",
            "stds",
            "duration_means",
            "duration_stds",
            "movement_means",
            "movement_stds",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Template thiếu mảng: {', '.join(sorted(missing))}")
        schema_version = int(np.asarray(data["schema_version"]).item())
        if schema_version not in _FEATURE_COUNTS:
            raise ValueError("Phiên bản schema template không được hỗ trợ")
        statistics_version = int(
            np.asarray(data["template_statistics_version"]).item()
            if "template_statistics_version" in data
            else 1
        )
        if statistics_version not in (1, 2):
            raise ValueError("Phiên bản thống kê template không được hỗ trợ")
        templates = _validate_template_arrays(
            data["labels"],
            data["means"],
            data["stds"],
            data["duration_means"],
            data["duration_stds"],
            data["movement_means"],
            data["movement_stds"],
            feature_count=_FEATURE_COUNTS[schema_version],
            std_min=_STD_MINS[schema_version],
        )
        templates["schema_version"] = np.asarray(schema_version, dtype=np.int64)
        templates["template_statistics_version"] = np.asarray(
            statistics_version, dtype=np.int64
        )
        templates["feature_count"] = _FEATURE_COUNTS[schema_version]
        target_frames = np.asarray(
            data["target_frames"]
            if "target_frames" in data
            else templates["means"].shape[1]
        )
        if (
            target_frames.ndim != 0
            or int(target_frames.item()) != templates["means"].shape[1]
        ):
            raise ValueError("target_frames không khớp với chiều thời gian của means")
        templates["target_frames"] = target_frames.astype(np.int64)
        for key in ("signer_counts", "sample_counts"):
            if key in data:
                counts = np.asarray(data[key])
                if (
                    counts.shape != (len(templates["labels"]),)
                    or not np.issubdtype(counts.dtype, np.integer)
                    or (counts < 0).any()
                ):
                    raise ValueError(f"{key} phải là vector số nguyên không âm")
                templates[key] = counts.astype(np.int64)
        if "signer_counts" in templates and "sample_counts" in templates:
            if (templates["signer_counts"] > templates["sample_counts"]).any():
                raise ValueError("signer_counts không thể vượt sample_counts")
        for key, shape, dtype in (
            ("valid_counts", templates["means"].shape, np.integer),
            ("required_features", templates["means"].shape[::2], np.bool_),
            ("movement_valid_counts", templates["movement_means"].shape, np.integer),
        ):
            if key in data:
                values = data[key]
                if values.shape != shape or not np.issubdtype(values.dtype, dtype):
                    raise ValueError(f"Invalid {key} in template")
                if dtype == np.integer:
                    counts = (
                        templates.get("signer_counts")
                        if statistics_version >= 2
                        else None
                    )
                    if counts is None:
                        counts = templates.get("sample_counts")
                    elif "sample_counts" in templates:
                        counts = np.where(
                            counts > 0, counts, templates["sample_counts"]
                        )
                    limit = (
                        counts.reshape((-1,) + (1,) * (values.ndim - 1))
                        if counts is not None
                        else 0
                    )
                    if (values < 0).any() or (values > limit).any():
                        raise ValueError(f"Invalid {key} in template")
                templates[key] = values
        if "wrist_phase_reference" in data:
            phases = data["wrist_phase_reference"]
            shape = (len(templates["labels"]), len(_WRIST_PHASE_GROUPS), _WRIST_PHASES, 4)
            if phases.shape != shape or not np.isfinite(phases).all() or (phases[..., 2:] < 0).any():
                raise ValueError("Invalid wrist_phase_reference in template")
            templates["wrist_phase_reference"] = phases
        if "handedness_counts" in data:
            counts = np.asarray(data["handedness_counts"])
            classes = (
                tuple(str(value) for value in data["handedness_classes"].tolist())
                if "handedness_classes" in data
                else HANDEDNESS_CLASSES
            )
            if (
                classes != HANDEDNESS_CLASSES
                or counts.shape != (len(templates["labels"]), len(HANDEDNESS_CLASSES))
                or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any()
            ):
                raise ValueError("Invalid handedness_counts in template")
            sample_counts = templates.get("sample_counts")
            if sample_counts is not None and not np.array_equal(
                counts.sum(axis=1), sample_counts
            ):
                raise ValueError("handedness_counts must sum to sample_counts")
            templates["handedness_classes"] = np.asarray(HANDEDNESS_CLASSES)
            templates["handedness_counts"] = counts.astype(np.int64)
        if isinstance(path, (str, PathLike)):
            scoring = read_scoring_sidecar(path)
            if scoring is not None:
                templates["geometric_spread"] = scoring["geometric_spread"]
                templates["scoring_calibration"] = scoring.get("calibration", {})
        return templates


# căn chỉnh chuỗi chuyển động đầu vào với chuỗi chuyển động mẫu (template) bằng thuật toán DTW (Dynamic Time Warping)
# ghép frame của chuỗi chuyển động đầu vào với frame của template, tính chi phí DTW trung bình trên đường căn chỉnh
"""
Tính sai khác giữa từng frame của chuỗi đầu vào và template.
Sử dụng quy hoạch động để tìm đường đi có tổng chi phí nhỏ nhất.
Truy vết đường đi tối ưu (path), xác định frame nào tương ứng với frame nào.
Tính chi phí DTW trung bình trên đường căn chỉnh.
"""


MIN_COVERAGE = 0.8
MIN_DTW_OVERLAP = 0.5
MAX_MOVEMENT_GAP = 0.1
MIN_SUSTAINED_STEPS = 3
MIN_SUSTAINED_TIME_RATIO = 0.08
BAD_THRESHOLD_MIN_SIGNERS = 600
CORE_PENALTY_CAP = 20.0
CORE_PENALTY_SATURATION_RATE = 0.25
REVIEW_PERCENTILE = 90.0
BAD_PERCENTILE = 99.5


def _feature_validity(sequence, supplied=None):
    if supplied is not None:
        valid = np.asarray(supplied)
        if valid.shape != sequence.shape or valid.dtype != bool:
            raise ValueError(
                "feature_validity must be a boolean matrix shaped like features"
            )
        valid = valid.copy()
        valid[:, QUALITY_INDICES_V2] = False
        return valid
    # Older feature samples expose block-level flags only.
    valid = np.zeros(sequence.shape, dtype=bool)
    presence = sequence[:, _V2_LAYOUT.presence] > 0.5
    flags = sequence[:, V2_MASK_START:] > 0.5
    hand_width = _V2_LAYOUT.dominant_local.stop - _V2_LAYOUT.dominant_local.start
    pose_width = 2 * len(_POSE_POINTS)
    lip_width = _V2_LAYOUT.positions.stop - 2 * hand_width - pose_width
    widths = (hand_width, hand_width, pose_width, lip_width)
    positions = np.repeat(presence, widths, axis=1)
    valid[:, _V2_LAYOUT.positions] = positions
    valid[1:, _V2_LAYOUT.velocity] = positions[1:] & positions[:-1]
    for hand, local in enumerate((_V2_LAYOUT.dominant_local, _V2_LAYOUT.other_local)):
        valid[:, local] = presence[:, hand, None]
        start = V2_ARM_START + 3 * hand
        valid[:, start : start + 3] = flags[:, hand + 2, None]
        start = V2_HANDSHAPE_START + 8 * hand
        valid[:, start : start + 8] = presence[:, hand, None]
        start = V2_LOCAL_TIPS_START + 10 * hand
        valid[:, start : start + 10] = flags[:, hand, None]
        start = V2_FACE_START + 20 * hand
        valid[:, start : start + 20] = (flags[:, 5] & presence[:, hand])[:, None]
    valid[:, V2_BILATERAL_START:V2_FACE_START] = flags[:, 4, None]
    return valid


# Each row describes travel between the median positions of adjacent quarters.
_WRIST_PHASES = 3
_WRIST_PHASE_GROUPS = ("trajectory", "movement")


def _wrist_phase_vectors(sequence, valid, duration):
    wrist_indices = V2_TRAJECTORY_INDICES[:2]
    wrist = sequence[:, wrist_indices]
    tracked = valid[:, wrist_indices].all(axis=1)
    anchors = np.full((_WRIST_PHASES + 1, 2), np.nan)
    times = np.full(len(anchors), np.nan)
    for i, window in enumerate(np.array_split(np.arange(len(wrist)), len(anchors))):
        observed = window[tracked[window]]
        if len(observed) >= 2 and len(observed) >= MIN_COVERAGE * len(window):
            anchors[i] = np.median(wrist[observed], axis=0)
            times[i] = np.median(observed) / (len(wrist) - 1)
    displacement = np.diff(anchors, axis=0)
    velocity = np.full_like(displacement, np.nan)
    if duration is not None and np.isfinite(duration) and duration > 0:
        velocity = displacement / (np.diff(times)[:, None] * duration)
    return np.stack((displacement, velocity))


def _motion_vector_loss(actual, expected, resolution, tolerance=None):
    """Return measurable motion and its unmatched portion, in the same units."""
    magnitude = np.maximum(np.linalg.norm(actual, axis=-1), np.linalg.norm(expected, axis=-1))
    motion = np.maximum(0.0, magnitude - resolution)
    difference = np.linalg.norm(actual - expected, axis=-1)
    allowance = resolution if tolerance is None else np.maximum(resolution, tolerance)
    unmatched = np.minimum(motion, np.maximum(0.0, difference - allowance))
    return motion, unmatched


def _landmark_motion_fit(aligned, reference, valid, group, std=None):
    total = unmatched = 0.0
    landmarks = {}
    dominant_indices = V2_TRAJECTORY_INDICES[:2 * len(_TRAJECTORY_POINTS)]
    if group == "movement":
        dominant_indices = dominant_indices + (_V2_LAYOUT.velocity.start - _V2_LAYOUT.positions.start)
    for point, pair in zip(_TRAJECTORY_POINTS, dominant_indices.reshape(-1, 2)):
        tracked = valid[:, pair].all(axis=1)
        if tracked.mean() < MIN_COVERAGE or tracked.sum() < MIN_SUSTAINED_STEPS:
            continue
        actual = aligned[:, pair]
        expected = reference[:, pair]
        spread = np.linalg.norm(std[:, pair], axis=1) if std is not None else None
        if group == "trajectory":
            # Use a shared time origin and reduce noise in the first tracked position.
            actual = actual[tracked]
            expected = expected[tracked]
            actual = actual - np.median(actual[:MIN_SUSTAINED_STEPS], axis=0)
            expected = expected - np.median(expected[:MIN_SUSTAINED_STEPS], axis=0)
            if spread is not None:
                spread = spread[tracked]
        else:
            # Median velocity over observed triplets preserves sustained reversals
            # while a single tracking spike cannot dominate the comparison.
            complete = tracked[:-2] & tracked[1:-1] & tracked[2:]
            if not complete.any():
                continue
            actual = np.median(np.stack((actual[:-2], actual[1:-1], actual[2:])), axis=0)[complete]
            expected = np.median(np.stack((expected[:-2], expected[1:-1], expected[2:])), axis=0)[complete]
            if spread is not None:
                spread = np.median(np.stack((spread[:-2], spread[1:-1], spread[2:])), axis=0)[complete]
        motion, loss = _motion_vector_loss(actual, expected, np.linalg.norm(STD_MIN_V2[pair]), spread)
        weight = float(motion.sum())
        if weight > 0:
            lost = float(loss.sum())
            total += weight
            unmatched += lost
            landmarks[point] = round(100.0 * (1.0 - lost / weight), 2)
    if not total:
        return None
    return {"score": 100.0 * (1.0 - unmatched / total), "landmark_scores": landmarks}


def _wrist_phase_fit(vectors, reference, group, duration):
    group_index = _WRIST_PHASE_GROUPS.index(group)
    phases = []
    total = unmatched = 0.0
    envelope_score = 100.0
    for phase, actual in enumerate(vectors[group_index]):
        x, y, radius, signers = reference[group_index, phase]
        if signers < GEOMETRIC_THRESHOLD_MIN_SIGNERS or not np.isfinite(actual).all():
            continue
        expected = np.array([x, y])
        # For an almost stationary template, sub-resolution tracking jitter
        # can exceed the entire observed motion. Use the existing wrist scale
        # floor in matching units before interpreting a difference as motion.
        resolution = float(np.linalg.norm(STD_MIN_V2[V2_TRAJECTORY_INDICES[:2]]))
        if group == "movement":
            resolution /= duration / (_WRIST_PHASES + 1)
        tolerance = max(radius, resolution)
        distance = float(np.linalg.norm(actual - expected))
        scale = max(np.linalg.norm(expected), np.linalg.norm(actual), tolerance)
        excess = max(0.0, distance - tolerance)
        envelope_score = min(envelope_score, 100.0 * (1.0 - min(1.0, excess / scale)))
        # If the positive envelope includes zero, its center has no dependable
        # direction. The envelope distance still scores excessive travel.
        direction_reliable = bool(np.linalg.norm(expected) > tolerance)
        motion, loss = _motion_vector_loss(actual, expected, resolution, tolerance)
        if not direction_reliable:
            motion = loss = 0.0
        total += float(motion)
        unmatched += float(loss)
        phases.append({
            "phase": phase + 1,
            "reference_xy": expected.tolist(),
            "actual_xy": actual.tolist(),
            "distance": distance,
            "positive_radius": float(radius),
            "applied_tolerance": float(tolerance),
            "direction_reliable": direction_reliable,
            "signer_count": int(signers),
            "unmatched_motion": float(loss),
            "vector_score": float(100.0 * (1.0 - loss / motion)) if motion > 0 else None,
        })
    if not phases:
        return None
    agreement = 100.0 * (1.0 - unmatched / total) if total > 0 else None
    worst = max(phases, key=lambda item: (
        item["distance"] - item["applied_tolerance"], item["unmatched_motion"]
    ))
    return {
        **worst,
        "phase_count": _WRIST_PHASES,
        "phases": phases,
        "unit": "normalized_displacement" if group == "trajectory" else "normalized_displacement_per_second",
        "vector_agreement_score": agreement,
        "envelope_score": envelope_score,
        "score": envelope_score if agreement is None else min(agreement, envelope_score),
    }


def _relative_to_first_valid(values, validity):
    relative = np.asarray(values, dtype=float).copy()
    validity = np.asarray(validity, dtype=bool)
    for column in range(relative.shape[1]):
        valid_rows = np.flatnonzero(validity[:, column])
        if valid_rows.size:
            relative[:, column] -= relative[valid_rows[0], column]
        else:
            relative[:, column] = 0.0
    return relative


def _dtw_overlap(query_valid, reference_valid):
    common = query_valid & reference_valid
    minimum = MIN_DTW_OVERLAP * max(query_valid.sum(), reference_valid.sum())
    return common, common.any() and common.sum() >= minimum


def _dtw_path(
    sequence, reference, scale, query_valid=None, reference_valid=None, *, band_ratio=None
):
    """Return (query-index, template-index) path and normalized DTW cost."""
    n, m = len(sequence), len(reference)
    band = (
        max(abs(n - m), int(np.ceil(max(n, m) * band_ratio)))
        if band_ratio is not None else None
    )
    costs = np.full((n + 1, m + 1), np.inf, dtype=float)
    costs[0, 0] = 0.0
    previous = np.full((n + 1, m + 1), -1, dtype=np.int8)

    if query_valid is not None:
        reference_counts = reference_valid.sum(axis=1)

    for i in range(1, n + 1):
        delta = (sequence[i - 1] - reference) / scale
        squared = np.minimum(delta * delta, 16.0)
        if query_valid is None:
            local_costs = squared.mean(axis=1)
        else:
            common = query_valid[i - 1] & reference_valid
            counts = common.sum(axis=1)
            minimum = MIN_DTW_OVERLAP * np.maximum(
                query_valid[i - 1].sum(), reference_counts
            )
            local_costs = np.divide(
                np.where(common, squared, 0.0).sum(axis=1),
                counts,
                out=np.full(m, 16.0),
                where=(counts > 0) & (counts >= minimum),
            )
        for j, local in enumerate(local_costs, start=1):
            if band is not None and abs(i - j) > band:
                continue
            best = costs[i - 1, j - 1]
            step = 0
            if costs[i - 1, j] < best:
                best = costs[i - 1, j]
                step = 1
            if costs[i, j - 1] < best:
                best = costs[i, j - 1]
                step = 2
            costs[i, j] = local + best
            previous[i, j] = step

    path = []
    i, j = n, m
    while i or j:
        if i and j:
            path.append((i - 1, j - 1))
            step = previous[i, j]
            if step == 0:
                i -= 1
                j -= 1
            elif step == 1:
                i -= 1
            else:
                j -= 1
        elif i:
            path.append((i - 1, 0))
            i -= 1
        else:
            path.append((0, j - 1))
            j -= 1
    path.reverse()
    return path, float(costs[n, m] / max(1, len(path)))


# căn chỉnh chuỗi đầu vào theo cấu trúc thời gian của template
"""
Gọi _dtw_path() để tìm đường căn chỉnh tối ưu.
Với mỗi frame trong template, tìm các frame tương ứng trong chuỗi đầu vào.
Tính giá trị trung bình của các frame đầu vào tương ứng.
Tạo chuỗi mới aligned có cùng số frame và cấu trúc với template.
"""


# dựa vào dtw ghép ở trên, đưa chuỗi đầu vào về cùng cấu trúc thời gian với template
def _align_observations(
    sequence,
    reference,
    scale,
    query_valid,
    reference_valid,
    *,
    training=False,
    return_query_steps=False,
    band_ratio=None,
):
    path, distance = _dtw_path(
        sequence, reference, scale, query_valid, reference_valid,
        band_ratio=band_ratio,
    )
    totals = np.zeros_like(reference, dtype=float)
    counts = np.zeros_like(reference, dtype=int)
    if return_query_steps:
        query_totals = np.zeros(len(reference))
        query_counts = np.zeros(len(reference), dtype=int)
    for i, j in path:
        common, enough = _dtw_overlap(query_valid[i], reference_valid[j])
        if enough:
            # In training, a well-supported pair can fill holes in the medoid.
            valid = query_valid[i] if training else common
            totals[j, valid] += sequence[i, valid]
            counts[j, valid] += 1
            if return_query_steps:
                query_totals[j] += i
                query_counts[j] += 1
    observed = counts > 0
    values = np.divide(totals, counts, out=np.zeros_like(totals), where=observed)
    if return_query_steps:
        query_steps = np.divide(
            query_totals,
            query_counts,
            out=np.full(len(reference), np.nan),
            where=query_counts > 0,
        )
        return values, observed, distance, query_steps
    return values, observed, distance


def _align_to_template(sequence, reference, scale):
    path, distance = _dtw_path(sequence, reference, scale)
    aligned = np.empty_like(reference, dtype=float)
    for template_index in range(len(reference)):
        query_indices = [i for i, j in path if j == template_index]
        if not query_indices:
            raise ValueError("DTW tạo ra bước template chưa được căn chỉnh")
        aligned[template_index] = np.mean(sequence[query_indices], axis=0)
    return aligned, distance


# tính toán các đặc trưng chuyển động từ chuỗi đầu vào
def _movement_validity(validity):
    wrist = _V2_LAYOUT.velocity.start
    return validity[1:, wrist : wrist + 2].all(axis=1)


def _column_coverage(validity):
    coverage = validity.mean(axis=0)
    coverage[_V2_LAYOUT.velocity] = (
        validity[1:, _V2_LAYOUT.velocity].mean(axis=0) if len(validity) > 1 else 0
    )
    return coverage


def _longest_missing_run(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, ~valid, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def _sequence_movement(
    features, schema_version=SCHEMA_VERSION, duration_seconds=None, validity=None
):
    if schema_version == SCHEMA_VERSION_V2:
        velocity = features[:, _V2_LAYOUT.velocity]
        transitions = velocity[1:]
        valid_frames = _movement_validity(_feature_validity(features, validity))
        if not len(transitions):
            return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)
        wrist_delta = transitions[:, :2]
        valid = np.isfinite(wrist_delta).all(axis=1) & valid_frames
        if not valid.any():
            return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)
        wrist_delta = wrist_delta[valid]
        speed = np.linalg.norm(wrist_delta, axis=1)
        frame_interval = (
            float(duration_seconds) / (len(features) - 1)
            if duration_seconds is not None and len(features) > 1
            else 1.0
        )
        return np.array(
            [
                speed.mean(),
                (speed * frame_interval).sum(),
                (wrist_delta[:, 0] * frame_interval).sum(),
                (wrist_delta[:, 1] * frame_interval).sum(),
            ],
            dtype=float,
        )

    movement = features[:, MOVEMENT_START:FEATURE_COUNT]
    transitions = movement[1:] if len(movement) > 1 else movement
    valid = np.isfinite(transitions).all(axis=1)
    if not valid.any():
        return np.full(N_MOVEMENT_FEATURES, np.nan, dtype=float)
    values = transitions[valid]
    return np.array(
        [
            values[:, 0].mean(),
            values[:, 0].sum(),
            values[:, 1].sum(),
            values[:, 2].sum(),
        ],
        dtype=float,
    )


# trích xuất dữ liệu đầu vào từ chuỗi đặc trưng hoặc mapping mẫu trước khi ddauw vào quá trình nhận diện haowjc đánh giá lỗi
def _extract_sample_input(
    x, duration_seconds, movement_features, schema_version=SCHEMA_VERSION
):
    validity = None
    if isinstance(x, Mapping):  # kiểm tra dữ liệu đầu vào
        sample = x
        sample_schema = sample.get("schema_version", schema_version)
        if sample_schema != schema_version:
            raise ValueError(
                f"sample có schema {sample_schema}, cần schema {schema_version}"
            )
        x = sample.get("features")
        validity = sample.get("feature_validity")
        duration_seconds = sample.get("duration_seconds", duration_seconds)
        movement_features = sample.get(
            "movement_features", sample.get("movement", movement_features)
        )
    sequence = np.asarray(x, dtype=float)
    feature_count = _FEATURE_COUNTS[schema_version]
    if sequence.ndim != 2 or sequence.shape[1] != feature_count:
        raise ValueError(f"features phải có dạng (T, {feature_count})")
    if sequence.shape[0] == 0:
        return sequence, duration_seconds, movement_features
    if duration_seconds is not None:
        duration_seconds = float(duration_seconds)
        if not np.isfinite(duration_seconds) or duration_seconds < 0:
            raise ValueError("duration_seconds phải hữu hạn và không âm")
    if movement_features is None:
        movement_features = _sequence_movement(
            sequence,
            schema_version,
            duration_seconds,
            validity,
        )
    movement_features = np.asarray(movement_features, dtype=float)
    if movement_features.shape != (N_MOVEMENT_FEATURES,):
        raise ValueError(
            f"movement_features phải có đúng {N_MOVEMENT_FEATURES} giá trị"
        )
    return sequence, duration_seconds, movement_features


# Chuyển mức độ sai lệch của các đặc trưng thành điểm số từ 0–100.
def _score(z):
    """Convert standardized deviations to a 0-100 score."""
    if z.size == 0:
        return None
    rmse = np.sqrt(np.mean(np.minimum(np.abs(z), 4.0) ** 2))
    return 100.0 * (1.0 - min(float(rmse), 4.0) / 4.0)


# Xác định đặc trưng bị sai lệch nhiều nhất (một cái), xảy ra ở frame nào và sai lệch bao nhiêu.
def _scoring_metrics(scored_z, temporal_z):
    temporal_z = temporal_z[np.isfinite(temporal_z)]
    return {
        "rmse": float(np.sqrt(np.mean(np.minimum(np.abs(scored_z), 4.0) ** 2))),
        "outlier_rate": float(np.mean(np.abs(temporal_z) > 2)),
    }


def _calibrated_score(metrics, baseline, *, penalize_local):
    base_rmse = float(baseline["base_rmse"])
    p90_rmse = float(baseline["p90_rmse"])
    bad_rmse = float(baseline["bad_rmse"])
    if p90_rmse <= base_rmse:
        p90_rmse = float(np.nextafter(base_rmse, np.inf))
    if baseline.get("bad_threshold_reliable", False):
        if bad_rmse <= p90_rmse:
            bad_rmse = float(np.nextafter(p90_rmse, np.inf))
        score = np.interp(
            metrics["rmse"],
            [base_rmse, p90_rmse, bad_rmse],
            [100.0, 90.0, 0.0],
        )
    else:
        score = np.interp(metrics["rmse"], [base_rmse, p90_rmse], [100.0, 90.0])
        if metrics["rmse"] > p90_rmse:
            span = max(p90_rmse - base_rmse, np.finfo(float).eps)
            excess = (metrics["rmse"] - p90_rmse) / span
            score = 90.0 - min(20.0, 10.0 * excess)
    if penalize_local:
        excess = max(0.0, metrics["outlier_rate"] - baseline["expected_outlier_rate"])
        score -= min(20.0, 100.0 * excess)
    # Prevent a short, severe movement mismatch from disappearing inside RMSE.
    score -= min(30.0, max(0.0, float(metrics.get("max_abs_z", 0.0)) - 2.5) * 4.0)
    score -= min(15.0, max(0.0, float(metrics.get("p95_abs_z", 0.0)) - 2.0) * 5.0)
    score -= min(15.0, float(metrics.get("extreme_rate", 0.0)) * 100.0)
    return max(0.0, float(score))


def _status_label(status):
    return {
        "ok": "OK",
        "needs_review": "Cần xem lại động tác",
        "different_but_acceptable": "Khác template nhưng có thể chấp nhận",
        "possible_error": "Có thể sai (cần sửa)",
        "insufficient_data": "Không đủ dữ liệu để kết luận",
    }.get(status, status)


def _feature_roles(indices, metadata, other_hand_present):
    roles = []
    for index in indices:
        name = metadata[index]["feature"].removeprefix("velocity_")
        if name.startswith("other_") and not other_hand_present:
            roles.append(0.0)
        elif name.startswith(("dominant_", "other_")):
            roles.append(1.0)
        else:
            roles.append(0.25)
    return np.asarray(roles)


def _feature_evidence_key(feature, group):
    tokens = feature.removeprefix("velocity_").split("_")
    if tokens and tokens[-1] == "local":
        tokens.pop()
    if tokens and tokens[-1] in ("x", "y"):
        tokens.pop()
    if tokens and tokens[-1] in ("forehead", "nose", "eyes", "mouth", "chin"):
        tokens.pop()

    side = tokens[0] if tokens and tokens[0] in ("dominant", "other") else ""
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    finger = next((token for token in tokens if token in fingers), None)
    if group in ("handshape", "movement") and side and finger:
        return f"{side}_{finger}"
    return "_".join(tokens)


def _keep_consecutive_runs(mask, minimum_steps):
    mask = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    kept = np.zeros_like(mask)
    for start, end in zip(starts, ends):
        if end - start >= minimum_steps:
            kept[start:end] = True
    return kept


def _soft_core_penalty(core_rates, feature_metadata, names, group):
    if not core_rates:
        return 0.0, {}

    rates_by_key = {}
    indices_by_key = {}
    for index, rate in core_rates.items():
        feature = (names or {}).get(index, feature_metadata[index]["feature"])
        key = _feature_evidence_key(feature, group)
        rates_by_key[key] = max(rates_by_key.get(key, 0.0), rate)
        indices_by_key.setdefault(key, []).append(index)

    mean_rate = float(np.mean(list(rates_by_key.values())))
    penalty = CORE_PENALTY_CAP * (
        1.0 - np.exp(-mean_rate / CORE_PENALTY_SATURATION_RATE)
    )
    total_rate = sum(rates_by_key.values())
    shares = {}
    if total_rate:
        for key, members in indices_by_key.items():
            share = penalty * rates_by_key[key] / total_rate / len(members)
            for index in members:
                shares[index] = float(share)
    return float(penalty), shares


def _weighted_scoring_metrics(z, weights, global_z, *, outlier_z=None):
    valid = np.isfinite(z)
    cell_weights = valid * weights
    total_weight = cell_weights.sum()
    squared = np.where(valid, np.minimum(np.abs(z), 4.0) ** 2, 0.0)
    diagnostic_z = z if outlier_z is None else outlier_z
    finite_abs = np.abs(diagnostic_z[np.isfinite(diagnostic_z)])
    if total_weight == 0 and not global_z.size:
        return None
    return {
        "rmse": float(
            np.sqrt(
                (
                    np.sum(squared * cell_weights)
                    + np.sum(np.minimum(np.abs(global_z), 4) ** 2)
                )
                / (total_weight + global_z.size)
            )
        ),
        "outlier_rate": (
            float(np.sum(cell_weights * (np.abs(diagnostic_z) >= 2)) / total_weight)
            if total_weight
            else 0.0
        ),
        "p95_abs_z": float(np.percentile(finite_abs, 95)) if finite_abs.size else 0.0,
        "max_abs_z": float(np.max(finite_abs)) if finite_abs.size else 0.0,
        "extreme_rate": float(np.mean(finite_abs >= 3.0)) if finite_abs.size else 0.0,
        "tracking_coverage": (
            float(valid[:, weights > 0].mean()) if (weights > 0).any() else 0.0
        ),
    }


def _scoring_metric_deviations(z, actual, reference, indices, schema_version):
    values = np.asarray(z, dtype=float).copy()
    if schema_version != SCHEMA_VERSION_V2:
        return values
    curvature_range = FINGER_CURVATURE_MAX - FINGER_CURVATURE_MIN
    for column, index in enumerate(indices):
        if int(index) in _CURVATURE_FEATURES_V2:
            values[:, column] = (
                actual[:, column] - reference[:, column]
            ) / curvature_range
    return values


def _index_curvature_diagnostic(z, actual, reference):
    valid = np.isfinite(z) & np.isfinite(actual) & np.isfinite(reference)
    if not valid.any():
        return None
    valid_steps = np.flatnonzero(valid)
    distances = np.abs(actual[valid] - reference[valid]) / (
        FINGER_CURVATURE_MAX - FINGER_CURVATURE_MIN
    )
    max_distance_index = int(np.argmax(distances))
    time_step = int(valid_steps[max_distance_index])
    return {
        "time_step": time_step,
        "z_score": round(float(z[time_step]), 2),
        "normalized_distance": round(float(distances[max_distance_index]), 4),
        "max_abs_z_score": round(float(np.max(np.abs(z[valid]))), 2),
        "max_normalized_distance": round(float(np.max(distances)), 4),
        "reference": round(float(reference[time_step]), 4),
        "actual": round(float(actual[time_step]), 4),
    }


def _feature_contributions(
    z, indices, weights, feature_metadata, feature_thresholds=None
):
    """Rank sustained deviations against per-feature review tolerances."""
    contributions = {}
    report_z = np.full_like(z, np.nan, dtype=float)
    core_rates = {}
    for column, (index, weight) in enumerate(zip(indices, weights)):
        if weight == 0:
            continue
        values = z[:, column]
        valid = np.isfinite(values)
        feature = feature_metadata[index]["feature"]
        threshold = (
            feature_thresholds.get(feature, {}).get("review_abs_z", 2.0)
            if feature_thresholds
            else 2.0
        )
        signed = np.where(valid & (np.abs(values) >= threshold), np.sign(values), 0)
        minimum_steps = max(
            MIN_SUSTAINED_STEPS,
            int(np.ceil(len(values) * MIN_SUSTAINED_TIME_RATIO)),
        )
        sustained = np.zeros(len(values), dtype=bool)
        for direction in (-1, 1):
            sustained |= _keep_consecutive_runs(signed == direction, minimum_steps)
        reportable = sustained | (valid & (np.abs(values) >= threshold))
        if not reportable.any():
            continue
        report_z[reportable, column] = values[reportable]
        excess = np.maximum(0.0, np.abs(values[reportable]) - threshold)
        contributions[int(index)] = float(weight * excess.sum())
        if sustained.any():
            core_rates[int(index)] = float(sustained.mean())
    return contributions, report_z, core_rates


def _temporal_deviation(
    z, actual, reference, feature_indices, names, feature_metadata=FEATURES
):
    flat_index = int(np.argmax(np.abs(z)))
    time_index, local_feature = np.unravel_index(flat_index, z.shape)
    feature_index = int(feature_indices[local_feature])
    metadata = feature_metadata[feature_index]
    scale = metadata.get("scale", 1.0)
    deviation = {
        "feature": (names or {}).get(feature_index, metadata["feature"]),
        "time_step": int(time_index),
        "reference": round(float(reference[time_index, local_feature] * scale), 4),
        "actual": round(float(actual[time_index, local_feature] * scale), 4),
        "delta": round(
            float(
                (
                    actual[time_index, local_feature]
                    - reference[time_index, local_feature]
                )
                * scale
            ),
            4,
        ),
        "unit": metadata["unit"],
        "z_score": round(float(z[time_index, local_feature]), 2),
    }
    if metadata["feature"].endswith("_curvature"):
        deviation["normalized_distance"] = round(
            abs(
                float(actual[time_index, local_feature])
                - float(reference[time_index, local_feature])
            )
            / (FINGER_CURVATURE_MAX - FINGER_CURVATURE_MIN),
            4,
        )
    if "finger" in metadata:
        deviation["finger"] = metadata["finger"]
    return deviation


def _vertical_position_direction(feature, delta):
    key = _measurement_threshold_key("location", feature)
    if key == ("location", "face_relative_y"):
        # Face-relative offsets use the signer-facing shoulder frame. Its
        # positive Y points up, unlike the base image-coordinate features.
        delta = -delta
    return "lower" if delta > 0 else "higher" if delta < 0 else "same"


def _annotate_deviation(deviation):
    delta = deviation["actual"] - deviation["reference"]
    z_abs = abs(deviation["z_score"])
    feature = deviation["feature"].lower()
    if feature.startswith("velocity_") and feature.endswith("_y"):
        direction = (
            "more_downward" if delta > 0 else "more_upward" if delta < 0 else "same"
        )
    elif feature.endswith("_y"):
        direction = _vertical_position_direction(feature, delta)
    else:
        direction = "higher" if delta > 0 else "lower" if delta < 0 else "same"
    deviation["direction"] = direction
    deviation["severity"] = (
        "minor" if z_abs < 3 else "moderate" if z_abs < 5 else "major"
    )
    return deviation


def _measurement_threshold_key(component, feature):
    parts = feature.split("__")
    if len(parts) == 3:
        if component == "location" and parts[1:] == ["raised_height", "median"]:
            return component, "raised_height"
        family = GENERATED_FAMILIES.get(parts[1])
        if family is not None and family.operation is not None:
            return component, parts[1]
    if component == "location":
        if feature == "dominant_other_wrist_distance":
            return "distance", "inter_wrist_distance"
        if feature == "dominant_other_middle_tip_distance":
            return "distance", "inter_middle_tip_distance"
        axis = feature.rsplit("_", 1)[-1]
        if axis not in {"x", "y"}:
            return None
        if feature.startswith("dominant_other_wrist_"):
            return "location", f"inter_hand_offset_{axis}"
        for side in ("dominant", "other"):
            for point in HAND_VERTICAL_LANDMARKS:
                prefix = f"{side}_{point}_"
                if axis == "y" and feature == f"{prefix}y":
                    return "location", f"shoulder_relative_{axis}"
                if point in {"wrist", "middle_tip"} and feature == f"{prefix}x":
                    return "location", f"shoulder_relative_{axis}"
            for point in ("wrist", "middle_tip"):
                prefix = f"{side}_{point}_"
                if feature in {
                    f"{prefix}{anchor}_{axis}"
                    for anchor in ("forehead", "nose", "eyes", "mouth", "chin")
                }:
                    return "location", f"face_relative_{axis}"
    if component == "orientation":
        if feature in {"dominant_elbow_angle", "other_elbow_angle"}:
            return "orientation", "elbow_angle"
        if feature in {
            "dominant_forearm_x",
            "dominant_forearm_y",
            "other_forearm_x",
            "other_forearm_y",
        }:
            return "orientation", "forearm_orientation"
    if component == "handshape" and feature.startswith(("dominant_", "other_")):
        if feature.endswith("_curvature"):
            return "handshape", "finger_curvature"
        if "_thumb_to_" in feature and feature.endswith("_mcp"):
            return "handshape", "thumb_distance"
    if component in {"movement", "trajectory"}:
        axis = feature.rsplit("_", 1)[-1]
        prefix = "velocity_" if component == "movement" else ""
        points = _TRAJECTORY_POINTS
        if axis in {"x", "y"} and feature in {
            f"{prefix}{hand}_{point}_{axis}"
            for hand in ("dominant", "other")
            for point in points
        }:
            if component == "movement":
                family = "wrist_velocity" if "_wrist_" in feature else "tip_velocity"
                return "velocity", f"{family}_{axis}"
            return "trajectory", f"displacement_{axis}"
    return None


def _hand_vertical_member_from_anchor_feature(feature):
    parts = feature.split("__")
    if (
        len(parts) != 3
        or parts[1] not in {"face_offset", "shoulder_offset", "torso_offset"}
        or parts[2] not in {"y", "median_y"}
    ):
        return None
    for side in ("dominant", "other"):
        for point in HAND_VERTICAL_LANDMARKS:
            member = f"{side}_{point}"
            if parts[0].startswith(f"{member}_"):
                return f"{member}_y"
    return None


def _unconfirmed_non_geometric_features(component, deviations, confirmed_features):
    return sorted(
        {
            item["feature"]
            for item in deviations
            if item.get("severity") == "major"
            and item.get("sustained_error_rate", 0.0) >= MIN_SUSTAINED_TIME_RATIO
            and item["feature"] not in confirmed_features
            and _measurement_threshold_key(component, item["feature"]) is None
        }
    )


def _assess_component_review(
    component,
    score,
    statistical_deviations,
    geometric_review,
    confirmed_features,
    metrics,
):
    review_features = {
        item["feature"]
        for item in statistical_deviations
        if item["feature"] not in confirmed_features
    }
    has_review = bool(review_features or geometric_review)
    high_outlier_rate = (
        metrics is not None and metrics["outlier_rate"] >= HIGH_OUTLIER_RATE_THRESHOLD
    )
    severe_unconfirmed = _unconfirmed_non_geometric_features(
        component, statistical_deviations, confirmed_features
    )

    reasons = []
    if has_review:
        reasons.append("needs_review")
    if high_outlier_rate:
        reasons.append("high_outlier_rate")
    if severe_unconfirmed:
        reasons.append("major_persistent_unconfirmed_non_geometric_deviation")
    if not reasons:
        return score, {}, high_outlier_rate

    return (
        score,
        {
            "fit_confidence": "low" if severe_unconfirmed else "medium",
            "review_reasons": reasons,
            **(
                {"unconfirmed_review_features": severe_unconfirmed}
                if severe_unconfirmed
                else {}
            ),
        },
        high_outlier_rate,
    )


def _sustained_geometry(mask, query_steps, minimum_steps, minimum_query_span):
    sustained = _keep_consecutive_runs(mask, minimum_steps)
    edges = np.flatnonzero(np.diff(np.r_[False, sustained, False]))
    for start, end in zip(edges[::2], edges[1::2]):
        if query_steps[end - 1] - query_steps[start] < minimum_query_span:
            sustained[start:end] = False
    return sustained


def _motion_window_runs(mask, window=5, required=3):
    """Keep local runs with at least three threshold crossings per five frames."""
    mask = np.asarray(mask, dtype=bool)
    active = np.zeros_like(mask)
    if len(mask) < window:
        return _keep_consecutive_runs(mask, required)
    for start in range(len(mask) - window + 1):
        stop = start + window
        if np.count_nonzero(mask[start:stop]) >= required:
            active[start:stop] = True
    return active


def _geometric_tolerance(rule, threshold_data):
    del rule
    threshold = (
        threshold_data.get("threshold")
        if isinstance(threshold_data, Mapping)
        else threshold_data
    )
    if (
        not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        return None
    return float(threshold)


def _geometric_severe_tolerance(threshold_data):
    if not isinstance(threshold_data, Mapping):
        return None
    threshold = threshold_data.get("severe_threshold")
    if not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
        return None
    return float(threshold)


def _physical_strength(delta, tolerance, rule, severe_tolerance=None):
    if severe_tolerance is not None and severe_tolerance > tolerance:
        denominator = severe_tolerance - tolerance
    else:
        denominator = tolerance * (rule.bad_multiplier - 1)
    return float(
        np.clip(
            (abs(delta) - tolerance) / denominator,
            0.0,
            1.0,
        )
    )


def _severity_label(strength):
    return (
        "major" if strength >= 2 / 3 else "moderate" if strength >= 1 / 3 else "minor"
    )


def _same_direction_runs(mask, delta, query_steps, minimum_steps, minimum_span):
    return _sustained_geometry(
        mask & (delta > 0), query_steps, minimum_steps, minimum_span
    ) | _sustained_geometry(
        mask & (delta < 0), query_steps, minimum_steps, minimum_span
    )


def _longest_true_run(mask, query_steps):
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    best_frames = 0
    best_span = 0.0
    for start, end in zip(edges[::2], edges[1::2]):
        frames = end - start
        span = float(query_steps[end - 1] - query_steps[start])
        if frames > best_frames or (frames == best_frames and span > best_span):
            best_frames = frames
            best_span = span
    return best_frames, best_span


def _hand_vertical_group_runs(
    z,
    deltas,
    indices,
    metadata,
    spread_by_feature,
    query_steps,
    quality,
    anchor_classes,
    pending_vertical_support,
):
    feature_columns = {
        metadata[index]["feature"]: column for column, index in enumerate(indices)
    }
    supported = {}
    diagnostics = {}
    minimum_steps = MIN_SUSTAINED_STEPS
    minimum_span = minimum_steps - 1
    for side in ("dominant", "other"):
        members = {}
        for point in HAND_VERTICAL_LANDMARKS:
            feature = f"{side}_{point}_y"
            column = feature_columns.get(feature)
            if column is None:
                continue
            threshold_data = spread_by_feature.get(feature)
            threshold = _geometric_tolerance(
                GENERATED_FAMILIES["shoulder_relative_y"].threshold,
                threshold_data,
            )
            if (
                threshold is None
                or _tracking_coverage_for_error({}, feature, quality) < MIN_COVERAGE
            ):
                continue
            values = deltas[:, column]
            valid = np.isfinite(z[:, column]) & np.isfinite(query_steps)
            members[feature] = (
                column,
                threshold_data,
                valid & (np.abs(values) > threshold),
            )

        if len(members) < HAND_VERTICAL_MIN_LANDMARKS:
            continue
        direction_runs = []
        largest_overlap = 0
        largest_primary_overlap = 0
        longest_run = 0
        longest_span = 0.0
        for direction in (-1, 1):
            primary_masks = {
                feature: candidate & (direction * deltas[:, column] > 0)
                for feature, (column, _, candidate) in members.items()
            }
            corroborating_masks = {}
            for feature in members:
                pending = [
                    mask
                    for _, mask, sign in pending_vertical_support.get(feature, ())
                    if sign == direction
                ]
                corroborating_masks[feature] = (
                    np.logical_or.reduce(pending)
                    if pending
                    else np.zeros(len(query_steps), dtype=bool)
                )
            masks = {
                feature: primary_masks[feature] | corroborating_masks[feature]
                for feature in members
            }
            count = np.sum(np.stack(list(masks.values())), axis=0)
            primary_count = np.sum(np.stack(list(primary_masks.values())), axis=0)
            largest_primary_overlap = max(
                largest_primary_overlap, int(np.max(primary_count))
            )
            qualifying = (count >= HAND_VERTICAL_MIN_LANDMARKS) & (primary_count >= 1)
            largest_overlap = max(largest_overlap, int(np.max(count)))
            run_frames, run_span = _longest_true_run(qualifying, query_steps)
            if run_frames > longest_run or (
                run_frames == longest_run and run_span > longest_span
            ):
                longest_run, longest_span = run_frames, run_span
            direction_runs.append(
                (
                    masks,
                    primary_masks,
                    corroborating_masks,
                    direction,
                    _sustained_geometry(
                        qualifying,
                        query_steps,
                        minimum_steps,
                        minimum_span,
                    ),
                )
            )
        pending_features = set()
        for _, _, _, direction, run in direction_runs:
            for entries in pending_vertical_support.values():
                for pending_feature, pending_mask, pending_sign in entries:
                    if (
                        pending_feature.startswith(f"{side}_")
                        and pending_sign == direction
                        and np.logical_and(pending_mask, run).any()
                    ):
                        pending_features.add(pending_feature)
        for feature, (column, threshold_data, candidate) in members.items():
            anchor_data = anchor_classes.get(feature)
            semantic_mismatch = np.zeros_like(candidate)
            if anchor_data is not None:
                actual_class, reference_class = anchor_data
                semantic_mismatch = (
                    (actual_class != "unknown")
                    & (reference_class != "unknown")
                    & (actual_class != reference_class)
                )
            diagnostics[feature] = {
                "group": f"hand_vertical:{side}",
                "required_landmarks": HAND_VERTICAL_MIN_LANDMARKS,
                "max_same_direction_landmarks": largest_overlap,
                "minimum_primary_landmarks": 1,
                "max_primary_landmarks": largest_primary_overlap,
                "required_consecutive_frames": minimum_steps,
                "observed_consecutive_frames": longest_run,
                "required_query_span": minimum_span,
                "observed_query_span": round(longest_span, 3),
                "semantic_anchor_mismatch_frames": int(
                    np.count_nonzero(candidate & semantic_mismatch)
                ),
                "corroborating_pending_features": sorted(pending_features),
            }
        for feature in members:
            for _, primary_masks, _, _, run in direction_runs:
                active = primary_masks[feature] & run
                if active.any():
                    supported[feature] = (
                        supported.get(feature, np.zeros_like(active)) | active
                    )
    return supported, diagnostics


def _raised_hand_phase(height, valid):
    """Find a sustained upper position followed by a lower terminal position."""
    if not (valid[0] and valid[-1]) or valid.mean() < MIN_COVERAGE:
        return None
    excursion = GENERATED_FAMILIES["raised_height"].threshold.minimum_delta
    high = np.percentile(height[valid], 20)  # Image y increases downwards.
    if height[-1] - high < excursion:
        return None
    raised = _keep_consecutive_runs(
        valid & (height <= high + excursion / 2), MIN_SUSTAINED_STEPS
    )
    if not raised.any():
        return None
    release = np.arange(len(height)) > np.flatnonzero(raised)[-1]
    return raised, release


def _raised_height_strength(
    delta,
    valid,
    raised,
    query_steps,
    duration,
    query_length,
    spread,
    feature,
    residuals,
    sustained,
):
    # Intervals carry source time. Repeated DTW steps have zero weight.
    widths = np.diff(query_steps)
    active = raised[1:] & raised[:-1] & np.isfinite(widths) & (widths > 0)
    tracked = active & valid[1:] & valid[:-1]
    if not tracked.any() or widths[tracked].sum() < MIN_COVERAGE * widths[active].sum():
        return 0.0
    offsets = (delta[1:] + delta[:-1]) / 2
    order = np.argsort(offsets[tracked])
    weights = np.cumsum(widths[tracked][order])
    median = offsets[tracked][order][np.searchsorted(weights, weights[-1] / 2)]
    key = f"{feature}__raised_height__median"
    if residuals is not None:
        residuals[key] = abs(float(median))
    if key not in spread or median <= 0 or not duration or query_length <= 1:
        return 0.0
    rule = GENERATED_FAMILIES["raised_height"].threshold
    threshold_data = spread[key]
    tol = _geometric_tolerance(rule, threshold_data)
    if tol is None:
        return 0.0
    above = raised & valid & (delta > tol)
    run = _sustained_geometry(
        above,
        query_steps,
        MIN_SUSTAINED_STEPS,
        rule.minimum_seconds * (query_length - 1) / duration,
    )
    if not (run & sustained).any():
        return 0.0
    return _physical_strength(
        median, tol, rule, _geometric_severe_tolerance(threshold_data)
    )


def _corroborated_finger_strengths(curves, query_steps, minimum_steps, minimum_span):
    """Score only the severity shared by distinct fingers of the same hand."""
    result = {}
    by_hand_direction = {}
    for feature, sign, curve in curves:
        side = feature.split("_", 1)[0]
        by_hand_direction.setdefault((side, sign), []).append((feature, curve))
    for fingers in by_hand_direction.values():
        for group in combinations(fingers, HANDSHAPE_CORROBORATION_FINGERS):
            joint = np.minimum.reduce([curve for _, curve in group])
            for level in np.unique(joint[joint >= 2 / 3])[::-1]:
                if _sustained_geometry(
                    joint >= level, query_steps, minimum_steps, minimum_span
                ).any():
                    for name, _ in group:
                        result[name] = max(result.get(name, 0.0), float(level))
                    break
    return result


def _motion_peer_runs(feature, columns, deltas, z, spread, rule, tolerance, query_steps,
                      minimum_steps, minimum_span):
    """Find another tracked point crossing its own bound on the same hand and axis."""
    hand = feature.removeprefix("velocity_").split("_", 1)[0]
    axis = feature[-1]
    prefix = "velocity_" if feature.startswith("velocity_") else ""
    column = columns[feature]
    primary = deltas[:, column]
    measured = np.isfinite(query_steps) & np.isfinite(z[:, column]) & (np.abs(primary) > tolerance)
    runs = {}
    for point in _TRAJECTORY_POINTS:
        peer = f"{prefix}{hand}_{point}_{axis}"
        if peer == feature or peer not in columns:
            continue
        bound = _geometric_tolerance(rule, spread.get(peer))
        if bound is None:
            continue
        other = columns[peer]
        delta = deltas[:, other]
        overlap = measured & np.isfinite(z[:, other]) & (np.abs(delta) > bound)
        overlap &= np.sign(delta) == np.sign(primary)
        sustained = _same_direction_runs(overlap, primary, query_steps, minimum_steps, minimum_span)
        if sustained.any():
            runs[peer] = sustained
    return runs


def _geometric_deviations(
    component,
    z,
    actual,
    reference,
    spread_by_feature,
    indices,
    names,
    metadata,
    *,
    query_steps,
    query_length,
    duration,
    quality,
    residuals=None,
    strengths=None,
    corroborated=None,
    reference_valid=None,
    face_support=None,
    anchor_classes=None,
    pending_vertical_support=None,
    wrist_phase_fit=None,
):
    confirmed = []
    review = []
    finger_curves = []
    columns = {metadata[index]["feature"]: col for col, index in enumerate(indices)}
    deltas = actual - reference
    minimum_steps = max(
        MIN_SUSTAINED_STEPS, int(np.ceil(len(z) * MIN_SUSTAINED_TIME_RATIO))
    )
    anchor_classes = anchor_classes or {}
    pending_vertical_support = pending_vertical_support or {}
    vertical_group_runs = {}
    vertical_group_diagnostics = {}
    if component == "location":
        vertical_group_runs, vertical_group_diagnostics = _hand_vertical_group_runs(
            z,
            deltas,
            indices,
            metadata,
            spread_by_feature,
            query_steps,
            quality,
            anchor_classes,
            pending_vertical_support,
        )
    phases = {}
    if component == "location":
        for side in ("dominant", "other"):
            tip = columns.get(f"{side}_middle_tip_y")
            if tip is not None:
                mask = (
                    np.isfinite(reference[:, tip])
                    if reference_valid is None
                    else reference_valid[:, tip]
                )
                phases[side] = _raised_hand_phase(reference[:, tip], mask)
    for column, index in enumerate(indices):
        feature = metadata[index]["feature"]
        key = _measurement_threshold_key(component, feature)
        if key is None:
            continue
        _, measurement = key
        rule = GENERATED_FAMILIES[measurement].threshold
        minimum_query_span = MIN_SUSTAINED_STEPS - 1
        if duration is not None and duration > 0:
            minimum_query_span = max(
                minimum_query_span, rule.minimum_seconds * (query_length - 1) / duration
            )
        delta = deltas[:, column]
        valid = np.isfinite(z[:, column]) & np.isfinite(query_steps)
        coverage = _tracking_coverage_for_error({}, feature, quality)
        if component == "orientation":
            side = feature.split("_", 1)[0]
            coverage = min(
                coverage, quality["coverage"].get(f"{side}_arm_present", 0.0)
            )

        if measurement.startswith("face_relative_"):
            # Compare hand-to-face offsets around an expected close approach.
            paired = columns.get(feature[:-1] + ("x" if feature.endswith("y") else "y"))
            if paired is None:
                continue
            reference_distance = np.hypot(reference[:, column], reference[:, paired])
            valid &= np.isfinite(z[:, paired]) & (
                reference_distance <= FACE_REFERENCE_MAX_DISTANCE
            )
        if residuals is not None and coverage >= MIN_COVERAGE and valid.any():
            residuals[feature] = float(np.percentile(np.abs(delta[valid]), 90))
        threshold_data = spread_by_feature.get(feature)
        tolerance = _geometric_tolerance(rule, threshold_data)
        if tolerance is None:
            continue
        phase = (
            phases.get(feature.split("_", 1)[0])
            if measurement == "shoulder_relative_y"
            else None
        )
        if phase is not None:
            # A hand returning a little earlier can already be at its template end height.
            # A drop beyond the normal return envelope remains eligible.
            raised, release = phase
            reached_height = valid & raised & (np.abs(delta) <= tolerance)
            if (
                reference_valid is None or reference_valid[-1, column]
            ) and _sustained_geometry(
                reached_height, query_steps, minimum_steps, minimum_query_span
            ).any():
                valid &= ~(
                    release
                    & (delta > 0)
                    & (actual[:, column] <= reference[-1, column] + tolerance)
                )
        exceeds = valid & (np.abs(delta) > tolerance)
        if component == "movement":
            exceeds = _motion_window_runs(exceeds, window=5, required=3)
        supported = exceeds
        motion_peers = {}
        paired_run = tip_run = np.zeros_like(exceeds)
        if measurement == "shoulder_relative_y":
            # Group support is found before the natural-return exemption above;
            # keep only frames where this feature itself still exceeds.
            supported = vertical_group_runs.get(feature, np.zeros_like(exceeds)) & exceeds
        elif component in {"movement", "trajectory"}:
            motion_peers = _motion_peer_runs(
                feature, columns, deltas, z, spread_by_feature, rule, tolerance,
                query_steps, minimum_steps, minimum_query_span,
            )
            if motion_peers:
                supported = np.logical_or.reduce(list(motion_peers.values()))
            elif "_wrist_" not in feature:
                supported = np.zeros_like(exceeds)
        if measurement == "shoulder_relative_x" or (
            measurement.startswith("displacement_") and "_middle_tip_" in feature and not motion_peers
        ):
            # A shift of the whole hand should move both points on the same axis.
            peer = (
                feature.replace("_wrist_", "_middle_tip_")
                if "_wrist_" in feature
                else feature.replace("_middle_tip_", "_wrist_")
            )
            support_column = columns.get(peer)
            if support_column is not None:
                peer_delta = deltas[:, support_column]
                peer_threshold_data = spread_by_feature.get(peer)
                peer_tolerance = _geometric_tolerance(rule, peer_threshold_data)
                if peer_tolerance is None:
                    supported = (
                        exceeds if "wrist" in feature else np.zeros_like(exceeds)
                    )
                    peer_valid = np.zeros_like(exceeds)
                else:
                    peer_valid = np.isfinite(z[:, support_column])
                peer_valid = np.isfinite(z[:, support_column])
                same_direction = peer_valid & (np.sign(delta) == np.sign(peer_delta))
                if peer_tolerance is not None:
                    supported = (
                        exceeds & same_direction & (np.abs(peer_delta) > peer_tolerance)
                    )
                    if "wrist" in feature:
                        # Keep a sustained wrist path as reduced-confidence
                        # evidence when the peer is tracked but does not corroborate.
                        supported = exceeds
                seconds_to_steps = (query_length - 1) / duration if duration else 0.0
                if "_middle_tip_" in feature and peer_tolerance is not None:
                    # A fingertip can follow the wrong path even when the wrist
                    # barely moves. Reject strong motion in the opposite direction.
                    opposite = (np.sign(delta) != np.sign(peer_delta)) & (
                        np.abs(peer_delta) > peer_tolerance
                    )
                    tip_only = (
                        valid
                        & peer_valid
                        & ~opposite
                        & (np.abs(delta) > TIP_ONLY_TOLERANCE_FACTOR * tolerance)
                    )
                    tip_run = _same_direction_runs(
                        tip_only,
                        delta,
                        query_steps,
                        minimum_steps,
                        max(minimum_query_span, TIP_ONLY_SECONDS * seconds_to_steps),
                    )
            else:
                # A missing peer lowers confidence but does not erase sustained wrist evidence.
                if "wrist" not in feature:
                    supported = np.zeros_like(exceeds)
        sustained = (
            paired_run
            | tip_run
            | _same_direction_runs(
                supported, delta, query_steps, minimum_steps, minimum_query_span
            )
        )
        phase_strength = 0.0
        if phase is not None and coverage >= MIN_COVERAGE:
            phase_strength = _raised_height_strength(
                delta,
                valid,
                phase[0],
                query_steps,
                duration,
                query_length,
                spread_by_feature,
                feature,
                residuals,
                sustained,
            )
        if not (exceeds.any() or sustained.any()):
            continue
        is_confirmed = sustained.any() and coverage >= MIN_COVERAGE
        measured_steps = sustained if sustained.any() else exceeds
        if component in {"movement", "trajectory"}:
            measured_steps = measured_steps & valid & (np.abs(delta) > tolerance)
        if not measured_steps.any():
            continue
        # A short downward tail can be hand release after the sign. Keep it
        # for review unless another tracked point or phase supports the error.
        # Use input time because DTW may repeat or stretch template steps.
        possible_release = False
        if (
            is_confirmed and component == "movement" and query_length > 1
            and feature in {"velocity_dominant_wrist_y", "velocity_other_wrist_y"}
        ):
            last_step = query_length - 1
            times = query_steps[measured_steps]
            possible_release = bool(
                times.min() >= 0.80 * last_step
                and times.max() >= last_step - 1
                and np.all(delta[measured_steps] > 0)
                and np.all(actual[measured_steps, column] > 0)
                and not np.any(reference[measured_steps, column] < -tolerance)
                and not motion_peers
            )
        steps = np.flatnonzero(measured_steps)
        step = int(steps[np.argmax(np.abs(delta[steps]))])
        item = _temporal_deviation(
            z[step : step + 1, column : column + 1],
            actual[step : step + 1, column : column + 1],
            reference[step : step + 1, column : column + 1],
            [index],
            names,
            metadata,
        )
        item["time_step"] = step
        peers_at_step = sorted(peer for peer, mask in motion_peers.items() if mask[step])
        if peers_at_step:
            item["motion_peer_features"] = peers_at_step
        if (
            is_confirmed and wrist_phase_fit and duration and query_length > 1
            and feature in {
                "velocity_dominant_wrist_x",
                "velocity_dominant_wrist_y",
                "dominant_wrist_x",
                "dominant_wrist_y",
            }
        ):
            # Match a native-time phase to real, signed threshold crossings.
            # Window padding and duplicated DTW steps cannot supply support.
            axis = 0 if feature.endswith("_x") else 1
            relative_time = query_steps / (query_length - 1)
            signed_crossings = valid & (np.sign(delta[step]) * delta > tolerance)
            phase_count = wrist_phase_fit["phase_count"]
            for phase in wrist_phase_fit["phases"]:
                if not phase.get("direction_reliable", True) or phase["distance"] <= phase["applied_tolerance"]:
                    continue
                number = phase["phase"]
                start = (number - 0.5) / (phase_count + 1)
                end = (number + 0.5) / (phase_count + 1)
                in_phase = (relative_time >= start) & (relative_time <= end)
                phase_run = _sustained_geometry(
                    signed_crossings & in_phase, query_steps, minimum_steps, minimum_query_span
                )
                if not phase_run[step]:
                    continue
                observed = np.array([phase["actual_xy"][axis]])
                expected = np.array([phase["reference_xy"][axis]])
                resolution = STD_MIN_V2[V2_TRAJECTORY_INDICES[axis]]
                if component == "movement":
                    resolution = resolution * (phase_count + 1) / duration
                motion, loss = _motion_vector_loss(observed, expected, resolution)
                if (observed[0] - expected[0]) * delta[step] > 0 and loss > motion / 2:
                    item["supporting_wrist_phase"] = number
                    break
        if possible_release and "supporting_wrist_phase" not in item:
            is_confirmed = False
            item["review_reason"] = "possible_terminal_hand_release"
        _annotate_deviation(item)
        scoring_tolerance = tolerance
        if paired_run[step]:
            scoring_tolerance = min(
                tolerance, max(SPATIAL_PEER_MINIMUM, SPATIAL_PEER_RATIO * tolerance)
            )
        severe_tolerance = _geometric_severe_tolerance(threshold_data)
        strength = _physical_strength(
            delta[step], scoring_tolerance, rule, severe_tolerance
        )
        observed_frames, observed_span = _longest_true_run(
            valid & (np.sign(delta) == np.sign(delta[step])) & exceeds,
            query_steps,
        )
        item["geometric_threshold"] = round(tolerance, 4)
        item["threshold_margin"] = round(abs(float(delta[step])) - tolerance, 4)
        item["threshold_source"] = (
            threshold_data.get("source", "legacy_numeric_threshold")
            if isinstance(threshold_data, Mapping)
            else "legacy_numeric_threshold"
        )
        item["measurement_layers"] = {
            "scale": {
                "reference": "nearest_body_reference",
                "unit": GENERATED_FAMILIES[measurement].unit,
            },
            "threshold": {"source": item["threshold_source"]},
            "anchor": {"strategy": "nearest_body_part_class"},
        }
        if isinstance(threshold_data, Mapping):
            item["threshold_signer_count"] = threshold_data.get("signer_count")
            item["severe_threshold"] = (
                round(severe_tolerance, 4) if severe_tolerance else None
            )
        item["required_consecutive_frames"] = minimum_steps
        item["observed_consecutive_frames"] = observed_frames
        item["required_query_span"] = round(minimum_query_span, 3)
        item["observed_query_span"] = round(observed_span, 3)
        group_diagnostic = vertical_group_diagnostics.get(feature)
        if group_diagnostic is not None:
            item["group_confirmation"] = group_diagnostic
            if group_diagnostic["corroborating_pending_features"]:
                item["corroborating_pending_features"] = group_diagnostic[
                    "corroborating_pending_features"
                ]
        anchor_data = anchor_classes.get(feature)
        if anchor_data is not None:
            observed_anchor, template_anchor = anchor_data
            item["semantic_anchor"] = {
                "observed": str(observed_anchor[step]),
                "template": str(template_anchor[step]),
                "changed": bool(observed_anchor[step] != template_anchor[step]),
            }
        if delta[step] > 0:
            strength = max(strength, phase_strength)
        item["severity"] = _severity_label(strength)
        side = feature.split("_", 1)[0]
        if (
            measurement.startswith("shoulder_relative_")
            and face_support
            and side in face_support
        ):
            # Check the signed position while independent face anchors are deviating.
            overlap = (
                sustained
                & (np.sign(delta) == np.sign(delta[step]))
                & face_support[side]
            )
            if _sustained_geometry(
                overlap, query_steps, minimum_steps, minimum_query_span
            ).any():
                item["face_anchor_supported"] = True
        if phase_strength > 0 and delta[step] > 0 and paired_run[step]:
            item["raised_phase_supported"] = True
        if is_confirmed:
            if (
                measurement == "finger_curvature"
                and corroborated is not None
                and duration
            ):
                sign = np.sign(delta[step])
                curve = np.clip(
                    (sign * delta - tolerance)
                    / (tolerance * (rule.bad_multiplier - 1)),
                    0,
                    1,
                )
                finger_curves.append((feature, sign, np.where(sustained, curve, 0.0)))
            if strengths is not None:
                strengths[item["feature"]] = strength
            confirmed.append(item)
        else:
            review.append(item)
    if finger_curves:
        span = max(
            MIN_SUSTAINED_STEPS - 1,
            (query_length - 1)
            * max(
                HANDSHAPE_CORROBORATION_RATIO,
                HANDSHAPE_CORROBORATION_SECONDS / duration,
            ),
        )
        corroborated.update(
            _corroborated_finger_strengths(
                finger_curves, query_steps, minimum_steps, span
            )
        )
    return confirmed, review


def _motion_timing_supported(deviation, duration, expected_duration):
    if duration is None:
        return False
    _, family, phase = deviation["feature"].split("__")
    if family != "phase_time" or phase not in {"early", "middle", "late"}:
        return False
    total_delta = duration - expected_duration
    floor = max(
        MOTION_TIMING_TOTAL_MINIMUM_SECONDS,
        MOTION_TIMING_TOTAL_MINIMUM_RATIO * expected_duration,
    )
    return abs(total_delta) >= floor and deviation["delta"] * total_delta > 0


def _generated_geometric_errors(
    observations, spread, query_steps, query_length, duration, residuals, support=None
):
    by_group = {}
    for observation in observations:
        family = GENERATED_FAMILIES[observation.family]
        group = family.component
        feature = observation.feature
        available = np.isfinite(observation.actual) & np.isfinite(observation.reference)
        minimum_steps = MIN_SUSTAINED_STEPS if observation.aligned else 1
        if available.sum() < minimum_steps:
            continue

        delta = observation.actual - observation.reference
        if residuals is not None:
            residuals.setdefault(group, {})[feature] = float(
                np.percentile(np.abs(delta[available]), 90)
            )
        threshold_data = spread.get(group, {}).get(feature)
        rule = family.threshold
        tolerance = _geometric_tolerance(rule, threshold_data)
        if tolerance is None:
            continue
        exceeds = available & (np.abs(delta) > tolerance)
        if observation.aligned:
            minimum_span = MIN_SUSTAINED_STEPS - 1
            if duration:
                minimum_span = max(
                    minimum_span, rule.minimum_seconds * (query_length - 1) / duration
                )
            exceeds = _sustained_geometry(
                exceeds & (delta > 0), query_steps, minimum_steps, minimum_span
            ) | _sustained_geometry(
                exceeds & (delta < 0), query_steps, minimum_steps, minimum_span
            )
        candidates = np.flatnonzero(exceeds)
        if not candidates.size:
            continue
        step = int(candidates[np.argmax(np.abs(delta[candidates]))])
        severe_tolerance = _geometric_severe_tolerance(threshold_data)
        threshold_source = (
            threshold_data.get("source", "legacy_numeric_threshold")
            if isinstance(threshold_data, Mapping)
            else "legacy_numeric_threshold"
        )
        threshold_signers = (
            threshold_data.get("signer_count")
            if isinstance(threshold_data, Mapping)
            else None
        )
        strength = _physical_strength(delta[step], tolerance, rule, severe_tolerance)
        item = _annotate_deviation(
            {
                "feature": feature,
                "reference": round(float(observation.reference[step]), 4),
                "actual": round(float(observation.actual[step]), 4),
                "delta": round(float(delta[step]), 4),
                "unit": family.unit,
                "z_score": round(
                    float(delta[step] / max(tolerance, np.finfo(float).eps)), 2
                ),
                "geometric_threshold": round(tolerance, 4),
                "threshold_margin": round(abs(float(delta[step])) - tolerance, 4),
                "threshold_source": threshold_source,
                "threshold_signer_count": threshold_signers,
                "severe_threshold": (
                    round(severe_tolerance, 4) if severe_tolerance is not None else None
                ),
            }
        )
        layers = measurement_layers(family)
        item["measurement_layers"] = {
            "scale": {
                "reference": layers["scale"].reference,
                "unit": layers["scale"].unit,
            },
            "threshold": {"source": threshold_source},
            "anchor": {"strategy": layers["anchor"].strategy},
        }
        if observation.aligned:
            item["time_step"] = step
        item["severity"] = _severity_label(strength)
        if support is not None:
            time_delta = delta if observation.aligned else observation.support_delta
            if time_delta is not None:
                sign = np.sign(delta[step])
                support[feature] = sign * time_delta > tolerance
        by_group.setdefault(group, []).append((item, strength))
    return by_group


def _cross_measurement(feature):
    name, _, suffix = feature.partition("__")
    side, _, point = name.partition("_")
    if side not in {"dominant", "other"}:
        return None
    if suffix.startswith("face_distance__"):
        for anchor in (
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "mouth",
        ):
            if point.endswith("_" + anchor):
                return "face_distance", side, point[: -(len(anchor) + 1)], anchor
    if (
        point.startswith("thumb_to_")
        and point.endswith("_mcp")
        and (not suffix or suffix == "handshape_median__median")
    ):
        return "thumb_distance", side, "thumb", point.removeprefix("thumb_to_")
    return None


def _cross_confirmations(
    candidates, support, query_steps, query_length, duration, *, face_support=None
):
    if duration is None or duration <= 0:
        return {}
    grouped = {}
    for items in candidates.values():
        for item, strength in items:
            feature = item["feature"]
            identity = _cross_measurement(feature)
            if identity is not None and strength > 0 and feature in support:
                family, side, point, anchor = identity
                sign = np.sign(item["delta"])
                grouped.setdefault((family, side, sign), []).append(
                    (item, strength, point, anchor)
                )

    confirmed = {}
    for (family, side, _), entries in grouped.items():
        face = family == "face_distance"
        minimum = CROSS_FACE_MIN_PAIRS if face else CROSS_THUMB_MIN_PAIRS
        minimum_delta = CROSS_FACE_MIN_DELTA if face else CROSS_THUMB_MIN_DELTA
        rule = GENERATED_FAMILIES[family].threshold
        if len({(point, anchor) for _, _, point, anchor in entries}) < minimum:
            continue
        minimum_seconds = (
            max(rule.minimum_seconds, CROSS_FACE_MIN_SECONDS)
            if face
            else rule.minimum_seconds
        )
        query_span = max(
            MIN_SUSTAINED_STEPS - 1, minimum_seconds * (query_length - 1) / duration
        )
        masks = np.stack([support[item["feature"]] for item, _, _, _ in entries])
        best = {}
        for start in range(len(query_steps) - MIN_SUSTAINED_STEPS + 1):
            for stop in range(start + MIN_SUSTAINED_STEPS - 1, len(query_steps)):
                interval = query_steps[start : stop + 1]
                if not np.isfinite(interval).all():
                    break
                if interval[-1] - interval[0] < query_span:
                    continue
                distinct = {}
                for active, (item, strength, point, anchor) in zip(
                    masks[:, start : stop + 1].all(axis=1), entries
                ):
                    pair = (point, anchor)
                    if active and (
                        pair not in distinct or strength > distinct[pair][1]
                    ):
                        distinct[pair] = (item, strength)
                if (
                    len(distinct) >= minimum
                    and len({anchor for _, anchor in distinct}) >= 2
                    and (not face or len({point for point, _ in distinct}) >= 2)
                    and np.median([abs(item["delta"]) for item, _ in distinct.values()])
                    >= max(rule.minimum_delta, minimum_delta)
                ):
                    if face and face_support is not None:
                        shared = np.logical_and.reduce(
                            [support[item["feature"]] for item, _ in distinct.values()]
                        )
                        face_support.setdefault(side, np.zeros_like(shared))
                        face_support[side] |= _sustained_geometry(
                            shared, query_steps, MIN_SUSTAINED_STEPS, query_span
                        )
                    if len(distinct) > len(best):
                        best = distinct
                # The shortest valid window has the most possible support.
                break

        if best:
            group_strength = float(
                np.median([strength for _, strength in best.values()])
            )
            for item, _ in best.values():
                confirmed[item["feature"]] = group_strength
    return confirmed


def _trajectory_summary_supported(item):
    """Confirm strong, speed-invariant wrist trajectory defects (frozen or reversed strokes)."""
    feature = item.get("feature", "")
    threshold = float(item.get("geometric_threshold") or 0.0)
    if threshold <= 0:
        return False
    delta = float(item.get("delta") or 0.0)
    actual = float(item.get("actual") or 0.0)
    reference = float(item.get("reference") or 0.0)
    if "__path_length__" in feature or "__amplitude__" in feature:
        return reference > 0 and actual < 0.25 * reference and abs(delta) >= threshold
    if "__phase_order__" in feature:
        return (
            actual * reference < 0
            and abs(reference) >= 0.35
            and abs(actual) >= 0.35
            and abs(delta) >= 1.35 * threshold
        )
    return False


def _feedback_evidence(group, items, baseline, cross_strengths, fingers):
    """Return features eligible for a correction, independently of display top_k."""
    if baseline and baseline.get("bad_threshold_reliable"):
        return {item["feature"] for item in items}
    supported = set(cross_strengths) | set(fingers)
    thresholds = (baseline or {}).get("feature_thresholds", {})
    extreme = {}
    orientation_by_side = {}
    for item in items:
        feature = item["feature"]
        threshold = float(item.get("geometric_threshold") or 0.0)
        ratio = abs(float(item.get("delta") or 0.0)) / threshold if threshold > 0 else 0.0
        run_frames = int(item.get("observed_consecutive_frames", 0))
        if group == "movement":
            is_phase_timing = "__phase_time__" in feature
            if (
                item.get("supporting_wrist_phase")
                or (item.get("motion_peer_features") and ratio >= 1.75 and run_frames >= 4)
                or ("wrist" in feature and ratio >= 2.2 and run_frames >= 4)
                or (is_phase_timing and ratio >= 3.0)
            ):
                supported.add(feature)
        elif group == "trajectory":
            if (
                (item.get("supporting_wrist_phase") and ratio >= 1.5)
                or _trajectory_summary_supported(item)
                or (item.get("motion_peer_features") and ratio >= 2.2 and run_frames >= 5)
                or ("wrist" in feature and ratio >= 2.2 and run_frames >= 5)
            ):
                supported.add(feature)
        elif group == "orientation":
            side = feature.split("_", 1)[0]
            if ratio >= 2.5 and run_frames >= 5:
                supported.add(feature)
            elif ratio >= 1.65:
                orientation_by_side.setdefault(side, []).append(feature)
        group_confirmation = item.get("group_confirmation", {})
        if (
            group_confirmation.get("required_landmarks", HAND_VERTICAL_MIN_LANDMARKS)
            <= group_confirmation.get("max_same_direction_landmarks", 0)
            and group_confirmation.get("minimum_primary_landmarks", 1)
            <= group_confirmation.get("max_primary_landmarks", 0)
            and group_confirmation.get(
                "required_consecutive_frames", MIN_SUSTAINED_STEPS
            )
            <= group_confirmation.get("observed_consecutive_frames", 0)
            and (
                ratio >= 1.30
                or item.get("face_anchor_supported")
                or (item.get("semantic_anchor") or {}).get("changed")
            )
        ):
            supported.add(feature)
        if item.get("raised_phase_supported") or item.get("face_anchor_supported"):
            supported.add(feature)
        bound = thresholds.get(feature, {}).get("bad_abs_z")
        if bound is None or abs(item["z_score"]) <= bound:
            continue
        interpretation = _error_group_for_deviation(item, group)
        if interpretation:
            side = feature.removeprefix("velocity_").split("_", 1)[0]
            key = (side, *interpretation[:4])
            extreme.setdefault(key, []).append(feature)
    for side_features in orientation_by_side.values():
        if len(side_features) >= 2:
            supported.update(side_features)
    for features in extreme.values():
        if len({_feature_evidence_key(f, group) for f in features}) >= 2:
            supported.update(features)
    return supported


def _error_group_identity(interpretation, feature):
    identity = _cross_measurement(feature)
    return (*interpretation[:-1], identity[:2] if identity else None)


def _error_group_for_deviation(deviation, component):
    feature = deviation["feature"].lower()
    base_feature = (
        feature[len("velocity_") :] if feature.startswith("velocity_") else feature
    )
    tokens = base_feature.split("_")
    delta = float(deviation.get("delta", 0.0))
    anchors = {"forehead", "nose", "eyes", "mouth", "chin"}
    axis = tokens[-1] if tokens[-1] in {"x", "y"} else None
    is_velocity = feature.startswith("velocity_")

    generated_key = feature.split("__")
    family = (
        GENERATED_FAMILIES.get(generated_key[1]) if len(generated_key) == 3 else None
    )
    if family is not None and family.operation == "phase_time":
        body_part = "sign"
        measurement_type = "movement_timing"
        reference_body_part = None
    elif (cross := _cross_measurement(feature)) is not None and cross[
        0
    ] == "thumb_distance":
        body_part = "hand"
        measurement_type = "handshape"
        reference_body_part = None
    elif family is not None and family.references:
        body_part = "hands" if family.references == "other_hand" else "hand"
        reference_body_part = {
            "face": "face",
            "other_hand": "other_hand",
            "shoulder": None,
            "torso": "torso",
        }[family.references]
        measurement_type = {
            "face": "hand_face_relation",
            "other_hand": "hand_to_hand_relation",
            "shoulder": "shoulder_relative_position",
            "torso": "shoulder_relative_position",
        }[family.references]
        suffix = generated_key[-1].removeprefix("median_")
        axis = suffix if suffix in {"x", "y"} else None
    elif tokens[0] in {"dominant", "other"} and any(
        anchor in tokens for anchor in anchors
    ):
        body_part = "hand"
        measurement_type = "hand_face_relation"
        reference_body_part = "face"
    elif base_feature.startswith("pose_"):
        if not any(point in tokens for point in ("wrist", "elbow")):
            return None
        body_part = "arm"
        measurement_type = "movement_velocity" if is_velocity else "arm_posture"
        reference_body_part = None
    elif "elbow" in tokens or "forearm" in tokens:
        body_part = "arm"
        measurement_type = "movement_velocity" if is_velocity else "arm_posture"
        reference_body_part = None
    elif base_feature.startswith("dominant_other_"):
        body_part = "hands"
        measurement_type = (
            "movement_velocity" if is_velocity else "hand_to_hand_relation"
        )
        reference_body_part = "other_hand"
    elif base_feature.startswith(("dominant_", "other_")):
        body_part = "hand"
        if is_velocity or component == "movement":
            measurement_type = "movement_velocity"
        elif component == "trajectory":
            measurement_type = "trajectory"
        elif component == "handshape":
            measurement_type = "handshape"
        elif component == "orientation":
            measurement_type = "orientation"
        else:
            measurement_type = "shoulder_relative_position"
        reference_body_part = None
    elif component in {"movement", "trajectory"} and "wrist" in tokens:
        body_part = "hand"
        measurement_type = (
            "movement_velocity" if component == "movement" else "trajectory"
        )
        reference_body_part = None
    elif component == "duration":
        body_part = "sign"
        measurement_type = "duration"
        reference_body_part = None
    else:
        return None

    if axis:
        dimension = "horizontal" if axis == "x" else "vertical"
        if measurement_type == "movement_velocity":
            if axis == "x":
                direction = "more_rightward" if delta > 0 else "more_leftward"
            else:
                direction = "more_downward" if delta > 0 else "more_upward"
        elif axis == "x":
            direction = "right" if delta > 0 else "left" if delta < 0 else "same"
        else:
            direction = _vertical_position_direction(feature, delta)
    elif measurement_type in {"duration", "movement_timing"}:
        dimension = "duration"
        direction = "longer" if delta > 0 else "shorter" if delta < 0 else "same"
    elif measurement_type in {"handshape", "orientation"}:
        if (
            measurement_type == "handshape"
            and (cross := _cross_measurement(feature)) is not None
        ):
            dimension = "thumb_configuration"
            direction = "farther" if delta > 0 else "closer" if delta < 0 else "same"
        else:
            dimension = measurement_type
            direction = (
                "increased" if delta > 0 else "decreased" if delta < 0 else "same"
            )
    elif measurement_type == "arm_posture":
        dimension = "posture"
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "same"
    else:
        dimension = "distance" if "distance" in tokens else "movement"
        if dimension == "distance":
            direction = "farther" if delta > 0 else "closer" if delta < 0 else "same"
        else:
            direction = (
                "increased" if delta > 0 else "decreased" if delta < 0 else "same"
            )

    evidence_tokens = tokens[:-1] if axis else tokens
    if evidence_tokens and evidence_tokens[0] == "velocity":
        evidence_tokens = evidence_tokens[1:]
    if measurement_type == "hand_face_relation":
        evidence_tokens = [token for token in evidence_tokens if token not in anchors]
    if evidence_tokens and evidence_tokens[-1] == "local":
        evidence_tokens = evidence_tokens[:-1]
    evidence_unit = "_".join(evidence_tokens)
    return (
        body_part,
        dimension,
        direction,
        measurement_type,
        reference_body_part,
        evidence_unit,
    )


def _tracking_coverage_for_error(component_data, feature, quality):
    coverage = quality.get("coverage", {})
    base_feature = (
        feature[len("velocity_") :] if feature.startswith("velocity_") else feature
    )
    if base_feature.startswith("dominant_other_"):
        keys = (
            "dominant_hand_present",
            "other_hand_present",
            "both_hands_present",
        )
    elif base_feature.startswith("dominant_") and any(
        anchor in base_feature
        for anchor in ("_forehead_", "_nose_", "_eyes_", "_mouth_", "_chin_")
    ):
        keys = ("dominant_hand_present", "face_anchors_present")
    elif base_feature.startswith("other_") and any(
        anchor in base_feature
        for anchor in ("_forehead_", "_nose_", "_eyes_", "_mouth_", "_chin_")
    ):
        keys = ("other_hand_present", "face_anchors_present")
    elif base_feature.startswith("dominant_"):
        keys = ("dominant_hand_present",)
    elif base_feature.startswith("other_"):
        keys = ("other_hand_present",)
    elif base_feature.startswith("pose_"):
        keys = ("pose_present",)
    else:
        keys = ()
    values = [
        float(coverage[key])
        for key in keys
        if key in coverage
        and isinstance(coverage[key], (int, float))
        and np.isfinite(coverage[key])
    ]
    if values:
        return min(values)

    metric_coverage = component_data.get("scoring_metrics", {}).get("tracking_coverage")
    if isinstance(metric_coverage, (int, float)) and np.isfinite(metric_coverage):
        return float(np.clip(metric_coverage, 0.0, 1.0))
    return 0.0


def _coincident_arm_velocity_features(evidence):
    supported = set()
    for side in ("left", "right"):
        wrist = f"velocity_pose_{side}_wrist_y"
        elbow = f"velocity_pose_{side}_elbow_y"
        if wrist in evidence and elbow in evidence:
            wrist_step = evidence[wrist].get("time_step")
            elbow_step = evidence[elbow].get("time_step")
            if (
                wrist_step is not None
                and elbow_step is not None
                and abs(wrist_step - elbow_step) < MIN_SUSTAINED_STEPS
            ):
                supported.update((wrist, elbow))
    return supported


def _summarize_error_groups(
    components,
    review_candidates,
    quality,
    *,
    confirmed_only=False,
    cross_strengths=None,
    motion_review_only=False,
):
    """Group evidence for feedback while retaining its confirmation status."""
    grouped = {}
    grouped_components = {}
    grouped_units = {}
    candidates = {}
    for component, component_data in components.items():
        if motion_review_only:
            continue
        for deviation in component_data.get("deviations", []):
            key = (component, deviation.get("feature"), deviation.get("time_step"))
            candidates[key] = deviation
    for candidate in review_candidates:
        component = candidate.get("component")
        if motion_review_only and (
            candidate.get("status") != "needs_review"
            or candidate.get("reason") not in {
                "geometric_candidate_pending_corroboration",
                "geometric_threshold_exceeded_without_sufficient_support",
            }
            or candidate.get("geometric_threshold") is None
            or candidate.get("time_step") is None
        ):
            continue
        if component in components:
            key = (component, candidate.get("feature"), candidate.get("time_step"))
            if candidates.get(key, {}).get("status") != "possible_error":
                candidates[key] = candidate

    for (component, feature, _), deviation in candidates.items():
        if not feature or deviation.get("status", "needs_review") not in {
            "needs_review",
            "possible_error",
        }:
            continue
        if confirmed_only and deviation.get("status") != "possible_error":
            continue
        interpretation = _error_group_for_deviation(deviation, component)
        if interpretation is None:
            continue
        (
            body_part,
            dimension,
            direction,
            measurement_type,
            reference_body_part,
            evidence_unit,
        ) = interpretation
        key = _error_group_identity(interpretation, feature)
        evidence = grouped.setdefault(key, {})
        grouped_components.setdefault(key, set()).add((component, feature))
        grouped_units.setdefault(key, set()).add(evidence_unit)
        current = evidence.get(feature)
        if current is None or abs(float(deviation.get("z_score", 0.0))) > abs(
            float(current.get("z_score", 0.0))
        ):
            evidence[feature] = deviation

    severity_rank = {"minor": 0, "moderate": 1, "major": 2}
    summaries = []
    for key, evidence in grouped.items():
        body_part, dimension, direction, measurement_type, reference_body_part, _ = key
        evidence_units = grouped_units[key]
        evidence_components = grouped_components[key]
        statuses = {item.get("status", "needs_review") for item in evidence.values()}
        if (
            body_part == "arm"
            and dimension == "vertical"
            and measurement_type == "movement_velocity"
            and "possible_error" not in statuses
            and all(feature.startswith("velocity_pose_") for feature in evidence)
        ):
            supported = _coincident_arm_velocity_features(evidence)
            if not supported:
                continue
            evidence = {feature: evidence[feature] for feature in supported}
            evidence_components = {
                pair for pair in evidence_components if pair[1] in supported
            }
            evidence_units = supported

        features = sorted(evidence)
        if len(evidence_units) < 2 and not (confirmed_only or motion_review_only):
            continue
        component_names = {component for component, _ in evidence_components}
        component_data = [components[name] for name in component_names]
        coverage = min(
            _tracking_coverage_for_error(
                components[name],
                feature,
                quality,
            )
            for name, feature in evidence_components
        )
        independent_feature_support = (
            1.0 if confirmed_only else min(len(evidence_units) / 2.0, 1.0)
        )
        calibration_reliable = bool(component_data) and all(
            item.get("error_threshold_reliable", False) for item in component_data
        )
        calibration_factor = 1.0 if calibration_reliable else 0.5
        confidence = coverage * independent_feature_support * calibration_factor
        if confirmed_only:
            confidence_basis = (
                "sustained_geometric_threshold_and_tracking"
                if calibration_reliable
                else "sustained_geometric_threshold_and_tracking_with_unreliable_calibration"
            )
        elif calibration_reliable:
            confidence_basis = "tracking_and_distinct_landmark_support"
        else:
            confidence_basis = "tracking_and_distinct_landmark_support_discounted_for_unreliable_calibration"
        supported_strengths = [
            cross_strengths[feature]
            for feature in features
            if cross_strengths and feature in cross_strengths
        ]
        if supported_strengths:
            confidence = min(confidence, CROSS_ERROR_CONFIDENCE)
            calibration_reliable = False
            confidence_basis = (
                "coincident_cross_measurement_support_pending_external_validation"
            )
            severity = _severity_label(max(supported_strengths))
        else:
            severity = max(
                (item.get("severity", "minor") for item in evidence.values()),
                key=lambda value: severity_rank.get(value, 0),
            )
        summaries.append(
            {
                "body_part": body_part,
                "dimension": dimension,
                "direction": direction,
                "measurement_type": measurement_type,
                "severity": severity,
                "evidence_features": features,
                "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 2),
                "confidence_basis": confidence_basis,
                "calibration_reliable": calibration_reliable,
                "status": (
                    "possible_error" if "possible_error" in statuses else "needs_review"
                ),
            }
        )
        motion_peers = {peer for item in evidence.values() for peer in item.get("motion_peer_features", ())}
        phase_support = [item for item in evidence.values() if item.get("supporting_wrist_phase")]
        if motion_peers or phase_support or motion_review_only:
            summary = summaries[-1]
            summary["evidence_features"] = sorted(set(features) | motion_peers)
            if motion_review_only:
                summary["component"] = next(iter(component_names))
                summary["confidence_basis"] = "motion_geometry_and_vector_mismatch_pending_confirmation"
            else:
                summary["confidence_basis"] = (
                    "coincident_same_direction_motion_landmarks" if motion_peers
                    else "sustained_velocity_and_unwarped_wrist_phase"
                )
            summary["observations"] = [
                {field: item[field] for field in (
                    "feature", "time_step", "reference", "actual", "unit", "geometric_threshold",
                    "motion_peer_features", "supporting_wrist_phase", "observed_consecutive_frames",
                    "required_consecutive_frames", "reason",
                ) if field in item}
                for item in evidence.values()
                if all(field in item for field in ("time_step", "actual", "reference"))
            ]
            if phase_support:
                summary["supporting_wrist_phases"] = sorted({item["supporting_wrist_phase"] for item in phase_support})
        if reference_body_part is not None:
            summaries[-1]["reference_body_part"] = reference_body_part

    measurement_priority = {
        "shoulder_relative_position": 0,
        "hand_face_relation": 1,
        "arm_posture": 2,
        "hand_to_hand_relation": 3,
        "handshape": 4,
        "orientation": 5,
        "movement_velocity": 6,
        "trajectory": 7,
        "movement_timing": 8,
        "duration": 9,
    }
    summaries.sort(
        key=lambda item: (
            measurement_priority.get(item["measurement_type"], 99),
            -severity_rank.get(item["severity"], 0),
            -item["confidence"],
            item["body_part"],
            item["dimension"],
            item["direction"],
        )
    )
    return summaries


def _feedback_message(error):
    measurement = error["measurement_type"]
    direction = error["direction"]
    if measurement in {"trajectory", "movement_velocity"} and error.get("observations"):
        observation = max(error["observations"], key=lambda item: abs(item["actual"] - item["reference"]))
        axis = "ngang" if error["dimension"] == "horizontal" else "dọc"
        quantity = "Vận tốc" if measurement == "movement_velocity" else "Độ dịch chuyển"
        if error.get("status") == "needs_review":
            return (
                f"Cần xem lại {quantity.lower()} theo trục {axis} ở bước {observation['time_step']}. "
                f"Giá trị đo được {observation['actual']:g}, mẫu {observation['reference']:g}."
            )
        return (
            f"{quantity} theo trục {axis} của tay lệch mẫu ở bước {observation['time_step']}. "
            f"Giá trị đo được {observation['actual']:g}, mẫu {observation['reference']:g}."
        )
    if error["dimension"] == "thumb_configuration":
        return (
            "Thử mở ngón cái ra thêm như trong mẫu."
            if direction == "closer"
            else "Thử đưa ngón cái gần các ngón còn lại hơn như trong mẫu."
        )
    if measurement == "shoulder_relative_position" and direction in {"lower", "higher"}:
        return (
            "Thử nâng bàn tay lên gần độ cao trong mẫu."
            if direction == "lower"
            else "Thử hạ bàn tay xuống gần độ cao trong mẫu."
        )
    if measurement == "hand_face_relation" and error["dimension"] == "distance":
        return (
            "Thử đưa bàn tay gần mặt hơn."
            if direction == "farther"
            else "Thử đưa bàn tay ra xa mặt hơn."
        )
    if measurement == "handshape" and all(
        f.endswith("_curvature") for f in error["evidence_features"]
    ):
        return (
            "Thử duỗi các ngón tay thêm như trong mẫu."
            if direction == "increased"
            else "Thử gập các ngón tay thêm như trong mẫu."
        )
    return {
        "handshape": "Đối chiếu hình bàn tay với mẫu.",
        "orientation": "Đối chiếu hướng bàn tay với mẫu.",
        "trajectory": "Đối chiếu đường đi của bàn tay với mẫu.",
        "movement_velocity": "Đối chiếu tốc độ di chuyển của tay với mẫu.",
        "movement_timing": "Đối chiếu nhịp của từng pha chuyển động với mẫu.",
        "arm_posture": "Đối chiếu tư thế cánh tay với mẫu.",
        "hand_to_hand_relation": "Đối chiếu vị trí hai tay với nhau trong mẫu.",
        "hand_face_relation": "Đối chiếu vị trí bàn tay so với mặt trong mẫu.",
        "shoulder_relative_position": "Đối chiếu vị trí bàn tay so với vai trong mẫu.",
        "duration": "Đối chiếu thời lượng động tác với mẫu.",
    }[measurement]


def _learner_corrections(errors, location_evidence):
    """Attach a coincident face-distance finding to the same hand's position correction."""
    anchored = {
        item["feature"]
        for item in location_evidence
        if item.get("face_anchor_supported")
    }
    corrections = list(errors)
    for relation in errors:
        if (
            relation["measurement_type"] != "hand_face_relation"
            or relation["dimension"] != "distance"
        ):
            continue
        hands = {f.split("_", 1)[0] for f in relation["evidence_features"]}
        positions = [
            e
            for e in errors
            if e["measurement_type"] == "shoulder_relative_position"
            and any(
                f in anchored and f.split("_", 1)[0] in hands
                for f in e["evidence_features"]
            )
        ]
        if len(positions) == 1:
            positions[0].setdefault("supporting_measurements", []).append(relation)
            corrections.remove(relation)
    for error in corrections:
        error["feedback_vi"] = _feedback_message(error)
    return corrections


def _apply_confirmed_error_scores(
    components,
    errors,
    confirmed_evidence,
    strengths_by_group,
    corroborated_fingers=None,
):
    eligible = {
        (
            error["body_part"],
            error["dimension"],
            error["direction"],
            error["measurement_type"],
            error.get("reference_body_part"),
            (
                identity[:2]
                if (identity := _cross_measurement(error["evidence_features"][0]))
                else None
            ),
        ): error["confidence"]
        for error in errors
        if error["status"] == "possible_error"
        and error["confidence"] >= SCORE_ERROR_MIN_CONFIDENCE
    }
    for group, deviations in confirmed_evidence.items():
        component = components[group]
        if component["score"] is None:
            continue
        strengths = strengths_by_group.get(group, {})
        impacts = {}
        for item in deviations:
            interpretation = _error_group_for_deviation(item, group)
            if interpretation is None or item["status"] != "possible_error":
                continue
            feature = item["feature"]
            confidence = eligible.get(
                _error_group_identity(interpretation, feature), 0.0
            )
            impact = strengths.get(feature, 0.0) * confidence
            if group == "handshape" and confidence and corroborated_fingers:
                shared_strength = corroborated_fingers.get(feature, 0.0)
                if shared_strength > 0:
                    impact = max(impact, shared_strength)
            if impact > 0:
                measurement = interpretation[3]
                family = _AGGREGATION_FAMILIES.get(measurement, measurement)
                families = component.setdefault("family_confidence", {})
                families[family] = max(families.get(family, 0.0), confidence)
                impacts[feature] = max(impacts.get(feature, 0.0), impact)
        if not impacts:
            continue

        ranked_impacts = sorted(impacts.items(), key=lambda pair: pair[1], reverse=True)
        penalties = [
            SCORE_ERROR_COMPONENT_CAP_DROP * impact * (1.0 if rank == 0 else 0.5)
            for rank, (_, impact) in enumerate(ranked_impacts)
        ]
        combined_penalty = min(100.0, sum(penalties))
        strongest_feature = ranked_impacts[0][0]
        cap = max(0.0, 100.0 - combined_penalty)
        fit = component.get("template_fit_score", component["score"])
        score = min(fit, cap)
        component["score"] = round(score, 1)
        # Preserve the report field as the observed drop due to the cap.
        component["core_penalty"] = round(fit - score, 2)
        for item in component["deviations"]:
            if (
                item["feature"] == strongest_feature
                and item["status"] == "possible_error"
            ):
                item["core_penalty"] = component["core_penalty"]
                break
    return None


# Related measurements share one vote even when several components report them.
_AGGREGATION_FAMILIES = {
    "trajectory": "spatial",
    "shoulder_relative_position": "spatial",
    "hand_face_relation": "spatial",
    "hand_to_hand_relation": "spatial",
    "arm_posture": "spatial",
    "movement_velocity": "timing",
    "movement_timing": "timing",
    "duration": "timing",
}


def _family_score_cap(components, weights):
    confidences = {}
    for group, weight in weights.items():
        if weight <= 0:
            continue
        for family, confidence in (
            components[group].get("family_confidence", {}).items()
        ):
            confidences[family] = max(confidences.get(family, 0.0), confidence)
    cap = 100.0
    # Full-confidence families use the original 15, 15, 10 point increments.
    # Each increment is discounted by its own family's strongest evidence.
    for confidence, previous, following in zip(
        sorted(confidences.values(), reverse=True),
        CONFIRMED_COMPONENT_SCORE_CAPS,
        CONFIRMED_COMPONENT_SCORE_CAPS[1:],
    ):
        cap -= confidence * (previous - following)
    return confidences, round(cap, 2)


def aggregate_v2_score(components, weights):
    """Combine component scores with a confidence-weighted family cap."""
    scores = [components[group]["score"] for group in weights]
    if any(score is None for score in scores):
        return None
    weighted_average = float(np.average(scores, weights=list(weights.values())))
    _, cap = _family_score_cap(components, weights)
    return round(min(weighted_average, cap), 1)


def _top_temporal_deviations(
    z,
    actual,
    reference,
    feature_indices,
    names,
    feature_metadata,
    top_k,
    *,
    inclusive=False,
    feature_thresholds=None,
):
    candidates_by_feature = {}
    absolute = np.abs(z)
    for local_feature, feature_index in enumerate(feature_indices):
        feature_key = feature_metadata[feature_index]["feature"]
        feature = (names or {}).get(feature_index, feature_key)
        threshold = (
            feature_thresholds.get(feature_key, {}).get("review_abs_z", 2.0)
            if feature_thresholds
            else 2.0
        )
        nonzero = absolute[:, local_feature] > 0
        exceeds_threshold = nonzero & (
            absolute[:, local_feature] >= threshold
            if inclusive
            else absolute[:, local_feature] > threshold
        )
        for time_index in np.flatnonzero(exceeds_threshold):
            deviation = _temporal_deviation(
                z[time_index : time_index + 1, local_feature : local_feature + 1],
                actual[time_index : time_index + 1, local_feature : local_feature + 1],
                reference[
                    time_index : time_index + 1, local_feature : local_feature + 1
                ],
                [feature_index],
                names,
                feature_metadata,
            )
            deviation["time_step"] = int(time_index)
            deviation = _annotate_deviation(deviation)
            current = candidates_by_feature.get(feature)
            if current is None or abs(deviation["z_score"]) > abs(current["z_score"]):
                candidates_by_feature[feature] = deviation
    candidates = list(candidates_by_feature.values())
    candidates.sort(key=lambda item: abs(item["z_score"]), reverse=True)
    return candidates[:top_k]


def _quality_report(sequence, schema_version, source_flags=None):
    if schema_version != SCHEMA_VERSION_V2 or not len(sequence):
        return {"coverage": {}, "warnings": []}
    quality_names = {
        "dominant_hand_present": _V2_LAYOUT.presence.start,
        "other_hand_present": _V2_LAYOUT.presence.start + 1,
        "pose_present": _V2_LAYOUT.presence.start + 2,
        "lips_present": _V2_LAYOUT.presence.start + 3,
        "dominant_local_frame_valid": V2_MASK_START,
        "other_local_frame_valid": V2_MASK_START + 1,
        "dominant_arm_present": V2_MASK_START + 2,
        "other_arm_present": V2_MASK_START + 3,
        "both_hands_present": V2_MASK_START + 4,
        "face_anchors_present": V2_MASK_START + 5,
    }
    flags = sequence[:, list(quality_names.values())] > 0.5
    if source_flags is not None:
        flags = np.asarray(source_flags)
        if (
            flags.ndim != 2
            or not len(flags)
            or flags.shape[1] != len(quality_names)
            or flags.dtype != bool
        ):
            raise ValueError("Invalid source_quality_flags")
    coverage = {
        name: round(float(value), 3)
        for name, value in zip(quality_names, flags.mean(axis=0))
    }
    warnings = [
        {"code": "low_tracking_coverage", "feature": name, "coverage": value}
        for name, value in coverage.items()
        if value < MIN_COVERAGE
    ]
    return {"coverage": coverage, "warnings": warnings}


def _missing_component(group, reason, **details):
    return {"component": group, "reason": reason, **details}


def _empty_detection(use, sequence, schema_version, top_k, reason="no_hand"):
    missing = [_missing_component(group, reason) for group in use]
    return {
        "score": None,
        "status": "insufficient_data",
        "status_label": _status_label("insufficient_data"),
        "dtw_distance": None,
        "components": {
            group: {
                "score": None,
                "deviations": [],
                "status": "insufficient_data",
                "status_label": _status_label("insufficient_data"),
            }
            for group in use
        },
        "review_candidates": [],
        "errors": [] if schema_version == SCHEMA_VERSION_V2 else [reason],
        "tracking_issue": reason,
        "feedback_status": "insufficient_data",
        "required_components": list(use),
        "missing_required_components": missing,
        "quality": _quality_report(sequence, schema_version),
        "deviation_policy": {
            "selection": "largest_absolute_z_score",
            "max_items_per_component": top_k,
            "distinct_features_only": True,
            "minimum_consecutive_steps": MIN_SUSTAINED_STEPS,
            "minimum_sustained_time_ratio": MIN_SUSTAINED_TIME_RATIO,
            "bad_percentile": BAD_PERCENTILE,
            "minimum_independent_features": (
                1 if schema_version == SCHEMA_VERSION_V2 else 2
            ),
            "minimum_tracking_coverage": MIN_COVERAGE,
            "minimum_independent_signers_for_error": (
                0 if schema_version == SCHEMA_VERSION_V2 else BAD_THRESHOLD_MIN_SIGNERS
            ),
            "core_penalty_cap": (
                SCORE_ERROR_COMPONENT_CAP_DROP
                if schema_version == SCHEMA_VERSION_V2
                else CORE_PENALTY_CAP
            ),
            "core_penalty_saturation_rate": CORE_PENALTY_SATURATION_RATE,
            "error_confidence": "heuristic_0_to_1_not_calibrated_probability",
            "curvature_scoring": "range_normalized_distance",
            "curvature_range": [FINGER_CURVATURE_MIN, FINGER_CURVATURE_MAX],
            "unconfirmed_review_confidence": "low",
            "high_outlier_rate_threshold": HIGH_OUTLIER_RATE_THRESHOLD,
            "full_confidence_family_score_caps": list(CONFIRMED_COMPONENT_SCORE_CAPS),
        },
    }


"""
1. Kiểm tra dữ liệu đầu vào.
2. Lấy template của chữ cần đánh giá (J hoặc Z).
3. Căn chỉnh chuỗi chuyển động bằng DTW.
4. Tính mức độ sai lệch của từng nhóm đặc trưng.
5. Xác định đặc trưng bị sai lệch nhiều nhất.
6. Tính điểm cho từng nhóm và điểm tổng thể.
7. Trả về kết quả đánh giá cùng thông tin lỗi.
"""


# hàm chính thực hiện phát hiện và đánh giá lỗi chuyển động
def detect_errors(
    x,  # chuỗi đặc trưng động tác người dùng
    target,  # kí hiệu
    templates,
    names=None,  # tên cho đặc trưng
    use=None,
    duration_seconds=None,  # thời gian thực hiện động tác
    movement_features=None,  # đặc trưng chuyển động
    top_k=5,
    *,
    calibration=None,
    include_metrics=False,
    include_feature_statistics=False,
    geometric_residuals=None,
    geometric_hits=None,
    experimental_generated=False,
    profile_caps=None,
):
    """Compare a sample against a DTW-aligned schema-matched label template.

    ``x`` may be the feature matrix or a sample mapping containing ``features``,
    ``duration_seconds``, and ``movement_features``. Pass per-component
    ``calibration`` for the target to enable calibrated V2 scores. The legacy
    ``profile_caps`` argument is accepted and cleared but no longer used.
    """
    if profile_caps is not None:
        profile_caps.clear()
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if target not in templates["labels"].tolist():
        raise KeyError(target)
    schema_version = int(templates.get("schema_version", SCHEMA_VERSION))
    if schema_version not in _FEATURE_COUNTS:
        raise ValueError("Phiên bản schema template không được hỗ trợ")
    input_handedness = None
    if isinstance(x, Mapping) and x.get("handedness") is not None:
        input_handedness = str(x["handedness"]).strip().lower()
        if input_handedness not in HANDEDNESS_CLASSES:
            raise ValueError("handedness phải là left, right hoặc unknown")
    if use is None:
        use = (
            (
                "handshape",
                "orientation",
                "location",
                "trajectory",
                "movement",
                "duration",
            )
            if schema_version == SCHEMA_VERSION_V2
            else ("handshape", "orientation", "location", "movement", "duration")
        )
    if not use:
        raise ValueError("use phải chứa ít nhất một nhóm đặc trưng")
    if calibration is None:
        calibration = templates.get("scoring_calibration", {}).get(target)
    calibration = calibration if schema_version == SCHEMA_VERSION_V2 else None
    groups = _GROUPS[schema_version]
    groups_with_duration = _GROUPS_WITH_DURATION[schema_version]
    feature_metadata = _FEATURES[schema_version]
    group_weights = _WEIGHTS[schema_version]
    movement_metadata = _MOVEMENT_FEATURES[schema_version]
    unknown_groups = set(use) - set(groups_with_duration)
    if unknown_groups:
        raise ValueError(
            f"Nhóm đặc trưng chưa được hỗ trợ: {', '.join(sorted(unknown_groups))}"
        )

    # kiểm tra dữ liệu đầu vào
    sequence, duration_seconds, movement_features = _extract_sample_input(
        x, duration_seconds, movement_features, schema_version
    )
    has_hand = True
    if schema_version == SCHEMA_VERSION_V2 and sequence.shape[0]:
        presence_indices = (
            _V2_LAYOUT.presence.start,
            _V2_LAYOUT.presence.start + 1,
        )
        has_hand = bool((sequence[:, presence_indices] > 0.5).any())
    if sequence.shape[0] == 0 or not np.isfinite(sequence).all() or not has_hand:
        return _empty_detection(use, sequence, schema_version, top_k)
    if (
        schema_version == SCHEMA_VERSION
        and "duration" in use
        and duration_seconds is None
    ):
        raise ValueError("duration_seconds cần có khi chấm nhóm duration")
    if schema_version == SCHEMA_VERSION and not np.isfinite(movement_features).all():
        return _empty_detection(use, sequence, schema_version, top_k)

    # lấy template tương ứng và chữ cần đánh giá
    label_index = templates["labels"].tolist().index(target)
    geometric_spread = templates.get("geometric_spread", {}).get(target, {})
    reference = templates["means"][label_index]
    if schema_version == SCHEMA_VERSION_V2:
        sequence = bound_v2_curvature(sequence)
        reference = bound_v2_curvature(reference)
    std = templates["stds"][label_index]
    # căn chỉnh chuỗi đầu vào bằng DTW
    alignment_scale = np.maximum(std, _STD_MINS[schema_version][None, :])
    missing = []
    dtw_distance = None
    trajectory_observations = None
    generated_errors = {}
    generated_support = {}
    pending_vertical_support = {}
    anchor_classes = {}
    face_support = {}
    cross_strengths = {}
    trajectory_diagnostics = None
    wrist_vectors = None
    landmark_fits = {}
    if schema_version == SCHEMA_VERSION_V2:
        sample_valid = _feature_validity(
            sequence, x.get("feature_validity") if isinstance(x, Mapping) else None
        )
        source_valid = np.asarray(
            x.get("source_feature_validity", sample_valid)
            if isinstance(x, Mapping)
            else sample_valid
        )
        if (
            source_valid.ndim != 2
            or source_valid.shape[1] != sequence.shape[1]
            or source_valid.dtype != bool
            or not len(source_valid)
        ):
            raise ValueError("Invalid source_feature_validity")
        source_coverage = _column_coverage(source_valid)
        template_has_validity = all(
            key in templates
            for key in (
                "sample_counts",
                "valid_counts",
                "required_features",
                "movement_valid_counts",
            )
        )
        if template_has_validity:
            sample_count = int(templates["sample_counts"][label_index])
            signer_counts = templates.get("signer_counts")
            signer_count = (
                int(signer_counts[label_index])
                if signer_counts is not None
                and int(templates.get("template_statistics_version", 1)) >= 2
                else sample_count
            )
            signer_count = signer_count or sample_count
            minimum = max(min(2, signer_count), int(np.ceil(signer_count * 0.5)), 1)
            if "wrist_phase_reference" in templates:
                wrist_vectors = _wrist_phase_vectors(sequence, sample_valid, duration_seconds)
            required = templates["required_features"][label_index]
            reference_valid = (
                templates["valid_counts"][label_index] >= minimum
            ) & required
            aligned, aligned_valid, distance, query_steps = _align_observations(
                sequence,
                reference,
                alignment_scale,
                sample_valid & required,
                reference_valid,
                return_query_steps=True,
            )
            if aligned_valid.any():
                dtw_distance = distance
            z = np.where(aligned_valid, (aligned - reference) / std, np.nan)
            reference_coverage = _column_coverage(reference_valid)
            aligned_coverage = _column_coverage(aligned_valid)
            trajectory_indices = GROUPS_V2["trajectory"]
            trajectory_aligned, trajectory_valid, trajectory_distance, trajectory_steps = (
                _align_observations(
                    sequence,
                    reference,
                    alignment_scale,
                    sample_valid & required,
                    reference_valid,
                    return_query_steps=True,
                    band_ratio=0.20,
                )
            )
            actual_trajectory = _relative_to_first_valid(
                trajectory_aligned[:, trajectory_indices],
                trajectory_valid[:, trajectory_indices],
            )
            reference_trajectory = _relative_to_first_valid(
                reference[:, trajectory_indices],
                reference_valid[:, trajectory_indices],
            )
            trajectory_z = np.where(
                trajectory_valid[:, trajectory_indices],
                (actual_trajectory - reference_trajectory) / std[:, trajectory_indices],
                np.nan,
            )
            trajectory_observations = (
                trajectory_z,
                actual_trajectory,
                reference_trajectory,
                trajectory_valid[:, trajectory_indices],
                trajectory_steps,
            )
            for component_name in _WRIST_PHASE_GROUPS:
                if component_name in use:
                    landmark_fits[component_name] = _landmark_motion_fit(
                        trajectory_aligned, reference, trajectory_valid & reference_valid, component_name, std
                    )
            trajectory_diagnostics = {
                "alignment": "dtw_band_constrained",
                "band_ratio": 0.20,
                "constrained_dtw_distance": round(float(trajectory_distance), 4),
            }
    else:
        aligned, dtw_distance = _align_to_template(sequence, reference, alignment_scale)
        z = (
            aligned - reference
        ) / std  # Tính Z-score cho từng đặc trưng tại từng frame.
    if schema_version == SCHEMA_VERSION_V2 and template_has_validity:
        selected = {
            feature
            for group, features in geometric_spread.items()
            if group in use
            for feature in features
            if "__" in feature
        }
        if selected or geometric_residuals is not None or "location" in use:
            observations = list(
                generated_observations(
                    (sequence, sample_valid & required),
                    (aligned, aligned_valid),
                    (reference, reference_valid),
                    (duration_seconds, float(templates["duration_means"][label_index])),
                    {
                        metadata["feature"]: index
                        for index, metadata in feature_metadata.items()
                    },
                    use,
                    selected=None if geometric_residuals is not None else selected,
                )
            )
            geometric_observations = []
            for observation in observations:
                if observation.family == "anchor_class":
                    feature = (
                        observation.feature.removesuffix("__anchor_class__nearest")
                        + "_y"
                    )
                    anchor_classes[feature] = (
                        observation.actual,
                        observation.reference,
                    )
                else:
                    geometric_observations.append(observation)
            generated_errors = _generated_geometric_errors(
                geometric_observations,
                geometric_spread,
                query_steps,
                len(sequence),
                duration_seconds,
                geometric_residuals,
                support=generated_support,
            )
            cross_strengths = _cross_confirmations(
                generated_errors,
                generated_support,
                query_steps,
                len(sequence),
                duration_seconds,
                face_support=face_support,
            )
    result = {
        "components": {},
        "status": "ok",
        "status_label": _status_label("ok"),
        "handedness": {
            "input": input_handedness or "unknown",
            "template_counts": (
                {
                    str(side): int(count)
                    for side, count in zip(
                        templates.get("handedness_classes", HANDEDNESS_CLASSES),
                        templates["handedness_counts"][label_index],
                    )
                }
                if "handedness_counts" in templates
                else None
            ),
        },
        "review_candidates": [],
        "errors": [],
        "dtw_distance": round(dtw_distance, 4) if dtw_distance is not None else None,
        "required_components": list(use),
        "missing_required_components": missing,
        "quality": _quality_report(
            sequence,
            schema_version,
            x.get("source_quality_flags") if isinstance(x, Mapping) else None,
        ),
        "deviation_policy": {
            "selection": "largest_absolute_z_score",
            "max_items_per_component": top_k,
            "distinct_features_only": True,
            "minimum_consecutive_steps": MIN_SUSTAINED_STEPS,
            "minimum_sustained_time_ratio": MIN_SUSTAINED_TIME_RATIO,
            "bad_percentile": BAD_PERCENTILE,
            "minimum_independent_features": 2,
            "minimum_tracking_coverage": MIN_COVERAGE,
            "minimum_independent_signers_for_error": BAD_THRESHOLD_MIN_SIGNERS,
            "error_confidence": "heuristic_0_to_1_not_calibrated_probability",
            "curvature_scoring": "range_normalized_distance",
            "curvature_range": [FINGER_CURVATURE_MIN, FINGER_CURVATURE_MAX],
            "unconfirmed_review_confidence": "low",
            "high_outlier_rate_threshold": HIGH_OUTLIER_RATE_THRESHOLD,
            "full_confidence_family_score_caps": list(CONFIRMED_COMPONENT_SCORE_CAPS),
        },
    }

    if not experimental_generated:
        # A large total-duration change corroborates a same-direction shift in
        # a calibrated motion phase. Other generated families remain in review.
        expected_duration = float(templates["duration_means"][label_index])
        corroborated = {}
        for group, candidates in generated_errors.items():
            review = []
            for item, strength in candidates:
                if (
                    item["feature"] in cross_strengths
                    or _motion_timing_supported(item, duration_seconds, expected_duration)
                    or _trajectory_summary_supported(item)
                ):
                    corroborated.setdefault(group, []).append((item, strength))
                else:
                    review.append((item, strength))
                    member = _hand_vertical_member_from_anchor_feature(item["feature"])
                    support_mask = generated_support.get(item["feature"])
                    if member is not None and support_mask is not None:
                        pending_vertical_support.setdefault(member, []).append(
                            (
                                item["feature"],
                                support_mask,
                                int(np.sign(item["delta"])),
                            )
                        )
            candidates = review
            ranked = sorted(candidates, key=lambda pair: pair[1], reverse=True)
            result["review_candidates"].extend(
                {
                    **item,
                    "component": group,
                    "status": "needs_review",
                    "reason": "generated_measurement_pending_validation",
                }
                for item, _ in ranked[:top_k]
            )
        generated_errors = corroborated

    # đánh giá từng nhóm đặc trưng và tính điểm tổng thể
    if calibration:
        result["deviation_policy"]["selection"] = "clip_loo_percentile"
        result["deviation_policy"]["review_threshold"] = "per_feature_clip_loo_p90"
        if schema_version != SCHEMA_VERSION_V2:
            result["deviation_policy"]["error_threshold"] = "per_feature_loo_p99_5"
        result["deviation_policy"]["unreliable_score_fallback"] = (
            "p90_template_fit_then_confirmed_error_gate"
            if schema_version == SCHEMA_VERSION_V2
            else "p90_based_with_penalty_capped_at_20_points"
        )
        result["deviation_policy"]["error_threshold_reliable_components"] = [
            group
            for group in use
            if calibration.get(group, {}).get("bad_threshold_reliable", False)
        ]
        result["deviation_policy"]["calibrated_components"] = [
            group for group in use if group in calibration
        ]

    if schema_version == SCHEMA_VERSION_V2:
        result["deviation_policy"].update(
            error_threshold="sustained_geometry_with_corroboration_or_reliable_calibration",
            review_affects_component_score=False,
            wrist_phase_scoring="motion_weighted_signed_vector_agreement_and_positive_envelope",
            trajectory_path_scoring="signed_displacement_agreement_of_dominant_wrist_and_fingertips",
            movement_velocity_scoring="signed_velocity_agreement_of_dominant_wrist_and_fingertips",
            feedback_requires="reliable_calibration_or_corroborated_geometry",
            minimum_independent_features=1,
            minimum_independent_signers_for_error=0,
        )

    confirmed_evidence = {}
    physical_strengths = {}
    corroborated_fingers = {}
    for group in use:
        if group == "duration":
            if duration_seconds is None:
                missing.append(_missing_component(group, "missing_duration"))
                continue
            mean = float(templates["duration_means"][label_index])
            std_duration = max(
                float(templates["duration_stds"][label_index]), DURATION_STD_MIN
            )
            z_duration = (duration_seconds - mean) / std_duration
            baseline = calibration.get(group) if calibration else None
            feature_thresholds = (
                baseline.get("feature_thresholds", {}) if baseline else {}
            )
            review_threshold = feature_thresholds.get("duration", {}).get(
                "review_abs_z", 2.0
            )
            deviation = []
            if abs(z_duration) > 0 and abs(z_duration) >= review_threshold:
                deviation.append(
                    _annotate_deviation(
                        {
                            "feature": "duration",
                            "reference": round(mean, 4),
                            "actual": round(duration_seconds, 4),
                            "delta": round(duration_seconds - mean, 4),
                            "unit": "seconds",
                            "z_score": round(float(z_duration), 2),
                        }
                    )
                )
            duration_z = np.asarray([z_duration])
            metrics = _scoring_metrics(duration_z, duration_z)
            legacy_score = _score(duration_z)
            score = (
                _calibrated_score(metrics, baseline, penalize_local=True)
                if baseline
                else legacy_score
            )
            status = (
                "different_but_acceptable"
                if deviation or (baseline and score < 90.0)
                else "ok"
            )
            for item in deviation:
                item["status"] = "needs_review"
                result["review_candidates"].append(
                    {
                        **item,
                        "component": group,
                        "reason": "duration_deviation_without_independent_temporal_evidence",
                    }
                )
            score, review_metadata, high_outlier_rate = _assess_component_review(
                group,
                score,
                deviation,
                [],
                set(),
                metrics,
            )
            if high_outlier_rate and status == "ok":
                status = "different_but_acceptable"
            result["components"][group] = {
                "score": round(float(score), 1),
                "deviations": deviation,
                "status": status,
                "status_label": _status_label(status),
            }
            result["components"][group].update(review_metadata)
            if baseline:
                result["components"][group]["legacy_score"] = round(legacy_score, 1)
                result["components"][group]["template_fit_score"] = round(score, 1)
                result["components"][group]["error_threshold_reliable"] = bool(
                    baseline.get("bad_threshold_reliable", False)
                )
                result["components"][group]["score_calibration_mode"] = (
                    "signer_loo_p99_5"
                    if baseline.get("bad_threshold_reliable", False)
                    else "unreliable_p90_capped"
                )
                result["components"][group]["calibration_signer_count"] = int(
                    baseline.get("signer_count", 0)
                )
            if include_metrics:
                if include_feature_statistics:
                    metrics["feature_peak_abs_z"] = {"duration": abs(float(z_duration))}
                    metrics["component_peak_abs_z"] = abs(float(z_duration))
                result["components"][group]["scoring_metrics"] = metrics
            continue

        indices = groups[group]
        include_global_movement = group == "movement"
        if schema_version == SCHEMA_VERSION_V2:
            if not template_has_validity:
                missing.append(
                    _missing_component(group, "template_validity_unavailable")
                )
                continue
            required_indices = indices[required[indices]]
            if not required_indices.size:
                missing.append(
                    _missing_component(group, "insufficient_template_coverage")
                )
                continue
            checks = (
                ("insufficient_template_coverage", reference_coverage),
                ("insufficient_input_coverage", source_coverage),
                ("insufficient_aligned_coverage", aligned_coverage),
            )
            issue = next(
                (
                    (reason, coverage)
                    for reason, coverage in checks
                    if (coverage[required_indices] < MIN_COVERAGE).any()
                ),
                None,
            )
            if issue is not None:
                reason, coverage = issue
                affected = required_indices[coverage[required_indices] < MIN_COVERAGE]
                missing.append(
                    _missing_component(
                        group,
                        reason,
                        minimum_coverage=MIN_COVERAGE,
                        coverage=round(float(coverage[required_indices].min()), 4),
                        missing_features=[
                            feature_metadata[i]["feature"] for i in affected
                        ],
                    )
                )
                continue
            if group == "movement":
                transitions = source_valid[1:, required_indices]
                allowed_gap = int(np.ceil(len(transitions) * MAX_MOVEMENT_GAP))
                affected = [
                    i
                    for i in required_indices
                    if _longest_missing_run(source_valid[1:, i]) > allowed_gap
                ]
                if affected:
                    missing.append(
                        _missing_component(
                            group,
                            "movement_tracking_gap",
                            maximum_gap_frames=allowed_gap,
                            missing_features=[
                                feature_metadata[i]["feature"] for i in affected
                            ],
                        )
                    )
                    continue
                include_global_movement = (
                    duration_seconds is not None
                    and _movement_validity(source_valid).all()
                    and _movement_validity(sample_valid).all()
                    and np.isfinite(movement_features).all()
                    and (
                        templates["movement_valid_counts"][label_index] >= minimum
                    ).all()
                )
            indices = required_indices
        group_z = z[:, indices]
        group_actual = aligned[:, indices]
        group_reference = reference[:, indices]
        group_metadata = feature_metadata
        if group == "trajectory":
            trajectory_columns = np.searchsorted(GROUPS_V2["trajectory"], indices)
            group_z, group_actual, group_reference = (
                values[:, trajectory_columns] for values in trajectory_observations[:3]
            )
            group_valid = trajectory_observations[3][:, trajectory_columns]
            group_z = np.where(group_valid, group_z, np.nan)
            group_query_steps = trajectory_observations[4]
            group_metadata = dict(feature_metadata)
            for index in indices:
                group_metadata[index] = {
                    **feature_metadata[index],
                    "unit": "normalized_displacement_from_start",
                }
        scoring_group_z = _scoring_metric_deviations(
            group_z,
            group_actual,
            group_reference,
            indices,
            schema_version,
        )
        scored_z = group_z[np.isfinite(group_z)]
        global_z = np.empty(0)
        baseline = calibration.get(group) if calibration else None
        report_limit = len(indices) if baseline else top_k
        report_z = group_z
        feature_thresholds = baseline.get("feature_thresholds", {}) if baseline else {}
        contributions = {}
        core_rates = {}
        if schema_version == SCHEMA_VERSION_V2 and (baseline or include_metrics):
            other_hand_present = (
                result["quality"]["coverage"].get("other_hand_present", 0) > 0
            )
            roles = _feature_roles(indices, feature_metadata, other_hand_present)
            reliability = np.isfinite(group_z).mean(axis=0)
            feature_weights = roles * reliability
        if baseline:
            contributions, report_z, core_rates = _feature_contributions(
                group_z, indices, feature_weights, feature_metadata, feature_thresholds
            )
        deviations = []
        if include_global_movement:
            movement_mean = templates["movement_means"][label_index]
            movement_std = np.maximum(
                templates["movement_stds"][label_index], MOVEMENT_GLOBAL_STD_MIN
            )
            movement_z = (movement_features - movement_mean) / movement_std
            global_z = movement_z
            scored_z = np.concatenate([scored_z, movement_z])
            deviations.extend(
                _top_temporal_deviations(
                    report_z,
                    group_actual,
                    group_reference,
                    indices,
                    names,
                    group_metadata,
                    report_limit,
                    inclusive=bool(baseline),
                    feature_thresholds=feature_thresholds,
                )
            )
            for movement_index, movement_value in enumerate(movement_z):
                metadata = movement_metadata[movement_index]
                review_threshold = feature_thresholds.get(metadata["feature"], {}).get(
                    "review_abs_z", 2.0
                )
                if abs(movement_value) == 0 or abs(movement_value) < review_threshold:
                    continue
                scale = metadata.get("scale", 1.0)
                deviations.append(
                    _annotate_deviation(
                        {
                            "feature": metadata["feature"],
                            "reference": round(
                                float(movement_mean[movement_index] * scale), 4
                            ),
                            "actual": round(
                                float(movement_features[movement_index] * scale), 4
                            ),
                            "delta": round(
                                float(
                                    (
                                        movement_features[movement_index]
                                        - movement_mean[movement_index]
                                    )
                                    * scale
                                ),
                                4,
                            ),
                            "unit": metadata["unit"],
                            "z_score": round(float(movement_value), 2),
                        }
                    )
                )
            deviations.sort(key=lambda item: abs(item["z_score"]), reverse=True)
            deviations = deviations[:report_limit]
        else:
            deviations = _top_temporal_deviations(
                report_z,
                group_actual,
                group_reference,
                indices,
                names,
                group_metadata,
                report_limit,
                inclusive=bool(baseline),
                feature_thresholds=feature_thresholds,
            )

        legacy_score = _score(scored_z)
        group_score = legacy_score
        metrics = None
        if schema_version == SCHEMA_VERSION_V2 and (include_metrics or baseline):
            metrics = _weighted_scoring_metrics(
                scoring_group_z,
                feature_weights,
                global_z,
                outlier_z=group_z,
            )
            metrics["score_metric"] = (
                "range_normalized_curvature_and_z_other_features"
                if any(int(index) in _CURVATURE_FEATURES_V2 for index in indices)
                else "z"
            )
            if group == "handshape":
                index_curvature_column = next(
                    (
                        column
                        for column, index in enumerate(indices)
                        if feature_metadata[index]["feature"]
                        == "dominant_index_curvature"
                    ),
                    None,
                )
                if index_curvature_column is not None:
                    diagnostic = _index_curvature_diagnostic(
                        group_z[:, index_curvature_column],
                        group_actual[:, index_curvature_column],
                        group_reference[:, index_curvature_column],
                    )
                    if diagnostic is not None:
                        metrics["index_curvature_diagnostic"] = diagnostic
        elif include_metrics:
            metrics = _scoring_metrics(scored_z, group_z)
        if include_feature_statistics and metrics is not None:
            feature_peaks = {}
            for column, index in enumerate(indices):
                values = group_z[:, column]
                finite = np.abs(values[np.isfinite(values)])
                if finite.size:
                    feature = feature_metadata[index]["feature"]
                    feature_peaks[feature] = float(np.max(finite))
            for movement_index, movement_value in enumerate(global_z):
                feature_peaks[movement_metadata[movement_index]["feature"]] = abs(
                    float(movement_value)
                )
            metrics["feature_peak_abs_z"] = feature_peaks
            metrics["component_peak_abs_z"] = (
                max(feature_peaks.values()) if feature_peaks else 0.0
            )
        if baseline and metrics is not None:
            template_fit_score = _calibrated_score(
                metrics, baseline, penalize_local=True
            )
            core_indices = set(indices[roles >= 1.0])
            scoring_core_rates = {
                index: rate
                for index, rate in core_rates.items()
                if index in core_indices
            }
            core_penalty = 0.0
            legacy_core_penalties = {}
            if schema_version != SCHEMA_VERSION_V2:
                core_penalty, legacy_core_penalties = _soft_core_penalty(
                    scoring_core_rates, feature_metadata, names, group
                )
            group_score = max(0.0, template_fit_score - core_penalty)
            names_by_index = {
                (names or {}).get(index, feature_metadata[index]["feature"]): value
                for index, value in contributions.items()
            }
            index_by_name = {
                (names or {}).get(index, feature_metadata[index]["feature"]): index
                for index in scoring_core_rates
            }
            for item in deviations:
                contribution = names_by_index.get(item["feature"], 0.0)
                item["contribution"] = round(contribution, 4)
                index = index_by_name.get(item["feature"])
                if index in scoring_core_rates:
                    item["sustained_error_rate"] = round(core_rates[index], 4)
                if index in legacy_core_penalties:
                    item["core_penalty"] = round(legacy_core_penalties[index], 2)
            statistical_deviations = list(deviations)
            deviations.sort(key=lambda item: item["contribution"], reverse=True)
            deviations = deviations[:top_k]
        else:
            template_fit_score = None
            statistical_deviations = list(deviations)

        motion_fit = None
        phase_fit = None
        if group in _WRIST_PHASE_GROUPS and wrist_vectors is not None:
            phase_fit = _wrist_phase_fit(
                wrist_vectors, templates["wrist_phase_reference"][label_index], group, duration_seconds
            )
            if phase_fit is not None:
                phase_fit["score_before_phase_comparison"] = float(group_score)
                motion_fit = phase_fit["score"]
        landmark_fit = landmark_fits.get(group)
        if landmark_fit is not None:
            landmark_fit["score_before_motion_comparison"] = (
                phase_fit["score_before_phase_comparison"] if phase_fit else float(group_score)
            )
            motion_fit = landmark_fit["score"] if motion_fit is None else min(motion_fit, landmark_fit["score"])
        if motion_fit is not None:
            group_score = min(group_score, motion_fit)
            if template_fit_score is not None:
                template_fit_score = min(template_fit_score, motion_fit)
            if metrics is not None:
                metrics["motion_agreement_score"] = motion_fit

        confirmed_features = set()
        geometric_review = []
        if schema_version == SCHEMA_VERSION_V2:
            geometric_strengths = {}
            group_residuals = None
            if geometric_residuals is not None:
                group_residuals = geometric_residuals.setdefault(group, {})
            geometric_errors, geometric_review = _geometric_deviations(
                group,
                group_z,
                group_actual,
                group_reference,
                geometric_spread.get(group, {}),
                indices,
                names,
                group_metadata,
                query_steps=(
                    group_query_steps if group == "trajectory" else query_steps
                ),
                query_length=len(sequence),
                duration=duration_seconds,
                quality=result["quality"],
                residuals=group_residuals,
                strengths=geometric_strengths,
                corroborated=corroborated_fingers,
                face_support=face_support,
                reference_valid=reference_valid[:, indices],
                anchor_classes=anchor_classes,
                pending_vertical_support=pending_vertical_support,
                wrist_phase_fit=phase_fit,
            )
            promoted_bases = {
                item["feature"].split("__")[0]
                for item, _ in generated_errors.get(group, ())
                if group == "handshape" and item["feature"] in cross_strengths
            }
            if promoted_bases:
                geometric_errors = [
                    item
                    for item in geometric_errors
                    if item["feature"] not in promoted_bases
                ]
            for item, strength in generated_errors.get(group, ()):
                geometric_errors.append(item)
                geometric_strengths[item["feature"]] = cross_strengths.get(
                    item["feature"], strength
                )
            physical_strengths[group] = geometric_strengths
            if geometric_hits is not None:
                geometric_hits[group] = geometric_strengths
            supported = _feedback_evidence(
                group, geometric_errors, baseline, cross_strengths, corroborated_fingers
            )
            geometric_review.extend(
                {**item, "reason": "geometric_candidate_pending_corroboration"}
                for item in geometric_errors
                if item["feature"] not in supported
            )
            strong_unconfirmed = any(
                float(item.get("geometric_threshold") or 0) > 0
                and abs(float(item.get("delta") or 0))
                >= 3.0 * float(item["geometric_threshold"])
                for item in geometric_review
                if item.get("review_reason") != "possible_terminal_hand_release"
            )
            if group in {"movement", "trajectory"} and strong_unconfirmed:
                if template_fit_score is not None:
                    template_fit_score = min(template_fit_score, 70.0)
                group_score = min(group_score, 70.0)
            geometric_errors = [
                item for item in geometric_errors if item["feature"] in supported
            ]
            confirmed_features = {item["feature"] for item in geometric_errors}
            if geometric_errors:
                # Prioritize the strongest geometric hits in the existing JSON
                # list, even when the score selected different diagnostics.
                existing = {item["feature"]: item for item in deviations}
                for item in geometric_errors:
                    previous = existing.get(item["feature"], {})
                    for field in ("contribution", "sustained_error_rate"):
                        if field in previous:
                            item[field] = previous[field]
                geometric_errors.sort(
                    key=lambda item: geometric_strengths[item["feature"]],
                    reverse=True,
                )
                confirmed_evidence[group] = geometric_errors
                for item in geometric_errors:
                    item["status"] = "possible_error"
                deviations = (
                    geometric_errors
                    + [
                        item
                        for item in deviations
                        if item["feature"] not in confirmed_features
                    ]
                )[:top_k]
                confirmed_features = {
                    item["feature"] for item in geometric_errors[:top_k]
                }
        status = (
            "possible_error"
            if confirmed_features
            else (
                "different_but_acceptable"
                if deviations
                or geometric_review
                or (template_fit_score is not None and template_fit_score < 90.0)
                else "ok"
            )
        )
        review_metadata = {}
        high_outlier_rate = False
        if schema_version == SCHEMA_VERSION_V2:
            confirmed_error_features = {
                item["feature"] for item in confirmed_evidence.get(group, ())
            }
            group_score, review_metadata, high_outlier_rate = _assess_component_review(
                group,
                group_score,
                statistical_deviations,
                geometric_review,
                confirmed_error_features,
                metrics,
            )
            if high_outlier_rate and status == "ok":
                status = "different_but_acceptable"
        for item in deviations:
            item_status = (
                "possible_error"
                if item["feature"] in confirmed_features
                else "needs_review"
            )
            item["status"] = item_status
            if item_status == "needs_review":
                result["review_candidates"].append(
                    {
                        **item,
                        "component": group,
                        "reason": (
                            "did_not_meet_geometric_error_rule"
                            if schema_version == SCHEMA_VERSION_V2
                            else "did_not_meet_multi_feature_persistent_error_rule"
                        ),
                    }
                )

        result["components"][group] = {
            "score": round(float(group_score), 1),
            "deviations": deviations,
            "status": status,
            "status_label": _status_label(status),
        }
        result["components"][group].update(review_metadata)
        if group in _WRIST_PHASE_GROUPS and schema_version == SCHEMA_VERSION_V2:
            component = result["components"][group]
            component["wrist_phase_fit"] = phase_fit
            if phase_fit is None:
                component["wrist_phase_unavailable"] = (
                    "template_has_no_phase_reference" if wrist_vectors is None
                    else "insufficient_tracked_phases_or_reference_signers"
                )
            reasons = []
            if phase_fit and any(p["distance"] > p["applied_tolerance"] for p in phase_fit["phases"]):
                reasons.append("wrist_phase_outside_positive_range")
            if landmark_fit and landmark_fit["score"] < 50 and geometric_review:
                reasons.append("motion_geometry_and_vector_mismatch")
            if landmark_fit is not None:
                fit_key = "trajectory_path_fit" if group == "trajectory" else "movement_velocity_fit"
                component[fit_key] = landmark_fit
            review_bound = (baseline or {}).get("motion_agreement_p10")
            if motion_fit is not None and review_bound is not None and motion_fit < review_bound:
                reasons.append("motion_agreement_below_positive_p10")
            if reasons:
                component.setdefault("review_reasons", []).extend(reasons)
                if component["status"] != "possible_error":
                    component.update(status="needs_review", status_label=_status_label("needs_review"))
        if confirmed_features:
            result["components"][group]["confirmed_features"] = sorted(
                confirmed_features
            )
        if group == "trajectory":
            result["components"][group][
                "comparison"
            ] = (
                "band_constrained_dtw_and_unwarped_wrist_phases"
                if phase_fit is not None
                else "band_constrained_dtw_landmark_displacement_from_start"
            )
            if trajectory_diagnostics is not None:
                result["components"][group]["alignment_diagnostics"] = trajectory_diagnostics
        result["review_candidates"].extend(
            {
                **item,
                "component": group,
                "reason": item.get(
                    "reason", "geometric_threshold_exceeded_without_sufficient_support"
                ),
                "status": "needs_review",
            }
            for item in geometric_review
        )
        if baseline and metrics is not None:
            result["components"][group].update(
                {
                    "legacy_score": round(legacy_score, 1),
                    "template_fit_score": round(template_fit_score, 1),
                    "core_penalty": round(core_penalty, 2),
                    "error_threshold_reliable": bool(
                        baseline.get("bad_threshold_reliable", False)
                    ),
                    "score_calibration_mode": (
                        "signer_loo_p99_5"
                        if baseline.get("bad_threshold_reliable", False)
                        else "unreliable_p90_capped"
                    ),
                    "calibration_signer_count": int(baseline.get("signer_count", 0)),
                }
            )
        if include_metrics and metrics is not None:
            result["components"][group]["scoring_metrics"] = metrics

    # tính điểm chung, điểm tùy vào nhóm nòa có trọng số lớn hơn WEIGHTS
    if missing:
        for item in missing:
            group = item["component"]
            # A native-chain measurement can survive unavailable DTW scoring
            # for its component; only scalar (unaligned) evidence qualifies.
            independent = [
                (deviation, strength)
                for deviation, strength in generated_errors.get(group, ())
                if "time_step" not in deviation
                and deviation["feature"] in cross_strengths
            ]
            independent.sort(key=lambda pair: pair[1], reverse=True)
            if geometric_hits is not None and independent:
                geometric_hits[group] = {
                    deviation["feature"]: strength
                    for deviation, strength in independent
                }
            if independent:
                confirmed_evidence[group] = [
                    {**deviation, "status": "possible_error"}
                    for deviation, _ in independent
                ]
            result["components"][group] = {
                "score": None,
                "deviations": [
                    {**deviation, "status": "possible_error"}
                    for deviation, _ in independent[:top_k]
                ],
                "status": "insufficient_data",
                "status_label": _status_label("insufficient_data"),
            }
        result["components"] = {group: result["components"][group] for group in use}
        result["score"] = None
        result["status"] = "insufficient_data"
        result["status_label"] = _status_label("insufficient_data")
    fit_confidences = {
        component.get("fit_confidence") for component in result["components"].values()
    }
    if "low" in fit_confidences:
        result["fit_confidence"] = "low"
    elif "medium" in fit_confidences:
        result["fit_confidence"] = "medium"
    candidate_map = {}
    for candidate in result["review_candidates"]:
        key = (
            candidate.get("component"),
            candidate.get("feature"),
            candidate.get("time_step"),
        )
        candidate_map[key] = candidate
    result["review_candidates"] = list(candidate_map.values())
    scoring_components = result["components"]
    if schema_version == SCHEMA_VERSION_V2:
        scoring_components = {
            group: {**component, "deviations": confirmed_evidence.get(group, [])}
            for group, component in result["components"].items()
        }
    result["errors"] = _summarize_error_groups(
        scoring_components,
        result["review_candidates"],
        result["quality"],
        confirmed_only=schema_version == SCHEMA_VERSION_V2,
        cross_strengths=cross_strengths,
    )
    weights = [group_weights[group] for group in use]
    if calibration and not missing:
        fit = [
            component.get("template_fit_score", component["score"])
            for component in result["components"].values()
        ]
        result["template_fit_score"] = round(float(np.average(fit, weights=weights)), 1)
    if schema_version == SCHEMA_VERSION_V2:
        _apply_confirmed_error_scores(
            result["components"],
            result["errors"],
            confirmed_evidence,
            physical_strengths,
            corroborated_fingers,
        )
        has_corrections = bool(result["errors"])
        review_components = {
            name: component for name, component in result["components"].items()
            if name in _WRIST_PHASE_GROUPS and component["status"] == "needs_review"
            and "motion_geometry_and_vector_mismatch" in component.get("review_reasons", ())
        }
        if review_components:
            result["errors"].extend(_summarize_error_groups(
                review_components, result["review_candidates"], result["quality"],
                motion_review_only=True,
            ))
        result["errors"] = _learner_corrections(
            result["errors"], confirmed_evidence.get("location", [])
        )
        if has_corrections:
            result["feedback_status"] = "correction_available"
        elif missing:
            result["feedback_status"] = "insufficient_data"
        elif result["errors"]:
            result["feedback_status"] = "needs_review"
        else:
            result["feedback_status"] = "no_actionable_error"
    if missing:
        return result

    if schema_version == SCHEMA_VERSION_V2:
        profile_weights = dict(zip(use, weights))
        families, cap = _family_score_cap(result["components"], profile_weights)
        result["score"] = aggregate_v2_score(result["components"], profile_weights)
        result["aggregation_family_confidence"] = families
        result["confirmed_component_count"] = sum(
            bool(result["components"][group].get("confirmed_features")) for group in use
        )
        result["confirmed_component_score_cap"] = cap
    else:
        scores = [result["components"][group]["score"] for group in use]
        result["score"] = round(float(np.average(scores, weights=weights)), 1)
    component_statuses = [result["components"][group]["status"] for group in use]
    result["status"] = (
        "possible_error"
        if "possible_error" in component_statuses
        else "needs_review" if "needs_review" in component_statuses
        else (
            "different_but_acceptable"
            if "different_but_acceptable" in component_statuses
            else "ok"
        )
    )
    result["status_label"] = _status_label(result["status"])
    return result


# sửa cho thành lưu lại json
def main(
    features,
    target,
    templates,
    names=None,
    use=None,
    duration_seconds=None,
    movement_features=None,
):
    """Detect deviations against a time-varying template for ``target``."""
    return detect_errors(
        features,
        target,
        templates,
        names=names,
        use=use,
        duration_seconds=duration_seconds,
        movement_features=movement_features,
    )
