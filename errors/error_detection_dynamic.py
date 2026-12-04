"""Dynamic, time-aligned feature templates for sign error detection."""

from collections.abc import Mapping

import numpy as np

from errors.handshape import HANDSHAPE_FEATURES
from errors.location import LOCATION_FEATURES, N_LOCATION_FEATURES
from errors.movement import MOVEMENT_FEATURES, N_MOVEMENT_FEATURES
from errors.orientation import (
    N_ORIENTATION_FEATURES,
    ORIENTATION_FEATURES,
)
from features.feature_extraction import (
    FEATURE_COUNT_V2,
    V2_ARM_START,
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
V2_TRAJECTORY_INDICES = (
    _V2_LAYOUT.positions.start + np.asarray(_trajectory_offsets, dtype=int)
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
        "unit": "normalized_per_frame",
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
                    counts = templates.get("sample_counts")
                    limit = (
                        counts.reshape((-1,) + (1,) * (values.ndim - 1))
                        if counts is not None
                        else 0
                    )
                    if (values < 0).any() or (values > limit).any():
                        raise ValueError(f"Invalid {key} in template")
                templates[key] = values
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
REVIEW_CANDIDATE_Z = 1.0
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


def _dtw_path(sequence, reference, scale, query_valid=None, reference_valid=None):
    """Return (query-index, template-index) path and normalized DTW cost."""
    n, m = len(sequence), len(reference)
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
            minimum = MIN_DTW_OVERLAP * np.maximum(query_valid[i - 1].sum(), reference_counts)
            local_costs = np.divide(
                np.where(common, squared, 0.0).sum(axis=1),
                counts,
                out=np.full(m, 16.0),
                where=(counts > 0) & (counts >= minimum),
            )
        for j, local in enumerate(local_costs, start=1):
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
    sequence, reference, scale, query_valid, reference_valid, *, training=False
):
    path, distance = _dtw_path(sequence, reference, scale, query_valid, reference_valid)
    totals = np.zeros_like(reference, dtype=float)
    counts = np.zeros_like(reference, dtype=int)
    for i, j in path:
        common, enough = _dtw_overlap(query_valid[i], reference_valid[j])
        if enough:
            # In training, a well-supported pair can fill holes in the medoid.
            valid = query_valid[i] if training else common
            totals[j, valid] += sequence[i, valid]
            counts[j, valid] += 1
    observed = counts > 0
    values = np.divide(totals, counts, out=np.zeros_like(totals), where=observed)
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
    if bad_rmse <= p90_rmse:
        bad_rmse = float(np.nextafter(p90_rmse, np.inf))
    score = np.interp(
        metrics["rmse"],
        [base_rmse, p90_rmse, bad_rmse],
        [100.0, 90.0, 0.0],
    )
    if penalize_local:
        excess = max(0.0, metrics["outlier_rate"] - baseline["expected_outlier_rate"])
        score -= min(20.0, 100.0 * excess)
    return max(0.0, float(score))


def _status_label(status):
    return {
        "ok": "OK",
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


def _confirmed_error_features(
    z,
    indices,
    roles,
    source_coverage,
    group,
    feature_metadata,
    feature_thresholds,
    bad_threshold_reliable,
):
    if not bad_threshold_reliable or not len(z):
        return set()

    minimum_steps = max(
        MIN_SUSTAINED_STEPS,
        int(np.ceil(len(z) * MIN_SUSTAINED_TIME_RATIO)),
    )
    grouped_masks = {}
    grouped_names = {}
    for column, (index, role) in enumerate(zip(indices, roles)):
        if role < 1.0 or source_coverage[index] < MIN_COVERAGE:
            continue
        feature = feature_metadata[index]["feature"]
        thresholds = feature_thresholds.get(feature, {})
        bad_threshold = thresholds.get("bad_abs_z")
        if (
            bad_threshold is None
            or bad_threshold <= 0
            or not thresholds.get("reliable", False)
        ):
            continue

        values = z[:, column]
        valid = np.isfinite(values)
        key = _feature_evidence_key(feature, group)
        for direction in (-1, 1):
            mask = _keep_consecutive_runs(
                valid & (direction * values >= bad_threshold),
                minimum_steps,
            )
            if not mask.any():
                continue
            group_key = (key, direction)
            grouped_masks[group_key] = (
                grouped_masks.get(group_key, np.zeros(len(z), dtype=bool)) | mask
            )
            grouped_names.setdefault(group_key, set()).add(feature)

    confirmed = set()
    for direction in (-1, 1):
        masks = {
            key: mask
            for (key, sign), mask in grouped_masks.items()
            if sign == direction
        }
        if len(masks) < 2:
            continue
        support = np.sum(np.stack(list(masks.values())), axis=0) >= 2
        confirmed_steps = _keep_consecutive_runs(support, minimum_steps)
        if not confirmed_steps.any():
            continue
        for key, mask in masks.items():
            if np.any(mask & confirmed_steps):
                confirmed.update(grouped_names[(key, direction)])
    return confirmed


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


def _weighted_scoring_metrics(z, weights, global_z):
    valid = np.isfinite(z)
    cell_weights = valid * weights
    total_weight = cell_weights.sum()
    squared = np.where(valid, np.minimum(np.abs(z), 4.0) ** 2, 0.0)
    if total_weight == 0 and not global_z.size:
        return None
    return {
        "rmse": float(np.sqrt(
            (np.sum(squared * cell_weights) + np.sum(np.minimum(np.abs(global_z), 4) ** 2))
            / (total_weight + global_z.size)
        )),
        "outlier_rate": (
            float(np.sum(cell_weights * (np.abs(z) >= 2)) / total_weight)
            if total_weight else 0.0
        ),
        "tracking_coverage": float(valid[:, weights > 0].mean()) if (weights > 0).any() else 0.0,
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
    if "finger" in metadata:
        deviation["finger"] = metadata["finger"]
    return deviation


def _annotate_deviation(deviation):
    delta = deviation["actual"] - deviation["reference"]
    z_abs = abs(deviation["z_score"])
    deviation["direction"] = "higher" if delta > 0 else "lower" if delta < 0 else "same"
    deviation["severity"] = (
        "minor" if z_abs < 3 else "moderate" if z_abs < 5 else "major"
    )
    return deviation


def _vertical_position_review_candidates(
    z,
    actual,
    reference,
    feature_indices,
    names,
    feature_metadata,
    reported_features,
):
    candidates = []
    for column, feature_index in enumerate(feature_indices):
        feature = feature_metadata[feature_index]["feature"]
        if (
            not feature.startswith("dominant_wrist_")
            or not feature.endswith("_y")
            or feature in reported_features
        ):
            continue
        values = z[:, column]
        if not np.isfinite(values).any():
            continue
        time_index = int(np.nanargmax(np.abs(values)))
        z_score = float(values[time_index])
        if REVIEW_CANDIDATE_Z <= abs(z_score) < 3.0:
            candidate = _temporal_deviation(
                z[time_index : time_index + 1, column : column + 1],
                actual[time_index : time_index + 1, column : column + 1],
                reference[time_index : time_index + 1, column : column + 1],
                [feature_index],
                names,
                feature_metadata,
            )
            candidate = _annotate_deviation(candidate)
            candidate.update(
                {
                    "component": "location",
                    "confidence": "low",
                    "reason": "subthreshold_vertical_wrist_position",
                    "status": "needs_review",
                }
            )
            candidates.append(candidate)
    candidates.sort(key=lambda item: abs(item["z_score"]), reverse=True)
    return candidates


def _error_group_for_deviation(deviation, component):
    feature = deviation["feature"].lower()
    base_feature = feature[len("velocity_") :] if feature.startswith("velocity_") else feature
    tokens = base_feature.split("_")
    delta = float(deviation.get("delta", 0.0))
    anchors = {"forehead", "nose", "eyes", "mouth", "chin"}
    axis = tokens[-1] if tokens[-1] in {"x", "y"} else None
    is_velocity = feature.startswith("velocity_")

    if (
        tokens[0] in {"dominant", "other"}
        and any(anchor in tokens for anchor in anchors)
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
            "movement_velocity"
            if is_velocity
            else "hand_to_hand_relation"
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
            direction = "lower" if delta > 0 else "higher" if delta < 0 else "same"
    elif measurement_type == "duration":
        dimension = "duration"
        direction = "longer" if delta > 0 else "shorter" if delta < 0 else "same"
    elif measurement_type in {"handshape", "orientation"}:
        dimension = measurement_type
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "same"
    elif measurement_type == "arm_posture":
        dimension = "posture"
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "same"
    else:
        dimension = "distance" if "distance" in tokens else "movement"
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "same"

    evidence_tokens = tokens[:-1] if axis else tokens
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


def _tracking_coverage_for_error(component_data, body_part, feature, quality):
    coverage = quality.get("coverage", {})
    base_feature = (
        feature[len("velocity_") :]
        if feature.startswith("velocity_")
        else feature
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

    metric_coverage = component_data.get("scoring_metrics", {}).get(
        "tracking_coverage"
    )
    if isinstance(metric_coverage, (int, float)) and np.isfinite(metric_coverage):
        return float(np.clip(metric_coverage, 0.0, 1.0))
    return 0.0


def _summarize_error_groups(components, review_candidates, quality):
    """Group actionable evidence; confidence measures support, not error probability."""
    grouped = {}
    grouped_components = {}
    grouped_units = {}
    candidates = {}
    for component, component_data in components.items():
        for deviation in component_data.get("deviations", []):
            key = (component, deviation.get("feature"), deviation.get("time_step"))
            candidates[key] = deviation
    for candidate in review_candidates:
        component = candidate.get("component")
        if component in components:
            candidates[
                (component, candidate.get("feature"), candidate.get("time_step"))
            ] = candidate

    for (component, feature, _), deviation in candidates.items():
        if not feature or deviation.get("status", "needs_review") not in {
            "needs_review",
            "possible_error",
        }:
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
        key = (body_part, dimension, direction, measurement_type, reference_body_part)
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
        body_part, dimension, direction, measurement_type, reference_body_part = key
        features = sorted(evidence)
        evidence_units = grouped_units[key]
        if len(evidence_units) < 2:
            continue
        evidence_components = grouped_components[key]
        component_names = {component for component, _ in evidence_components}
        component_data = [components[name] for name in component_names]
        coverage = min(
            _tracking_coverage_for_error(
                components[name],
                body_part,
                feature,
                quality,
            )
            for name, feature in evidence_components
        )
        independent_feature_support = min(len(evidence_units) / 2.0, 1.0)
        confidence = coverage * independent_feature_support
        statuses = {
            item.get("status", "needs_review") for item in evidence.values()
        }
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
                "calibration_reliable": bool(component_data)
                and all(
                    item.get("error_threshold_reliable", False)
                    for item in component_data
                ),
                "status": (
                    "possible_error" if "possible_error" in statuses else "needs_review"
                ),
            }
        )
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
        "duration": 8,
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
                reference[time_index : time_index + 1, local_feature : local_feature + 1],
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
        "errors": [reason],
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
            "minimum_independent_features": 2,
            "minimum_tracking_coverage": MIN_COVERAGE,
            "minimum_independent_signers_for_error": BAD_THRESHOLD_MIN_SIGNERS,
            "core_penalty_cap": CORE_PENALTY_CAP,
            "core_penalty_saturation_rate": CORE_PENALTY_SATURATION_RATE,
            "error_confidence": "heuristic_0_to_1_not_calibrated_probability",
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
):
    """Compare a sample against a DTW-aligned schema-matched label template.

    ``x`` may be the feature matrix or a sample mapping containing ``features``,
    ``duration_seconds``, and ``movement_features``. Pass per-component
    ``calibration`` for the target to enable calibrated V2 scores.
    """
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
    reference = templates["means"][label_index]
    std = templates["stds"][label_index]
    # căn chỉnh chuỗi đầu vào bằng DTW
    alignment_scale = np.maximum(std, _STD_MINS[schema_version][None, :])
    missing = []
    dtw_distance = None
    trajectory_observations = None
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
            # Require multiple observations whenever multiple reference clips exist.
            minimum = max(min(2, sample_count), int(np.ceil(sample_count * 0.5)), 1)
            required = templates["required_features"][label_index]
            reference_valid = (
                templates["valid_counts"][label_index] >= minimum
            ) & required
            aligned, aligned_valid, distance = _align_observations(
                sequence,
                reference,
                alignment_scale,
                sample_valid & required,
                reference_valid,
            )
            if aligned_valid.any():
                dtw_distance = distance
            z = np.where(aligned_valid, (aligned - reference) / std, np.nan)
            reference_coverage = _column_coverage(reference_valid)
            aligned_coverage = _column_coverage(aligned_valid)
            trajectory_indices = GROUPS_V2["trajectory"]
            actual_trajectory = _relative_to_first_valid(
                aligned[:, trajectory_indices], aligned_valid[:, trajectory_indices]
            )
            reference_trajectory = _relative_to_first_valid(
                reference[:, trajectory_indices],
                reference_valid[:, trajectory_indices],
            )
            trajectory_z = np.where(
                aligned_valid[:, trajectory_indices],
                (actual_trajectory - reference_trajectory)
                / std[:, trajectory_indices],
                np.nan,
            )
            trajectory_observations = (
                trajectory_z,
                actual_trajectory,
                reference_trajectory,
            )
    else:
        aligned, dtw_distance = _align_to_template(sequence, reference, alignment_scale)
        z = (
            aligned - reference
        ) / std  # Tính Z-score cho từng đặc trưng tại từng frame.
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
        },
    }

    # đánh giá từng nhóm đặc trưng và tính điểm tổng thể
    if calibration:
        result["deviation_policy"]["selection"] = "signer_loo_percentile"
        result["deviation_policy"]["review_threshold"] = "per_feature_loo_p90"
        result["deviation_policy"]["error_threshold"] = "per_feature_loo_p99_5"
        result["deviation_policy"]["error_threshold_reliable_components"] = [
            group
            for group in use
            if calibration.get(group, {}).get("bad_threshold_reliable", False)
        ]
        result["deviation_policy"]["calibrated_components"] = [
            group for group in use if group in calibration
        ]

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
            feature_thresholds = baseline.get("feature_thresholds", {}) if baseline else {}
            review_threshold = feature_thresholds.get(
                "duration", {}
            ).get("review_abs_z", 2.0)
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
                _calibrated_score(metrics, baseline, penalize_local=False)
                if baseline else legacy_score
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
            result["components"][group] = {
                "score": round(float(score), 1),
                "deviations": deviation,
                "status": status,
                "status_label": _status_label(status),
            }
            if baseline:
                result["components"][group]["legacy_score"] = round(legacy_score, 1)
                result["components"][group]["template_fit_score"] = round(score, 1)
                result["components"][group]["error_threshold_reliable"] = bool(
                    baseline.get("bad_threshold_reliable", False)
                )
                result["components"][group]["calibration_signer_count"] = int(
                    baseline.get("sample_count", 0)
                )
            if include_metrics:
                if include_feature_statistics:
                    metrics["feature_peak_abs_z"] = {
                        "duration": abs(float(z_duration))
                    }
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
            trajectory_columns = np.searchsorted(
                GROUPS_V2["trajectory"], indices
            )
            group_z, group_actual, group_reference = (
                values[:, trajectory_columns] for values in trajectory_observations
            )
            group_metadata = dict(feature_metadata)
            for index in indices:
                group_metadata[index] = {
                    **feature_metadata[index],
                    "unit": "normalized_displacement_from_start",
                }
        scored_z = group_z[np.isfinite(group_z)]
        global_z = np.empty(0)
        baseline = calibration.get(group) if calibration else None
        report_limit = len(indices) if baseline else top_k
        report_z = group_z
        feature_thresholds = baseline.get("feature_thresholds", {}) if baseline else {}
        if schema_version == SCHEMA_VERSION_V2 and (baseline or include_metrics):
            other_hand_present = result["quality"]["coverage"].get("other_hand_present", 0) > 0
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
                review_threshold = feature_thresholds.get(
                    metadata["feature"], {}
                ).get("review_abs_z", 2.0)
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
            metrics = _weighted_scoring_metrics(group_z, feature_weights, global_z)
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
            template_fit_score = _calibrated_score(metrics, baseline, penalize_local=False)
            core_indices = set(indices[roles >= 1.0])
            core_penalty, core_penalties = _soft_core_penalty(
                {
                    index: rate
                    for index, rate in core_rates.items()
                    if index in core_indices
                },
                feature_metadata,
                names,
                group,
            )
            group_score = max(0.0, template_fit_score - core_penalty)
            names_by_index = {
                (names or {}).get(index, feature_metadata[index]["feature"]): value
                for index, value in contributions.items()
            }
            index_by_name = {
                (names or {}).get(index, feature_metadata[index]["feature"]): index
                for index in core_penalties
            }
            for item in deviations:
                contribution = names_by_index.get(item["feature"], 0.0)
                item["contribution"] = round(contribution, 4)
                index = index_by_name.get(item["feature"])
                if index in core_penalties:
                    item["sustained_error_rate"] = round(core_rates[index], 4)
                    item["core_penalty"] = round(core_penalties[index], 2)
            deviations.sort(key=lambda item: item["contribution"], reverse=True)
            deviations = deviations[:top_k]
        else:
            template_fit_score = None

        confirmed_features = set()
        if baseline and schema_version == SCHEMA_VERSION_V2:
            confirmed_features = _confirmed_error_features(
                group_z,
                indices,
                roles,
                source_coverage,
                group,
                feature_metadata,
                feature_thresholds,
                baseline.get("bad_threshold_reliable", False),
            )
        status = (
            "possible_error"
            if confirmed_features
            else "different_but_acceptable"
            if deviations
            or (
                template_fit_score is not None
                and template_fit_score < 90.0
            )
            else "ok"
        )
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
                            "insufficient_independent_signer_calibration"
                            if baseline
                            and not baseline.get("bad_threshold_reliable", False)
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
        if confirmed_features:
            result["components"][group]["confirmed_features"] = sorted(
                confirmed_features
            )
        if group == "trajectory":
            result["components"][group]["comparison"] = (
                "dtw_aligned_landmark_displacement_from_start"
            )
        if group == "location" and schema_version == SCHEMA_VERSION_V2:
            location_review_candidates = _vertical_position_review_candidates(
                group_z,
                aligned[:, indices],
                reference[:, indices],
                indices,
                names,
                feature_metadata,
                {item["feature"] for item in deviations},
            )
            result["review_candidates"].extend(location_review_candidates)
            if location_review_candidates and status == "ok":
                status = "different_but_acceptable"
                result["components"][group]["status"] = status
                result["components"][group]["status_label"] = _status_label(status)
        if baseline and metrics is not None:
            result["components"][group].update({
                "legacy_score": round(legacy_score, 1),
                "template_fit_score": round(template_fit_score, 1),
                "core_penalty": round(core_penalty, 2),
                "error_threshold_reliable": bool(
                    baseline.get("bad_threshold_reliable", False)
                ),
                "calibration_signer_count": int(baseline.get("sample_count", 0)),
            })
        if include_metrics and metrics is not None:
            result["components"][group]["scoring_metrics"] = metrics

    # tính điểm chung, điểm tùy vào nhóm nòa có trọng số lớn hơn WEIGHTS
    if missing:
        for item in missing:
            result["components"][item["component"]] = {
                "score": None,
                "deviations": [],
                "status": "insufficient_data",
                "status_label": _status_label("insufficient_data"),
            }
        result["components"] = {group: result["components"][group] for group in use}
        result["score"] = None
        result["status"] = "insufficient_data"
        result["status_label"] = _status_label("insufficient_data")
        result["errors"] = _summarize_error_groups(
            result["components"], result["review_candidates"], result["quality"]
        )
        return result

    candidate_map = {}
    for candidate in result["review_candidates"]:
        key = (
            candidate.get("component"),
            candidate.get("feature"),
            candidate.get("time_step"),
        )
        candidate_map[key] = candidate
    result["review_candidates"] = list(candidate_map.values())
    result["errors"] = _summarize_error_groups(
        result["components"], result["review_candidates"], result["quality"]
    )

    weights = np.array([group_weights[group] for group in use], dtype=float)
    scores = np.array(
        [result["components"][group]["score"] for group in use], dtype=float
    )
    result["score"] = round(float(np.average(scores, weights=weights)), 1)
    if calibration:
        fit = [
            result["components"][group].get("template_fit_score", result["components"][group]["score"])
            for group in use
        ]
        result["template_fit_score"] = round(float(np.average(fit, weights=weights)), 1)
    component_statuses = [
        result["components"][group]["status"] for group in use
    ]
    result["status"] = (
        "possible_error"
        if "possible_error" in component_statuses
        else "different_but_acceptable"
        if "different_but_acceptable" in component_statuses
        else "ok"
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
