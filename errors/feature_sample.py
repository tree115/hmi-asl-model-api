"""Prepare training samples and build time-varying error-detection templates."""

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from ai.gesturesign_features import landmarks as lm
from ai.gesturesign_features.resample import interpolate
from ai.gesturesign_features.sequence_preprocess import preprocess_sequence
from errors.error_detection_dynamic import (
    DURATION_STD_MIN,
    FEATURE_COUNT,
    FEATURE_COUNT_V2,
    HANDEDNESS_CLASSES,
    MOVEMENT_GLOBAL_STD_MIN,
    QUALITY_INDICES_V2,
    BAD_PERCENTILE,
    BAD_THRESHOLD_MIN_SIGNERS,
    REVIEW_PERCENTILE,
    SCHEMA_VERSION,
    SCHEMA_VERSION_V2,
    STD_MIN,
    STD_MIN_V2,
    MIN_COVERAGE,
    _align_observations,
    _column_coverage,
    _dtw_path,
    _feature_validity,
    _movement_validity,
    _sequence_movement,
    _validate_template_arrays,
    _wrist_phase_vectors,
    detect_errors,
    _measurement_threshold_key,
)
from errors.movement import N_MOVEMENT_FEATURES, get_movement_features
from errors.threshold_config import (
    GENERATED_FAMILIES,
    GEOMETRIC_OUTLIER_MAD_MULTIPLIER,
    GEOMETRIC_SEVERE_MIN_RATIO,
    GEOMETRIC_THRESHOLD_MIN_SIGNERS,
    GEOMETRIC_THRESHOLD_PERCENTILES,
)
from features import feature_extraction_dynamic as fe


class InsufficientHandDataError(ValueError):
    """Raised when a recording does not contain enough usable hand landmarks."""


def _hand_presence(frames, start):
    return np.isfinite(frames[:, start : start + lm.N_HAND, :2]).any(axis=(1, 2))


def _wrist_travel(frames, start, x_scale=1.0):
    wrist = frames[:, start + lm.HAND_WRIST, :2]
    wrist = wrist.copy()
    wrist[:, 0] *= x_scale
    valid = np.isfinite(wrist).all(axis=1)
    adjacent = valid[1:] & valid[:-1]
    if not adjacent.any():
        return 0.0
    delta = np.diff(wrist, axis=0)[adjacent]
    return float(np.linalg.norm(delta, axis=1).sum())


def _select_signing_hand(frames, image_width=1.0, image_height=1.0):
    starts = (lm.LEFT_HAND_START, lm.RIGHT_HAND_START)
    presence = [_hand_presence(frames, start) for start in starts]
    counts = [int(mask.sum()) for mask in presence]
    if counts[0] != counts[1]:
        selected = int(counts[1] > counts[0])
    else:
        x_scale = image_width / image_height
        travel = [_wrist_travel(frames, start, x_scale) for start in starts]
        selected = int(travel[1] > travel[0])
    return starts[selected]


def extract_dynamic_features(hand_data, pose, *, image_width, image_height):
    """Return per-frame [T, FEATURE_COUNT] handshape/orientation/location/movement."""
    features = fe.extract_hand_features(
        hand_data,
        pose,
        image_width=image_width,
        image_height=image_height,
    )
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"feature_extraction returned unexpected shape {features.shape}; "
            f"expected [T, {FEATURE_COUNT}]"
        )
    return features


def extract_dynamic_features_v2(
    frames, *, image_width, image_height, duration_seconds, return_validity=False,
    mirror=None, handedness=None,
):
    """Return v2 per-frame features for a full [T, 543, 3] landmark sequence."""
    features = fe.extract_hand_features_v2(
        frames,
        image_width=image_width,
        image_height=image_height,
        duration_seconds=duration_seconds,
        mirror=mirror,
        handedness=handedness,
        return_validity=return_validity,
    )
    values = features[0] if return_validity else features
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT_V2:
        raise ValueError(
            f"feature_extraction returned unexpected shape {values.shape}; "
            f"expected [T, {FEATURE_COUNT_V2}]"
        )
    return features


def make_feature_sample(
    frames,
    fps,
    label,
    signer_id=None,
    target_frames=32,
    preprocess_options=None,
    *,
    image_width,
    image_height,
    schema_version=SCHEMA_VERSION,
    handedness=None,
):
    """Prepare one raw recording as a v1 or v2 template-training sample.

    Schema v1 keeps the original single-hand 61D vector. Schema v2 uses the
    bilateral 552D feature representation and requires retrained templates.
    """
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label phải là chuỗi không rỗng")
    if handedness is not None:
        if not isinstance(handedness, str) or handedness.lower() not in ("left", "right"):
            raise ValueError("handedness must be left or right")
        handedness = handedness.lower()
    options = dict(preprocess_options or {})
    options["target_frames"] = target_frames
    options["image_width"] = image_width
    options["image_height"] = image_height
    prepared = preprocess_sequence(frames, fps, **options)
    if prepared.status != "ok":
        raise InsufficientHandDataError(
            f"Insufficient hand landmarks to create a sample (status={prepared.status})"
        )

    validity_fields = {}
    if schema_version == SCHEMA_VERSION:
        hand_start = _select_signing_hand(prepared.frames, image_width, image_height)
        if handedness is not None:
            hand_start = lm.LEFT_HAND_START if handedness == "left" else lm.RIGHT_HAND_START
        handedness = "left" if hand_start == lm.LEFT_HAND_START else "right"
        hand_data = prepared.frames[:, hand_start : hand_start + lm.N_HAND, :]
        pose = prepared.frames[:, lm.POSE_START : lm.POSE_START + lm.N_POSE, :]
        per_frame = extract_dynamic_features(
            hand_data,
            pose,
            image_width=image_width,
            image_height=image_height,
        )
        movement = get_movement_features(
            hand_data,
            pose,
            image_width=image_width,
            image_height=image_height,
        )
    elif schema_version == SCHEMA_VERSION_V2:
        if handedness is None:
            handedness = fe.detect_signing_handedness(prepared.frames)
        mirror = handedness == "left"
        per_frame, validity = extract_dynamic_features_v2(
            prepared.frames,
            image_width=image_width,
            image_height=image_height,
            duration_seconds=prepared.duration_seconds,
            mirror=mirror,
            handedness=handedness,
            return_validity=True,
        )
        # Repaired landmarks can stabilize geometry but do not count as observations.
        source_features, source_validity = fe.extract_hand_features_v2(
            np.asarray(frames)[prepared.trim_start:prepared.trim_end],
            image_width=image_width,
            image_height=image_height,
            duration_seconds=prepared.duration_seconds,
            mirror=mirror,
            handedness=handedness,
            return_validity=True,
        )
        validity &= _resample_validity(source_validity, len(per_frame))
        validity_fields = {
            "feature_validity": validity,
            "source_feature_validity": source_validity,
            "source_quality_flags": source_features[:, QUALITY_INDICES_V2] > 0.5,
        }
        movement = _sequence_movement(
            per_frame, SCHEMA_VERSION_V2, prepared.duration_seconds, validity
        )
    else:
        raise ValueError(f"Unsupported feature schema version: {schema_version}")

    if not np.isfinite(per_frame).all():
        raise ValueError("Sample chứa feature NaN hoặc infinity sau tiền xử lý")
    if movement.shape != (N_MOVEMENT_FEATURES,) or (
        schema_version == SCHEMA_VERSION and not np.isfinite(movement).all()
    ):
        raise ValueError("Không tính được feature movement tổng thể cho sample")

    return {
        "label": label.strip(),
        "signer_id": str(signer_id) if signer_id is not None else "",
        "features": per_frame,
        "duration_seconds": float(prepared.duration_seconds),
        "movement_features": movement,
        "schema_version": schema_version,
        "handedness": handedness,
        **validity_fields,
    }


def _resample_features(features, target_frames):
    if features.shape[0] == 1:
        positions = np.zeros(target_frames, dtype=np.float64)
    else:
        positions = np.linspace(
            0, features.shape[0] - 1, target_frames, dtype=np.float64
        )
    return interpolate(features.astype(np.float64), positions).astype(float)


def _resample_validity(validity, target_frames):
    positions = np.linspace(0, len(validity) - 1, target_frames)
    return validity[np.floor(positions).astype(int)] & validity[np.ceil(positions).astype(int)]


def _signer_groups(samples):
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        signer_id = str(sample.get("signer_id", "")).strip()
        groups[signer_id or f"__clip_{index}"].append(index)
    return groups


def _signer_balanced_statistics(values, valid, signer_groups):
    values = np.asarray(values, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    signer_means = []
    signer_variances = []
    signer_validity = []

    for indices in signer_groups.values():
        signer_values = values[indices]
        signer_valid = valid[indices]
        clip_counts = signer_valid.sum(axis=0)
        signer_mean = np.divide(
            np.where(signer_valid, signer_values, 0).sum(axis=0),
            clip_counts,
            out=np.zeros_like(clip_counts, dtype=float),
            where=clip_counts > 0,
        )
        within_signer_variance = np.divide(
            np.where(
                signer_valid,
                (signer_values - np.expand_dims(signer_mean, axis=0)) ** 2,
                0,
            ).sum(axis=0),
            clip_counts,
            out=np.zeros_like(signer_mean),
            where=clip_counts > 0,
        )
        signer_means.append(signer_mean)
        signer_variances.append(within_signer_variance)
        signer_validity.append(clip_counts > 0)

    signer_means = np.stack(signer_means)
    signer_variances = np.stack(signer_variances)
    signer_validity = np.stack(signer_validity)
    signer_counts = signer_validity.sum(axis=0)
    mean = np.divide(
        np.where(signer_validity, signer_means, 0).sum(axis=0),
        signer_counts,
        out=np.zeros_like(signer_means[0]),
        where=signer_counts > 0,
    )
    variance = np.divide(
        np.where(
            signer_validity,
            signer_variances + (signer_means - mean) ** 2,
            0,
        ).sum(axis=0),
        signer_counts,
        out=np.zeros_like(mean),
        where=signer_counts > 0,
    )
    return mean, np.sqrt(variance), signer_counts


def _movement_from_sample(sample, features, schema_version, validity=None):
    values = sample.get("movement_features")
    if values is None:
        values = _sequence_movement(
            features,
            schema_version,
            sample.get("duration_seconds"),
            validity,
        )
    values = np.asarray(values, dtype=float)
    if values.shape != (N_MOVEMENT_FEATURES,) or (
        schema_version == SCHEMA_VERSION and not np.isfinite(values).all()
    ):
        raise ValueError(
            f"movement_features phải có {N_MOVEMENT_FEATURES} giá trị hữu hạn"
        )
    return values


def _prepare_samples(samples, target_frames, schema_version):
    grouped = defaultdict(list)
    feature_count = {
        SCHEMA_VERSION: FEATURE_COUNT,
        SCHEMA_VERSION_V2: FEATURE_COUNT_V2,
    }[schema_version]
    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"sample {sample_index} phải là dictionary")
        sample_schema = sample.get("schema_version", schema_version)
        if sample_schema != schema_version:
            raise ValueError(
                f"sample {sample_index} có schema {sample_schema}, "
                f"cần schema {schema_version}"
            )
        label = sample.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"sample {sample_index} thiếu label hợp lệ")
        raw_handedness = sample.get("handedness")
        handedness = (
            "unknown"
            if raw_handedness is None
            else str(raw_handedness).strip().lower()
        )
        if handedness not in HANDEDNESS_CLASSES:
            raise ValueError(
                f"handedness của sample {sample_index} phải là left, right hoặc unknown"
            )
        features = np.asarray(sample.get("features"), dtype=float)
        if (
            features.ndim != 2
            or features.shape[0] == 0
            or features.shape[1] != feature_count
        ):
            raise ValueError(
                f"features của sample {sample_index} phải có dạng (T, {feature_count})"
            )
        if not np.isfinite(features).all():
            raise ValueError(f"features của sample {sample_index} chứa NaN/infinity")
        duration = float(sample.get("duration_seconds", np.nan))
        if not np.isfinite(duration) or duration < 0:
            raise ValueError(
                f"duration_seconds của sample {sample_index} phải hữu hạn và không âm"
            )
        quality = {}
        if schema_version == SCHEMA_VERSION_V2:
            valid = _feature_validity(features, sample.get("feature_validity"))
            features = fe.bound_v2_curvature(features)
            source = np.asarray(sample.get("source_feature_validity", valid))
            if source.ndim != 2 or source.shape[1] != feature_count or source.dtype != bool or not len(source):
                raise ValueError("Invalid source_feature_validity")
            resampled = _resample_features(np.where(valid, features, np.nan), target_frames)
            quality = {
                "valid": _resample_validity(valid, target_frames),
                "wrist_phases": _wrist_phase_vectors(features, valid, duration),
                "source": source,
                "complete_movement": len(valid) > 1 and _movement_validity(valid).all(),
            }
            resampled = np.nan_to_num(resampled)
            movement = _movement_from_sample(sample, features, schema_version, valid)
        else:
            resampled = _resample_features(features, target_frames)
            movement = _movement_from_sample(sample, resampled, schema_version)
        grouped[label.strip()].append(
            {
                "features": resampled,
                "duration": duration,
                "movement": movement,
                "signer_id": str(sample.get("signer_id", "")),
                "handedness": handedness,
                **quality,
            }
        )
    if not grouped:
        raise ValueError("Cần ít nhất một feature sample để tạo template")
    return grouped


def _align_label_samples(samples, std_min):
    sequences = [sample["features"] for sample in samples]
    validity = [sample.get("valid") for sample in samples]
    masked = validity[0] is not None
    signer_groups = _signer_groups(samples)
    sequence_values = np.stack(sequences)
    if masked:
        _, std, _ = _signer_balanced_statistics(
            sequence_values, np.stack(validity), signer_groups
        )
    else:
        _, std, _ = _signer_balanced_statistics(
            sequence_values,
            np.ones_like(sequence_values, dtype=bool),
            signer_groups,
        )
    scale = np.maximum(std, std_min)
    distances = np.zeros((len(sequences), len(sequences)), dtype=float)
    for i, sequence in enumerate(sequences):
        for j in range(i):
            _, distance = _dtw_path(sequence, sequences[j], scale, validity[i], validity[j])
            distances[i, j] = distance
            distances[j, i] = distance
    total_distances = np.zeros(len(sequences), dtype=float)
    for indices in signer_groups.values():
        total_distances += distances[:, indices].mean(axis=1)
    reference_index = int(np.argmin(total_distances))
    reference = sequences[reference_index]

    if masked:
        observations = [
            _align_observations(sequence, reference, scale, valid, validity[reference_index], training=True)
            for sequence, valid in zip(sequences, validity)
        ]
        return np.stack([item[0] for item in observations]), np.stack([item[1] for item in observations])

    aligned = []
    for sequence in sequences:
        path, _ = _dtw_path(sequence, reference, scale)
        aligned_sequence = np.empty_like(reference)
        for time_index in range(len(reference)):
            sample_indices = [i for i, j in path if j == time_index]
            if not sample_indices:
                raise ValueError("DTW tạo ra bước template chưa được căn chỉnh")
            aligned_sequence[time_index] = np.mean(sequence[sample_indices], axis=0)
        aligned.append(aligned_sequence)
    return np.stack(aligned), None


def _fit_wrist_phases(samples, signer_groups):
    """Learn travel and velocity on the input time axis, before DTW alignment."""
    vectors = np.stack([sample["wrist_phases"] for sample in samples])
    reference = np.zeros((*vectors.shape[1:3], 4))
    for group, phase in np.ndindex(vectors.shape[1:3]):
        clips_by_signer = []
        for indices in signer_groups.values():
            if not samples[indices[0]]["signer_id"].strip():
                continue
            clips = vectors[indices, group, phase]
            clips = clips[np.isfinite(clips).all(axis=1)]
            if len(clips):
                clips_by_signer.append(clips)
        if len(clips_by_signer) < GEOMETRIC_THRESHOLD_MIN_SIGNERS:
            continue
        centers = np.stack([np.median(clips, axis=0) for clips in clips_by_signer])
        center = np.median(centers, axis=0)
        # Each signer's clips are evaluated against the other signers.
        # Repeated recordings from one person do not dominate the envelope.
        residuals = []
        for i, clips in enumerate(clips_by_signer):
            held_out_center = np.median(np.delete(centers, i, axis=0), axis=0)
            distances = np.linalg.norm(clips - held_out_center, axis=1)
            residuals.append(np.percentile(distances, GEOMETRIC_THRESHOLD_PERCENTILES[0]))
        radius = np.percentile(residuals, GEOMETRIC_THRESHOLD_PERCENTILES[0])
        reference[group, phase] = (*center, radius, len(clips_by_signer))
    return reference


def _pooled_curvature_std_floor(aligned_by_label):
    values_by_feature = {
        int(index): [] for index in fe.V2_CURVATURE_COLUMNS
    }
    for aligned, valid in aligned_by_label.values():
        available = np.ones_like(aligned, dtype=bool) if valid is None else valid
        for index in values_by_feature:
            values = aligned[:, :, index][available[:, :, index]]
            if values.size:
                values_by_feature[index].append(values)

    feature_stds = []
    epsilon = np.finfo(float).eps
    for values in values_by_feature.values():
        if not values:
            continue
        pooled = np.concatenate(values)
        if pooled.size > 1:
            spread = float(np.std(pooled))
            if np.isfinite(spread) and spread > epsilon:
                feature_stds.append(spread)
    if not feature_stds:
        return None
    return float(np.median(feature_stds))


def build_dynamic_templates(
    samples, target_frames=32, *, schema_version=SCHEMA_VERSION
):
    """Build templates for the requested feature schema.

    Each sample mapping contains ``label``, per-frame ``features``,
    ``duration_seconds``, optional ``movement_features``, and optional
    ``signer_id``. Samples must all use ``schema_version``. They are resampled
    to ``target_frames`` and DTW-aligned within each label before statistics
    are computed. Repeated clips from one signer share that signer's weight.
    """
    if not isinstance(target_frames, int) or target_frames < 1:
        raise ValueError("target_frames must be a positive integer")
    if schema_version not in (SCHEMA_VERSION, SCHEMA_VERSION_V2):
        raise ValueError(f"Unsupported feature schema version: {schema_version}")
    feature_count = {
        SCHEMA_VERSION: FEATURE_COUNT,
        SCHEMA_VERSION_V2: FEATURE_COUNT_V2,
    }[schema_version]
    std_min = {
        SCHEMA_VERSION: STD_MIN,
        SCHEMA_VERSION_V2: STD_MIN_V2,
    }[schema_version]
    grouped = _prepare_samples(samples, target_frames, schema_version)
    labels = sorted(grouped)
    aligned_by_label = {
        label: _align_label_samples(grouped[label], std_min)
        for label in labels
    }
    if schema_version == SCHEMA_VERSION_V2:
        curvature_std_floor = _pooled_curvature_std_floor(aligned_by_label)
        if curvature_std_floor is not None:
            std_min = np.asarray(std_min, dtype=float).copy()
            std_min[fe.V2_CURVATURE_COLUMNS] = curvature_std_floor
    means = []
    stds = []
    duration_means = []
    duration_stds = []
    movement_means = []
    movement_stds = []
    signer_counts = []
    sample_counts = []
    valid_counts = []
    wrist_phase_references = []
    required_features = []
    movement_valid_counts = []
    handedness_counts = []

    for label in labels:
        label_samples = grouped[label]
        handedness_counts.append(
            np.asarray(
                [
                    sum(sample["handedness"] == side for sample in label_samples)
                    for side in HANDEDNESS_CLASSES
                ],
                dtype=np.int64,
            )
        )
        signer_groups = _signer_groups(label_samples)
        aligned, valid = aligned_by_label[label]
        aligned_valid = (
            np.ones_like(aligned, dtype=bool) if valid is None else valid
        )
        mean, std, counts = _signer_balanced_statistics(
            aligned, aligned_valid, signer_groups
        )
        if valid is not None:
            valid_counts.append(counts)
            wrist_phase_references.append(_fit_wrist_phases(label_samples, signer_groups))
            coverage = np.stack(
                [_column_coverage(sample["source"]) for sample in label_samples]
            )
            signer_coverage = np.stack(
                [coverage[indices].mean(axis=0) for indices in signer_groups.values()]
            )
            required_features.append(
                (signer_coverage >= MIN_COVERAGE).mean(axis=0) > 0.5
            )
        means.append(mean)
        stds.append(np.maximum(std, std_min[None, :]))

        durations = np.asarray([sample["duration"] for sample in label_samples])
        duration_mean, duration_std, _ = _signer_balanced_statistics(
            durations, np.ones_like(durations, dtype=bool), signer_groups
        )
        duration_means.append(float(duration_mean))
        duration_stds.append(max(float(duration_std), DURATION_STD_MIN))

        movements = np.stack([sample["movement"] for sample in label_samples])
        if valid is None:
            eligible = np.ones(len(label_samples), dtype=bool)
        else:
            eligible = np.array([
                _movement_validity(sample["source"]).size > 0
                and _movement_validity(sample["source"]).all()
                and sample["complete_movement"]
                for sample in label_samples
            ])
        movement_mean, movement_std, counts = _signer_balanced_statistics(
            movements,
            eligible[:, None] & np.isfinite(movements),
            signer_groups,
        )
        if valid is not None:
            movement_valid_counts.append(counts)
        movement_means.append(movement_mean)
        movement_stds.append(np.maximum(movement_std, MOVEMENT_GLOBAL_STD_MIN))
        signer_counts.append(len(signer_groups))
        sample_counts.append(len(label_samples))

    templates = _validate_template_arrays(
        labels,
        np.stack(means),
        np.stack(stds),
        np.asarray(duration_means),
        np.asarray(duration_stds),
        np.stack(movement_means),
        np.stack(movement_stds),
        feature_count=feature_count,
        std_min=std_min,
    )
    templates["schema_version"] = np.asarray(schema_version, dtype=np.int64)
    templates["template_statistics_version"] = np.asarray(2, dtype=np.int64)
    templates["feature_count"] = feature_count
    templates["target_frames"] = np.asarray(target_frames, dtype=np.int64)
    templates["signer_counts"] = np.asarray(signer_counts, dtype=np.int64)
    templates["sample_counts"] = np.asarray(sample_counts, dtype=np.int64)
    templates["handedness_classes"] = np.asarray(HANDEDNESS_CLASSES)
    templates["handedness_counts"] = np.stack(handedness_counts)
    if schema_version == SCHEMA_VERSION_V2:
        templates["wrist_phase_reference"] = np.stack(wrist_phase_references)
        templates["valid_counts"] = np.stack(valid_counts)
        templates["required_features"] = np.stack(required_features)
        templates["movement_valid_counts"] = np.stack(movement_valid_counts)
    return templates


def _stable_geometric_features(signer_residuals):
    stable = {}
    for feature, values in signer_residuals.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values) & (values >= 0)]
        if len(values) < GEOMETRIC_THRESHOLD_MIN_SIGNERS:
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        sigma = 1.4826 * mad
        clean = values
        if sigma > 0:
            fence = median + GEOMETRIC_OUTLIER_MAD_MULTIPLIER * sigma
            inliers = values[values <= fence]
            clean = (
                inliers
                if len(inliers) >= GEOMETRIC_THRESHOLD_MIN_SIGNERS - 1
                else np.minimum(values, fence)
            )
        threshold, severe_threshold = np.percentile(
            clean, GEOMETRIC_THRESHOLD_PERCENTILES
        )
        if threshold <= 0 or not np.isfinite(severe_threshold):
            continue
        severe_threshold = max(
            float(severe_threshold),
            float(threshold) * GEOMETRIC_SEVERE_MIN_RATIO,
        )
        stable[feature] = {
            "threshold": float(threshold),
            "severe_threshold": float(severe_threshold),
            "signer_count": int(len(values)),
            "source": "signer_loo_positive_residual_percentiles",
        }
    return stable


def _loo_geometric_spread(residuals_by_signer, *, exclude_signer=None):
    by_feature = defaultdict(lambda: defaultdict(list))
    for signer, signers_residuals in residuals_by_signer.items():
        if signer == exclude_signer:
            continue
        for group, features in signers_residuals.items():
            for feature, clip_p90_values in features.items():
                by_feature[group][feature].append(float(np.median(clip_p90_values)))
    return {group: _stable_geometric_features(features) for group, features in by_feature.items()}


def fit_scoring_calibration(
    samples, target_frames=32, *, geometric_spread=None, geometric_audit=None, cross_audit=None
):
    """Fit per-clip LOO scores and optionally collect geometric spread and flag counts.

    Geometry uses clip P90 absolute residuals or the absolute residual of a
    phase/sequence statistic, in the feature's original units.
    Scoring baselines use one held-out clip per fold. Geometric spread continues
    to aggregate clip residuals by signer before cross-measurement audits.
    """
    by_label = defaultdict(list)
    for sample in samples:
        by_label[sample["label"]].append(sample)

    calibration = {}
    for label, examples in by_label.items():
        signer_metadata_complete = all(
            isinstance(sample.get("signer_id"), str)
            and bool(sample["signer_id"].strip())
            for sample in examples
        )
        signers = defaultdict(list)
        signer_for_clip = []
        for index, sample in enumerate(examples):
            signer = sample.get("signer_id")
            signer_key = (
                str(signer).strip()
                if isinstance(signer, str) and signer.strip()
                else f"__clip_{index}"
            )
            signers[signer_key].append(sample)
            signer_for_clip.append(signer_key)
        if len(examples) < 5:
            continue

        records_by_group = defaultdict(list)
        motion_agreement_by_signer = defaultdict(lambda: defaultdict(list))
        component_peaks_by_clip = defaultdict(dict)
        feature_peaks_by_clip = defaultdict(lambda: defaultdict(dict))
        feature_signers = defaultdict(lambda: defaultdict(set))
        residuals_by_signer = {}
        audit_cases = []
        for clip_index, sample in enumerate(examples):
            held_out_signer = signer_for_clip[clip_index]
            training_samples = [
                training_sample
                for index, training_sample in enumerate(examples)
                if index != clip_index
            ]
            fold = build_dynamic_templates(
                training_samples,
                target_frames=target_frames,
                schema_version=SCHEMA_VERSION_V2,
            )
            signer_metrics = defaultdict(list)
            signer_feature_peaks = defaultdict(lambda: defaultdict(list))
            signer_residuals = defaultdict(lambda: defaultdict(list))
            residuals = {} if any(
                output is not None for output in (geometric_spread, geometric_audit, cross_audit)
            ) else None
            result = detect_errors(
                sample,
                label,
                fold,
                include_metrics=True,
                include_feature_statistics=True,
                geometric_residuals=residuals,
            )
            if residuals is not None:
                for group, features in residuals.items():
                    for feature, value in features.items():
                        signer_residuals[group][feature].append(value)
            if geometric_audit is not None or cross_audit is not None:
                audit_cases.append((held_out_signer, sample, fold, residuals))
            for group, component in result["components"].items():
                metrics = component.get("scoring_metrics")
                if metrics is None:
                    continue
                signer_metrics[group].append(metrics)
                if "motion_agreement_score" in metrics:
                    motion_agreement_by_signer[group][held_out_signer].append(metrics["motion_agreement_score"])
                for feature, peak in metrics.get("feature_peak_abs_z", {}).items():
                    signer_feature_peaks[group][feature].append(float(peak))

            clip_key = f"clip_{clip_index:04d}"
            for group, metrics in signer_metrics.items():
                record = {
                    "rmse": float(np.median([item["rmse"] for item in metrics])),
                    "outlier_rate": float(
                        np.median([item["outlier_rate"] for item in metrics])
                    ),
                    "component_peak_abs_z": float(
                        max(item.get("component_peak_abs_z", 0.0) for item in metrics)
                    ),
                }
                records_by_group[group].append(record)
                component_peaks_by_clip[group][clip_key] = record[
                    "component_peak_abs_z"
                ]
                for feature, peaks in signer_feature_peaks[group].items():
                    feature_peaks_by_clip[group][feature][clip_key] = float(max(peaks))
                    feature_signers[group][feature].add(held_out_signer)

            accumulated = residuals_by_signer.setdefault(
                held_out_signer, defaultdict(lambda: defaultdict(list))
            )
            for group, features in signer_residuals.items():
                for feature, values in features.items():
                    accumulated[group][feature].extend(values)

        if geometric_spread is not None and signer_metadata_complete:
            geometric_spread[label] = _loo_geometric_spread(residuals_by_signer)
        if (geometric_audit is not None or cross_audit is not None) and signer_metadata_complete:
            counts = defaultdict(lambda: {"evaluable_clips": 0, "flagged_clips": 0})
            cross_counts = defaultdict(int)
            for signer, sample, fold, residuals in audit_cases:
                fold["geometric_spread"] = {
                    label: _loo_geometric_spread(residuals_by_signer, exclude_signer=signer)
                }
                if cross_audit is not None:
                    result = detect_errors(sample, label, fold)
                    confirmed = {
                        "face_distance" if error["dimension"] == "distance" else "thumb_distance"
                        for primary in result["errors"] if isinstance(primary, dict)
                        for error in [primary, *primary.get("supporting_measurements", [])]
                        if error["confidence_basis"] == "coincident_cross_measurement_support_pending_external_validation"
                    }
                    cross_counts["clips"] += 1
                    cross_counts["any"] += bool(confirmed)
                    for family in confirmed:
                        cross_counts[family] += 1
                if geometric_audit is None:
                    continue
                hits = {}
                detect_errors(
                    sample, label, fold, geometric_hits=hits, experimental_generated=True
                )
                evaluable = {
                    _measurement_threshold_key(group, feature)
                    for group, features in residuals.items()
                    for feature in features
                }
                flagged = {
                    _measurement_threshold_key(group, feature)
                    for group, features in hits.items()
                    for feature in features
                }
                for group, measurement in evaluable:
                    count = counts[f"{group}.{measurement}"]
                    count["evaluable_clips"] += 1
                    count["flagged_clips"] += (group, measurement) in flagged
            if geometric_audit is not None:
                geometric_audit[label] = dict(counts)
            if cross_audit is not None:
                cross_audit[label] = dict(cross_counts)

        baselines = {}
        for group, records in records_by_group.items():
            if len(records) < 5:
                continue
            rmse_values = np.asarray([item["rmse"] for item in records], dtype=float)
            outlier_values = np.asarray(
                [item["outlier_rate"] for item in records], dtype=float
            )
            ordered_component_peaks = {
                clip: float(component_peaks_by_clip[group][clip])
                for clip in sorted(component_peaks_by_clip[group])
            }
            component_peaks = np.asarray(
                list(ordered_component_peaks.values()), dtype=float
            )
            base, p90, bad_rmse = np.percentile(
                rmse_values, [35, 90, BAD_PERCENTILE]
            )
            feature_thresholds = {}
            feature_distributions = {}
            feature_clip_distributions = {}
            for feature, peaks_by_clip in feature_peaks_by_clip[group].items():
                ordered_peaks = {
                    clip: float(peaks_by_clip[clip])
                    for clip in sorted(peaks_by_clip)
                }
                values = np.asarray(list(ordered_peaks.values()), dtype=float)
                if not values.size or not np.any(values > 0):
                    continue
                review_abs_z, bad_abs_z = np.percentile(
                    values, [REVIEW_PERCENTILE, BAD_PERCENTILE]
                )
                feature_thresholds[feature] = {
                    "review_abs_z": float(review_abs_z),
                    "bad_abs_z": float(bad_abs_z),
                    "sample_count": int(values.size),
                    "reliable": (
                        signer_metadata_complete
                        and len(feature_signers[group][feature])
                        >= BAD_THRESHOLD_MIN_SIGNERS
                    ),
                }
                feature_distributions[feature] = values.tolist()
                feature_clip_distributions[feature] = ordered_peaks
            baselines[group] = {
                "base_rmse": float(base),
                "p90_rmse": float(p90),
                "bad_rmse": float(bad_rmse),
                "positive_p99_5_rmse": float(bad_rmse),
                "bad_rmse_source": "positive_leave_one_clip_out_p99_5",
                "expected_outlier_rate": float(
                    np.percentile(outlier_values, REVIEW_PERCENTILE)
                ),
                "sample_count": len(records),
                "clip_count": len(examples),
                "signer_count": len(signers),
                "fold_method": "leave_one_clip_out",
                "signer_metadata_complete": signer_metadata_complete,
                "bad_threshold_min_signers": BAD_THRESHOLD_MIN_SIGNERS,
                "bad_threshold_reliable": (
                    signer_metadata_complete
                    and len(signers) >= BAD_THRESHOLD_MIN_SIGNERS
                ),
                "component_peak_abs_z_distribution": component_peaks.tolist(),
                "component_peak_abs_z_by_clip": ordered_component_peaks,
                "feature_peak_abs_z_distribution": feature_distributions,
                "feature_peak_abs_z_by_clip": feature_clip_distributions,
                "feature_thresholds": feature_thresholds,
            }
            agreement = motion_agreement_by_signer[group]
            if signer_metadata_complete and len(agreement) >= GEOMETRIC_THRESHOLD_MIN_SIGNERS:
                # Calibrate review on held-out positive clips, giving each signer equal weight.
                signer_scores = [np.median(scores) for scores in agreement.values()]
                baselines[group]["motion_agreement_p10"] = float(np.percentile(signer_scores, 10))
        calibration[label] = baselines
    return calibration


def fit_bad_rmse(samples, templates, baselines):
    """Record wrong-attempt separation without replacing positive tolerances."""
    wrong_rmse = defaultdict(list)
    for sample in samples:
        label = sample["label"]
        result = detect_errors(sample, label, templates, include_metrics=True)
        for group, component in result["components"].items():
            if "scoring_metrics" in component:
                wrong_rmse[label, group].append(component["scoring_metrics"]["rmse"])

    updated = {}
    for label, groups in baselines.items():
        updated[label] = {}
        for group, baseline in groups.items():
            values = wrong_rmse[label, group]
            stats = dict(baseline, bad_sample_count=len(values))
            if len(values) >= 5:
                median = float(np.median(values))
                stats["incorrect_rmse_median"] = median
                stats["incorrect_separates_from_positive_p90"] = (
                    median > baseline["p90_rmse"]
                )
            updated[label][group] = stats
    return updated


def save_templates(path, templates):
    """Persist arrays returned by ``build_dynamic_templates`` as NPZ."""
    path = Path(path)
    required = (
        "labels",
        "means",
        "stds",
        "duration_means",
        "duration_stds",
        "movement_means",
        "movement_stds",
    )
    missing = [key for key in required if key not in templates]
    if missing:
        raise ValueError(f"Template thiếu trường: {', '.join(missing)}")
    with path.open("wb") as file:
        np.savez_compressed(
            file,
            schema_version=np.asarray(
                templates.get("schema_version", SCHEMA_VERSION), dtype=np.int64
            ),
            template_statistics_version=templates.get(
                "template_statistics_version", np.asarray(1, dtype=np.int64)
            ),
            **{
                key: templates[key]
                for key in (
                    "wrist_phase_reference",
                    "valid_counts",
                    "required_features",
                    "movement_valid_counts",
                    "handedness_classes",
                    "handedness_counts",
                )
                if key in templates
            },
            labels=templates["labels"],
            means=templates["means"],
            stds=templates["stds"],
            duration_means=templates["duration_means"],
            duration_stds=templates["duration_stds"],
            movement_means=templates["movement_means"],
            movement_stds=templates["movement_stds"],
            target_frames=templates.get(
                "target_frames",
                np.asarray(templates["means"].shape[1], dtype=np.int64),
            ),
            signer_counts=templates.get(
                "signer_counts",
                np.zeros(len(templates["labels"]), dtype=np.int64),
            ),
            sample_counts=templates.get(
                "sample_counts",
                np.zeros(len(templates["labels"]), dtype=np.int64),
            ),
        )


def build_popsign_templates(
    samples,
    validation_signers,
    target_frames=32,
    *,
    schema_version=SCHEMA_VERSION,
    seed=42,
):
    """Build templates with a signer-disjoint split for PopSign recordings.

    Select at most 24 training and 6 validation clips per label, cycling
    through signers before selecting another clip from the same signer.
    """
    if isinstance(validation_signers, (str, bytes)):
        raise ValueError("validation_signers must be an iterable of signer IDs")
    held_signers = {str(signer).strip() for signer in validation_signers}
    if not held_signers or "" in held_signers:
        raise ValueError("validation_signers must contain valid signer IDs")
    if not isinstance(target_frames, int) or target_frames < 1:
        raise ValueError("target_frames must be a positive integer")
    if schema_version not in (SCHEMA_VERSION, SCHEMA_VERSION_V2):
        raise ValueError(f"Unsupported feature schema version: {schema_version}")

    rng = np.random.default_rng(seed)
    grouped = defaultdict(lambda: defaultdict(list))
    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"sample {sample_index} must be a dictionary")
        raw_signer = sample.get("signer_id")
        signer = "" if raw_signer is None else str(raw_signer).strip()
        if not signer:
            raise ValueError(f"sample {sample_index} needs a PopSign signer_id")
        if sample.get("schema_version", schema_version) != schema_version:
            raise ValueError(f"sample {sample_index} uses a different feature schema")
        label = sample.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"sample {sample_index} needs a valid label")
        label = label.strip()
        grouped[label][signer].append({**sample, "label": label, "signer_id": signer})

    if not grouped:
        raise ValueError("At least one PopSign feature sample is required")

    def select_clips(by_signer, limit):
        queues = deque()
        for signer in rng.permutation(sorted(by_signer)):
            clips = by_signer[signer]
            queues.append(deque(clips[i] for i in rng.permutation(len(clips))))

        selected = []
        while queues and len(selected) < limit:
            clips = queues.popleft()
            selected.append(clips.popleft())
            if clips:
                queues.append(clips)
        return selected

    training, validation = [], []
    for label, by_signer in sorted(grouped.items()):
        train_pool = {
            s: clips for s, clips in by_signer.items() if s not in held_signers
        }
        val_pool = {s: clips for s, clips in by_signer.items() if s in held_signers}
        if not train_pool or not val_pool:
            raise ValueError(
                f"Label {label!r} needs videos from both training and validation signers"
            )
        training.extend(select_clips(train_pool, 24))
        validation.extend(select_clips(val_pool, 6))

    templates = build_dynamic_templates(
        training, target_frames=target_frames, schema_version=schema_version
    )
    return templates, validation
