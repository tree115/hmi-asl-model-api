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
    detect_errors,
)
from errors.movement import N_MOVEMENT_FEATURES, get_movement_features
from features import feature_extraction as fe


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


def _masked_statistics(values, valid, axis):
    counts = valid.sum(axis=axis)
    total = np.where(valid, values, 0).sum(axis=axis)
    mean = np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)
    squared = np.where(valid, (values - np.expand_dims(mean, axis)) ** 2, 0)
    std = np.sqrt(np.divide(squared.sum(axis=axis), counts, out=np.zeros_like(mean), where=counts > 0))
    return mean, std, counts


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
            source = np.asarray(sample.get("source_feature_validity", valid))
            if source.ndim != 2 or source.shape[1] != feature_count or source.dtype != bool or not len(source):
                raise ValueError("Invalid source_feature_validity")
            resampled = _resample_features(np.where(valid, features, np.nan), target_frames)
            quality = {
                "valid": _resample_validity(valid, target_frames),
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
    if masked:
        _, std, _ = _masked_statistics(
            np.concatenate(sequences), np.concatenate(validity), axis=0
        )
    else:
        std = np.std(np.stack(sequences), axis=(0, 1))
    scale = np.maximum(std, std_min)
    total_distances = np.zeros(len(sequences), dtype=float)
    for i, sequence in enumerate(sequences):
        for j in range(i):
            _, distance = _dtw_path(sequence, sequences[j], scale, validity[i], validity[j])
            total_distances[i] += distance
            total_distances[j] += distance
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


def build_dynamic_templates(
    samples, target_frames=32, *, schema_version=SCHEMA_VERSION
):
    """Build templates for the requested feature schema.

    Each sample mapping contains ``label``, per-frame ``features``,
    ``duration_seconds``, optional ``movement_features``, and optional
    ``signer_id``. Samples must all use ``schema_version``. They are resampled
    to ``target_frames`` and DTW-aligned within each label before statistics
    are computed.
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
    means = []
    stds = []
    duration_means = []
    duration_stds = []
    movement_means = []
    movement_stds = []
    signer_counts = []
    sample_counts = []
    valid_counts = []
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
        aligned, valid = _align_label_samples(label_samples, std_min)
        if valid is None:
            mean, std = aligned.mean(axis=0), aligned.std(axis=0)
        else:
            mean, std, counts = _masked_statistics(aligned, valid, axis=0)
            valid_counts.append(counts)
            coverage = np.stack([_column_coverage(sample["source"]) for sample in label_samples])
            # A feature is expected when most clips observe it for at least 80% of the sign.
            required_features.append((coverage >= MIN_COVERAGE).mean(axis=0) > 0.5)
        means.append(mean)
        stds.append(np.maximum(std, std_min[None, :]))

        durations = np.asarray([sample["duration"] for sample in label_samples])
        duration_means.append(float(durations.mean()))
        duration_stds.append(max(float(durations.std()), DURATION_STD_MIN))

        movements = np.stack([sample["movement"] for sample in label_samples])
        if valid is None:
            movement_mean, movement_std = movements.mean(axis=0), movements.std(axis=0)
        else:
            eligible = np.array([
                _movement_validity(sample["source"]).size > 0
                and _movement_validity(sample["source"]).all()
                and sample["complete_movement"]
                for sample in label_samples
            ])
            movement_mean, movement_std, counts = _masked_statistics(
                movements, eligible[:, None] & np.isfinite(movements), axis=0
            )
            movement_valid_counts.append(counts)
        movement_means.append(movement_mean)
        movement_stds.append(np.maximum(movement_std, MOVEMENT_GLOBAL_STD_MIN))
        signer_ids = {sample["signer_id"] for sample in label_samples}
        signer_counts.append(len(signer_ids - {""}))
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
    templates["feature_count"] = feature_count
    templates["target_frames"] = np.asarray(target_frames, dtype=np.int64)
    templates["signer_counts"] = np.asarray(signer_counts, dtype=np.int64)
    templates["sample_counts"] = np.asarray(sample_counts, dtype=np.int64)
    templates["handedness_classes"] = np.asarray(HANDEDNESS_CLASSES)
    templates["handedness_counts"] = np.stack(handedness_counts)
    if schema_version == SCHEMA_VERSION_V2:
        templates["valid_counts"] = np.stack(valid_counts)
        templates["required_features"] = np.stack(required_features)
        templates["movement_valid_counts"] = np.stack(movement_valid_counts)
    return templates


def fit_scoring_calibration(samples, target_frames=32):
    """Estimate V2 tolerances from leave-one-signer-out positive samples."""
    by_label = defaultdict(list)
    for sample in samples:
        by_label[sample["label"]].append(sample)

    calibration = {}
    for label, examples in by_label.items():
        signer_metadata_complete = all(
            sample.get("signer_id") is not None for sample in examples
        )
        signers = defaultdict(list)
        for index, sample in enumerate(examples):
            signer = sample.get("signer_id")
            signer_key = str(signer) if signer is not None else f"__clip_{index}"
            signers[signer_key].append(sample)
        if len(signers) < 5:
            continue

        records_by_group = defaultdict(list)
        feature_peaks_by_group = defaultdict(lambda: defaultdict(list))
        for held_out_signer, held_out_samples in signers.items():
            training_samples = [
                sample
                for signer, signer_samples in signers.items()
                if signer != held_out_signer
                for sample in signer_samples
            ]
            fold = build_dynamic_templates(
                training_samples,
                target_frames=target_frames,
                schema_version=SCHEMA_VERSION_V2,
            )
            signer_metrics = defaultdict(list)
            signer_feature_peaks = defaultdict(lambda: defaultdict(list))
            for sample in held_out_samples:
                result = detect_errors(
                    sample,
                    label,
                    fold,
                    include_metrics=True,
                    include_feature_statistics=True,
                )
                for group, component in result["components"].items():
                    metrics = component.get("scoring_metrics")
                    if metrics is None:
                        continue
                    signer_metrics[group].append(metrics)
                    for feature, peak in metrics.get("feature_peak_abs_z", {}).items():
                        signer_feature_peaks[group][feature].append(float(peak))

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
                for feature, peaks in signer_feature_peaks[group].items():
                    feature_peaks_by_group[group][feature].append(float(max(peaks)))

        baselines = {}
        for group, records in records_by_group.items():
            if len(records) < 5:
                continue
            rmse_values = np.asarray([item["rmse"] for item in records], dtype=float)
            outlier_values = np.asarray(
                [item["outlier_rate"] for item in records], dtype=float
            )
            component_peaks = np.asarray(
                [item["component_peak_abs_z"] for item in records], dtype=float
            )
            base, p90, bad_rmse = np.percentile(
                rmse_values, [35, 90, BAD_PERCENTILE]
            )
            feature_thresholds = {}
            feature_distributions = {}
            for feature, peaks in feature_peaks_by_group[group].items():
                values = np.asarray(peaks, dtype=float)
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
                        and int(values.size) >= BAD_THRESHOLD_MIN_SIGNERS
                    ),
                }
                feature_distributions[feature] = values.tolist()
            baselines[group] = {
                "base_rmse": float(base),
                "p90_rmse": float(p90),
                "bad_rmse": float(bad_rmse),
                "positive_p99_5_rmse": float(bad_rmse),
                "bad_rmse_source": "positive_leave_one_signer_out_p99_5",
                "expected_outlier_rate": float(
                    np.percentile(outlier_values, REVIEW_PERCENTILE)
                ),
                "sample_count": len(records),
                "clip_count": len(examples),
                "signer_metadata_complete": signer_metadata_complete,
                "bad_threshold_min_signers": BAD_THRESHOLD_MIN_SIGNERS,
                "bad_threshold_reliable": (
                    signer_metadata_complete
                    and len(records) >= BAD_THRESHOLD_MIN_SIGNERS
                ),
                "component_peak_abs_z_distribution": component_peaks.tolist(),
                "feature_peak_abs_z_distribution": feature_distributions,
                "feature_thresholds": feature_thresholds,
            }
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
            **{
                key: templates[key]
                for key in (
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
