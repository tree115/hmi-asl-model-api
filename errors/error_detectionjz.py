"""Template-based handshape, orientation and motion analysis for dynamic J/Z."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from errors.error_detection_dynamic import _align_to_template, _dtw_path
from errors.handshape import HANDSHAPE_FEATURES
from errors.orientation_dynamic import ORIENTATION_FEATURES
from features.feature_extractionjz import FEATURE_VERSION
from errors import jz_coaching

SCHEMA_VERSION = 5
TRAJECTORY_STD_FLOOR = 0.08
HANDSHAPE_STD_FLOOR = 0.04
ORIENTATION_STD_FLOOR = 0.10
DEFAULT_DEVIATION_THRESHOLD = 2.0
_TARGETS = ("J", "Z")
_FINGERS = ("index", "pinky")
_SIGNING_FINGER = {"J": "pinky", "Z": "index"}
_COMPONENT_WEIGHTS = {"handshape": 0.30, "orientation": 0.15, "trajectory": 0.55}

FEATURES = {
    "handshape": tuple(HANDSHAPE_FEATURES.values()),
    "orientation": tuple(ORIENTATION_FEATURES[i] for i in (4, 5, 0, 1)),
    "trajectory": tuple(
        {
            "feature": f"{finger}_tip_d{axis}_from_start",
            "unit": "palm_lengths",
            "finger": finger,
        }
        for finger in _FINGERS
        for axis in ("x", "y")
    ),
    "movement_features": (
        {"feature": "large_turn_count", "unit": "count"},
        {"feature": "absolute_turn_radians", "unit": "radians"},
        {"feature": "signed_turn_radians", "unit": "radians"},
        {"feature": "path_length", "unit": "palm_lengths"},
        {"feature": "bbox_width_fraction", "unit": "ratio"},
        {"feature": "endpoint_x", "unit": "palm_lengths"},
        {"feature": "endpoint_y", "unit": "palm_lengths"},
    ),
}
MOVEMENT_GLOBAL_STD_MIN = {
    "large_turn_count": 0.5,
    "absolute_turn_radians": 0.45,
    "signed_turn_radians": 0.45,
    "path_length": 0.15,
    "bbox_width_fraction": 0.10,
    "endpoint_x": 0.10,
    "endpoint_y": 0.10,
}
DETECTOR_VERSION = "jz-1"
_REQUIRED_STATS = ("handshape", "orientation", "trajectory", "movement_features")


def _target(value):
    if not isinstance(value, str):
        raise ValueError("target must be 'J' or 'Z'")
    target = value.strip().upper()
    if target not in _TARGETS:
        raise ValueError("target must be 'J' or 'Z'")
    return target


def _positive_finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _feature_array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return array


def _movement_vector(motion):
    """Map clip-level metrics to the order defined by this schema."""
    extent = np.asarray(motion["bbox_max"]) - np.asarray(motion["bbox_min"])
    span = float(extent.sum())
    values = {
        **motion,
        # Width/(width + height) stays finite even for a horizontal stroke.
        "bbox_width_fraction": float(extent[0] / span) if span > 0 else 0.0,
        "endpoint_x": motion["endpoint"][0],
        "endpoint_y": motion["endpoint"][1],
    }
    return np.asarray(
        [values[item["feature"]] for item in FEATURES["movement_features"]]
    )


def _observations(features, target, frames):
    if (
        not isinstance(features, Mapping)
        or features.get("feature_version") != FEATURE_VERSION
    ):
        raise ValueError("unsupported J/Z feature version")
    if features.get("label") is not None and _target(features["label"]) != target:
        raise ValueError("feature label does not match the requested target")
    if features.get("target_frames") != frames:
        raise ValueError("feature trajectory length does not match the template")

    tracks = features["movement"]
    trajectory = np.column_stack(
        [
            _feature_array(tracks[finger]["trajectory"], (frames, 2), finger)
            for finger in _FINGERS
        ]
    )
    observations = {
        "trajectory": trajectory,
        "handshape": _feature_array(
            features["handshape"], (frames, len(FEATURES["handshape"])), "handshape"
        ),
        "orientation": _feature_array(
            features["orientation_image_sequence"],
            (frames, len(FEATURES["orientation"])),
            "image orientation",
        ),
        "movement_features": _feature_array(
            _movement_vector(tracks[_SIGNING_FINGER[target]]),
            (len(FEATURES["movement_features"]),),
            "movement_features",
        ),
    }
    if features.get("orientation_delta_reference") == "shoulder":
        observations["orientation_shoulder"] = _feature_array(
            features["orientation_sequence"],
            observations["orientation"].shape,
            "shoulder orientation",
        )
    return observations


def _signer_groups(rows):
    groups = {}
    for index, row in enumerate(rows):
        signer = row["signer"]
        key = ("signer", str(signer)) if signer else ("clip", index)
        groups.setdefault(key, []).append(index)
    return groups.values()


def _trajectory_medoid(rows, floor):
    """Choose the observed trajectory with lowest signer-balanced DTW cost."""
    tracks = [row["trajectory"] for row in rows]
    scale = np.full(tracks[0].shape[1], floor)
    weights = np.empty(len(rows))
    for indices in _signer_groups(rows):
        weights[indices] = 1 / len(indices)
    costs = np.zeros(len(rows))
    for i, first in enumerate(tracks):
        for j in range(i + 1, len(tracks)):
            _, cost = _dtw_path(first, tracks[j], scale)
            costs[i] += weights[j] * cost
            costs[j] += weights[i] * cost
    return rows[int(np.argmin(costs))]


def _stats(rows, group, floor, *, medoid=None):
    rows = [row for row in rows if group in row]
    samples = [row[group] for row in rows]
    if medoid is not None and len(samples) > 1:
        anchor = medoid[group]
        scale = np.broadcast_to(floor, anchor.shape[-1:])
        samples = [
            sample if row is medoid else _align_to_template(sample, anchor, scale)[0]
            for row, sample in zip(rows, samples)
        ]
    samples = np.stack(samples)
    signer_means = np.stack(
        [samples[indices].mean(axis=0) for indices in _signer_groups(rows)]
    )
    return {
        f"{group}_mean": signer_means.mean(axis=0),
        f"{group}_std": np.maximum(signer_means.std(axis=0), floor),
    }


def build_jz_templates(samples, *, trajectory_std_floor=TRAJECTORY_STD_FLOOR):
    """Build per-letter reference statistics from correctly signed clips."""
    trajectory_std_floor = _positive_finite(
        trajectory_std_floor, "trajectory_std_floor"
    )
    grouped = {label: [] for label in _TARGETS}
    frames = None
    handedness_normalization = set()
    for sample in samples:
        if not isinstance(sample, Mapping) or not isinstance(
            sample.get("features"), Mapping
        ):
            raise ValueError("each sample must contain a feature mapping")
        features = sample["features"]
        preprocessing = features.get("preprocessing")
        if not isinstance(preprocessing, Mapping):
            raise ValueError("feature preprocessing metadata is required")
        handedness = preprocessing.get("handedness")
        if handedness not in (None, "Left", "Right"):
            raise ValueError("invalid feature handedness metadata")
        if not isinstance(preprocessing.get("image_mirrored"), bool):
            raise ValueError("feature image_mirrored metadata must be boolean")
        handedness_normalization.add(handedness is not None)
        label = _target(sample.get("label", features.get("label")))
        if frames is None:
            frames = features.get("target_frames")
            if not isinstance(frames, int) or frames < 12:
                raise ValueError("invalid J/Z sample frame count")
        row = _observations(features, label, frames)
        row["planar"] = features.get("planar")
        row["signer"] = sample.get("signer_id")
        grouped[label].append(row)

    if len(handedness_normalization) != 1:
        raise ValueError(
            "all reference clips must either provide handedness or leave it unknown"
        )
    labels = {}
    movement_floors = np.asarray(
        [
            MOVEMENT_GLOBAL_STD_MIN[item["feature"]]
            for item in FEATURES["movement_features"]
        ]
    )
    for label, rows in grouped.items():
        if not rows:
            continue
        medoid = _trajectory_medoid(rows, trajectory_std_floor)
        reference = {
            "sample_count": len(rows),
            "signer_count": len({str(row["signer"]) for row in rows if row["signer"]}),
            **_stats(rows, "handshape", HANDSHAPE_STD_FLOOR, medoid=medoid),
            **_stats(rows, "orientation", ORIENTATION_STD_FLOOR, medoid=medoid),
            **_stats(rows, "trajectory", trajectory_std_floor, medoid=medoid),
            **_stats(rows, "movement_features", movement_floors),
        }
        shoulder_rows = [row for row in rows if "orientation_shoulder" in row]
        if shoulder_rows:
            shoulder_medoid = (
                medoid
                if "orientation_shoulder" in medoid
                else _trajectory_medoid(shoulder_rows, trajectory_std_floor)
            )
            reference.update(
                _stats(
                    shoulder_rows,
                    "orientation_shoulder",
                    ORIENTATION_STD_FLOOR,
                    medoid=shoulder_medoid,
                )
            )
        if all(row["planar"] is not None for row in rows):
            reference.update(jz_coaching.profile(rows, label, medoid))
        labels[label] = reference

    templates = {
        "schema_version": SCHEMA_VERSION,
        "feature_version": FEATURE_VERSION,
        "target_frames": frames,
        "labels": labels,
        "preprocessing": {
            "handedness_normalized": handedness_normalization.pop(),
            "coordinate_system": "unmirrored_image_axes",
        },
    }
    _validate_templates(templates)
    return templates


def _validate_templates(templates):
    if (
        not isinstance(templates, Mapping)
        or templates.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError("unsupported J/Z template schema")
    if templates.get("feature_version") != FEATURE_VERSION:
        raise ValueError("template feature version does not match this extractor")
    frames = templates.get("target_frames")
    labels = templates.get("labels")
    if (
        not isinstance(frames, int)
        or frames < 12
        or not isinstance(labels, Mapping)
        or not labels
    ):
        raise ValueError("invalid J/Z template dimensions or labels")

    for label, reference in labels.items():
        if label != _target(label) or not isinstance(reference, Mapping):
            raise ValueError(f"invalid template for {label}")
        try:
            sample_count = int(reference["sample_count"])
            signer_count = int(reference["signer_count"])
            if sample_count < 1 or not 0 <= signer_count <= sample_count:
                raise ValueError("invalid sample or signer count")
            groups = list(_REQUIRED_STATS)
            if "planar_reference" in reference:
                _feature_array(reference["planar_reference"], (frames, 10), "planar_reference")
                lo, hi = _feature_array(reference["aspect_limits"], (2,), "aspect_limits")
                marks = np.asarray(reference["stroke_marks"])
                if (lo < 0 or hi <= lo or marks.shape != (3 if label == "J" else 4,)
                        or marks.dtype.kind not in "iu" or marks[0] != 0
                        or marks[-1] != frames - 1 or np.any(np.diff(marks.astype(int)) <= 0)):
                    raise ValueError("invalid planar reference measurements or stroke marks")
            if (
                "orientation_shoulder_mean" in reference
                or "orientation_shoulder_std" in reference
            ):
                groups.append("orientation_shoulder")
            for group in groups:
                size = len(
                    FEATURES[
                        "orientation" if group == "orientation_shoulder" else group
                    ]
                )
                shape = (size,) if group == "movement_features" else (frames, size)
                _feature_array(reference[f"{group}_mean"], shape, f"{group}_mean")
                std = _feature_array(reference[f"{group}_std"], shape, f"{group}_std")
                if (std <= 0).any():
                    raise ValueError(f"{group}_std must be positive")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid template arrays for {label}: {exc}") from exc
    thresholds = templates.get("score_thresholds", {})
    if not isinstance(thresholds, Mapping) or any(
        label not in labels
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or not 0 <= value <= 100
        for label, value in thresholds.items()
    ):
        raise ValueError("invalid J/Z calibrated score thresholds")
    preprocessing = templates.get("preprocessing")
    if preprocessing is not None and (
        not isinstance(preprocessing, Mapping)
        or not isinstance(preprocessing.get("handedness_normalized"), bool)
        or preprocessing.get("coordinate_system") != "unmirrored_image_axes"
    ):
        raise ValueError("invalid J/Z preprocessing metadata")
    return frames


def _score(z_scores):
    values = np.asarray(z_scores, dtype=float)
    if values.size == 0:
        return None
    rmse = float(np.sqrt(np.mean(np.minimum(np.abs(values), 4.0) ** 2)))
    return round(100.0 * (1.0 - min(rmse, 4.0) / 4.0), 1)


def _issue(code, group, actual, expected, z, threshold, frames, **params):
    magnitude = abs(float(z))
    return {
        "code": code,
        "priority": round(min(magnitude / (2 * threshold), 1.0), 3),
        "severity": "major" if magnitude >= 1.5 * threshold else "moderate",
        "phase": "whole",
        "input_frames": frames,
        "params": {
            "expected": round(float(expected), 4),
            "actual": round(float(actual), 4),
            **params,
        },
        "cause_group": group,
    }


def _sequence_score(actual, reference, std, valid=None):
    indices = np.arange(len(actual)) if valid is None else np.flatnonzero(valid)
    path, _ = _dtw_path(actual[indices], reference, std)
    matches = [[] for _ in reference]
    for sample, template in path:
        matches[template].append(indices[sample])
    aligned = np.stack([actual[indices].mean(axis=0) for indices in matches])
    return (aligned - reference) / std, aligned, matches


def _evaluate(features, target, reference, frame_count, threshold, *, collect_issues):
    data = _observations(features, target, frame_count)
    orientation_key = (
        "orientation_shoulder"
        if "orientation_shoulder" in data and "orientation_shoulder_mean" in reference
        else "orientation"
    )
    start = features.get("segment_start_frame")
    end = features.get("segment_end_frame")
    whole = [int(start), int(end)] if start is not None and end is not None else None
    issues = []
    components = {}
    for group in _COMPONENT_WEIGHTS:
        key = orientation_key if group == "orientation" else group
        mean = reference[f"{key}_mean"]
        source = np.asarray(features["source_frames"])
        missing = features.get("unobserved_frames", [])
        valid = ~np.isin(source, missing)
        if group == "trajectory":
            valid = np.ones(frame_count, dtype=bool)
            for finger in _FINGERS:
                offsets = features["movement"][finger]["source_frames"]
                valid &= ~np.isin(np.asarray(offsets) + start, missing)
        if not valid.any():
            components[group] = {"score": None}
            raise ValueError("insufficient observed frames for comparison")
        z, aligned, matches = _sequence_score(data[key], mean, reference[f"{key}_std"], valid)
        components[group] = {"score": _score(z)}
        if not collect_issues:
            continue
        for column, metadata in enumerate(FEATURES[group]):
            source = features.get("source_frames")
            if group == "trajectory":
                source = features["movement"][metadata["finger"]].get("source_frames")
                if source is not None and start is not None:
                    source = np.asarray(source) + start
                else:
                    source = None
            span = whole
            runs = []
            for sign in (-1, 1):
                active = np.flatnonzero(sign * z[:, column] >= threshold)
                for run in np.split(active, np.flatnonzero(np.diff(active) != 1) + 1):
                    if len(run) < 2:
                        continue
                    observed = np.unique(np.asarray(source)[np.concatenate([matches[k] for k in run])])
                    if len(observed) >= 3 and not np.any(
                        (np.asarray(missing) >= observed[0]) & (np.asarray(missing) <= observed[-1])
                    ):
                        peak = int(run[np.argmax(np.abs(z[run, column]))])
                        runs.append((abs(z[peak, column]), peak, [int(observed[0]), int(observed[-1])]))
            if not runs:
                continue
            _, step, span = max(runs)
            deviation = z[step, column]
            feature = metadata["feature"]
            scale = metadata.get("scale", 1.0)
            issue = _issue(
                f"{group}.{feature}_deviation",
                group,
                aligned[step, column] * scale,
                mean[step, column] * scale,
                deviation,
                threshold,
                span,
                unit=metadata["unit"],
            )
            issue["template_step"] = step
            if source is not None:
                issue["phase"] = (
                    "start"
                    if step < frame_count / 3
                    else ("end" if step >= 2 * frame_count / 3 else "middle")
                )
            issues.append(issue)

    values = data["movement_features"]
    means = reference["movement_features_mean"]
    z = (values - means) / reference["movement_features_std"]
    trajectory = components["trajectory"]
    trajectory["score"] = round((trajectory["score"] + _score(z)) / 2, 1)
    if collect_issues:
        for index, metadata in enumerate(FEATURES["movement_features"]):
            if abs(z[index]) < threshold:
                continue
            name = metadata["feature"]
            low = z[index] < 0
            direction = "low" if low else "high"
            code = f"jz.{name}_{direction}"
            group = "trajectory_shape"
            params = {"unit": metadata["unit"]}
            if name == "large_turn_count":
                code = f"{target.lower()}.corner_count_{direction}"
            elif name == "path_length":
                group = "trajectory_scale"
                code = "jz.stroke_too_small" if low else "jz.stroke_too_large"
                if means[index] > 0:
                    params["ratio"] = round(float(values[index] / means[index]), 4)
            issues.append(
                _issue(
                    code,
                    group,
                    values[index],
                    means[index],
                    z[index],
                    threshold,
                    whole,
                    **params,
                )
            )
    score = round(
        sum(
            weight * components[group]["score"]
            for group, weight in _COMPONENT_WEIGHTS.items()
        ),
        1,
    )
    return score, components, issues, orientation_key


def detect_jz_errors(
    features, target, templates, *, deviation_threshold=DEFAULT_DEVIATION_THRESHOLD
):
    """Return JSON-serializable measurements and issue codes for downstream use."""
    target = _target(target)
    threshold = _positive_finite(deviation_threshold, "deviation_threshold")
    frame_count = _validate_templates(templates)
    references = templates["labels"]
    reference = references[target]
    template_preprocessing = templates.get("preprocessing")
    input_preprocessing = features.get("preprocessing")
    if template_preprocessing is not None:
        if not isinstance(input_preprocessing, Mapping):
            raise ValueError("input preprocessing metadata is required")
        input_handedness_normalized = input_preprocessing.get("handedness") in (
            "Left",
            "Right",
        )
        if (
            input_handedness_normalized
            != template_preprocessing["handedness_normalized"]
        ):
            raise ValueError(
                "input handedness normalization does not match the J/Z template"
            )
    coaching = None
    planar_score = None
    if "planar_reference" in reference:
        planar_result = jz_coaching.feedback(features, reference, target)
        if planar_result is None:
            return {"status": "retry", "reason": "capture_quality", "message": jz_coaching.RETRY,
                    "score": None, "issues": [], "learner_feedback": []}
        coaching, planar_score = planar_result
    score, components, issues, orientation_key = _evaluate(
        features,
        target,
        reference,
        frame_count,
        threshold,
        collect_issues=True,
    )
    closest = {"label": target, "score": score}
    for other, other_reference in references.items():
        if other == target:
            continue
        other_score, *_ = _evaluate(
            {**features, "label": None},
            other,
            other_reference,
            frame_count,
            threshold,
            collect_issues=False,
        )
        if other_score > closest["score"]:
            closest = {"label": other, "score": other_score}

    cutoff = templates.get("score_thresholds", {}).get(target)
    if reference["signer_count"] < 2:
        cutoff = None
    margin = round(score - cutoff, 1) if cutoff is not None else None
    issues.sort(key=lambda item: (item["severity"] != "major", -item["priority"]))
    for index, issue in enumerate(issues, 1):
        issue["id"] = f"i{index}"

    motion = features["movement"][_SIGNING_FINGER[target]]
    warnings = []
    if features.get("interpolated_frames", 0):
        warnings.append("tracking.interpolated")
    if cutoff is None:
        warnings.append("template.uncalibrated")
    if reference["signer_count"] < 2:
        warnings.append("template.insufficient_signers")
    passed = margin >= 0 if margin is not None else None
    error = {
        "status": ("below_threshold" if passed is False else "passed" if passed
                   else "needs_review" if issues else "reference_only"),
        "passed": passed,
        "issue_counts": {
            group: sum(i["cause_group"] == group for i in issues)
            for group in dict.fromkeys(i["cause_group"] for i in issues)
        },
        "primary_issue": issues[0]["id"] if issues else None,
        "warnings": warnings,
    }
    return {
        "label": target,
        "status": "ok",
        "confidence": None,
        "detector_version": DETECTOR_VERSION,
        "learner_feedback": coaching,
        "planar_reference_score": planar_score,
        "score": score,
        "passed": passed,
        "error": error,
        "feedback_mode": "calibrated" if margin is not None else "reference_only",
        "reference_signer_count": int(reference["signer_count"]),
        "margin": margin,
        "closest_label": closest,
        "components": components,
        "primary_issue": issues[0]["id"] if issues else None,
        "issues": issues,
        "strengths": (
            [{"code": "handshape.stable"}]
            if components["handshape"]["score"] >= 85
            and not any(issue["cause_group"] == "handshape" for issue in issues)
            else []
        ),
        "measurements": {
            "corner_count": int(motion["large_turn_count"]),
            "path_length_palm": float(motion["path_length"]),
            "duration_seconds": features.get("duration_seconds"),
            "orientation_reference": (
                "shoulders" if orientation_key.endswith("_shoulder") else "image_axes"
            ),
        },
        "quality": {
            "coverage": {"dominant_hand_present": features.get("hand_coverage")},
            "warnings": warnings,
        },
    }


def save_jz_templates(path, templates):
    """Save templates as a non-pickled NumPy archive."""
    _validate_templates(templates)
    labels = templates["labels"]
    metadata = {
        key: templates[key]
        for key in ("schema_version", "feature_version", "target_frames")
    }
    metadata["labels"] = list(labels)
    if "preprocessing" in templates:
        metadata["preprocessing"] = templates["preprocessing"]
    if "score_thresholds" in templates:
        metadata["score_thresholds"] = templates["score_thresholds"]
    arrays = {"metadata": np.asarray(json.dumps(metadata))}
    for label, reference in labels.items():
        for name, value in reference.items():
            arrays[f"{label.lower()}_{name}"] = np.asarray(value)
    np.savez_compressed(Path(path), **arrays)


def load_jz_templates(path):
    """Load a J/Z template archive written by save_jz_templates."""
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("unsupported J/Z template schema")
            labels = {}
            for label in metadata["labels"]:
                prefix = _target(label).lower() + "_"
                reference = {
                    name[len(prefix) :]: archive[name]
                    for name in archive.files
                    if name.startswith(prefix)
                }
                for key in ("sample_count", "signer_count"):
                    reference[key] = int(reference[key].item())
                labels[label] = reference
            templates = {**metadata, "labels": labels}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid J/Z template archive: {exc}") from exc
    _validate_templates(templates)
    return templates
