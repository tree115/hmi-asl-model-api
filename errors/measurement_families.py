"""Generate geometry from V2 coordinates without adding template feature columns."""

from dataclasses import dataclass
import re

import numpy as np

from errors.threshold_config import FACE_REFERENCE_MAX_DISTANCE, GENERATED_FAMILIES


@dataclass(frozen=True)
class Observation:
    family: str
    feature: str
    actual: np.ndarray
    reference: np.ndarray
    aligned: bool
    support_delta: np.ndarray | None = None


def _points(values, valid, columns):
    def point(name):
        indices = [columns[f"{name}_{axis}"] for axis in "xy"]
        return np.where(valid[:, indices].all(axis=1)[:, None], values[:, indices], np.nan)

    left = point("pose_left_shoulder")
    right = point("pose_right_shoulder")
    width = np.linalg.norm(right - left, axis=1)
    scale = np.where(width > 1e-6, width, np.nan)[:, None]
    center = (left + right) / 2
    hand_pattern = re.compile(
        r"(dominant|other)_(wrist|(thumb|index|middle|ring|pinky)_(cmc|mcp|ip|pip|dip|tip))_x"
    )
    hands = {
        name[:-2]: (point(name[:-2]) - center) / scale
        for name in columns if hand_pattern.fullmatch(name)
    }
    face = {
        part: (point(f"pose_{part}") - center) / scale
        for part in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
    }
    lips = np.stack([point(f"lip_{index}") for index in range(40)])
    face["mouth"] = (lips.mean(axis=0) - center) / scale
    return hands, {
        "face": face,
        "shoulder": {"left_shoulder": (left - center) / scale, "right_shoulder": (right - center) / scale},
        # V2 tracks the upper torso at the shoulder midpoint.
        "torso": {"upper_torso": (center - center) / scale},
        "other_hand": {name: coords for name, coords in hands.items() if name.startswith("other_")},
    }


def _signals(family, points, other_points):
    hands, references = points
    others, other_references = other_points
    for name, hand in hands.items():
        if family.references == "other_hand" and name.startswith("other_"):
            continue
        for anchor, target in references[family.references].items():
            actual = hand - target
            expected = others[name] - other_references[family.references][anchor]
            yield name, anchor, actual, expected


def _wrist_statistics(operation, path, duration):
    live = np.flatnonzero(np.isfinite(path).all(axis=1))
    if len(live) < 4 or len(live) / len(path) < 0.8:
        return {}
    # Keep timestamps while interpolating short gaps between observed samples.
    ticks = np.arange(live[0], live[-1] + 1)
    if np.diff(live).max() > max(2, round(0.08 * len(path))):
        return {}
    total_steps = len(path)
    path = np.column_stack([np.interp(ticks, live, axis[live]) for axis in path.T])
    if operation == "amplitude":
        return dict(zip("xy", np.ptp(path, axis=0)))
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = speed.sum()
    if operation == "path_length":
        return {"total": length}
    if length < 0.05:
        return {}
    if operation == "phase_order":
        return {
            axis: (np.argmax(path[:, i]) - np.argmin(path[:, i])) / (len(path) - 1)
            for i, axis in enumerate("xy")
            if np.ptp(path[:, i]) >= 0.12
        }
    if operation == "phase_time" and duration is not None and duration > 0:
        checkpoints = np.interp(
            [0.10, 0.35, 0.65, 0.90], np.r_[0, np.cumsum(speed)] / length,
            ticks * duration / (total_steps - 1),
        )
        return {**dict(zip(("early", "middle", "late"), np.diff(checkpoints))), "total": duration}
    return {}


def _feature_name(name, key, suffix):
    return f"{name}__{key}__{suffix}"


def _scalar(key, name, actual, reference, *, support_delta=None):
    return Observation(
        key, name, np.asarray([actual]), np.asarray([reference]), False, support_delta
    )


def generated_observations(native, aligned, reference, durations, columns, use, *, selected=None):
    native_values, native_valid = native
    aligned_values, aligned_valid = aligned
    reference_values, reference_valid = reference
    native_points = _points(*native, columns)
    aligned_points = _points(*aligned, columns)
    reference_points = _points(*reference, columns)
    for key, family in GENERATED_FAMILIES.items():
        if family.component not in use or (
            selected is not None and not any(f"__{key}__" in feature for feature in selected)
        ):
            continue
        if family.references:
            expected_native = iter(_signals(family, native_points, reference_points))
            for name, anchor, actual, expected in _signals(family, aligned_points, reference_points):
                _, _, actual_native, _ = next(expected_native)
                suffixes = ("x", "y") if family.operation == "offset" else ("distance",)
                close = np.linalg.norm(expected, axis=1) <= FACE_REFERENCE_MAX_DISTANCE
                if family.operation == "distance":
                    actual, expected, actual_native = (
                        np.linalg.norm(values, axis=1)[:, None]
                        for values in (actual, expected, actual_native)
                    )
                aligned_delta = actual - expected
                if family.references == "face":
                    actual = np.where(close[:, None], actual, np.nan)
                base = f"{name}_{anchor}"
                for col, suffix in enumerate(suffixes):
                    feature = _feature_name(base, key, suffix)
                    if selected is None or feature in selected:
                        yield Observation(key, feature, actual[:, col], expected[:, col], True)
                    full = _feature_name(base, key, f"median_{suffix}")
                    actual_col, reference_col = actual_native[:, col], expected[:, col]
                    if (selected is None or full in selected) and (
                        np.isfinite(actual_col).mean() >= 0.8 and np.isfinite(reference_col).mean() >= 0.8
                    ):
                        yield _scalar(
                            key, full, np.nanmedian(actual_col), np.nanmedian(reference_col),
                            support_delta=aligned_delta[:, col],
                        )
        elif family.operation == "median":
            for name, index in columns.items():
                matches = {
                    "handshape": name.endswith(("_curvature", "_mcp")) and ("_to_" in name or name.endswith("_curvature")),
                    "orientation": name.endswith("_elbow_angle"),
                    "movement": name.startswith("velocity_") and name.endswith(("_wrist_x", "_wrist_y")),
                }
                if not matches.get(family.component):
                    continue
                feature = _feature_name(name, key, "median")
                if selected is not None and feature not in selected:
                    continue
                if native_valid[:, index].mean() < 0.8 or reference_valid[:, index].mean() < 0.8:
                    continue
                scale = 180 if family.component == "orientation" else 1
                yield _scalar(
                    key, feature,
                    np.median(native_values[native_valid[:, index], index]) * scale,
                    np.median(reference_values[reference_valid[:, index], index]) * scale,
                    support_delta=np.where(
                        aligned_valid[:, index] & reference_valid[:, index],
                        (aligned_values[:, index] - reference_values[:, index]) * scale,
                        np.nan,
                    ),
                )
        else:
            for name, path in native_points[0].items():
                if not name.endswith("_wrist"):
                    continue
                actual = _wrist_statistics(family.operation, path, durations[0])
                expected = _wrist_statistics(family.operation, reference_points[0][name], durations[1])
                for suffix in sorted(actual.keys() & expected.keys()):
                    feature = _feature_name(name, key, suffix)
                    if selected is None or feature in selected:
                        yield _scalar(key, feature, actual[suffix], expected[suffix])
