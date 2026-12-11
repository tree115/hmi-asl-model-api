"""Handshape, signed orientation and fingertip motion for dynamic J/Z."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from ai.motion import fit_z
from features.jz_planar import j_geometry, measure, median_tip_path
from errors.handshape import HANDSHAPE_FEATURES
from errors.orientation_dynamic import ORIENTATION_FEATURES
from features.feature_extraction_dynamic import (
    calc_distance_per_frame,
    calc_hand_angle_midpoint,
    calc_palm_orientation_feats,
    calc_shoulder_hand_orientation_feats,
    signed_angle_feats,
)

FEATURE_VERSION = "jz_dual_fingertip_trajectory_v5"
LANDMARK_COUNT = 21
DEFAULT_TARGET_FRAMES = 45
TIP_LANDMARKS = {"J": 20, "Z": 8}
_PALM_ANCHORS = (5, 9, 13, 17)
_EPSILON = 1e-6
_FINGERTIPS = {"index": 8, "pinky": 20}
_MIN_MOVEMENT_SPEED = 0.15  # Palm lengths per second.
_LARGE_TURN = np.deg2rad(45.0)


class TrackingError(ValueError):
    """Hand landmarks could not be recovered within the tracking gap limit."""


def _interpolate_hand_gaps(points, times):
    valid = np.isfinite(points).all(axis=(1, 2))
    observed = np.flatnonzero(valid)
    if len(observed) < 2:
        raise TrackingError("insufficient_hand_tracking")
    missing = np.flatnonzero(~valid)
    if not missing.size:
        return points, 0
    # Only fill gaps bracketed by observations. Short edge gaps can be dropped.
    boundaries = np.r_[-1, observed, len(points)]
    if np.max(np.diff(boundaries) - 1) > 3:
        raise TrackingError("hand_tracking_gap_exceeds_3_frames")
    interior = missing[(missing > observed[0]) & (missing < observed[-1])]
    points = points.copy(order="C")
    flat = points.reshape(len(points), -1)
    for column in flat.T:
        column[interior] = np.interp(times[interior], times[observed], column[observed])
    return points, len(interior)


def _label(value):
    if not isinstance(value, str):
        raise ValueError("label must be 'J' or 'Z'")
    label = value.strip().upper()
    if label not in TIP_LANDMARKS:
        raise ValueError("label must be 'J' or 'Z'")
    return label


def _smooth_track(track):
    smoothed = track.copy()
    smoothed[1:-1] = (track[:-2] + 2 * track[1:-1] + track[2:]) / 4
    return smoothed


def _handshape_features(points):
    angles = calc_hand_angle_midpoint(points)
    distances = calc_distance_per_frame(points)
    if not np.isfinite(distances).all():
        raise ValueError("degenerate_palm_scale")
    return np.column_stack((angles, distances))


def _orientation_features(points, pose):
    finger = points[:, 9] - points[:, 0]
    across = points[:, 5] - points[:, 17]
    if (np.linalg.norm(finger, axis=1) <= _EPSILON).any():
        raise ValueError("degenerate_hand_orientation")

    image_axis = np.broadcast_to([1.0, 0.0], finger.shape)
    axes = np.column_stack((
        signed_angle_feats(finger, image_axis),
        signed_angle_feats(across, image_axis),
    ))
    shoulder_valid = np.zeros(len(points), dtype=bool)
    if pose is not None:
        shoulder = pose[:, 12] - pose[:, 11]
        shoulder_valid = (
            np.isfinite(shoulder).all(axis=1)
            & (np.linalg.norm(shoulder, axis=1) > _EPSILON)
        )
        if shoulder_valid.all():
            axes = calc_shoulder_hand_orientation_feats(points, pose)
        else:
            shoulder_valid[:] = False

    palm = calc_palm_orientation_feats(points)
    return palm, axes, bool(shoulder_valid.all())


def _movement_window(tips, times):
    # Use the faster fingertip at each step so clipping is independent of label.
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=2) / np.diff(times)[:, None]
    speed = speed.max(axis=1)
    threshold = max(_MIN_MOVEMENT_SPEED, 0.1 * np.percentile(speed, 90))
    active = np.flatnonzero(speed >= threshold)
    if active.size == 0:
        return slice(0, len(times))
    start, stop = int(active[0]), int(active[-1]) + 2
    # Tracking jitter during a final hold can keep instantaneous speed high.
    # Remove only a continuous plateau at the endpoint, retaining its arrival.
    end_time = times[stop - 1]
    end_samples = tips[start:stop][times[start:stop] >= end_time - 0.10]
    endpoint = np.median(end_samples, axis=0)
    excursion = np.linalg.norm(tips[start:stop] - endpoint, axis=2).max(axis=1)
    outside = np.flatnonzero(excursion > 0.08)  # palm lengths
    if outside.size:
        arrival = start + int(outside[-1]) + 1
        if arrival >= start + 2 and arrival < stop and end_time - times[arrival] >= 0.20:
            stop = arrival + 1
    return slice(start, stop)


def _movement_features(track, times, target_frames, frame_offsets):
    displacements = np.diff(track, axis=0)
    distances = np.linalg.norm(displacements, axis=1)
    elapsed = np.diff(times)
    arc = np.r_[0.0, np.cumsum(distances)]
    path_length = float(arc[-1])
    if path_length <= _EPSILON:
        sampled = np.zeros((target_frames, 2))
        source_frames = np.linspace(0, len(track) - 1, target_frames)
    else:
        unique_arc, indices = np.unique(arc, return_index=True)
        sample_arc = np.linspace(0.0, path_length, target_frames)
        sampled = _resample_features(track[indices], unique_arc, sample_arc)
        source_frames = np.interp(sample_arc, unique_arc, indices)
        source_frames[-1] = len(track) - 1
        sampled[-1] = track[-1]

    segments = np.diff(sampled, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    nonzero = lengths > _EPSILON
    directions = np.zeros_like(segments)
    directions[nonzero] = segments[nonzero] / lengths[nonzero, None]
    headings = np.arctan2(directions[nonzero, 1], directions[nonzero, 0])
    turns = np.diff(np.unwrap(headings))
    # Adjacent large turns of the same sign represent one corner.
    signs = np.where(np.abs(turns) >= _LARGE_TURN, np.sign(turns), 0)
    large_turns = np.count_nonzero((signs != 0) & (signs != np.r_[0, signs][:-1]))

    return {
        "trajectory": sampled,
        "source_frames": np.rint(np.interp(source_frames, np.arange(len(track)), frame_offsets)).astype(int),
        "segment_directions": directions,
        "large_turn_count": int(large_turns),
        "signed_turn_radians": float(turns.sum()),
        "absolute_turn_radians": float(np.abs(turns).sum()),
        "path_length": path_length,
        "bbox_min": track.min(axis=0),
        "bbox_max": track.max(axis=0),
        "endpoint": track[-1].copy(),
        "velocity": displacements / elapsed[:, None],
        "speed": distances / elapsed,
        "duration_seconds": float(times[-1] - times[0]),
    }


def _resample_features(values, timestamps, sample_times):
    return np.column_stack(
        [
            np.interp(sample_times, timestamps, values[:, index])
            for index in range(values.shape[1])
        ]
    )


def extract_jz_features(
    landmarks,
    timestamps_ms=None,
    *,
    label=None,
    image_width,
    image_height,
    target_frames=DEFAULT_TARGET_FRAMES,
    pose=None,
    fps=None,
    handedness=None,
    image_mirrored=False,
):
    """Extract J/Z features from MediaPipe image-normalized landmarks.

    Provide timestamps in milliseconds or FPS for contiguous frames. Optional
    pose landmarks share the hand coordinate space. Orientation uses the
    shoulder axis when valid throughout the segment, with the image x-axis as fallback.
    Motion is in palm lengths, velocity in palm lengths per second, and turns
    in radians (positive clockwise in image coordinates). The optional label
    selects the legacy trajectory and metrics. Mirrored images are first
    unmirrored; known left hands and their pose are then mirrored into the
    right-hand image convention before extraction.
    """
    label = _label(label) if label is not None else None
    if handedness is not None and handedness not in ("Left", "Right"):
        raise ValueError("handedness must be Left or Right")
    if not isinstance(image_mirrored, bool):
        raise ValueError("image_mirrored must be a boolean")
    if (
        not isinstance(target_frames, int)
        or isinstance(target_frames, bool)
        or target_frames < 12
    ):
        raise ValueError("target_frames must be an integer of at least 12")
    try:
        image_width = float(image_width)
        image_height = float(image_height)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "image_width and image_height must be positive and finite"
        ) from exc
    if (
        not np.isfinite(image_width)
        or image_width <= 0
        or not np.isfinite(image_height)
        or image_height <= 0
    ):
        raise ValueError("image_width and image_height must be positive and finite")

    try:
        points = np.asarray(
            [np.full((LANDMARK_COUNT, 2), np.nan) if frame is None
             else np.asarray(frame, dtype=float)[..., :2] for frame in landmarks],
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("landmarks and timestamps_ms must be numeric") from exc

    if (
        points.ndim != 3
        or points.shape[1] != LANDMARK_COUNT
        or points.shape[2] < 2
        or points.shape[0] < 3
    ):
        raise ValueError("landmarks must have shape [T>=3, 21, >=2]")
    if fps is not None:
        fps = float(fps)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite")
    if timestamps_ms is None:
        if fps is None:
            raise ValueError("timestamps_ms or fps is required")
        times = np.arange(len(points), dtype=float) * (1000.0 / fps)
    else:
        times = np.asarray(timestamps_ms, dtype=float)
    if times.shape != (len(points),) or not np.isfinite(times).all():
        raise ValueError("timestamps_ms must be a finite vector with one value per frame")
    if np.any(np.diff(times) <= 0):
        raise ValueError("timestamps_ms must be strictly increasing")

    image_scale = np.array([image_width, image_height], dtype=float)
    pixels = points[:, :, :2] * image_scale
    pose_pixels = None
    if pose is not None:
        pose = np.asarray(pose, dtype=float)
        if (
            pose.ndim != 3
            or pose.shape[0] != len(points)
            or pose.shape[1] < 13
            or pose.shape[2] < 2
        ):
            raise ValueError("pose must have shape [T, at least 13, at least 2]")
        pose_pixels = pose[:, :, :2] * image_scale

    if image_mirrored:
        pixels[:, :, 0] = image_width - pixels[:, :, 0]
        if pose_pixels is not None:
            pose_pixels[:, :, 0] = image_width - pose_pixels[:, :, 0]

    if handedness == "Left":
        pixels[:, :, 0] = image_width - pixels[:, :, 0]
        if pose_pixels is not None:
            pose_pixels[:, :, 0] = image_width - pose_pixels[:, :, 0]
            pose_pixels[:, [11, 12]] = pose_pixels[:, [12, 11]]

    observed = np.isfinite(pixels).all(axis=(1, 2))
    hand_coverage = float(observed.mean())
    pixels, interpolated_count = _interpolate_hand_gaps(pixels, times)
    tracked = np.flatnonzero(observed)
    if tracked.size < 3:
        raise TrackingError("insufficient_hand_tracking")
    pixels = pixels[tracked]
    times = times[tracked]
    if pose_pixels is not None:
        pose_pixels = pose_pixels[tracked]

    palm_lengths = np.linalg.norm(
        pixels[:, _PALM_ANCHORS] - pixels[:, :1], axis=2
    )
    valid_lengths = palm_lengths[palm_lengths > _EPSILON]
    if not valid_lengths.size:
        raise ValueError("degenerate_palm_scale")
    scale = float(np.median(valid_lengths))

    tips = pixels[:, list(_FINGERTIPS.values())] / scale
    seconds = (times - times[0]) / 1000.0
    if label is None:
        window = _movement_window(tips, seconds)
    else:
        tip_pixels = median_tip_path(pixels[:, TIP_LANDMARKS[label]])
        window = _movement_window((tip_pixels / scale)[:, None, :], seconds)
        if label == "J":
            # The recognition thresholds use projected hand size, not palm length.
            size = max(float(np.median(np.ptp(pixels, axis=1).max(axis=1))), _EPSILON)
            path = tip_pixels / size
            for i in range(window.start + 2, window.stop - 1):
                low, descent, hook = j_geometry(path[window.start:i+1])
                if low == 0 or descent < .20 or hook < .12:
                    continue
                end = int(np.searchsorted(seconds, seconds[i] + .15))
                if end >= window.stop or np.any(np.diff(tracked[i:end+1]) != 1):
                    continue
                if np.max(np.linalg.norm(path[i:end+1] - path[i], axis=1)) <= .04:
                    window = slice(window.start, i+1)
                    break
    source_ids = tracked[window]
    if len(source_ids) < 3:
        raise TrackingError("insufficient_observed_motion_frames")
    times = times[window]
    time_seconds = (times - times[0]) / 1000.0
    sample_times = np.linspace(times[0], times[-1], target_frames)

    handshape = _resample_features(
        _handshape_features(pixels[window]), times, sample_times
    )
    if pose_pixels is not None:
        pose_pixels = pose_pixels[window]
    palm, axes, use_shoulders = _orientation_features(pixels[window], pose_pixels)
    endpoint_axes = axes[[0, -1], :2]
    first, last = endpoint_axes
    rotation_delta = np.arctan2(
        first[0] * last[1] - first[1] * last[0], np.dot(first, last)
    )
    orientation_sequence = _resample_features(
        np.column_stack((palm, axes[:, :2])), times, sample_times
    )
    image_orientation = orientation_sequence
    if use_shoulders:
        finger = pixels[window, 9] - pixels[window, 0]
        image_axis = np.broadcast_to([1.0, 0.0], finger.shape)
        image_orientation = _resample_features(
            np.column_stack((palm, signed_angle_feats(finger, image_axis))),
            times,
            sample_times,
        )
    orientation = _resample_features(np.column_stack((axes, palm)), times, sample_times)

    motion = {}
    tracks = {}
    for index, name in enumerate(_FINGERTIPS):
        tip = tips[window, index]
        tracks[name] = _smooth_track(tip - tip[0])
        motion[name] = _movement_features(tracks[name], time_seconds, target_frames, source_ids - source_ids[0])

    features = {
        "planar": measure(pixels[window], times, target_frames),
        "feature_version": FEATURE_VERSION,
        "preprocessing": {
            "handedness": handedness,
            "image_mirrored": image_mirrored,
        },
        "label": label,
        "handshape": handshape,
        "handshape_start": handshape[0].copy(),
        "handshape_end": handshape[-1].copy(),
        "orientation": orientation,
        "orientation_sequence": orientation_sequence,
        "orientation_image_sequence": image_orientation,
        "orientation_palm_delta": palm[-1] - palm[0],
        "orientation_axis_delta_radians": float(rotation_delta),
        "orientation_delta_reference": (
            "shoulder" if use_shoulders else "image"
        ),
        "movement": motion,
        "segment_start_frame": int(source_ids[0]),
        "segment_end_frame": int(source_ids[-1]),
        "interpolated_frames": interpolated_count,
        "unobserved_frames": np.flatnonzero(~observed),
        "hand_coverage": hand_coverage,
        "source_frames": np.rint(np.interp(sample_times, times, source_ids)).astype(int),
        "duration_seconds": float(time_seconds[-1]),
        "palm_scale_pixels": scale,
        "target_frames": target_frames,
    }
    if label is None:
        return features

    tip_name = "pinky" if label == "J" else "index"
    track = _resample_features(tracks[tip_name], times, sample_times)
    deltas = np.diff(track, axis=0)
    path_length = float(np.linalg.norm(deltas, axis=1).sum())
    lowest_point = int(np.argmax(track[:, 1]))
    metrics = {
        "path_length": path_length,
        "displacement_x": float(track[-1, 0]),
        "displacement_y": float(track[-1, 1]),
        "max_downward_excursion": float(track[lowest_point, 1]),
        "lowest_point_fraction": float(lowest_point / (len(track) - 1)),
        "hook_displacement_x": float(track[-1, 0] - track[lowest_point, 0]),
        "hook_displacement_y": float(track[-1, 1] - track[lowest_point, 1]),
        "duration_seconds": float((times[-1] - times[0]) / 1000.0),
    }

    geometry = None
    if label == "Z":
        geometry = fit_z(track)
        metrics["three_strokes_p95_deviation"] = geometry["p95_deviation"]

    features.update({
        "trajectory": track,
        "metrics": metrics,
        "geometry": geometry,
        "landmark_index": TIP_LANDMARKS[label],
    })
    return features


def validate_jz_features(features, *, expected_label=None, target_frames=None):
    """Validate a feature mapping before it is used for template training or scoring."""
    if not isinstance(features, Mapping):
        raise ValueError("features must be a mapping returned by extract_jz_features")
    label = _label(features.get("label"))
    if expected_label is not None and label != _label(expected_label):
        raise ValueError("feature label does not match the requested target")
    if features.get("feature_version") != FEATURE_VERSION:
        raise ValueError("unsupported J/Z feature version")

    try:
        trajectory = np.asarray(features["trajectory"], dtype=float)
        handshape = np.asarray(features["handshape"], dtype=float)
        orientation = np.asarray(features["orientation"], dtype=float)
        frame_count = int(features["target_frames"])
        metrics = features["metrics"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("incomplete J/Z feature mapping") from exc
    if (
        trajectory.shape != (frame_count, 2)
        or handshape.shape != (frame_count, len(HANDSHAPE_FEATURES))
        or orientation.shape != (frame_count, len(ORIENTATION_FEATURES))
        or frame_count < 12
        or not np.isfinite(trajectory).all()
        or not np.isfinite(handshape).all()
        or not np.isfinite(orientation).all()
    ):
        raise ValueError("trajectory must be a finite [target_frames, 2] array")
    if target_frames is not None and frame_count != target_frames:
        raise ValueError("feature trajectory length does not match the template")
    if not isinstance(metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    for name, value in metrics.items():
        if value is not None:
            if not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"metric {name!r} must be a finite number or None")
    return label, trajectory, metrics, handshape, orientation
