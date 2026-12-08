"""Prepare landmark sequences for fixed-length sign analysis.

The pipeline trims stationary edges, fills short bounded hand gaps, applies a
temporal median filter, and resamples landmarks to a fixed number of frames.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from . import landmarks as lm
from .resample import interpolate

FloatFrames = npt.NDArray[np.float32]


@dataclass(frozen=True)
class SequencePreprocessResult:
    status: str
    frames: FloatFrames
    duration_seconds: float | None
    source_frames: int
    trim_start: int
    trim_end: int


def _validate_options(
    fps: float,
    target_frames: int,
    max_gap: int,
    smoothing_window: int,
    motion_threshold: float,
    trim_padding: int,
    max_missing_ratio: float,
    image_width: float,
    image_height: float,
) -> None:
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")
    if target_frames < 1:
        raise ValueError("target_frames must be at least 1")
    if max_gap < 0:
        raise ValueError("max_gap cannot be negative")
    if smoothing_window < 1 or smoothing_window % 2 == 0:
        raise ValueError("smoothing_window must be a positive odd number")
    if not np.isfinite(motion_threshold) or motion_threshold < 0:
        raise ValueError("motion_threshold must be a non-negative finite number")
    if trim_padding < 0:
        raise ValueError("trim_padding cannot be negative")
    if not np.isfinite(max_missing_ratio) or not 0 <= max_missing_ratio <= 1:
        raise ValueError("max_missing_ratio must be between 0 and 1")
    if not np.isfinite(image_width) or image_width <= 0:
        raise ValueError("image_width must be a positive finite number")
    if not np.isfinite(image_height) or image_height <= 0:
        raise ValueError("image_height must be a positive finite number")


def _hand_presence(frames: FloatFrames, start: int) -> npt.NDArray[np.bool_]:
    hand = frames[:, start : start + lm.N_HAND, :2]
    return np.isfinite(hand).any(axis=(1, 2))


def _missing_runs(present: npt.NDArray[np.bool_]):
    missing = ~present
    changes = np.diff(np.pad(missing.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return zip(starts, ends)


def _interpolate_short_hand_gaps(
    frames: FloatFrames, max_gap: int
) -> tuple[FloatFrames, npt.NDArray[np.bool_]]:
    filled = frames.copy()
    hand_presence = np.stack(
        [
            _hand_presence(frames, lm.LEFT_HAND_START),
            _hand_presence(frames, lm.RIGHT_HAND_START),
        ],
        axis=1,
    )
    effective_presence = hand_presence.copy()
    starts = (lm.LEFT_HAND_START, lm.RIGHT_HAND_START)

    for hand_index, start in enumerate(starts):
        presence = hand_presence[:, hand_index]
        for gap_start, gap_end in _missing_runs(presence):
            gap_length = gap_end - gap_start
            if gap_length > max_gap or gap_start == 0 or gap_end == len(frames):
                continue

            target_frames = np.arange(gap_start, gap_end)
            hand = frames[:, start : start + lm.N_HAND, :]
            flat = hand.reshape(len(frames), -1)
            filled_flat = filled[:, start : start + lm.N_HAND, :].reshape(
                len(frames), -1
            )
            for coordinate in range(flat.shape[1]):
                valid = np.flatnonzero(np.isfinite(flat[:, coordinate]) & presence)
                if valid.size == 0:
                    continue
                filled_flat[target_frames, coordinate] = np.interp(
                    target_frames,
                    valid,
                    flat[valid, coordinate],
                )
            effective_presence[target_frames, hand_index] = True

    return filled, effective_presence


def _shoulder_scale(frames: FloatFrames, x_scale: float = 1.0) -> float:
    pose = frames[:, lm.POSE_START : lm.POSE_START + lm.N_POSE, :2]
    left = pose[:, lm.POSE_LEFT_SHOULDER]
    right = pose[:, lm.POSE_RIGHT_SHOULDER]
    shoulder = right - left
    shoulder[:, 0] *= x_scale
    widths = np.linalg.norm(shoulder, axis=1)
    valid_widths = widths[np.isfinite(widths) & (widths > 1e-6)]
    if valid_widths.size:
        return float(np.median(valid_widths))

    palm = frames[:, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND, :2]
    wrist = palm[:, lm.HAND_WRIST]
    middle = palm[:, lm.HAND_MIDDLE_MCP]
    finger = middle - wrist
    finger[:, 0] *= x_scale
    lengths = np.linalg.norm(finger, axis=1)
    valid_lengths = lengths[np.isfinite(lengths) & (lengths > 1e-6)]
    if valid_lengths.size:
        return float(np.median(valid_lengths))
    return 1.0


def _wrist_activity(
    frames: FloatFrames,
    hand_presence: npt.NDArray[np.bool_],
    fps: float,
    x_scale: float = 1.0,
) -> npt.NDArray[np.float64]:
    activity = np.zeros(len(frames), dtype=np.float64)
    scale = _shoulder_scale(frames, x_scale)

    for hand_index, start in enumerate((lm.LEFT_HAND_START, lm.RIGHT_HAND_START)):
        wrist = frames[:, start + lm.HAND_WRIST, :2].astype(np.float64)
        wrist[:, 0] *= x_scale
        valid = hand_presence[:, hand_index] & np.isfinite(wrist).all(axis=1)
        for frame_index in range(1, len(frames)):
            if valid[frame_index - 1] and valid[frame_index]:
                speed = (
                    np.linalg.norm(wrist[frame_index] - wrist[frame_index - 1])
                    * fps
                    / scale
                )
                activity[frame_index] = max(activity[frame_index], speed)
    return activity


def _smooth_landmarks(frames: FloatFrames, window: int) -> FloatFrames:
    if window == 1 or len(frames) < 2:
        return frames

    radius = window // 2
    padded = np.pad(
        frames,
        ((radius, radius), (0, 0), (0, 0)),
        mode="edge",
    )
    windows = np.stack(
        [padded[index : index + len(frames)] for index in range(window)],
        axis=1,
    )
    smoothed = np.ma.median(np.ma.masked_invalid(windows), axis=1).filled(np.nan)
    smoothed[~np.isfinite(frames)] = np.nan
    return smoothed.astype(np.float32)


def _fixed_length_resample(frames: FloatFrames, target_frames: int) -> FloatFrames:
    if target_frames == 1:
        positions = np.zeros(1, dtype=np.float64)
    else:
        positions = np.linspace(0, len(frames) - 1, target_frames, dtype=np.float64)
    return interpolate(frames, positions)


def preprocess_sequence(
    frames: npt.ArrayLike,
    fps: float,
    target_frames: int = 32,
    max_gap: int = 5,
    smoothing_window: int = 3,
    motion_threshold: float = 0.15,
    trim_padding: int = 2,
    max_missing_ratio: float = 0.5,
    *,
    image_width: float,
    image_height: float,
) -> SequencePreprocessResult:
    """Trim, repair, smooth, and resample a [T, 543, 3] landmark sequence.

    ``motion_threshold`` is measured in shoulder widths per second. Short,
    bounded gaps in either hand are linearly filled up to ``max_gap`` frames.
    Longer gaps remain missing; if missing-hand coverage exceeds
    ``max_missing_ratio`` inside the trimmed interval, the result is ``no_hand``.
    ``image_width`` and ``image_height`` correct aspect ratio when measuring
    motion; returned landmark coordinates remain unchanged. Duration is
    measured over the trimmed input frame span before resampling.
    """
    _validate_options(
        fps,
        target_frames,
        max_gap,
        smoothing_window,
        motion_threshold,
        trim_padding,
        max_missing_ratio,
        image_width,
        image_height,
    )
    sequence = np.asarray(frames, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[1] < lm.N_POINTS or sequence.shape[2] < 2:
        raise ValueError("frames must have shape [T, at least 543, at least 2]")

    source_count = len(sequence)
    empty = np.empty((0, sequence.shape[1], sequence.shape[2]), dtype=np.float32)
    original_presence = np.stack(
        [
            _hand_presence(sequence, lm.LEFT_HAND_START),
            _hand_presence(sequence, lm.RIGHT_HAND_START),
        ],
        axis=1,
    )
    any_hand = original_presence.any(axis=1)
    if source_count == 0 or not any_hand.any():
        return SequencePreprocessResult("no_hand", empty, None, source_count, 0, 0)

    repaired, effective_presence = _interpolate_short_hand_gaps(sequence, max_gap)
    activity = _wrist_activity(
        repaired, effective_presence, fps, image_width / image_height
    )
    active = np.flatnonzero(activity >= motion_threshold)

    first_present = int(np.flatnonzero(any_hand)[0])
    last_present = int(np.flatnonzero(any_hand)[-1])
    if active.size:
        start = max(first_present, int(active[0]) - trim_padding)
        end = min(last_present + 1, int(active[-1]) + trim_padding + 1)
        if end <= start:
            start, end = first_present, last_present + 1
    else:
        start, end = first_present, last_present + 1

    interval_presence = any_hand[start:end]
    missing_ratio = 1.0 - float(interval_presence.mean())
    if missing_ratio > max_missing_ratio:
        return SequencePreprocessResult(
            "no_hand", empty, None, source_count, start, end
        )

    trimmed = repaired[start:end].copy()
    trimmed_presence = effective_presence[start:end]
    for hand_index, hand_start in enumerate((lm.LEFT_HAND_START, lm.RIGHT_HAND_START)):
        missing_frames = ~trimmed_presence[:, hand_index]
        trimmed[missing_frames, hand_start : hand_start + lm.N_HAND, :] = np.nan

    smoothed = _smooth_landmarks(trimmed, smoothing_window)
    duration = max(0, len(trimmed) - 1) / float(fps)
    output = _fixed_length_resample(smoothed, target_frames)
    return SequencePreprocessResult(
        "ok",
        output,
        duration,
        source_count,
        start,
        end,
    )
