"""Extract raw MediaPipe Holistic landmarks from videos."""

from os import PathLike

import cv2
import mediapipe as mp
import numpy as np

from ai.gesturesign_features import landmarks as lm


def _copy_landmarks(
    frame: np.ndarray, group, start: int, count: int
) -> None:
    if group is None:
        return

    points = group.landmark
    if len(points) != count:
        raise ValueError(
            f"Expected {count} landmarks at offset {start}, got {len(points)}"
        )

    frame[start : start + count] = [(point.x, point.y, point.z) for point in points]


def extract_video_landmarks(
    video_path: str | PathLike[str],
) -> tuple[np.ndarray, float, float, float]:
    """Return (frames, fps, width, height) for a single-signer video.

    Frames have shape (T, N_POINTS, 3) and dtype float32. Coordinates are
    the normalized MediaPipe x, y, z values in the shared landmark layout.
    Missing groups are filled with NaN and every decoded frame is retained.
    """
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS for {video_path}")
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError(f"Invalid video dimensions for {video_path}")

        with mp.solutions.holistic.Holistic(model_complexity=2) as holistic:
            while True:
                success, image = capture.read()
                if not success:
                    break

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
                _copy_landmarks(frame, result.face_landmarks, lm.FACE_START, lm.N_FACE)
                _copy_landmarks(
                    frame, result.left_hand_landmarks, lm.LEFT_HAND_START, lm.N_HAND
                )
                _copy_landmarks(frame, result.pose_landmarks, lm.POSE_START, lm.N_POSE)
                _copy_landmarks(
                    frame, result.right_hand_landmarks, lm.RIGHT_HAND_START, lm.N_HAND
                )
                frames.append(frame)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No frames were decoded from {video_path}")
    return np.stack(frames), fps, width, height
