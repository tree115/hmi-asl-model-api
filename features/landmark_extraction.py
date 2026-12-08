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


def _fallback_side(result, hand_index: int, image_mirrored: bool) -> str | None:
    handedness = result.multi_handedness or ()
    if hand_index >= len(handedness):
        return None

    classifications = handedness[hand_index].classification
    if not classifications:
        return None

    side = classifications[0].label.lower()
    if side not in ("left", "right"):
        return None
    if not image_mirrored:
        side = "right" if side == "left" else "left"
    return side


def extract_video_landmarks(
    video_path: str | PathLike[str],
    *,
    image_mirrored: bool = False,
) -> tuple[np.ndarray, float, float, float]:
    """Return (frames, fps, width, height) for a single-signer video.

    Frames have shape (T, N_POINTS, 3) and dtype float32. Coordinates are
    the normalized MediaPipe x, y, z values in the shared landmark layout.
    Missing groups are filled with NaN and every decoded frame is retained.
    Hand groups follow the API word contract (and the GestureSign model):
    Holistic's left/right hand on an unmirrored image is stored unchanged.
    Only mirrored sources are swapped. Frames where Holistic misses both
    hands are retried with static MediaPipe Hands, whose handedness label
    assumes mirrored input and is therefore inverted for unmirrored sources.
    """
    if not isinstance(image_mirrored, bool):
        raise ValueError("image_mirrored must be a boolean")

    capture = cv2.VideoCapture(str(video_path))
    frames = []
    fallback_frames: list[list[tuple[np.ndarray, str | None]]] = []
    holistic_hand_counts = {"left": 0, "right": 0}
    hand_detector = None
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
                left_hand = result.left_hand_landmarks
                right_hand = result.right_hand_landmarks
                # Swapping unmirrored Holistic output inverted every hand
                # (GestureSign recognised 0/48 stored PopSign clips that way,
                # 39/48 without the swap).
                if image_mirrored:
                    left_hand, right_hand = right_hand, left_hand
                if left_hand is not None:
                    holistic_hand_counts["left"] += 1
                if right_hand is not None:
                    holistic_hand_counts["right"] += 1
                _copy_landmarks(
                    frame, left_hand, lm.LEFT_HAND_START, lm.N_HAND
                )
                _copy_landmarks(frame, result.pose_landmarks, lm.POSE_START, lm.N_POSE)
                _copy_landmarks(
                    frame, right_hand, lm.RIGHT_HAND_START, lm.N_HAND
                )

                frame_fallbacks = []
                if left_hand is None and right_hand is None:
                    if hand_detector is None:
                        hand_detector = mp.solutions.hands.Hands(
                            static_image_mode=True,
                            max_num_hands=2,
                            min_detection_confidence=0.5,
                        )
                    rgb.flags.writeable = True
                    fallback_result = hand_detector.process(rgb)
                    for hand_index, fallback_hand in enumerate(
                        fallback_result.multi_hand_landmarks or ()
                    ):
                        if len(fallback_hand.landmark) != lm.N_HAND:
                            raise ValueError(
                                "Fallback detector returned an unexpected "
                                "number of hand landmarks"
                            )
                        points = np.asarray(
                            [
                                (point.x, point.y, point.z)
                                for point in fallback_hand.landmark
                            ],
                            dtype=np.float32,
                        )
                        frame_fallbacks.append(
                            (
                                points,
                                _fallback_side(
                                    fallback_result, hand_index, image_mirrored
                                ),
                            )
                        )
                fallback_frames.append(frame_fallbacks)
                frames.append(frame)
    finally:
        try:
            if hand_detector is not None:
                hand_detector.close()
        finally:
            capture.release()

    if not frames:
        raise ValueError(f"No frames were decoded from {video_path}")

    observed_sides = [
        side for side, count in holistic_hand_counts.items() if count > 0
    ]
    for frame, candidates in zip(frames, fallback_frames):
        assigned_sides = set()
        for points, side in candidates:
            if len(observed_sides) == 1 and len(candidates) == 1:
                side = observed_sides[0]
            if side is None or side in assigned_sides:
                continue
            start = (
                lm.LEFT_HAND_START if side == "left" else lm.RIGHT_HAND_START
            )
            frame[start : start + lm.N_HAND] = points
            assigned_sides.add(side)

    return np.stack(frames), fps, width, height
