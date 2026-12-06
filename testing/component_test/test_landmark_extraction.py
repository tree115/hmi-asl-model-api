import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ai.gesturesign_features import landmarks as lm
from features import landmark_extraction


def _hand(x):
    return SimpleNamespace(
        landmark=[
            SimpleNamespace(x=x + index * 0.001, y=0.5, z=0.0)
            for index in range(lm.N_HAND)
        ]
    )


class _Capture:
    def __init__(self, frame_count):
        self.frame_count = frame_count
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        return {
            landmark_extraction.cv2.CAP_PROP_FPS: 30.0,
            landmark_extraction.cv2.CAP_PROP_FRAME_WIDTH: 64.0,
            landmark_extraction.cv2.CAP_PROP_FRAME_HEIGHT: 64.0,
        }[property_id]

    def read(self):
        if self.index >= self.frame_count:
            return False, None
        self.index += 1
        return True, np.zeros((64, 64, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class _Holistic:
    def __init__(self, results):
        self.results = iter(results)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def process(self, image):
        return next(self.results)


class LandmarkExtractionTests(unittest.TestCase):
    def test_fallback_recovers_single_hand_on_holistic_miss(self):
        tracked_hand = _hand(0.4)
        fallback_hand = _hand(0.6)
        holistic = _Holistic(
            [
                SimpleNamespace(
                    face_landmarks=None,
                    left_hand_landmarks=tracked_hand,
                    pose_landmarks=None,
                    right_hand_landmarks=None,
                ),
                SimpleNamespace(
                    face_landmarks=None,
                    left_hand_landmarks=None,
                    pose_landmarks=None,
                    right_hand_landmarks=None,
                ),
                SimpleNamespace(
                    face_landmarks=None,
                    left_hand_landmarks=tracked_hand,
                    pose_landmarks=None,
                    right_hand_landmarks=None,
                ),
            ]
        )
        fallback = SimpleNamespace(
            multi_hand_landmarks=[fallback_hand],
            multi_handedness=[
                SimpleNamespace(
                    classification=[SimpleNamespace(label="Right")]
                )
            ],
        )
        hand_detector = SimpleNamespace(
            process=lambda image: fallback,
            close=lambda: None,
        )
        capture = _Capture(3)

        with (
            patch.object(
                landmark_extraction.cv2, "VideoCapture", return_value=capture
            ),
            patch.object(
                landmark_extraction.mp.solutions.holistic,
                "Holistic",
                return_value=holistic,
            ),
            patch.object(
                landmark_extraction.mp.solutions.hands,
                "Hands",
                return_value=hand_detector,
            ) as hands_constructor,
        ):
            frames, fps, width, height = landmark_extraction.extract_video_landmarks(
                "test.mp4", image_mirrored=False
            )

        # Unmirrored Holistic output keeps its own left/right labels (API contract).

        left = frames[:, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND]
        right = frames[:, lm.RIGHT_HAND_START : lm.RIGHT_HAND_START + lm.N_HAND]
        self.assertTrue(np.isfinite(left).all())
        self.assertTrue(np.isnan(right).all())
        self.assertEqual(hands_constructor.call_count, 1)
        self.assertEqual((fps, width, height), (30.0, 64.0, 64.0))
        self.assertTrue(capture.released)

    def test_fallback_handedness_is_corrected_for_unmirrored_input(self):
        result = SimpleNamespace(
            multi_handedness=[
                SimpleNamespace(
                    classification=[SimpleNamespace(label="Left")]
                )
            ]
        )

        self.assertEqual(
            landmark_extraction._fallback_side(result, 0, image_mirrored=False),
            "right",
        )


if __name__ == "__main__":
    unittest.main()
