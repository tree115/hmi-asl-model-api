import unittest

import numpy as np

from ai.gesturesign_features import landmarks as lm
from testing.hello_test.dataset_test import _replay_landmarks


class ReplayLandmarkTests(unittest.TestCase):
    def test_parses_word_request_landmark_groups(self):
        face = [None] * lm.N_FACE
        left_hand = [None] * lm.N_HAND
        pose = [None] * lm.N_POSE
        face[1] = [0.1, 0.2, 0.3]
        left_hand[0] = [0.4, 0.5, 0.6]
        pose[0] = [0.7, 0.8, 0.9]
        replay = {
            "client_attempt_id": "attempt-1",
            "target_label": "hello",
            "fps": 30,
            "frames": [
                {
                    "face": face,
                    "left_hand": left_hand,
                    "pose": pose,
                    "right_hand": None,
                }
            ],
        }

        frames, clip = _replay_landmarks(replay)

        self.assertEqual(frames.shape, (1, lm.N_POINTS, 3))
        np.testing.assert_allclose(frames[0, lm.FACE_START + 1], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(
            frames[0, lm.LEFT_HAND_START], [0.4, 0.5, 0.6]
        )
        np.testing.assert_allclose(frames[0, lm.POSE_START], [0.7, 0.8, 0.9])
        self.assertTrue(np.isnan(frames[0, lm.RIGHT_HAND_START]).all())
        self.assertEqual(clip, {"id": "attempt-1", "sign": "hello", "fps": 30.0})

    def test_still_parses_indexed_replay_format(self):
        replay = {
            "points": [lm.LEFT_HAND_START, lm.POSE_START],
            "clips": [
                {
                    "id": "clip-1",
                    "sign": "hello",
                    "fps": 30,
                    "frames": [[0.1, 0.2, 0.3, 0.4]],
                }
            ],
        }

        frames, clip = _replay_landmarks(replay)

        self.assertEqual(frames.shape, (1, lm.N_POINTS, 3))
        np.testing.assert_allclose(frames[0, lm.LEFT_HAND_START], [0.1, 0.2, 0.0])
        np.testing.assert_allclose(frames[0, lm.POSE_START], [0.3, 0.4, 0.0])
        self.assertEqual(clip, replay["clips"][0])


if __name__ == "__main__":
    unittest.main()
