import os
from pathlib import Path
import unittest

import numpy as np

from features import feature_extraction_dynamic as fe

INDEX_PIP_EXTENSION_FEATURE = 2
HANDSHAPE_DISTANCE_START = 25
DISTANCE_LANDMARKS = (0, 4, 8, 12, 16, 20)


def _synthetic_hand_and_pose():
    hand = np.array(
        [
            [0.00, 0.00],
            [-0.15, 0.10],
            [-0.25, 0.25],
            [-0.35, 0.40],
            [-0.45, 0.55],
            [-0.20, 0.35],
            [-0.24, 0.60],
            [0.00, 0.80],
            [0.20, 0.90],
            [0.00, 0.40],
            [0.00, 0.70],
            [0.00, 0.95],
            [0.00, 1.20],
            [0.15, 0.35],
            [0.18, 0.60],
            [0.20, 0.82],
            [0.22, 1.02],
            [0.30, 0.28],
            [0.35, 0.50],
            [0.38, 0.68],
            [0.40, 0.85],
        ],
        dtype=float,
    )
    hands = hand[None, ...]
    pose = np.zeros((1, 33, 2), dtype=float)
    pose[:, 11] = (-0.5, -0.5)
    pose[:, 12] = (0.5, -0.5)
    pose[:, 23] = (-0.5, 0.5)
    pose[:, 24] = (0.5, 0.5)
    return hands, pose


def _straighten_index(hand):
    base = hand[0, 5]
    pip = hand[0, 6]
    direction = pip - base
    hand[0, 7] = pip + 2 * direction
    hand[0, 8] = pip + 3 * direction


def _distance_feature_index(point_a, point_b):
    pair_indices = list(zip(*np.triu_indices(len(DISTANCE_LANDMARKS), k=1)))
    pair = tuple(
        sorted(
            (
                DISTANCE_LANDMARKS.index(point_a),
                DISTANCE_LANDMARKS.index(point_b),
            )
        )
    )
    return HANDSHAPE_DISTANCE_START + pair_indices.index(pair)


class HandshapeFeatureTests(unittest.TestCase):
    def test_synthetic_handshape_is_40d_and_scale_translation_invariant(self):
        hand, pose = _synthetic_hand_and_pose()

        features = fe.calc_handshape_feats(hand, pose)
        transformed = fe.calc_handshape_feats(
            hand * 2.5 + np.array([4.0, -3.0]),
            pose * 2.5 + np.array([4.0, -3.0]),
        )

        self.assertEqual(features.shape, (1, 40))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(features, transformed, rtol=1e-6, atol=1e-6)

        changed_hand = hand.copy()
        changed_hand[0, 20, 1] += 0.4
        changed_features = fe.calc_handshape_feats(changed_hand, pose)
        self.assertFalse(np.allclose(features, changed_features))

    def test_H01_index_extension_increases_extension_feature(self):
        bent_hand, pose = _synthetic_hand_and_pose()
        straight_hand = bent_hand.copy()
        _straighten_index(straight_hand)

        bent = fe.calc_handshape_feats(bent_hand, pose)
        straight = fe.calc_handshape_feats(straight_hand, pose)

        self.assertGreater(
            straight[0, INDEX_PIP_EXTENSION_FEATURE],
            bent[0, INDEX_PIP_EXTENSION_FEATURE],
        )

    def test_H02_index_flexion_decreases_extension_feature(self):
        bent_hand, pose = _synthetic_hand_and_pose()
        straight_hand = bent_hand.copy()
        _straighten_index(straight_hand)

        straight = fe.calc_handshape_feats(straight_hand, pose)
        bent = fe.calc_handshape_feats(bent_hand, pose)

        self.assertLess(
            bent[0, INDEX_PIP_EXTENSION_FEATURE],
            straight[0, INDEX_PIP_EXTENSION_FEATURE],
        )

    def test_H03_thumb_spread_increases_thumb_index_tip_distance(self):
        hand, pose = _synthetic_hand_and_pose()
        spread_hand = hand.copy()
        spread_hand[0, 1:5, 0] -= 0.2
        distance_feature = _distance_feature_index(4, 8)

        baseline = fe.calc_handshape_feats(hand, pose)
        spread = fe.calc_handshape_feats(spread_hand, pose)

        self.assertGreater(spread[0, distance_feature], baseline[0, distance_feature])

    def test_H04_closing_fingers_decreases_index_middle_tip_distance(self):
        hand, pose = _synthetic_hand_and_pose()
        closed_hand = hand.copy()
        closed_hand[0, 5:9, 0] -= 0.15
        distance_feature = _distance_feature_index(8, 12)

        baseline = fe.calc_handshape_feats(hand, pose)
        closed = fe.calc_handshape_feats(closed_hand, pose)

        self.assertLess(closed[0, distance_feature], baseline[0, distance_feature])

    @unittest.skipUnless(
        os.environ.get("HANDSHAPE_TEST_VIDEO"),
        "set HANDSHAPE_TEST_VIDEO to run the real-video handshape test",
    )
    def test_handshape_features_from_video(self):
        from features import media_tools as mt

        video_path = Path(os.environ["HANDSHAPE_TEST_VIDEO"])
        self.assertTrue(video_path.is_file(), f"video not found: {video_path}")

        landmarks = mt.process_video(str(video_path), cngt_vid=False, draw=False)
        hand = np.asarray(landmarks["l_hand"], dtype=float)
        pose = np.asarray(landmarks["pose"], dtype=float)
        self.assertGreater(hand.shape[0], 0, "video produced no frames")
        self.assertEqual(hand.shape[1:], (21, 2))
        self.assertEqual(pose.shape[1:], (33, 2))

        valid = (
            np.isfinite(hand).all(axis=(1, 2))
            & np.isfinite(pose[:, [11, 12, 23, 24], :]).all(axis=(1, 2))
            & (np.abs(pose[:, 11, 0] - pose[:, 12, 0]) > 1e-4)
            & (np.abs(pose[:, 11, 1] - pose[:, 23, 1]) > 1e-4)
        )
        self.assertTrue(valid.any(), "video has no frames with a detected hand and pose")

        raw = {
            "l_hand": hand[valid],
            "pose": pose[valid],
            "video_dim": landmarks["video_dim"],
        }
        normalized = mt.normalise_coordinates(mt.get_pixel_coordinates(raw))
        features = fe.calc_handshape_feats(
            np.asarray(normalized["l_hand"]),
            np.asarray(normalized["pose"]),
        )

        self.assertEqual(features.shape, (int(valid.sum()), 40))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
