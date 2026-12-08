import unittest

import numpy as np

from errors.location import (
    LOCATION_FEATURES,
    get_location_features,
    location_features_per_frame,
)
from errors.movement import (
    MOVEMENT_FEATURES,
    get_movement_features,
    movement_features_per_frame,
)


def _hand_and_pose():
    hand = np.zeros((3, 21, 2), dtype=float)
    wrist_positions = ((1.0, 1.0), (1.5, 1.5), (2.0, 1.5))
    for frame_index, wrist in enumerate(wrist_positions):
        hand[frame_index] = np.asarray(wrist) + np.arange(21)[:, None] * (
            0.01,
            0.02,
        )

    pose = np.zeros((3, 33, 2), dtype=float)
    pose[:, 11] = (0.0, 0.0)
    pose[:, 12] = (2.0, 0.0)
    return hand, pose


class LocationMovementFeatureTests(unittest.TestCase):
    def test_location_features_are_shoulder_relative_and_named(self):
        hand, pose = _hand_and_pose()

        per_frame = location_features_per_frame(hand, pose)
        summary = get_location_features(hand, pose)

        self.assertEqual(per_frame.shape, (3, 12))
        self.assertEqual(summary.shape, (12,))
        np.testing.assert_allclose(per_frame[0, :2], [0.0, 0.5])
        np.testing.assert_allclose(summary, np.median(per_frame, axis=0))
        self.assertEqual(LOCATION_FEATURES[0]["feature"], "wrist_x")
        self.assertEqual(LOCATION_FEATURES[11]["feature"], "pinky_tip_y")

    def test_movement_features_report_speed_path_and_net_displacement(self):
        hand, pose = _hand_and_pose()

        per_frame = movement_features_per_frame(hand, pose)
        summary = get_movement_features(hand, pose)

        self.assertEqual(per_frame.shape, (3, 3))
        self.assertEqual(summary.shape, (4,))
        np.testing.assert_allclose(
            summary,
            [
                (np.sqrt(0.25**2 + 0.25**2) + 0.25) / 2,
                np.sqrt(0.25**2 + 0.25**2) + 0.25,
                0.5,
                0.25,
            ],
        )
        self.assertEqual(MOVEMENT_FEATURES[0]["feature"], "mean_wrist_speed")
        self.assertEqual(MOVEMENT_FEATURES[3]["feature"], "wrist_displacement_y")

    def test_movement_summary_corrects_image_aspect_ratio(self):
        hand, pose = _hand_and_pose()
        image_size = np.array([640.0, 360.0])
        normalized_hand = hand / image_size
        normalized_pose = pose / image_size

        expected = get_movement_features(hand, pose)
        actual = get_movement_features(
            normalized_hand,
            normalized_pose,
            image_width=640,
            image_height=360,
        )

        np.testing.assert_allclose(actual, expected)

    def test_empty_sequences_return_nan_clip_summaries(self):
        hand = np.empty((0, 21, 2), dtype=float)
        pose = np.empty((0, 33, 2), dtype=float)

        self.assertTrue(np.isnan(get_location_features(hand, pose)).all())
        self.assertTrue(np.isnan(get_movement_features(hand, pose)).all())


if __name__ == "__main__":
    unittest.main()
