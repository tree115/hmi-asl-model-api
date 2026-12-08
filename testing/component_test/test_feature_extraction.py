import unittest

import numpy as np

from ai.gesturesign_features import landmarks as lm
from ai.gesturesign_features.features import (
    feature_layout as gesture_feature_layout,
    mirror_landmarks,
    sequence_features as gesture_sequence_features,
)
from features.feature_extraction_dynamic import (
    FEATURE_COUNT_V2,
    V2_HANDSHAPE_START,
    bound_v2_curvature,
    calc_hand_distance,
    compute_wrist_velocity,
    extract_hand_features,
    extract_hand_features_v2,
)


def _landmarks():
    hand = np.zeros((2, 21, 3), dtype=float)
    pose = np.zeros((2, 33, 3), dtype=float)
    pose[:, 11] = (0.4, 0.3, 0.0)
    pose[:, 12] = (0.6, 0.3, 0.0)
    pose[:, 23] = (0.4, 0.7, 0.0)
    pose[:, 24] = (0.6, 0.7, 0.0)
    for frame_index in range(len(hand)):
        for point_index in range(21):
            hand[frame_index, point_index] = (
                0.4 + frame_index * 0.002 + point_index * 0.003,
                0.6 + point_index * 0.01,
                0.0,
            )
    return hand, pose


def _full_landmarks():
    frames = np.full((3, lm.N_POINTS, 3), np.nan, dtype=float)
    for frame_index in range(len(frames)):
        pose = frames[
            frame_index, lm.POSE_START : lm.POSE_START + lm.N_POSE
        ]
        pose[:] = (0.5, 0.5, 0.0)
        pose[0] = (0.5, 0.25, 0.0)
        pose[2] = (0.46, 0.3, 0.0)
        pose[5] = (0.54, 0.3, 0.0)
        pose[7] = (0.4, 0.32, 0.0)
        pose[8] = (0.6, 0.32, 0.0)
        pose[9] = (0.48, 0.36, 0.0)
        pose[10] = (0.52, 0.36, 0.0)
        pose[11] = (0.4, 0.45, 0.0)
        pose[12] = (0.6, 0.45, 0.0)
        pose[13] = (0.35, 0.55, 0.0)
        pose[14] = (0.65, 0.55, 0.0)
        pose[15] = (0.3, 0.65, 0.0)
        pose[16] = (0.7, 0.65, 0.0)
        for index in (10, 1, 152):
            frames[frame_index, index] = (0.5, 0.3 + index * 0.0001, 0.0)

        hand_shape = np.array(
            [
                (0.0, 0.0),
                (-0.02, -0.01),
                (-0.04, -0.03),
                (-0.055, -0.06),
                (-0.07, -0.09),
                (-0.04, -0.04),
                (-0.05, -0.08),
                (-0.055, -0.12),
                (-0.06, -0.16),
                (0.0, -0.05),
                (0.0, -0.10),
                (0.0, -0.15),
                (0.0, -0.20),
                (0.04, -0.04),
                (0.05, -0.08),
                (0.055, -0.12),
                (0.06, -0.16),
                (0.07, -0.02),
                (0.085, -0.05),
                (0.095, -0.08),
                (0.105, -0.11),
            ]
        )
        for start, direction, move in (
            (lm.LEFT_HAND_START, -1.0, 0.0),
            (lm.RIGHT_HAND_START, 1.0, frame_index * 0.002),
        ):
            hand = frames[frame_index, start : start + lm.N_HAND]
            hand[:, :2] = hand_shape + (0.5 + direction * 0.04 + move, 0.65)
            hand[:, 2] = 0.0
    return frames


class FeatureExtractionTests(unittest.TestCase):
    def test_extract_hand_features_scales_both_inputs_without_mutating_them(self):
        hand, pose = _landmarks()
        original_hand = hand.copy()
        original_pose = pose.copy()
        expected = extract_hand_features(
            hand * np.array([1920, 1080, 1]),
            pose * np.array([1920, 1080, 1]),
            image_width=1,
            image_height=1,
        )

        actual = extract_hand_features(
            hand, pose, image_width=1920, image_height=1080
        )

        self.assertEqual(actual.shape, (2, 61))
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_array_equal(hand, original_hand)
        np.testing.assert_array_equal(pose, original_pose)

    def test_collapsed_palm_returns_nan_distances_instead_of_infinity(self):
        distances = calc_hand_distance(np.zeros((21, 2)))

        self.assertEqual(distances.shape, (15,))
        self.assertTrue(np.isnan(distances).all())

    def test_wrist_velocity_honors_zero_start_and_always_returns_an_array(self):
        wrist = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

        cropped = compute_wrist_velocity(wrist, t1=0, t2=2)
        missing = compute_wrist_velocity(
            np.array([[np.nan, np.nan]]), remove_nan=True
        )

        np.testing.assert_array_equal(cropped, [1.0])
        self.assertIsInstance(missing, np.ndarray)
        self.assertEqual(missing.shape, (0,))

    def test_v2_curvature_cap_preserves_missing_points_and_other_measurements(self):
        features = np.zeros((2, FEATURE_COUNT_V2))
        features[0, V2_HANDSHAPE_START:V2_HANDSHAPE_START + 6] = (17.2, 1.4, 0, 0.9, 3.6, 8)
        bounded = bound_v2_curvature(features)
        np.testing.assert_allclose(
            bounded[0, V2_HANDSHAPE_START:V2_HANDSHAPE_START + 6], (3, 1.4, 0, 1, 3, 8)
        )
        self.assertEqual(features[0, V2_HANDSHAPE_START], 17.2)
        np.testing.assert_array_equal(bounded[1], features[1])

    def test_v2_features_include_both_hands_and_presence_flags(self):
        frames = _full_landmarks()

        features = extract_hand_features_v2(
            frames,
            image_width=1280,
            image_height=720,
            duration_seconds=1.0,
        )

        self.assertEqual(features.shape, (3, FEATURE_COUNT_V2))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(features[:, -6:], 1.0)
        relation_start = gesture_feature_layout("hands_pose_lips").sequence_dim + 6 + 16 + 20
        self.assertGreater(features[:, relation_start + 2].mean(), 0.0)

    def test_v2_missing_landmark_blocks_are_zero_filled_and_masked(self):
        frames = _full_landmarks()
        frames[:, : lm.N_FACE] = np.nan
        frames[:, lm.RIGHT_HAND_START : lm.RIGHT_HAND_START + lm.N_HAND] = np.nan

        features = extract_hand_features_v2(
            frames,
            image_width=1280,
            image_height=720,
            duration_seconds=1.0,
        )

        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(
            features[:, -6:], np.tile([1, 0, 1, 1, 0, 0], (len(frames), 1))
        )

    def test_v2_features_are_mirror_invariant_and_velocity_uses_duration(self):
        frames = _full_landmarks()
        layout = gesture_feature_layout("hands_pose_lips")
        features = extract_hand_features_v2(
            frames, image_width=1280, image_height=720, duration_seconds=1.0
        )
        mirrored = extract_hand_features_v2(
            mirror_landmarks(frames),
            image_width=1280,
            image_height=720,
            duration_seconds=1.0,
        )
        slower = extract_hand_features_v2(
            frames, image_width=1280, image_height=720, duration_seconds=2.0
        )

        np.testing.assert_allclose(features, mirrored, atol=1e-6)
        np.testing.assert_allclose(
            slower[:, layout.velocity],
            features[:, layout.velocity] / 2,
            atol=1e-6,
        )

    def test_dynamic_hand_local_features_are_invariant_to_palm_rotation(self):
        frames = _full_landmarks()
        frames[:, lm.POSE_START : lm.POSE_START + lm.N_POSE] = np.nan
        layout = gesture_feature_layout("hands_pose_lips")
        rotated = frames.copy()
        right_hand = rotated[
            :, lm.RIGHT_HAND_START : lm.RIGHT_HAND_START + lm.N_HAND, :2
        ]
        wrist = right_hand[:, lm.HAND_WRIST : lm.HAND_WRIST + 1].copy()
        relative = right_hand - wrist
        angle = np.deg2rad(137.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        right_hand[:] = wrist + relative @ rotation.T

        original_features = gesture_sequence_features(
            frames,
            "hands_pose_lips",
            canonicalize_hand_rotation=True,
        )
        rotated_features = gesture_sequence_features(
            rotated,
            "hands_pose_lips",
            canonicalize_hand_rotation=True,
        )

        np.testing.assert_allclose(
            original_features[:, layout.dominant_local],
            rotated_features[:, layout.dominant_local],
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
