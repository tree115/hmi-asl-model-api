import unittest

import numpy as np

from ai.gesturesign_features import landmarks as lm
from ai.gesturesign_features.sequence_preprocess import preprocess_sequence


def _sequence(frame_count):
    frames = np.full((frame_count, lm.N_POINTS, 3), np.nan, dtype=np.float32)
    for frame_index in range(frame_count):
        pose = frames[frame_index, lm.POSE_START : lm.POSE_START + lm.N_POSE]
        pose[lm.POSE_LEFT_SHOULDER] = (0.4, 0.3, 0.0)
        pose[lm.POSE_RIGHT_SHOULDER] = (0.6, 0.3, 0.0)
        pose[23] = (0.4, 0.7, 0.0)

        hand = frames[
            frame_index, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND
        ]
        wrist_x = 0.5 + max(0, min(frame_index - 5, 9)) * 0.01
        for point_index in range(lm.N_HAND):
            hand[point_index] = (
                wrist_x + point_index * 0.001,
                0.6 + point_index * 0.002,
                0.0,
            )
    return frames


class SequencePreprocessTests(unittest.TestCase):
    def test_motion_trimming_is_invariant_to_image_aspect_ratio(self):
        pixel_frames = _sequence(20)
        pixel_frames[:, :, :2] *= np.array([640, 480], dtype=np.float32)
        frames_4_3 = pixel_frames.copy()
        frames_4_3[:, :, :2] /= np.array([640, 480], dtype=np.float32)
        frames_16_9 = pixel_frames.copy()
        frames_16_9[:, :, :2] /= np.array([1920, 1080], dtype=np.float32)
        options = {
            "fps": 30,
            "target_frames": 20,
            "motion_threshold": 0.15,
            "trim_padding": 0,
            "smoothing_window": 1,
        }

        result_4_3 = preprocess_sequence(
            frames_4_3, image_width=640, image_height=480, **options
        )
        result_16_9 = preprocess_sequence(
            frames_16_9, image_width=1920, image_height=1080, **options
        )

        self.assertEqual(result_4_3.trim_start, result_16_9.trim_start)
        self.assertEqual(result_4_3.trim_end, result_16_9.trim_end)

    def test_trims_static_edges_and_returns_fixed_length_and_duration(self):
        frames = _sequence(20)

        result = preprocess_sequence(
            frames,
            fps=30,
            target_frames=32,
            motion_threshold=0.15,
            trim_padding=0,
            smoothing_window=1,
            image_width=640,
            image_height=480,
        )

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.frames.shape, (32, lm.N_POINTS, 3))
        self.assertGreater(result.trim_start, 0)
        self.assertLess(result.trim_end, len(frames))
        self.assertAlmostEqual(
            result.duration_seconds,
            (result.trim_end - result.trim_start - 1) / 30,
        )

    def test_interpolates_short_hand_gap(self):
        frames = _sequence(12)
        hand_start = lm.LEFT_HAND_START
        frames[5:7, hand_start : hand_start + lm.N_HAND] = np.nan

        result = preprocess_sequence(
            frames,
            fps=30,
            target_frames=12,
            max_gap=2,
            motion_threshold=1000,
            smoothing_window=1,
            image_width=640,
            image_height=480,
        )

        self.assertEqual(result.status, "ok")
        self.assertTrue(
            np.isfinite(
                result.frames[5:7, hand_start : hand_start + lm.N_HAND, :2]
            ).all()
        )

    def test_returns_no_hand_when_too_much_of_trimmed_sequence_is_missing(self):
        frames = _sequence(12)
        hand_start = lm.LEFT_HAND_START
        frames[4:8, hand_start : hand_start + lm.N_HAND] = np.nan

        result = preprocess_sequence(
            frames,
            fps=30,
            target_frames=12,
            max_gap=1,
            motion_threshold=1000,
            max_missing_ratio=0.25,
            smoothing_window=1,
            image_width=640,
            image_height=480,
        )

        self.assertEqual(result.status, "no_hand")
        self.assertEqual(result.frames.shape[0], 0)
        self.assertIsNone(result.duration_seconds)

    def test_median_smoothing_removes_single_frame_wrist_spike(self):
        frames = _sequence(9)
        hand_start = lm.LEFT_HAND_START
        frames[4, hand_start, 0] += 0.3

        result = preprocess_sequence(
            frames,
            fps=30,
            target_frames=9,
            motion_threshold=1000,
            smoothing_window=3,
            image_width=640,
            image_height=480,
        )

        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(
            result.frames[4, hand_start, 0],
            frames[3, hand_start, 0],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
