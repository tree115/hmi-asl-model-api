import tempfile
import unittest
from pathlib import Path

import numpy as np

from errors.error_detection_dynamic import (
    FEATURE_COUNT,
    FEATURE_COUNT_V2,
    MOVEMENT_START,
    SCHEMA_VERSION_V2,
    STD_MIN,
    V2_FACE_START,
    _summarize_error_groups,
    detect_errors,
    load_templates,
)
from errors.feature_sample import (
    build_dynamic_templates,
    make_feature_sample,
    save_templates,
)
from ai.gesturesign_features import landmarks as lm


def _sample(label, signer_id, duration, offset=0.0, time_shift=0):
    time = np.linspace(0.0, 1.0, 8)
    if time_shift:
        time = np.clip(time + time_shift / 8, 0.0, 1.0)
    features = np.zeros((len(time), FEATURE_COUNT), dtype=float)
    features[:, :40] = time[:, None] + offset
    features[:, 40:46] = time[:, None] * 0.5 + offset
    features[:, 46:58] = time[:, None] * 0.25 + offset
    features[:, MOVEMENT_START] = np.gradient(time)
    features[:, MOVEMENT_START + 1] = np.gradient(time)
    features[:, MOVEMENT_START + 2] = -np.gradient(time)
    return {
        "label": label,
        "signer_id": signer_id,
        "features": features,
        "duration_seconds": duration,
        "movement_features": np.array([0.2 + offset, 1.0 + offset, 0.5, -0.5]),
    }


def _raw_landmark_sequence():
    frames = np.full((12, lm.N_POINTS, 3), np.nan, dtype=np.float32)
    for frame_index in range(len(frames)):
        pose = frames[
            frame_index, lm.POSE_START : lm.POSE_START + lm.N_POSE
        ]
        pose[:] = 0.0
        pose[lm.POSE_LEFT_SHOULDER] = (0.4, 0.3, 0.0)
        pose[lm.POSE_RIGHT_SHOULDER] = (0.6, 0.3, 0.0)
        pose[lm.POSE_UPPER[7]] = (0.35, 0.5, 0.0)
        pose[lm.POSE_LEFT_WRIST] = (0.4, 0.6, 0.0)
        pose[23] = (0.4, 0.7, 0.0)
        pose[24] = (0.6, 0.7, 0.0)

        hand = frames[
            frame_index, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND
        ]
        for point_index in range(lm.N_HAND):
            hand[point_index] = (
                0.4 + frame_index * 0.002 + point_index * 0.003,
                0.6 + point_index * 0.01,
                0.0,
            )
    return frames


class DynamicTemplateTests(unittest.TestCase):
    def test_error_summaries_separate_positions_relations_and_movement(self):
        components = {
            "location": {
                "deviations": [
                    {
                        "feature": "dominant_middle_tip_y",
                        "delta": -0.6,
                        "z_score": -2.5,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                    {
                        "feature": "dominant_wrist_y",
                        "delta": -0.4,
                        "z_score": -2.2,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                    {
                        "feature": "pose_right_wrist_y",
                        "delta": -0.4,
                        "z_score": -3.1,
                        "severity": "moderate",
                        "status": "needs_review",
                    },
                    {
                        "feature": "pose_right_elbow_y",
                        "delta": -0.2,
                        "z_score": -2.9,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                    {
                        "feature": "dominant_wrist_nose_y",
                        "delta": 0.5,
                        "z_score": 2.3,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                    {
                        "feature": "dominant_wrist_chin_y",
                        "delta": 0.4,
                        "z_score": 2.0,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                    {
                        "feature": "pose_left_ear_y",
                        "delta": -0.1,
                        "z_score": -2.0,
                        "severity": "minor",
                        "status": "needs_review",
                    },
                ],
                "error_threshold_reliable": False,
                "scoring_metrics": {"tracking_coverage": 1.0},
            },
            "movement": {
                "deviations": [
                    {
                        "feature": "velocity_dominant_index_tip_x",
                        "delta": 2.2,
                        "z_score": 5.1,
                        "severity": "major",
                        "status": "needs_review",
                    },
                    {
                        "feature": "velocity_pose_right_wrist_y",
                        "delta": -7.0,
                        "z_score": -6.6,
                        "severity": "major",
                        "status": "needs_review",
                    },
                ],
                "error_threshold_reliable": False,
                "scoring_metrics": {"tracking_coverage": 0.96},
            },
        }

        errors = _summarize_error_groups(
            components,
            [],
            {
                "coverage": {
                    "dominant_hand_present": 1.0,
                    "pose_present": 1.0,
                    "face_anchors_present": 1.0,
                }
            },
        )

        self.assertEqual(
            [error["measurement_type"] for error in errors],
            [
                "shoulder_relative_position",
                "hand_face_relation",
                "arm_posture",
            ],
        )
        self.assertEqual(errors[0]["body_part"], "hand")
        self.assertEqual(errors[0]["direction"], "higher")
        self.assertEqual(
            errors[0]["evidence_features"],
            ["dominant_middle_tip_y", "dominant_wrist_y"],
        )
        self.assertEqual(errors[1]["reference_body_part"], "face")
        self.assertEqual(errors[1]["direction"], "lower")
        self.assertEqual(errors[1]["confidence"], 1.0)
        self.assertEqual(errors[2]["body_part"], "arm")
        self.assertEqual(errors[2]["evidence_features"], [
            "pose_right_elbow_y",
            "pose_right_wrist_y",
        ])
        self.assertEqual([error["confidence"] for error in errors], [1.0, 1.0, 1.0])
        self.assertTrue(all(not error["calibration_reliable"] for error in errors))
        self.assertTrue(all(error["status"] == "needs_review" for error in errors))
        self.assertTrue(
            all(
                "pose_left_ear_y" not in error["evidence_features"]
                and "velocity_dominant_index_tip_x" not in error["evidence_features"]
                for error in errors
            )
        )

    def test_raw_landmarks_become_a_61d_sample_with_duration_and_movement(self):
        sample = make_feature_sample(
            _raw_landmark_sequence(),
            fps=30,
            label="HELLO",
            signer_id="signer-1",
            target_frames=8,
            preprocess_options={"smoothing_window": 1},
            image_width=1920,
            image_height=1080,
        )

        self.assertEqual(sample["features"].shape, (8, FEATURE_COUNT))
        self.assertEqual(sample["movement_features"].shape, (4,))
        self.assertGreater(sample["duration_seconds"], 0)
        self.assertTrue(np.isfinite(sample["features"]).all())

    def test_build_templates_resamples_aligns_and_keeps_sequence_statistics(self):
        samples = [
            _sample("HELLO", "signer-1", 1.0),
            _sample("HELLO", "signer-2", 1.2, offset=0.01, time_shift=1),
            _sample("THANKS", "signer-1", 0.8, offset=0.2),
        ]

        templates = build_dynamic_templates(samples, target_frames=6)

        self.assertEqual(templates["means"].shape, (2, 6, FEATURE_COUNT))
        self.assertEqual(templates["stds"].shape, (2, 6, FEATURE_COUNT))
        self.assertEqual(templates["duration_means"].shape, (2,))
        self.assertEqual(templates["movement_means"].shape, (2, 4))
        self.assertEqual(templates["signer_counts"].tolist(), [2, 1])
        self.assertTrue(
            np.all(templates["stds"] >= STD_MIN[None, None, :])
        )
        self.assertAlmostEqual(templates["duration_means"][0], 1.1)

    def test_load_and_detect_dynamic_sequence_with_duration_and_movement(self):
        samples = [
            _sample("HELLO", "signer-1", 1.0),
            _sample("HELLO", "signer-2", 1.2, offset=0.01, time_shift=1),
        ]
        templates = build_dynamic_templates(samples, target_frames=6)
        query = {
            "features": samples[0]["features"],
            "duration_seconds": samples[0]["duration_seconds"],
            "movement_features": samples[0]["movement_features"],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "templates.npz"
            save_templates(path, templates)
            loaded = load_templates(path)
            result = detect_errors(query, "HELLO", loaded)

        self.assertEqual(loaded["means"].shape, (1, 6, FEATURE_COUNT))
        self.assertEqual(loaded["stds"].shape, (1, 6, FEATURE_COUNT))
        self.assertEqual(result["components"]["duration"]["score"], 75.0)
        self.assertEqual(result["components"]["duration"]["deviations"], [])
        self.assertIn("movement", result["components"])
        self.assertTrue(0 <= result["score"] <= 100)

    def test_detector_reports_duration_deviation(self):
        sample = _sample("HELLO", "signer-1", 1.0)
        templates = build_dynamic_templates([sample], target_frames=6)
        query = {
            "features": sample["features"][:4],
            "duration_seconds": 2.0,
            "movement_features": sample["movement_features"],
        }

        result = detect_errors(query, "HELLO", templates)

        self.assertLess(result["components"]["duration"]["score"], 100.0)
        self.assertEqual(
            result["components"]["duration"]["deviations"][0]["feature"],
            "duration",
        )

    def test_v2_missing_required_features_do_not_contaminate_template_or_score(self):
        sample = make_feature_sample(
            _raw_landmark_sequence(), fps=30, label="HELLO",
            target_frames=12, image_width=1920, image_height=1080,
            schema_version=SCHEMA_VERSION_V2,
        )
        feature_index = V2_FACE_START
        sample["feature_validity"][:, feature_index] = True
        sample["source_feature_validity"][:, feature_index] = True
        sample["features"][:, feature_index] = 0.5
        missing = {
            **sample,
            "features": sample["features"].copy(),
            "feature_validity": sample["feature_validity"].copy(),
            "source_feature_validity": sample["source_feature_validity"].copy(),
        }
        missing["features"][:, feature_index] = 0
        missing["feature_validity"][:, feature_index] = False
        missing["source_feature_validity"][:, feature_index] = False

        templates = build_dynamic_templates(
            [sample] * 4 + [missing], target_frames=12, schema_version=SCHEMA_VERSION_V2,
        )
        np.testing.assert_allclose(templates["means"][0, :, feature_index], 0.5)
        np.testing.assert_array_equal(templates["valid_counts"][0, :, feature_index], 4)
        result = detect_errors(missing, "HELLO", templates)
        self.assertIsNone(result["score"])
        self.assertIsNone(result["components"]["location"]["score"])
        self.assertIsNotNone(result["components"]["handshape"]["score"])
        self.assertEqual(
            [(item["component"], item["reason"]) for item in result["missing_required_components"]],
            [("location", "insufficient_input_coverage")],
        )

    def test_v2_samples_build_and_round_trip_versioned_templates(self):
        sample = make_feature_sample(
            _raw_landmark_sequence(),
            fps=30,
            label="HELLO",
            signer_id="signer-1",
            target_frames=8,
            preprocess_options={"smoothing_window": 1},
            image_width=1920,
            image_height=1080,
            schema_version=SCHEMA_VERSION_V2,
        )
        templates = build_dynamic_templates(
            [sample], target_frames=6, schema_version=SCHEMA_VERSION_V2
        )

        self.assertEqual(sample["features"].shape, (8, FEATURE_COUNT_V2))
        self.assertEqual(int(templates["schema_version"]), SCHEMA_VERSION_V2)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "templates-v2.npz"
            save_templates(path, templates)
            loaded = load_templates(path)
            result = detect_errors(
                sample,
                "HELLO",
                loaded,
            )

        self.assertEqual(int(loaded["schema_version"]), SCHEMA_VERSION_V2)
        self.assertEqual(loaded["means"].shape, (1, 6, FEATURE_COUNT_V2))
        self.assertIn("location", result["components"])
        self.assertTrue(0 <= result["score"] <= 100)
        with self.assertRaises(ValueError):
            build_dynamic_templates([sample], target_frames=6)
        with self.assertRaises(ValueError):
            detect_errors(
                {**sample, "schema_version": 1},
                "HELLO",
                loaded,
            )
        no_hand = detect_errors(
            {
                "features": np.zeros_like(sample["features"]),
                "duration_seconds": sample["duration_seconds"],
                "movement_features": np.zeros(4),
                "schema_version": SCHEMA_VERSION_V2,
            },
            "HELLO",
            loaded,
        )
        self.assertEqual(no_hand["errors"], ["no_hand"])


if __name__ == "__main__":
    unittest.main()
