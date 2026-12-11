import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from errors.error_detectionjz import (
    build_jz_templates,
    detect_jz_errors,
    load_jz_templates,
    save_jz_templates,
)
from errors.jz_sample import build_reference_template_from_directory
from features.feature_extractionjz import TrackingError, extract_jz_features
from testing.test_JZ.test_JZ import main as run_jz_test


def _hand_clip(label, *, translation=(0.0, 0.0), scale=1.0, frames=45):
    width, height = 640.0, 480.0
    times = np.linspace(0.0, 1000.0, frames)
    if label == "J":
        phase = np.linspace(0.0, 1.0, frames)
        path = np.column_stack(
            [
                0.3 * np.clip((phase - 0.65) / 0.35, 0.0, 1.0),
                np.where(
                    phase <= 0.65,
                    0.4 * phase / 0.65,
                    0.4 - 0.15 * (phase - 0.65) / 0.35,
                ),
            ]
        )
        tip_index = 20
    else:
        phase = np.linspace(0.0, 1.0, frames)
        path = np.column_stack(
            [
                np.interp(phase, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.45, 0.0, 0.45]),
                np.interp(phase, [0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.0, 0.45, 0.45]),
            ]
        )
        tip_index = 8

    center = np.array([320.0, 260.0])
    offset = np.asarray(translation, dtype=float)
    landmarks = np.tile(center, (frames, 21, 1))
    landmarks[:, 0] = center + [0.0, 100.0]
    landmarks[:, 5] = center + [-35.0, 0.0]
    landmarks[:, 9] = center + [-10.0, 0.0]
    landmarks[:, 13] = center + [15.0, 0.0]
    landmarks[:, 17] = center + [40.0, 0.0]
    landmarks[:, tip_index] = center + path * 100.0
    landmarks = center + (landmarks - center) * scale + offset
    normalized = np.zeros((frames, 21, 3), dtype=float)
    normalized[:, :, 0] = landmarks[:, :, 0] / width
    normalized[:, :, 1] = landmarks[:, :, 1] / height
    return normalized, times, width, height


def _extract(label, **options):
    landmarks, times, width, height = _hand_clip(label, **options)
    return extract_jz_features(
        landmarks,
        times,
        label=label,
        image_width=width,
        image_height=height,
    )


class JZFeatureAndErrorDetectionTests(unittest.TestCase):
    def test_j_features_are_normalized_for_translation_and_hand_scale(self):
        baseline = _extract("J")
        transformed = _extract("J", translation=(37.0, -22.0), scale=1.7)

        self.assertEqual(baseline["trajectory"].shape, (45, 2))
        self.assertEqual(baseline["handshape"].shape, (45, 40))
        self.assertEqual(baseline["orientation"].shape, (45, 6))
        self.assertTrue(np.isfinite(baseline["handshape"]).all())
        self.assertTrue(np.isfinite(baseline["orientation"]).all())
        np.testing.assert_allclose(
            baseline["trajectory"], transformed["trajectory"], atol=1e-8
        )
        np.testing.assert_allclose(
            baseline["handshape"], transformed["handshape"], atol=1e-8
        )
        np.testing.assert_allclose(
            baseline["orientation"], transformed["orientation"], atol=1e-8
        )
        self.assertGreater(baseline["metrics"]["max_downward_excursion"], 0.2)
        self.assertGreater(baseline["metrics"]["hook_displacement_x"], 0.1)

    def test_mirrored_images_and_left_hands_share_the_right_hand_basis(self):
        landmarks, times, width, height = _hand_clip("J")
        options = dict(
            label="J",
            image_width=width,
            image_height=height,
            handedness="Right",
        )
        reference = extract_jz_features(landmarks, times, **options)

        mirrored = landmarks.copy()
        mirrored[:, :, 0] = 1.0 - mirrored[:, :, 0]
        unmirrored_features = extract_jz_features(
            mirrored, times, image_mirrored=True, **options
        )
        left_hand_features = extract_jz_features(
            mirrored,
            times,
            handedness="Left",
            image_mirrored=False,
            label="J",
            image_width=width,
            image_height=height,
        )

        for candidate in (unmirrored_features, left_hand_features):
            np.testing.assert_allclose(candidate["handshape"], reference["handshape"])
            np.testing.assert_allclose(
                candidate["orientation_sequence"], reference["orientation_sequence"]
            )
            np.testing.assert_allclose(
                candidate["movement"]["pinky"]["trajectory"],
                reference["movement"]["pinky"]["trajectory"],
            )

    def test_template_builder_records_unknown_handedness_without_fake_signers(self):
        features = _extract("J")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            reference_dir = root / "references"
            reference_dir.mkdir()
            (reference_dir / "1.avi").touch()
            (reference_dir / "2.avi").touch()
            template_path = root / "template.npz"

            def extract(path, *_args, **_kwargs):
                if path.name == "2.avi":
                    raise ValueError("unusable test clip")
                return features

            with patch("errors.jz_sample.extract_video_features", side_effect=extract):
                templates, report = build_reference_template_from_directory(
                    reference_dir, template_path, "J"
                )

            self.assertEqual(templates["labels"]["J"]["sample_count"], 1)
            self.assertEqual(templates["labels"]["J"]["signer_count"], 0)
            self.assertFalse(templates["preprocessing"]["handedness_normalized"])
            self.assertEqual(report["reference_count"], 1)
            self.assertEqual(len(report["reference_errors"]), 1)
            self.assertFalse(report["calibrated"])

    def test_z_features_report_three_stroke_geometry(self):
        features = _extract("Z")

        self.assertTrue(features["geometry"]["matched"])
        self.assertLessEqual(features["geometry"]["p95_deviation"], 0.085)
        self.assertIn("three_strokes_p95_deviation", features["metrics"])

    def test_planar_feedback_filters_quality_and_prioritizes_fingers(self):
        for label in ("J", "Z"):
            features = _extract(label)
            templates = build_jz_templates([{"features": features, "label": label}])
            self.assertEqual(detect_jz_errors(features, label, templates)["learner_feedback"], [])
            features["planar"]["sequence"] = features["planar"]["sequence"].copy()
            blip = {**features, "planar": {**features["planar"]}}
            blip["planar"]["sequence"] = features["planar"]["sequence"].copy()
            blip["planar"]["sequence"][0, 4:9] += 1
            self.assertEqual(detect_jz_errors(blip, label, templates)["learner_feedback"], [])
            # Finger cues need the deviation on all three opening anchors, so a
            # one-frame blip is ignored; bend the fingers over the opening part.
            features["planar"]["sequence"][:10, 4:9] += 1
            messages = detect_jz_errors(features, label, templates)["learner_feedback"]
            self.assertEqual(len(messages), 2)
            self.assertTrue(all(item["message"].startswith("Ngón") for item in messages))
            features["planar"]["aspect"] *= .1
            result = detect_jz_errors(features, label, templates)
            self.assertEqual(result["status"], "retry")
            self.assertIsNone(result["score"])

    def test_invalid_timestamps_are_rejected(self):
        landmarks, times, width, height = _hand_clip("J")
        times[10] = times[9]

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            extract_jz_features(
                landmarks,
                times,
                label="J",
                image_width=width,
                image_height=height,
            )

    def test_template_detector_reports_out_of_template_trajectory(self):
        reference = _extract("J")
        other_signer = _extract("J", translation=(25.0, 10.0), scale=1.2)
        templates = build_jz_templates(
            [
                {"label": "J", "signer_id": "signer-1", "features": reference},
                {"label": "J", "signer_id": "signer-2", "features": other_signer},
            ]
        )

        matching = detect_jz_errors(reference, "J", templates)
        self.assertEqual(matching["label"], "J")
        self.assertEqual(matching["status"], "ok")
        self.assertIsNone(matching["passed"])
        self.assertEqual(matching["score"], 100.0)
        self.assertEqual(matching["issues"], [])
        self.assertIsNone(matching["primary_issue"])
        self.assertEqual(matching["quality"]["coverage"]["dominant_hand_present"], 1.0)
        json.dumps(matching, allow_nan=False)

        incorrect = dict(reference)
        incorrect["movement"] = dict(reference["movement"])
        pinky = dict(incorrect["movement"]["pinky"])
        pinky["trajectory"] = pinky["trajectory"].copy()
        pinky["trajectory"][24:, 0] += 0.5
        incorrect["movement"]["pinky"] = pinky
        result = detect_jz_errors(incorrect, "J", templates)
        self.assertIsNone(result["passed"])
        issue = next(
            item
            for item in result["issues"]
            if item["code"] == "trajectory.pinky_tip_dx_from_start_deviation"
        )
        self.assertGreater(issue["params"]["actual"], issue["params"]["expected"])
        self.assertGreaterEqual(issue["input_frames"][0], 0)
        self.assertLessEqual(issue["input_frames"][1], 44)

    def test_handshape_and_orientation_deviations_are_scored(self):
        reference = _extract("J")
        templates = build_jz_templates([{"label": "J", "features": reference}])

        incorrect_handshape = dict(reference)
        incorrect_handshape["handshape"] = reference["handshape"].copy()
        incorrect_handshape["handshape"][18:23, 1] += 0.5
        handshape_result = detect_jz_errors(incorrect_handshape, "J", templates)
        self.assertLess(handshape_result["components"]["handshape"]["score"], 100)
        self.assertIn(
            "handshape.thumb_base_angle_deviation",
            {item["code"] for item in handshape_result["issues"]},
        )

        incorrect_orientation = dict(reference)
        incorrect_orientation["orientation_image_sequence"] = reference[
            "orientation_image_sequence"
        ].copy()
        incorrect_orientation["orientation_image_sequence"][18:23, 2] += 0.5
        orientation_result = detect_jz_errors(incorrect_orientation, "J", templates)
        self.assertLess(orientation_result["components"]["orientation"]["score"], 100)
        self.assertIn(
            "orientation.finger_dir_cos_deviation",
            {item["code"] for item in orientation_result["issues"]},
        )

    def test_templates_round_trip_without_pickle(self):
        features = _extract("Z")
        templates = build_jz_templates(
            [{"label": "Z", "signer_id": "signer-1", "features": features}]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "jz-templates.npz"
            save_jz_templates(path, templates)
            loaded = load_jz_templates(path)

        result = detect_jz_errors(features, "Z", loaded)
        self.assertIsNone(result["passed"])
        self.assertEqual(result["score"], 100)
        self.assertIsNone(result["margin"])

    def test_missing_z_strokes_are_reported_as_incorrect(self):
        reference = _extract("Z")
        templates = build_jz_templates(
            [{"label": "Z", "signer_id": "signer-1", "features": reference}]
        )
        landmarks, times, width, height = _hand_clip("Z")
        landmarks[:, 8, 0] = np.linspace(0.5, 0.57, len(landmarks))
        landmarks[:, 8, 1] = 0.55
        incorrect = extract_jz_features(
            landmarks, times, image_width=width, image_height=height
        )
        result = detect_jz_errors(incorrect, "Z", templates)

        self.assertIsNone(result["passed"])
        turn_count = next(
            item for item in result["issues"] if item["code"] == "z.corner_count_low"
        )
        self.assertEqual(turn_count["params"]["actual"], 0)
        self.assertEqual(turn_count["params"]["expected"], 2)
        self.assertEqual(turn_count["phase"], "whole")
        self.assertEqual(result["measurements"]["corner_count"], 0)
        self.assertEqual(result["primary_issue"], result["issues"][0]["id"])
        self.assertNotIn("advice", turn_count)
        self.assertNotIn("message", turn_count)
        json.dumps(result, allow_nan=False)

    def test_closest_label_and_calibrated_margin(self):
        j, z = _extract("J"), _extract("Z")
        templates = build_jz_templates(
            [
                {"label": "J", "signer_id": "a", "features": j},
                {"label": "J", "signer_id": "b", "features": j},
                {"label": "Z", "signer_id": "a", "features": z},
            ]
        )
        templates["score_thresholds"] = {"J": 80, "Z": 80}
        result = detect_jz_errors({**z, "label": None}, "J", templates)
        self.assertEqual(result["closest_label"], {"label": "Z", "score": 100.0})
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["margin"], result["score"] - 80)

    def test_short_tracking_gaps_are_filled_and_long_gaps_are_rejected(self):
        landmarks, times, width, height = _hand_clip("Z")
        frames = list(landmarks)
        frames[8:11] = [None] * 3
        options = dict(image_width=width, image_height=height)
        baseline = extract_jz_features(landmarks, times, **options)
        recovered = extract_jz_features(frames, times, **options)
        self.assertEqual(recovered["interpolated_frames"], 3)
        np.testing.assert_allclose(
            recovered["movement"]["index"]["trajectory"],
            baseline["movement"]["index"]["trajectory"],
            atol=1e-8,
        )
        frames[11] = None
        with self.assertRaisesRegex(TrackingError, "exceeds_3_frames"):
            extract_jz_features(frames, times, **options)

    def test_dtw_uses_trimmed_clip_and_duration_does_not_change_score(self):
        hand, times, width, height = _hand_clip("Z")
        options = dict(image_width=width, image_height=height)
        reference = extract_jz_features(hand, times, **options)
        templates = build_jz_templates([{"label": "Z", "features": reference}])
        padded = np.concatenate(
            (np.repeat(hand[:1], 6, axis=0), hand, np.repeat(hand[-1:], 7, axis=0))
        )
        slower = extract_jz_features(padded, np.arange(len(padded)) * 40.0, **options)
        self.assertEqual(slower["segment_start_frame"], 6)
        self.assertEqual(slower["segment_end_frame"], 50)
        self.assertGreater(slower["duration_seconds"], reference["duration_seconds"])
        result = detect_jz_errors(slower, "Z", templates)
        self.assertEqual(result["score"], 100)
        self.assertNotIn("duration", result["components"])

    def test_runner_builds_manifest_archive_once_and_reuses_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            entries = []
            for label in ("J", "Z"):
                # Each signer needs a distinct clip: identical files are rejected
                # as duplicate content by build_template_archive.
                for shift, signer in enumerate(("a", "b")):
                    points, times, width, height = _hand_clip(
                        label, translation=(5.0 * shift, 0.0)
                    )
                    payload = {
                        "target_label": label,
                        "image_width": width,
                        "image_height": height,
                        "handedness": "Right",
                        "frames": [
                            {"timestamp_ms": time, "landmarks": frame.tolist()}
                            for frame, time in zip(points, times)
                        ],
                    }
                    filename = f"{label}_{signer}.json"
                    (root / filename).write_text(json.dumps(payload), encoding="utf-8")
                    entries.append(
                        dict(
                            path=filename,
                            label=label,
                            signer_id=signer,
                            handedness="Right",
                        )
                    )

            query = root / "query.json"
            query.write_text(json.dumps(payload), encoding="utf-8")
            manifest = root / "clips.json"
            manifest.write_text(json.dumps(entries), encoding="utf-8")
            template_path = root / "templates" / "jz.npz"
            output = root / "result.json"
            options = ["--template", str(template_path), "--output", str(output)]

            self.assertEqual(
                run_jz_test(
                    [
                        "--template-only",
                        "--manifest",
                        str(manifest),
                        "--target-frames",
                        "12",
                        *options,
                    ]
                ),
                0,
            )
            cache = json.loads(output.read_text(encoding="utf-8"))["template_cache"]
            self.assertFalse(cache["reused"])
            self.assertTrue(Path(cache["training_report"]).is_file())
            with patch(
                "testing.test_JZ.test_JZ.build_template_archive",
                side_effect=AssertionError("archive should be reused"),
            ):
                self.assertEqual(run_jz_test(["--input", str(query), *options]), 0)

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(report["template_cache"]["reused"])
            self.assertEqual(report["detection"]["score"], 100)
            self.assertTrue(report["detection"]["passed"])
            self.assertIn("Z", load_jz_templates(template_path)["score_thresholds"])


if __name__ == "__main__":
    unittest.main()
