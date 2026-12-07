import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from errors.error_detection_dynamic import (
    FEATURE_COUNT,
    FEATURE_COUNT_V2,
    MOVEMENT_START,
    SCHEMA_VERSION_V2,
    STD_MIN,
    V2_FACE_START,
    _annotate_deviation,
    file_digest,
    _apply_confirmed_error_scores,
    aggregate_v2_score,
    _calibrated_score,
    _summarize_error_groups,
    _geometric_deviations,
    _feedback_evidence,
    _learner_corrections,
    _cross_confirmations,
    _generated_geometric_errors,
    _geometric_tolerance,
    _index_curvature_diagnostic,
    _assess_component_review,
    _measurement_threshold_key,
    _motion_timing_supported,
    _scoring_metric_deviations,
    detect_errors,
    load_templates,
)
from errors.feature_sample import (
    _loo_geometric_spread,
    _pooled_curvature_std_floor,
    build_dynamic_templates,
    fit_scoring_calibration,
    make_feature_sample,
    save_templates,
)
from ai.gesturesign_features import landmarks as lm
from errors.measurement_families import Observation, _wrist_statistics
from errors.threshold_config import (
    GENERATED_FAMILIES,
    GEOMETRIC_THRESHOLD_PERCENTILES,
    SCORING_CACHE_VERSION,
)
from features.feature_extraction_dynamic import V2_CURVATURE_COLUMNS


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


def _constant_sample(signer_id, feature_value, duration, movement_value):
    return {
        "label": "HELLO",
        "signer_id": signer_id,
        "features": np.full((4, FEATURE_COUNT), feature_value, dtype=float),
        "duration_seconds": duration,
        "movement_features": np.full(4, movement_value, dtype=float),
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
    def test_curvature_std_floor_is_pooled_across_correct_clip_groups(self):
        first = np.zeros((2, 4, FEATURE_COUNT_V2))
        second = np.zeros((2, 4, FEATURE_COUNT_V2))
        first[:, :, V2_CURVATURE_COLUMNS] = 1.0
        second[:, :, V2_CURVATURE_COLUMNS] = 3.0

        floor = _pooled_curvature_std_floor(
            {
                "HELLO": (first, None),
                "BOOK": (second, None),
            }
        )

        self.assertAlmostEqual(floor, 1.0)

    def test_curvature_scoring_uses_feature_range_not_template_std(self):
        curvature_index = int(V2_CURVATURE_COLUMNS[0])
        indices = np.asarray([curvature_index, V2_FACE_START])
        raw_z = np.asarray([[39.96, 2.0]])
        actual = np.asarray([[3.0, 1.5]])
        reference = np.asarray([[1.0, 1.0]])

        values = _scoring_metric_deviations(
            raw_z, actual, reference, indices, SCHEMA_VERSION_V2
        )

        np.testing.assert_allclose(values, [[1.0, 2.0]])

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
                "arm_posture",
            ],
        )
        self.assertEqual(errors[0]["body_part"], "hand")
        self.assertEqual(errors[0]["direction"], "higher")
        self.assertEqual(
            errors[0]["evidence_features"],
            ["dominant_middle_tip_y", "dominant_wrist_y"],
        )
        self.assertEqual(errors[1]["body_part"], "arm")
        self.assertEqual(errors[1]["evidence_features"], [
            "pose_right_elbow_y",
            "pose_right_wrist_y",
        ])
        self.assertEqual([error["confidence"] for error in errors], [0.5, 0.5])
        self.assertEqual(
            errors[0]["confidence_basis"],
            "tracking_and_distinct_landmark_support_discounted_for_unreliable_calibration",
        )
        self.assertTrue(all(not error["calibration_reliable"] for error in errors))
        self.assertTrue(all(error["status"] == "needs_review" for error in errors))
        self.assertNotIn("hand_face_relation", [
            error["measurement_type"] for error in errors
        ])
        self.assertTrue(
            all(
                "pose_left_ear_y" not in error["evidence_features"]
                and "velocity_dominant_index_tip_x" not in error["evidence_features"]
                for error in errors
            )
        )

    def test_unreliable_bad_threshold_cannot_zero_component_score(self):
        baseline = {
            "base_rmse": 1.0,
            "p90_rmse": 2.0,
            "bad_rmse": 3.0,
            "bad_threshold_reliable": False,
        }
        metrics = {"rmse": 10.0, "outlier_rate": 1.0}

        score = _calibrated_score(metrics, baseline, penalize_local=False)

        self.assertEqual(score, 70.0)
        reliable_score = _calibrated_score(
            metrics,
            {**baseline, "bad_threshold_reliable": True},
            penalize_local=False,
        )
        self.assertEqual(reliable_score, 0.0)

    def test_geometric_location_needs_tracking_duration_and_same_hand_support(self):
        metadata = [
            {"feature": "dominant_wrist_y", "unit": "normalized"},
            {"feature": "dominant_middle_tip_y", "unit": "normalized"},
        ]
        reference = np.zeros((8, 2))
        spread = np.full_like(reference, 0.05)
        input_steps = np.arange(len(reference))
        good = np.full_like(reference, -0.40)
        brief = np.zeros_like(reference)
        brief[3] = good[3]
        opposite = good.copy()
        opposite[:, 1] *= -1
        cases = (
            (brief, input_steps, 1.0, 0),
            (opposite, input_steps, 1.0, 0),
            (good, np.zeros_like(input_steps), 1.0, 0),
            (good, input_steps, 0.5, 0),
            (good, input_steps, 1.0, 2),
        )
        for actual, aligned_steps, coverage, expected in cases:
            with self.subTest(steps=aligned_steps, coverage=coverage, expected=expected):
                errors, review = _geometric_deviations(
                    "location",
                    actual / spread,
                    actual,
                    reference,
                    {"dominant_wrist_y": 0.05, "dominant_middle_tip_y": 0.05},
                    [0, 1],
                    None,
                    metadata,
                    query_steps=aligned_steps,
                    query_length=len(input_steps),
                    duration=1.0,
                    quality={"coverage": {"dominant_hand_present": coverage}},
                )
                self.assertEqual(len(errors), expected)
                self.assertEqual(len(review), 2 - expected)
                self.assertTrue(all(item["direction"] == "higher" for item in errors))

    def test_low_signing_height_and_natural_return_are_distinct(self):
        names = ["dominant_wrist_y", "dominant_middle_tip_y"]
        metadata = [{"feature": name, "unit": "normalized"} for name in names]
        height = np.r_[0.0, -0.2, np.full(12, -0.6), np.linspace(-0.45, 0, 8)]
        reference = np.column_stack((height + 0.2, height))
        spread = {name: 0.16 for name in names}
        spread.update({f"{name}__raised_height__median": 0.075 for name in names})

        def detect(actual, steps):
            return _geometric_deviations(
                "location", (actual - reference) / 0.1, actual, reference, spread,
                [0, 1], None, metadata, query_steps=steps, query_length=len(reference),
                duration=1.4, quality={"coverage": {"dominant_hand_present": 1.0}},
            )[0]

        steps = np.arange(len(height))
        early_return = reference.copy()
        early_return[14:] = reference[-1]
        self.assertEqual(detect(early_return, steps), [])
        persistent = reference + 0.32
        errors = detect(persistent, steps)
        self.assertEqual([(e["direction"], e["severity"]) for e in errors], [("lower", "major")] * 2)
        self.assertEqual(detect(persistent, np.zeros_like(steps)), [])
        # A genuinely low end target, beyond the normal return, still counts.
        early_return[14:] += 0.5
        self.assertTrue(detect(early_return, steps))
        # The recording may start with the hand already raised.
        reference[:2] = reference[2]
        early_return = reference.copy()
        early_return[14:] = reference[-1]
        self.assertEqual(detect(early_return, steps), [])

    def test_feedback_requires_independent_same_direction_evidence(self):
        wrist = {"feature": "dominant_wrist_y", "z_score": 4.0, "delta": -0.4}
        tip = {"feature": "dominant_middle_tip_y", "z_score": 4.0, "delta": -0.5}
        baseline = {"feature_thresholds": {
            item["feature"]: {"bad_abs_z": 3.0} for item in [wrist, tip]
        }}
        classify = lambda items: _feedback_evidence("trajectory", items, baseline, {}, {})
        self.assertFalse(classify([wrist]))
        self.assertFalse(classify([wrist, {**tip, "delta": 0.5}]))
        self.assertFalse(classify([wrist, {**tip, "z_score": 2.0}]))
        self.assertEqual(classify([wrist, tip]), {wrist["feature"], tip["feature"]})

    def test_corroborating_face_distance_forms_one_position_correction(self):
        wrist = {"feature": "dominant_wrist_y", "face_anchor_supported": True}
        position = {"measurement_type": "shoulder_relative_position", "direction": "lower",
                    "dimension": "vertical", "evidence_features": [wrist["feature"]]}
        face = {"measurement_type": "hand_face_relation", "dimension": "distance", "direction": "farther",
                "evidence_features": ["dominant_wrist_nose__face_distance__median_distance"]}
        self.assertEqual(_learner_corrections([position, face], []), [position, face])
        self.assertEqual(_learner_corrections([position, face], [wrist]), [position])
        self.assertEqual(position["supporting_measurements"], [face])

    def test_handshape_cap_requires_overlapping_same_direction_fingers_on_one_hand(self):
        def score(names, segments):
            metadata = [{"feature": name, "unit": "normalized"} for name in names]
            reference = np.full((12, len(names)), 2.0)
            actual = reference.copy()
            for col, (start, stop, delta) in enumerate(segments):
                actual[start:stop, col] += delta
            strengths, corroborated = {}, {}
            coverage = {"dominant_hand_present": 1.0, "other_hand_present": 1.0}
            items, _ = _geometric_deviations(
                "handshape", (actual - reference) / 0.1, actual, reference,
                dict.fromkeys(names, 0.05), list(range(len(names))), None, metadata,
                query_steps=np.arange(12), query_length=12, duration=1.0,
                quality={"coverage": coverage}, strengths=strengths, corroborated=corroborated,
            )
            for item in items:
                item["status"] = "possible_error"
            comps = {
                "handshape": {
                    "score": 100,
                    "deviations": items,
                    "confirmed_features": [item["feature"] for item in items],
                }
            }
            errors = _summarize_error_groups(comps, [], {"coverage": coverage}, confirmed_only=True)
            _apply_confirmed_error_scores(
                comps, errors, {"handshape": items}, {"handshape": strengths}, corroborated
            )
            comps["location"] = {"score": 100}
            weights = {"handshape": 0.3, "location": 0.7}
            component_score = comps["handshape"]["score"]
            if corroborated:
                expected_average = 0.3 * component_score + 0.7 * 100
                self.assertEqual(
                    aggregate_v2_score(comps, weights),
                    min(round(expected_average, 1), 92.5),
                )
                self.assertEqual(aggregate_v2_score(comps, {"location": 1}), 100)
                comps["handshape"]["template_fit_score"] = 30
                _apply_confirmed_error_scores(
                    comps, errors, {"handshape": items}, {"handshape": strengths}, corroborated
                )
                self.assertLessEqual(comps["handshape"]["score"], 30)
                expected_average = 0.3 * comps["handshape"]["score"] + 0.7 * 100
                self.assertEqual(
                    aggregate_v2_score(comps, weights),
                    min(round(expected_average, 1), 92.5),
                )
            self.assertTrue(all(e["confidence"] == 0.5 for e in errors))
            return component_score

        names = ["dominant_index_curvature", "dominant_ring_curvature", "dominant_middle_curvature"]
        overlapping = score(names, [(0, 8, 0.8), (2, 10, 0.8), (1, 11, 0.8)])
        separate = score(names, [(0, 6, 0.8), (6, 12, 0.8), (0, 12, 0.8)])
        opposite = score(names, [(0, 8, 0.8), (0, 8, -0.8), (0, 8, 0.8)])
        other_hand = score([*names[:2], "other_middle_curvature"], [(0, 8, 0.8)] * 3)
        two_fingers = score(names[:2], [(0, 12, 0.8)] * 2)
        self.assertLess(overlapping, 100)
        self.assertLess(separate, 100)
        self.assertLess(opposite, 100)
        self.assertLess(other_hand, 100)
        self.assertLess(two_fingers, 100)

    def test_chin_to_nose_shift_is_major_even_with_broad_reference_spread(self):
        features = ["dominant_middle_tip_chin_x", "dominant_middle_tip_chin_y"]
        metadata = [{"feature": feature, "unit": "normalized"} for feature in features]
        reference = np.zeros((8, 2))
        rule = GENERATED_FAMILIES["face_relative_y"].threshold
        # Thresholds come from signer residuals; the rule no longer clips them.
        calibrated = {"threshold": 0.11, "severe_threshold": 0.22}
        self.assertEqual(_geometric_tolerance(rule, calibrated), 0.11)
        self.assertEqual(_geometric_tolerance(rule, 0.24), 0.24)
        self.assertIsNone(_geometric_tolerance(rule, None))
        self.assertIsNone(_geometric_tolerance(rule, {"threshold": 0.0}))

        observed = []
        for delta in (0.10, 0.12, 0.16, 0.20, 0.23):
            actual = reference.copy()
            actual[:, 1] = delta
            strengths = {}
            confirmed, review = _geometric_deviations(
                "location",
                actual / 0.24,
                actual,
                reference,
                dict.fromkeys(features, calibrated),
                [0, 1],
                None,
                metadata,
                query_steps=np.arange(len(reference)),
                query_length=len(reference),
                duration=1.0,
                quality={"coverage": {"dominant_hand_present": 1.0, "face_anchors_present": 1.0}},
                strengths=strengths,
            )
            self.assertEqual(review, [])
            observed.append(strengths.get(features[1], 0.0))
            if delta == 0.20:
                self.assertEqual(len(confirmed), 1)
                self.assertEqual(confirmed[0]["feature"], features[1])
                self.assertEqual(confirmed[0]["direction"], "higher")
                self.assertEqual(confirmed[0]["severity"], "major")
                components = {"location": {"deviations": [
                    {**confirmed[0], "status": "possible_error"}
                ]}}
                errors = _summarize_error_groups(components, [], {}, confirmed_only=True)
                self.assertEqual(errors[0]["direction"], "higher")
        np.testing.assert_allclose(observed, [0.0, 1/11, 5/11, 9/11, 1.0])

    def test_loo_spread_uses_native_residuals_with_equal_signer_weight(self):
        residuals = {
            str(index): {"location": {"dominant_wrist_y": clips}}
            for index, clips in enumerate(([0.02], [0.03], [0.04], [0.05], [20.0] * 15, [0.06]))
        }
        spread = _loo_geometric_spread(residuals, exclude_signer="1")
        # One median per signer: the single extreme outlier signer (20.0) is filtered by MAD
        # and severe_threshold maintains at least GEOMETRIC_SEVERE_MIN_RATIO * threshold.
        inliers = [0.02, 0.04, 0.05, 0.06]
        threshold, severe = np.percentile(inliers, GEOMETRIC_THRESHOLD_PERCENTILES)
        item = spread["location"]["dominant_wrist_y"]
        self.assertEqual(item["signer_count"], 5)
        self.assertAlmostEqual(item["threshold"], threshold)
        self.assertLess(item["threshold"], 0.1)
        self.assertAlmostEqual(item["severe_threshold"], max(severe, threshold * 1.75))
        self.assertEqual(item["source"], "signer_loo_positive_residual_percentiles")
        # Fewer than GEOMETRIC_THRESHOLD_MIN_SIGNERS signers gives no threshold.
        self.assertEqual(_loo_geometric_spread(dict(list(residuals.items())[:4])), {"location": {}})

    def test_cross_measurements_require_distinct_pairs_and_shared_source_time(self):
        names = [
            "dominant_wrist_nose__face_distance__median_distance",
            "dominant_thumb_cmc_nose__face_distance__median_distance",
            "dominant_thumb_cmc_left_eye__face_distance__median_distance",
            "dominant_wrist_right_eye__face_distance__median_distance",
            "dominant_wrist_nose__face_distance__distance",
        ]
        items = [({"feature": name, "delta": 0.32}, 0.7) for name in names]
        full = np.ones(16, dtype=bool)
        support = dict.fromkeys(names, full)
        steps = np.arange(16)
        with patch("errors.error_detection_dynamic.CROSS_FACE_MIN_PAIRS", 4):
            confirmed = _cross_confirmations({"location": items}, support, steps, 16, 1.0)
            self.assertEqual(len(confirmed), 4)
            self.assertEqual(set(confirmed.values()), {0.7})
            self.assertEqual(_cross_confirmations(
                {"location": items}, support, np.zeros(16), 16, 1.0
            ), {})
            support[names[2]] = np.r_[True, np.zeros(15, dtype=bool)]
            self.assertEqual(_cross_confirmations({"location": items}, support, steps, 16, 1.0), {})
            support[names[2]] = full
            items[2][0]["delta"] *= -1
            self.assertEqual(_cross_confirmations({"location": items}, support, steps, 16, 1.0), {})

    def test_cross_face_evidence_produces_one_physical_score_deduction_per_hand(self):
        points = ("wrist_nose", "thumb_cmc_nose", "wrist_right_eye", "thumb_cmc_left_eye")
        items = [
            {
                "feature": f"dominant_{point}__face_distance__median_distance",
                "delta": 0.30, "z_score": 1.0, "status": "possible_error",
            }
            for point in points
        ]
        strengths = {item["feature"]: 0.7 for item in items}
        components = {
            "location": {
                "score": 100,
                "error_threshold_reliable": True,
                "deviations": items,
                "confirmed_features": [item["feature"] for item in items],
            },
        }
        errors = _summarize_error_groups(
            components, [], {"coverage": {"dominant_hand_present": 1.0}},
            confirmed_only=True, cross_strengths=strengths,
        )
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["direction"], "farther")
        self.assertEqual(errors[0]["confidence"], 0.5)
        self.assertFalse(errors[0]["calibration_reliable"])
        self.assertEqual(len(errors[0]["evidence_features"]), 4)
        _apply_confirmed_error_scores(
            components, errors, {"location": items}, {"location": strengths}
        )
        self.assertEqual(components["location"]["core_penalty"], 52.5)
        self.assertEqual(components["location"]["score"], 47.5)

    def test_generated_measurement_requires_stable_signer_residuals(self):
        name = "dominant_index_tip_nose__face_offset__y"
        observation = Observation("face_offset", name, np.ones(12) * -0.25, np.zeros(12), True)
        residuals = {}
        # No calibrated threshold, or one above the offset, gives no error.
        for feature_spread, expected in (
            ({}, False),
            ({name: {"threshold": 0.30, "severe_threshold": 0.50}}, False),
            ({name: {"threshold": 0.02, "severe_threshold": 0.10}}, True),
        ):
            errors = _generated_geometric_errors(
                [observation], {"location": feature_spread}, np.arange(12), 12, 1.0, residuals
            )
            self.assertEqual(bool(errors), expected)
        self.assertEqual(residuals["location"][name], 0.25)
        self.assertEqual(errors["location"][0][0]["direction"], "higher")

    def test_global_wrist_measurements_preserve_native_time_and_order(self):
        wrist = np.column_stack((np.linspace(0, 1, 12), np.zeros(12)))
        self.assertAlmostEqual(_wrist_statistics("path_length", wrist, 1.0)["total"], 1)
        self.assertAlmostEqual(_wrist_statistics("amplitude", wrist * 0.4, 1.0)["x"], 0.4)
        self.assertAlmostEqual(_wrist_statistics("phase_time", wrist, 0.5)["total"], 0.5)
        self.assertEqual(_wrist_statistics("phase_order", wrist, 1.0)["x"], 1.0)
        self.assertEqual(_wrist_statistics("phase_order", wrist[::-1], 1.0)["x"], -1.0)

    def test_geometry_accepts_sustained_paired_height_and_independent_fingertip_path(self):
        # (component, axis, offsets, direction of last error, features with an error)
        samples = (
            ("location", "y", (0.16, 0.17), "lower", {"wrist", "middle_tip"}),
            ("location", "y", (0.16, -0.17), None, set()),
            # The fingertip alone follows the wrong path.
            ("trajectory", "x", (0.10, 0.68), "higher", {"middle_tip"}),
            # The wrist itself is far off; a fingertip moving the opposite way
            # is not an independent fingertip path.
            ("trajectory", "x", (-0.60, 0.68), "lower", {"wrist"}),
        )
        for component, axis, offsets, direction, expected in samples:
            with self.subTest(component=component, offsets=offsets):
                metadata = [
                    {"feature": f"dominant_{point}_{axis}", "unit": "normalized"}
                    for point in ("wrist", "middle_tip")
                ]
                reference = np.zeros((16, 2))
                actual = reference.copy()
                actual[5:11] = offsets
                thresholds = {
                    item["feature"]: {"threshold": 0.15, "severe_threshold": 0.30}
                    for item in metadata
                }
                for steps, points in ((np.arange(16), expected), (np.zeros(16), set())):
                    errors, _ = _geometric_deviations(
                        component, actual / 0.15, actual, reference, thresholds,
                        [0, 1], None, metadata, query_steps=steps, query_length=16,
                        duration=0.75, quality={"coverage": {"dominant_hand_present": 1.0}},
                    )
                    self.assertEqual(
                        {e["feature"] for e in errors},
                        {f"dominant_{point}_{axis}" for point in points},
                    )
                    if points:
                        self.assertEqual(errors[-1]["direction"], direction)

    def test_confirmed_gate_uses_physical_strength_and_preserves_review(self):
        def deviation(feature, z, status="possible_error"):
            return {"feature": feature, "delta": z, "z_score": z, "status": status}

        fingers = [
            deviation("dominant_middle_curvature", 49),
            deviation("dominant_ring_curvature", 9),
        ]
        phase = deviation("dominant_wrist__phase_time__early", 4)
        components = {
            "handshape": {
                "score": 100,
                "deviations": fingers[:1],
                "confirmed_features": [fingers[0]["feature"], fingers[1]["feature"]],
            },
            "movement": {
                "score": 100,
                "deviations": [phase],
                "confirmed_features": [phase["feature"]],
            },
            "duration": {"score": 100, "deviations": [deviation("duration", 12, "needs_review")]},
        }
        evidence = {"handshape": fingers, "movement": [phase]}
        scoring_components = {
            name: {**component, "deviations": evidence.get(name, [])}
            for name, component in components.items()
        }
        errors = _summarize_error_groups(
            scoring_components, [], {"coverage": {"dominant_hand_present": 1.0}},
            confirmed_only=True,
        )
        self.assertEqual(
            {item["measurement_type"] for item in errors}, {"handshape", "movement_timing"}
        )
        self.assertTrue(all(item["confidence"] == 0.5 for item in errors))
        strengths = {
            "handshape": {fingers[0]["feature"]: 0.2, fingers[1]["feature"]: 1.0},
            "movement": {phase["feature"]: 0.5},
            "duration": {"duration": 1.0},
        }
        _apply_confirmed_error_scores(components, errors, evidence, strengths)
        self.assertEqual(components["handshape"]["core_penalty"], 33.0)
        self.assertEqual(components["handshape"]["score"], 67.0)
        self.assertEqual(components["movement"]["score"], 85.0)
        self.assertEqual(components["duration"]["score"], 100)
        self.assertEqual(
            aggregate_v2_score(components, {"handshape": 0.01, "movement": 0.01, "duration": 0.98}),
            85.0,
        )

    def test_error_penalty_uses_diminishing_additional_feature_impacts(self):
        items = [
            {"feature": "dominant_index_curvature", "delta": 1, "z_score": 6, "status": "possible_error"},
            {"feature": "dominant_thumb_to_middle_mcp", "delta": -1, "z_score": -6, "status": "possible_error"},
        ]
        component = {
            "score": 100,
            "error_threshold_reliable": True,
            "deviations": items,
            "confirmed_features": [item["feature"] for item in items],
        }
        components = {"handshape": component}
        evidence = {"handshape": items}
        strengths = {
            "handshape": {items[0]["feature"]: 1.0, items[1]["feature"]: 0.5},
        }
        for coverage, expected in ((0.39, 100), (1.0, 25.0)):
            errors = _summarize_error_groups(
                components, [], {"coverage": {"dominant_hand_present": coverage}}, confirmed_only=True
            )
            component["score"] = 100
            _apply_confirmed_error_scores(components, errors, evidence, strengths)
            self.assertEqual(component["score"], expected)
        self.assertEqual(component["core_penalty"], 75.0)
        component["template_fit_score"] = 30.0
        _apply_confirmed_error_scores(components, errors, evidence, strengths)
        self.assertLessEqual(component["score"], 30.0)
        self.assertEqual(
            component["core_penalty"],
            round(30.0 - component["score"], 2),
        )

    def test_phase_timing_requires_corroboration_from_total_duration(self):
        phase = {"feature": "dominant_wrist__phase_time__early", "delta": 0.35}
        self.assertTrue(_motion_timing_supported(phase, 1.7, 1.0))
        for duration in (None, 1.2, 0.35):
            self.assertFalse(_motion_timing_supported(phase, duration, 1.0))
        total = {**phase, "feature": "dominant_wrist__phase_time__total"}
        self.assertFalse(_motion_timing_supported(total, 1.7, 1.0))

    def test_threshold_groups_use_only_supported_v2_features(self):
        examples = {
            ("location", "dominant_middle_tip_chin_y"): ("location", "face_relative_y"),
            ("location", "dominant_wrist_y"): ("location", "shoulder_relative_y"),
            ("location", "other_wrist_x"): ("location", "shoulder_relative_x"),
            ("location", "dominant_other_wrist_x"): ("location", "inter_hand_offset_x"),
            ("location", "dominant_other_wrist_distance"): ("distance", "inter_wrist_distance"),
            ("location", "dominant_other_middle_tip_distance"): ("distance", "inter_middle_tip_distance"),
            ("orientation", "dominant_elbow_angle"): ("orientation", "elbow_angle"),
            ("movement", "velocity_dominant_wrist_x"): ("velocity", "wrist_velocity_x"),
            ("trajectory", "other_wrist_y"): ("trajectory", "displacement_y"),
            ("handshape", "other_index_curvature"): ("handshape", "finger_curvature"),
            ("handshape", "dominant_thumb_to_index_mcp"): ("handshape", "thumb_distance"),
            ("movement", "velocity_pose_left_wrist_y"): None,
            ("location", "lip_4_y"): None,
        }
        for (component, feature), expected in examples.items():
            with self.subTest(feature=feature):
                self.assertEqual(_measurement_threshold_key(component, feature), expected)
                if expected is not None:
                    family = GENERATED_FAMILIES[expected[1]]
                    self.assertEqual(family.component, component)
                    self.assertIsNone(family.operation)

    def test_v2_summary_keeps_review_candidates_out_of_errors(self):
        wrist = {"feature": "dominant_wrist_y", "delta": -0.4, "status": "possible_error"}
        other = {"feature": "dominant_wrist_x", "delta": 0.5, "status": "needs_review"}
        components = {"location": {"deviations": [wrist, other]}}
        errors = _summarize_error_groups(
            components,
            [],
            {"coverage": {"dominant_hand_present": 1.0}},
            confirmed_only=True,
        )
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["evidence_features"], ["dominant_wrist_y"])
        self.assertEqual(errors[0]["direction"], "higher")
        self.assertEqual(errors[0]["status"], "possible_error")
        self.assertEqual(errors[0]["confidence"], 0.5)
        self.assertFalse(errors[0]["calibration_reliable"])

    def test_arm_velocity_review_requires_nearby_peaks_on_same_arm(self):
        wrist = {"feature": "velocity_pose_right_wrist_y", "time_step": 10, "delta": 1.0}
        quality = {"coverage": {"pose_present": 1.0}}
        for elbow_feature, step, expected_count in (
            ("velocity_pose_left_elbow_y", 10, 0),
            ("velocity_pose_right_elbow_y", 25, 0),
            ("velocity_pose_right_elbow_y", 11, 1),
        ):
            with self.subTest(feature=elbow_feature, step=step):
                elbow = {"feature": elbow_feature, "time_step": step, "delta": 1.0}
                components = {"movement": {"deviations": [wrist, elbow]}}
                self.assertEqual(
                    len(_summarize_error_groups(components, [], quality)), expected_count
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

    def test_template_statistics_weight_signers_equally_and_keep_within_signer_variance(self):
        samples = [
            _constant_sample("signer-1", 0.0, 1.0, 0.0),
            _constant_sample("signer-1", 0.0, 1.0, 0.0),
            _constant_sample("signer-1", 1.0, 1.0, 0.0),
            _constant_sample("signer-2", 1.0, 3.0, 2.0),
        ]

        templates = build_dynamic_templates(samples, target_frames=4)

        np.testing.assert_allclose(templates["means"][0], 2.0 / 3.0)
        np.testing.assert_allclose(templates["stds"][0], np.sqrt(2.0 / 9.0))
        self.assertAlmostEqual(templates["duration_means"][0], 2.0)
        self.assertAlmostEqual(templates["duration_stds"][0], 1.0)
        np.testing.assert_allclose(templates["movement_means"][0], 1.0)
        self.assertEqual(templates["sample_counts"].tolist(), [4])
        self.assertEqual(templates["signer_counts"].tolist(), [2])

    def test_scoring_calibration_keeps_loo_peaks_associated_with_signer_ids(self):
        samples = [
            make_feature_sample(
                _raw_landmark_sequence(),
                fps=30,
                label="HELLO",
                signer_id=f"signer-{index}",
                target_frames=8,
                image_width=1920,
                image_height=1080,
                schema_version=SCHEMA_VERSION_V2,
            )
            for index in range(5)
        ]

        def fake_detect_errors(sample, label, templates, **kwargs):
            self.assertEqual(label, "HELLO")
            self.assertIn("means", templates)
            self.assertEqual(int(templates["sample_counts"][0]), len(samples) - 1)
            self.assertTrue(kwargs["include_metrics"])
            peak = float(sample["signer_id"].split("-")[-1])
            return {
                "components": {
                    "location": {
                        "scoring_metrics": {
                            "rmse": 1.0,
                            "outlier_rate": 0.0,
                            "component_peak_abs_z": peak,
                            "feature_peak_abs_z": {"dominant_wrist_y": peak},
                        }
                    }
                }
            }

        with patch(
            "errors.feature_sample.detect_errors", side_effect=fake_detect_errors
        ):
            calibration = fit_scoring_calibration(samples, target_frames=8)

        baseline = calibration["HELLO"]["location"]
        expected = {f"clip_{index:04d}" for index in range(5)}
        self.assertEqual(baseline["fold_method"], "leave_one_clip_out")
        self.assertEqual(set(baseline["component_peak_abs_z_by_clip"]), expected)
        self.assertEqual(
            set(baseline["feature_peak_abs_z_by_clip"]["dominant_wrist_y"]),
            expected,
        )
        self.assertEqual(
            baseline["feature_peak_abs_z_distribution"]["dominant_wrist_y"],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        )
        self.assertEqual(
            list(
                baseline["feature_peak_abs_z_by_clip"]["dominant_wrist_y"].values()
            ),
            baseline["feature_peak_abs_z_distribution"]["dominant_wrist_y"],
        )
        self.assertEqual(
            list(baseline["component_peak_abs_z_by_clip"].values()),
            baseline["component_peak_abs_z_distribution"],
        )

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
        self.assertEqual(int(loaded["template_statistics_version"]), 2)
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

    def test_major_persistent_non_geometric_deviation_lowers_confidence_only(self):
        deviations = [
            {
                "feature": "dominant_middle_dip_y_local",
                "severity": "major",
                "sustained_error_rate": 0.5625,
                "status": "needs_review",
            },
            {
                "feature": "dominant_index_curvature",
                "severity": "major",
                "sustained_error_rate": 0.5,
                "status": "possible_error",
            },
            {
                "feature": "dominant_ring_curvature",
                "severity": "major",
                "sustained_error_rate": 0.5,
                "status": "needs_review",
            },
        ]
        score, metadata, high_outlier_rate = _assess_component_review(
            "handshape",
            90.0,
            deviations,
            [],
            confirmed_features={"dominant_index_curvature"},
            metrics={"outlier_rate": 0.1},
        )

        self.assertEqual(score, 90.0)
        self.assertEqual(metadata["fit_confidence"], "low")
        self.assertFalse(high_outlier_rate)
        self.assertEqual(
            metadata["unconfirmed_review_features"],
            ["dominant_middle_dip_y_local"],
        )
        self.assertEqual(deviations[0]["status"], "needs_review")

    def test_high_outlier_rate_lowers_fit_confidence_only(self):
        score, metadata, high_outlier_rate = _assess_component_review(
            "orientation",
            92.5,
            [],
            [],
            set(),
            {"outlier_rate": 0.2916667},
        )

        self.assertEqual(score, 92.5)
        self.assertEqual(metadata["fit_confidence"], "medium")
        self.assertTrue(high_outlier_rate)

    def test_index_curvature_diagnostic_reports_z_and_range_distance(self):
        diagnostic = _index_curvature_diagnostic(
            np.asarray([2.0, 5.0]),
            np.asarray([1.0, 3.0]),
            np.asarray([1.0, 1.0]),
        )

        self.assertEqual(diagnostic["time_step"], 1)
        self.assertEqual(diagnostic["z_score"], 5.0)
        self.assertEqual(diagnostic["normalized_distance"], 1.0)
        self.assertEqual(diagnostic["max_abs_z_score"], 5.0)

    def test_aggregation_deduplicates_families_and_discounts_confidence(self):
        components = {
            group: {"score": 100.0}
            for group in ("handshape", "location", "trajectory")
        }
        weights = dict.fromkeys(components, 1.0)
        self.assertEqual(aggregate_v2_score(components, weights), 100)
        components["trajectory"]["family_confidence"] = {"spatial": 0.5}
        components["location"]["family_confidence"] = {"spatial": 0.4}
        self.assertEqual(aggregate_v2_score(components, weights), 92.5)
        components["handshape"]["family_confidence"] = {"handshape": 1.0}
        self.assertEqual(aggregate_v2_score(components, weights), 77.5)
        self.assertEqual(aggregate_v2_score(components, {"location": 1}), 94.0)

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
            sidecar = path.with_suffix(".scoring.json")
            spread = {"HELLO": {"location": {"dominant_wrist_y": 0.12}}}
            cache = {
                "version": SCORING_CACHE_VERSION,
                "template_sha256": file_digest(path),
                "geometric_spread": spread,
            }
            sidecar.write_text(json.dumps(cache), encoding="utf-8")
            loaded = load_templates(path)
            result = detect_errors(
                sample,
                "HELLO",
                loaded,
            )

            self.assertEqual(loaded["geometric_spread"], spread)
            cache["template_sha256"] = "0" * 64
            sidecar.write_text(json.dumps(cache), encoding="utf-8")
            self.assertNotIn("geometric_spread", load_templates(path))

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
        self.assertEqual(no_hand["errors"], [])
        self.assertEqual(no_hand["tracking_issue"], "no_hand")
        self.assertEqual(no_hand["feedback_status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
