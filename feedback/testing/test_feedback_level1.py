"""Kiểm thử Feedback cấp 1 với các trường hợp lỗi khác nhau.

Chạy: python -m unittest feedback.testing.test_feedback_level1 -v
"""

import json
import unittest

from feedback.feedback_generation import primary_component_results


def _det(**scores):
    """detection giả: group -> (score, |z| lớn nhất hoặc None nếu không lệch)."""
    comps = {}
    for group, (score, z) in scores.items():
        devs = [] if z is None else [{"feature": "f", "z_score": z}]
        comps[group] = {"score": score, "deviations": devs}
    return {"components": comps}


class PrimaryComponentTests(unittest.TestCase):
    def test_largest_z_wins_others_suppressed(self):
        # Ca thật ở màn luyện chữ B (tay làm chữ A): H z=47, L z=7.1, O z=2.67.
        res, sup = primary_component_results(_det(handshape=(19.8, 47.25), location=(28.8, 7.1), orientation=(54.2, 2.67)))
        self.assertEqual(res, {"H": False})
        self.assertEqual(sup, ["L", "O"])

    def test_score_not_used_across_groups(self):
        # Hình dạng 1 ngón lệch hẳn (z=6, điểm 84) vs hướng lệch nhẹ (z=3, điểm 62.5).
        res, sup = primary_component_results(_det(handshape=(84.2, 6.0), orientation=(62.5, 3.0), location=(100, None)))
        self.assertEqual(res, {"H": False, "L": True})
        self.assertEqual(sup, ["O"])

    def test_undeviated_components_stay_correct(self):
        res, sup = primary_component_results(_det(handshape=(95, None), orientation=(40, 3), location=(90, None)))
        self.assertEqual(res, {"H": True, "O": False, "L": True})
        self.assertEqual(sup, [])

    def test_tie_on_z_broken_by_lower_score(self):
        res, _ = primary_component_results(_det(handshape=(70, 4.0), orientation=(40, 4.0)))
        self.assertEqual(res["O"], False)
        self.assertNotIn("H", res)

    def test_clear_orientation_error_reported_first(self):
        # Làm P thay cho K: hướng lệch rõ, hình dạng cũng lệch do ảnh 2D -> báo hướng.
        det = _det(handshape=(10, 20.9), orientation=(30, 12.8))
        det["components"]["handshape"]["strength"] = 20.9
        det["components"]["orientation"]["strength"] = 12.8
        res, sup = primary_component_results(det)
        self.assertEqual(res, {"O": False})
        self.assertEqual(sup, ["H"])

    def test_weak_orientation_does_not_jump_queue(self):
        det = _det(handshape=(20, 9.0), orientation=(60, 3.0))
        det["components"]["handshape"]["strength"] = 9.0
        det["components"]["orientation"]["strength"] = 3.0
        res, _ = primary_component_results(det)
        self.assertEqual(res, {"H": False})

    def test_nothing_flagged_or_not_evaluated(self):
        self.assertEqual(primary_component_results(_det(handshape=(95, None))), ({}, []))
        self.assertEqual(primary_component_results({"errors": ["no_hand"]}), ({}, []))
        self.assertEqual(primary_component_results(None), ({}, []))

from feedback.feedback_generation import (
    LEVEL1_MESSAGES,
    SIGN_HANDSHAPE_TIPS,
    component_results_from_detection,
    generate_feedback,
    similar_sign,
)
from feedback.feedback_manager import FeedbackManager


def dev(feature, delta, unit, finger=None, reference=0.0, actual=None, z=2.5):
    d = {
        "feature": feature,
        "reference": reference,
        "actual": reference + delta if actual is None else actual,
        "delta": delta,
        "unit": unit,
        "z_score": z,
    }
    if finger:
        d["finger"] = finger
    return d


def detection(handshape=(), orientation=(), location=(), scores=None):
    scores = scores or {}
    groups = {"handshape": handshape, "orientation": orientation, "location": location}
    return {
        "components": {
            g: {"score": scores.get(g, 40.0 if devs else 95.0), "deviations": list(devs)}
            for g, devs in groups.items()
        },
        "score": 70.0,
    }


CORRECT = detection()
NO_HAND = {
    "score": None,
    "components": {g: {"score": None, "deviations": []} for g in ("handshape", "orientation", "location")},
    "errors": ["no_hand"],
}


class Level1MessageTests(unittest.TestCase):
    def test_each_component_has_level1_message(self):
        for comp in ("H", "L", "O"):
            fb = generate_feedback(comp, 1, None, target="A", version="V1")
            self.assertEqual(fb["message"], LEVEL1_MESSAGES["V1"][comp])
            self.assertEqual(fb["level"], 1)
            self.assertTrue(fb["hint"])

    def test_movement_not_applicable_in_v1(self):
        self.assertIsNone(generate_feedback("M", 1, None, version="V1"))
        fb = generate_feedback("M", 1, None, version="V2")
        self.assertEqual(fb["message"], "Gần được rồi! Tay bạn di chuyển chưa đúng.")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            generate_feedback("X", 1)
        with self.assertRaises(ValueError):
            generate_feedback("H", 4)
        with self.assertRaises(ValueError):
            generate_feedback("H", 1, version="V3")

    def test_output_is_json_serializable(self):
        info = {"score": 40.0, "deviations": [dev("index_pip_angle", -30.0, "degree", "index")]}
        json.dumps(generate_feedback("H", 1, info, target="D"), ensure_ascii=False)


class HandshapeHintTests(unittest.TestCase):
    def hint(self, d, target="A"):
        return generate_feedback("H", 1, {"score": 40.0, "deviations": [d]}, target=target)

    def test_joint_more_bent_than_reference_asks_to_straighten(self):
        fb = self.hint(dev("index_pip_angle", -30.0, "degree", "index", reference=170.0))
        self.assertEqual(fb["hint"], "Hãy duỗi ngón trỏ thẳng hơn.")
        self.assertEqual(fb["hint_source"], "deviation")

    def test_joint_straighter_than_reference_asks_to_bend(self):
        fb = self.hint(dev("ring_dip_angle", 25.0, "degree", "ring", reference=120.0))
        self.assertEqual(fb["hint"], "Hãy gập ngón áp út lại nhiều hơn.")

    def test_spread_angle(self):
        self.assertEqual(
            self.hint(dev("index_middle_angle", 15.0, "degree", "index_middle"))["hint"],
            "Hãy khép ngón trỏ và ngón giữa lại gần nhau hơn.",
        )
        self.assertEqual(
            self.hint(dev("index_middle_angle", -15.0, "degree", "index_middle"))["hint"],
            "Hãy tách ngón trỏ và ngón giữa ra xa nhau hơn.",
        )

    def test_wrist_distance(self):
        self.assertEqual(
            self.hint(dev("wrist_pinky_distance", -0.4, "palm_ratio", "pinky"))["hint"],
            "Hãy duỗi ngón út ra xa hơn.",
        )
        self.assertEqual(
            self.hint(dev("wrist_index_distance", 0.4, "palm_ratio", "index"))["hint"],
            "Hãy co ngón trỏ lại gần lòng bàn tay hơn.",
        )

    def test_fingertip_pair_distance(self):
        self.assertEqual(
            self.hint(dev("thumb_index_distance", 0.3, "palm_ratio", "thumb_index"))["hint"],
            "Hãy đưa đầu ngón cái và đầu ngón trỏ lại gần nhau hơn.",
        )

    def test_tiny_deviation_falls_back_to_sign_library(self):
        fb = self.hint(dev("index_pip_angle", -2.0, "degree", "index"), target="d")
        self.assertEqual(fb["hint"], SIGN_HANDSHAPE_TIPS["D"])
        self.assertEqual(fb["hint_source"], "sign_library")

    def test_unknown_sign_without_details_uses_generic(self):
        fb = generate_feedback("H", 1, {"score": 50.0, "deviations": []}, target="HELLO")
        self.assertEqual(fb["hint_source"], "generic")

    def test_all_static_letters_have_tip(self):
        static = set("ABCDEFGHIKLMNOPQRSTUVWXY") | {"J", "Z"}
        self.assertEqual(set(SIGN_HANDSHAPE_TIPS), static)


class OrientationAndLocationHintTests(unittest.TestCase):
    def hint(self, comp, d):
        return generate_feedback(comp, 1, {"score": 40.0, "deviations": [d]}, target="A")["hint"]

    def test_roll(self):
        self.assertIn("tay phải", self.hint("O", dev("palm_roll_sin", 0.4, "unitless")))
        self.assertIn("tay trái", self.hint("O", dev("palm_roll_sin", -0.4, "unitless")))
        self.assertIn("thẳng đứng", self.hint("O", dev("palm_roll_cos", -0.3, "unitless")))

    def test_flipped_palm(self):
        h = self.hint("O", dev("palm_horizontal_axis_x", -1.6, "unitless", reference=0.8, actual=-0.8))
        self.assertIn("lật cổ tay", h)

    def test_location(self):
        self.assertEqual(self.hint("L", dev("wrist_y", 0.2, "normalized_coordinate")), "Hãy nâng cổ tay lên cao hơn.")
        self.assertIn("tay phải", self.hint("L", dev("wrist_x", 0.2, "normalized_coordinate")))


class DetectionMappingTests(unittest.TestCase):
    def test_no_hand_is_not_evaluated(self):
        self.assertEqual(component_results_from_detection(NO_HAND), {})
        self.assertEqual(component_results_from_detection(None), {})

    def test_deviation_means_wrong(self):
        det = detection(handshape=[dev("index_pip_angle", -30.0, "degree", "index")])
        self.assertEqual(component_results_from_detection(det), {"H": False, "O": True, "L": True})

    def test_low_score_threshold(self):
        det = detection(scores={"orientation": 50.0})
        self.assertFalse(component_results_from_detection(det, threshold_score=60)["O"])


class ManagerTests(unittest.TestCase):
    H_WRONG = detection(handshape=[dev("index_pip_angle", -30.0, "degree", "index")])

    def test_no_hand_does_not_touch_history(self):
        m = FeedbackManager()
        out = m.process_attempt("p01", "A", NO_HAND)
        self.assertEqual(out["status"], "not_evaluated")
        self.assertEqual(m.store.get("p01", "A"), {})

    def test_correct_attempt_has_no_feedback(self):
        out = FeedbackManager().process_attempt("p01", "A", CORRECT)
        self.assertEqual(out["status"], "correct")
        self.assertEqual(out["feedbacks"], [])

    def test_first_error_gets_level1(self):
        out = FeedbackManager().process_attempt("p01", "D", self.H_WRONG)
        self.assertEqual(out["status"], "has_errors")
        self.assertEqual(len(out["feedbacks"]), 1)
        fb = out["feedbacks"][0]
        self.assertEqual((fb["component"], fb["level"]), ("H", 1))
        self.assertEqual(fb["hint"], "Hãy duỗi ngón trỏ thẳng hơn.")

    def test_fixed_mode_stays_level1_while_adaptive_escalates(self):
        fixed, adaptive = FeedbackManager(), FeedbackManager()
        for _ in range(3):
            f = fixed.process_attempt("p01", "A", self.H_WRONG, mode="fixed")
            a = adaptive.process_attempt("p01", "A", self.H_WRONG, mode="adaptive")
        self.assertEqual(f["feedbacks"][0]["level"], 1)
        self.assertGreater(a["feedbacks"][0]["level"], 1)

    def test_history_is_separate_per_sign(self):
        m = FeedbackManager()
        for _ in range(3):
            m.process_attempt("p01", "A", self.H_WRONG)
        out = m.process_attempt("p01", "B", self.H_WRONG)
        self.assertEqual(out["feedbacks"][0]["level"], 1)

    def test_multiple_errors_sorted_by_severity_and_limited(self):
        det = detection(
            handshape=[dev("index_pip_angle", -30.0, "degree", "index")],
            orientation=[dev("palm_roll_sin", 0.4, "unitless")],
            scores={"handshape": 60.0, "orientation": 20.0},
        )
        out = FeedbackManager().process_attempt("p01", "A", det)
        self.assertEqual([f["component"] for f in out["feedbacks"]], ["O", "H"])
        out = FeedbackManager().process_attempt("p01", "A", det, max_feedbacks=1)
        self.assertEqual(len(out["feedbacks"]), 1)


class AggregatedHandshapeHintTests(unittest.TestCase):
    """Nhiều đặc trưng lệch -> một gợi ý gom theo ngón + điểm cần tô."""

    def fb(self, devs, target="B"):
        return generate_feedback("H", 1, {"score": 20.0, "deviations": devs}, target=target)

    def test_fist_for_b_names_all_four_fingers(self):
        # Tay chữ A khi mẫu là B: cả 4 ngón gập (góc khớp nhỏ hơn mẫu ~90 độ).
        devs = [
            dev("middle_pip_angle", -95.0, "degree", "middle", z=-47.1),
            dev("ring_pip_angle", -92.0, "degree", "ring", z=-45.9),
            dev("index_pip_angle", -90.0, "degree", "index", z=-45.6),
            dev("pinky_pip_angle", -80.0, "degree", "pinky", z=-41.0),
            dev("index_pinky_angle", 20.0, "degree", "index_pinky", z=18.2),
            dev("wrist_ring_distance", -0.6, "palm_ratio", "ring", z=-17.6),
        ]
        fb = self.fb(devs)
        self.assertEqual(fb["hint"], "Hãy duỗi thẳng ngón trỏ, ngón giữa, ngón áp út và ngón út.")
        self.assertEqual(fb["hint_source"], "deviation")
        self.assertEqual(fb["highlight_landmarks"], list(range(5, 21)))
        self.assertEqual(fb["details"]["feature"], "middle_pip_angle")

    def test_conflicting_votes_keep_stronger(self):
        devs = [
            dev("index_pip_angle", -40.0, "degree", "index", z=-9.0),
            dev("wrist_index_distance", 0.1, "palm_ratio", "index", z=3.0),
        ]
        self.assertEqual(self.fb(devs)["hint"], "Hãy duỗi thẳng ngón trỏ.")

    def test_spread_pair_kept_when_it_is_the_main_error(self):
        # Tay chữ V khi mẫu là U: hai ngón tách ra; độ gập ngón trỏ chỉ lệch nhẹ.
        devs = [
            dev("index_middle_distance", 0.4, "palm_ratio", "index_middle", z=7.8),
            dev("index_middle_angle", 20.0, "degree", "index_middle", z=6.8),
            dev("index_mcp_angle", 8.0, "degree", "index", z=2.4),
        ]
        fb = self.fb(devs, target="U")
        self.assertEqual(fb["hint"], "Hãy khép ngón trỏ với ngón giữa sát nhau hơn.")
        self.assertEqual(fb["highlight_landmarks"], [5, 6, 7, 8, 9, 10, 11, 12])

    def test_pair_dropped_when_finger_bend_explains_it(self):
        # Tay chữ W khi mẫu là V: ngón áp út phải gập; ngón áp út sát ngón út là hệ quả.
        devs = [
            dev("ring_pip_angle", 70.0, "degree", "ring", z=20.0),
            dev("ring_pinky_angle", 15.0, "degree", "ring_pinky", z=6.0),
        ]
        self.assertEqual(self.fb(devs, target="V")["hint"], "Hãy gập ngón áp út lại.")

    def test_thumb_position_replaces_thumb_bend(self):
        # Tay chữ A khi mẫu là S: ngón cái phải vắt ngang trước các ngón.
        devs = [
            dev("thumb_pinky_distance", 0.5, "palm_ratio", "thumb_pinky", z=5.6),
            dev("thumb_ring_distance", 0.4, "palm_ratio", "thumb_ring", z=4.3),
            dev("thumb_middle_distance", 0.3, "palm_ratio", "thumb_middle", z=3.6),
            dev("thumb_ip_angle", 10.0, "degree", "thumb", z=3.3),
            dev("thumb_index_spread_angle", -6.0, "degree", "thumb_index", z=-2.3),
        ]
        fb = self.fb(devs, target="S")
        self.assertEqual(
            fb["hint"], "Hãy đưa đầu ngón cái lại gần ngón giữa, ngón áp út và ngón út."
        )
        self.assertEqual(fb["highlight_landmarks"], [1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

    def test_weak_second_action_left_out(self):
        devs = [
            dev("index_pip_angle", -60.0, "degree", "index", z=-20.0),
            dev("pinky_pip_angle", 10.0, "degree", "pinky", z=2.5),
        ]
        self.assertEqual(self.fb(devs)["hint"], "Hãy duỗi thẳng ngón trỏ.")

    def test_strong_second_action_added(self):
        devs = [
            dev("index_pip_angle", -60.0, "degree", "index", z=-10.0),
            dev("pinky_pip_angle", 40.0, "degree", "pinky", z=8.0),
        ]
        self.assertEqual(
            self.fb(devs)["hint"], "Hãy duỗi thẳng ngón trỏ. Gập ngón út lại."
        )

    def test_highlight_for_other_components_and_fallbacks(self):
        o = generate_feedback("O", 1, {"score": 40.0, "deviations": [dev("palm_roll_sin", 0.4, "unitless")]})
        self.assertEqual(o["highlight_landmarks"], [0, 1, 5, 9, 13, 17])
        l = generate_feedback("L", 1, {"score": 40.0, "deviations": [dev("wrist_y", 0.2, "normalized_coordinate")]})
        self.assertEqual(l["highlight_landmarks"], [0])
        tip = generate_feedback("H", 1, None, target="A")
        self.assertEqual(tip["hint_source"], "sign_library")
        self.assertEqual(tip["highlight_landmarks"], [])


class Orientation3DRuleTests(unittest.TestCase):
    """Luật chọn thành phần chính khi có góc 3D, và gợi ý hướng/chuyển động/chữ giống."""

    def det(self, accepted, excess, h_strength=9.0, o_devs=True):
        d = _det(handshape=(20, h_strength), orientation=(60, 3.0 if o_devs else None))
        d["components"]["handshape"]["strength"] = h_strength
        d["components"]["orientation"]["angle_3d"] = {"accepted": accepted, "excess": excess}
        return d

    def test_within_angle_threshold_is_correct_even_if_2d_deviates(self):
        res, sup = primary_component_results(self.det(True, 0.8))
        self.assertEqual(res, {"H": False, "O": True})
        self.assertEqual(sup, [])

    def test_far_beyond_threshold_reported_first(self):
        res, sup = primary_component_results(self.det(False, 3.0, h_strength=40.0, o_devs=False))
        self.assertEqual(res, {"O": False})
        self.assertEqual(sup, ["H"])

    def test_slightly_beyond_threshold_competes_by_strength(self):
        res, sup = primary_component_results(self.det(False, 1.3))
        self.assertEqual(res, {"H": False})
        self.assertEqual(sup, ["O"])

    def angle(self, key="palm", want="lòng bàn tay úp xuống", have="lòng bàn tay hướng ra trước"):
        other = "fingers" if key == "palm" else "palm"
        return {
            "accepted": False, "excess": 3.0, "main_axis": key,
            "normal_deviation_deg": 70.0, "finger_deviation_deg": 25.0,
            "learner": {key: have, other: "x"}, "reference": {key: want, other: "x"},
        }

    def test_orientation_hint_names_target_and_current(self):
        fb = generate_feedback("O", 1, {"score": 40.0, "deviations": [], "angle_3d": self.angle()})
        self.assertEqual(
            fb["hint"],
            "Hãy xoay cổ tay để lòng bàn tay úp xuống (bạn đang để lòng bàn tay hướng ra trước).",
        )
        self.assertEqual(fb["hint_source"], "deviation")
        same = self.angle(have="lòng bàn tay úp xuống")
        hint = generate_feedback("O", 1, {"score": 40.0, "deviations": [], "angle_3d": same})["hint"]
        self.assertEqual(hint, "Hãy xoay cổ tay thêm một chút để lòng bàn tay úp xuống rõ hơn.")
        self.assertNotIn("°", hint)  # người học là trẻ em: không nêu số độ
        fingers = self.angle("fingers", "các ngón chỉ sang ngang", "các ngón chỉ lên")
        hint = generate_feedback("O", 1, {"score": 40.0, "deviations": [], "angle_3d": fingers})["hint"]
        self.assertTrue(hint.startswith("Hãy xoay bàn tay để các ngón chỉ sang ngang"))

    def test_movement_hints_from_measurements(self):
        def hint(target, motion):
            return generate_feedback("M", 1, {"score": None, "deviations": [], "motion": motion},
                                     target=target, version="V2")
        j = hint("J", {"path_hand_widths": 0.9, "descent": 0.3, "hook": 0.05})
        self.assertEqual(j["hint"], "Ở cuối nét, hãy móc đầu ngón út sang ngang rõ hơn.")
        self.assertEqual(j["highlight_landmarks"], [17, 18, 19, 20])
        self.assertIn("to hơn", hint("J", {"path_hand_widths": 0.3, "descent": 0.1, "hook": 0.0})["hint"])
        self.assertIn("đứng yên", hint("J", {"path_hand_widths": 0.05, "descent": 0.0, "hook": 0.0})["hint"])
        z = hint("Z", {"three_strokes": {"matched": False}})
        self.assertIn("3 nét", z["hint"])
        self.assertEqual(z["highlight_landmarks"], [5, 6, 7, 8])
        self.assertEqual(hint("J", {"path_hand_widths": 0.9, "descent": 0.3, "hook": 0.2})["hint_source"], "generic")

    def test_similar_sign(self):
        self.assertEqual(
            similar_sign("a", "s", 0.91),
            {"label": "S", "confidence": 0.91, "message": "Hình như bạn đang làm chữ S, chưa phải chữ A."},
        )
        self.assertIsNone(similar_sign("A", "A", 0.99))
        self.assertIsNone(similar_sign("A", "S", 0.4))
        self.assertIsNone(similar_sign("A", None, None))


class PairFocusTests(unittest.TestCase):
    """Ý tưởng nhánh Tuyen: với cặp dễ nhầm, chỉ nhắc chỗ hai chữ khác nhau."""

    def test_pair_features_symmetric_and_need_two(self):
        from errors.pair_features import pair_features
        self.assertEqual(pair_features("a", "s"), pair_features("S", "A"))
        self.assertIn("thumb_pinky_distance", pair_features("A", "S"))
        self.assertEqual(pair_features("E", "S"), frozenset())  # chỉ 1 đặc trưng
        self.assertEqual(pair_features("M", "N"), frozenset())  # không có đặc trưng hình dạng
        self.assertEqual(pair_features("A", None), frozenset())

    def test_focus_keeps_only_pair_features(self):
        devs = [
            dev("index_pip_angle", -60.0, "degree", "index", z=-20.0),
            dev("thumb_pinky_distance", 0.5, "palm_ratio", "thumb_pinky", z=5.6),
        ]
        info = {"score": 20.0, "deviations": devs}
        self.assertEqual(generate_feedback("H", 1, info, target="S")["hint"], "Hãy duỗi thẳng ngón trỏ.")
        focused = generate_feedback("H", 1, {**info, "focus_features": ["thumb_pinky_distance"]}, target="S")
        self.assertEqual(focused["hint"], "Hãy đưa đầu ngón cái và đầu ngón út lại gần nhau hơn.")
        self.assertEqual(focused["highlight_landmarks"], [1, 2, 3, 4, 17, 18, 19, 20])

    def test_focus_without_matching_deviation_falls_back(self):
        devs = [dev("index_pip_angle", -60.0, "degree", "index", z=-20.0)]
        info = {"score": 20.0, "deviations": devs, "focus_features": ["thumb_pinky_distance"]}
        self.assertEqual(generate_feedback("H", 1, info, target="S")["hint"], "Hãy duỗi ngón trỏ thẳng hơn.")


if __name__ == "__main__":
    unittest.main()
