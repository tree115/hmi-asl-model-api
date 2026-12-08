"""Kiểm thử feedback cho từ (ký hiệu động).

Chạy: python -m unittest feedback.testing.test_word_feedback -v
"""

import unittest

from feedback.feedback_generation import generate_feedback
from feedback.feedback_manager import evaluate_attempt
from feedback.word_feedback import (
    primary_word_component,
    word_component_results,
    word_error_infos,
    word_key,
    word_steps,
)


def _det(feedback_status="no_actionable_error", errors=(), **groups):
    """detection từ giả: group -> (score, status, |z| của đặc trưng đã xác nhận hoặc None)."""
    components = {}
    for group, (score, status, z) in groups.items():
        deviations = [{"feature": f"{group}_review", "z_score": 9.0, "status": "needs_review"}]
        if z is not None:
            deviations.insert(0, {"feature": f"{group}_x", "z_score": z, "status": "possible_error"})
        components[group] = {"score": score, "status": status, "deviations": deviations}
    return {
        "status": "ok",
        "score": 80.0,
        "feedback_status": feedback_status,
        "components": components,
        "errors": list(errors),
    }


CORRECT = _det(
    handshape=(90, "different_but_acceptable", None),
    location=(85, "needs_review", None),
    orientation=(95, "ok", None),
    movement=(80, "different_but_acceptable", None),
    trajectory=(70, "needs_review", None),
    duration=(100, "ok", None),
)

WRONG_LOCATION = _det(
    feedback_status="correction_available",
    errors=[{
        "measurement_type": "shoulder_relative_position", "dimension": "vertical",
        "direction": "lower", "status": "possible_error", "evidence_features": ["dominant_wrist_y"],
    }],
    handshape=(88, "different_but_acceptable", None),
    location=(40, "possible_error", 7.5),
    orientation=(90, "ok", None),
    movement=(75, "possible_error", 3.0),
    trajectory=(60, "needs_review", None),
)


class WordComponentResultsTests(unittest.TestCase):
    def test_review_deviations_are_not_errors(self):
        # Lượt đúng: mọi nhóm có "deviations" cần xem lại nhưng không nhóm nào sai.
        self.assertEqual(word_component_results(CORRECT), {"H": True, "L": True, "O": True, "M": True})

    def test_confirmed_groups_are_wrong_and_trajectory_counts_as_movement(self):
        res = word_component_results(WRONG_LOCATION)
        self.assertEqual(res, {"H": True, "L": False, "O": True, "M": False})

    def test_insufficient_data_is_not_evaluated(self):
        det = _det(feedback_status="insufficient_data", handshape=(None, "insufficient_data", None))
        det["score"] = None
        self.assertEqual(word_component_results(det), {})
        out = evaluate_attempt({}, "HELLO", det, version="V2", component_results=word_component_results(det))
        self.assertEqual(out["status"], "not_evaluated")


class PrimaryWordComponentTests(unittest.TestCase):
    def test_strongest_confirmed_component_wins(self):
        res, suppressed = primary_word_component(WRONG_LOCATION)
        self.assertEqual(res, {"H": True, "L": False, "O": True})
        self.assertEqual(suppressed, ["M"])

    def test_without_confirmed_errors_lowest_score_wins(self):
        res, suppressed = primary_word_component(CORRECT)
        self.assertEqual(res, {"H": True, "L": True, "O": True, "M": False})
        self.assertEqual(suppressed, [])


class WordHintTests(unittest.TestCase):
    def test_confirmed_error_gives_specific_kid_friendly_hint(self):
        infos = word_error_infos(WRONG_LOCATION, "HELLO")
        fb = generate_feedback("L", 1, infos["L"], target="HELLO", version="V2")
        self.assertIn("thấp hơn", fb["hint"])
        self.assertIn("cạnh trán", fb["hint"])
        self.assertEqual(fb["hint_source"], "deviation")
        # Không lộ số đo / thuật ngữ cho trẻ.
        self.assertNotRegex(fb["hint"], r"\d|trục|bước")

    def test_no_specific_error_uses_generic_hint(self):
        infos = word_error_infos(CORRECT, "THANK YOU")
        fb = generate_feedback("M", 1, infos["M"], target="THANK YOU", version="V2")
        self.assertEqual(fb["message"], "Gần được rồi! Tay bạn di chuyển chưa đúng.")
        self.assertIn("tay mẫu", fb["hint"])

    def test_word_key_and_steps(self):
        self.assertEqual(word_key("thank you"), "THANKYOU")
        hint = "Đưa tay lên cao hơn một chút nhé."
        steps = word_steps("thank you", hint)
        self.assertEqual(len(steps), 3)
        self.assertNotIn(hint, steps)
        self.assertEqual(word_steps("UNKNOWN_WORD", hint), [hint])
        from feedback.word_feedback import word_fallback_hint
        finish_hint = word_fallback_hint("M", "FINISH")
        self.assertEqual(finish_hint.count("dứt khoát"), 1)


class SafeWordDiagnosisTests(unittest.TestCase):
    def test_strong_confirmed_error_is_specific(self):
        from feedback.word_feedback import safe_word_diagnosis

        det = _det(
            feedback_status="correction_available",
            errors=[{
                "measurement_type": "handshape", "dimension": "handshape",
                "direction": "increased", "severity": "major", "status": "possible_error",
                "evidence_features": ["dominant_index_curvature"],
            }],
            handshape=(30, "possible_error", 4.0),
            location=(90, "ok", None),
            orientation=(95, "ok", None),
            movement=(90, "ok", None),
        )
        diag = safe_word_diagnosis(det, "HELLO")
        self.assertTrue(diag["specific"])
        self.assertEqual(diag["diagnosis_source"], "dynamic_templates")
        self.assertEqual(diag["results"]["H"], False)

    def test_no_confirmed_error_uses_safe_fallback(self):
        from feedback.word_feedback import SAFE_FALLBACK_HINT, safe_word_diagnosis

        diag = safe_word_diagnosis(CORRECT, "HELLO")
        self.assertFalse(diag["specific"])
        self.assertEqual(diag["diagnosis_source"], "safe_fallback")
        self.assertEqual(diag["safe_hint"], SAFE_FALLBACK_HINT)
        self.assertFalse(all(diag["results"].values()))

    def test_attach_level2_3_uses_word_tips_and_word_skeletons(self):
        from feedback.feedback_generation import attach_level2_3

        fbs = [
            generate_feedback("H", 2, word_error_infos(CORRECT, "HELLO")["H"], target="HELLO", version="V2"),
            generate_feedback("H", 3, word_error_infos(CORRECT, "HELLO")["H"], target="HELLO", version="V2"),
        ]
        word_seq = {"type": "reference_word_sequence", "unit": "shoulder_width", "frames": [{"dominant_hand": [[0, 0]] * 21}]}
        attach_level2_3(fbs, "HELLO", word_skeletons={"HELLO": word_seq})
        self.assertEqual(fbs[0]["visual"], word_seq)
        self.assertIsNone(fbs[0]["steps"])
        self.assertEqual(fbs[1]["visual"], word_seq)
        self.assertTrue(any("trán" in s for s in fbs[1]["steps"]))

    def test_per_component_adaptive_escalation_and_major_jump(self):
        from feedback.word_feedback import (
            WORD_WRONG_THRESHOLD,
            safe_word_diagnosis,
            word_initial_levels,
        )

        # 1. Minor/moderate error repeating on M escalates with threshold=2: [1, 2, 2, 3]
        history = {}
        levels_m = []
        for _ in range(4):
            out = evaluate_attempt(
                history, "HELLO", CORRECT, mode="adaptive", version="V2",
                max_feedbacks=1, component_results={"M": False},
                error_infos=word_error_infos(CORRECT, "HELLO"),
                wrong_threshold=WORD_WRONG_THRESHOLD,
            )
            history = out["history"]
            levels_m.append(out["feedbacks"][0]["level"])
        self.assertEqual(levels_m, [1, 2, 2, 3])

        # 2. Switching to a new minor error on L while M is fixed drops back to L's Level 1
        out_l = evaluate_attempt(
            history, "HELLO", CORRECT, mode="adaptive", version="V2",
            max_feedbacks=1, component_results={"M": True, "L": False},
            error_infos=word_error_infos(CORRECT, "HELLO"),
            wrong_threshold=WORD_WRONG_THRESHOLD,
        )
        self.assertEqual(out_l["feedbacks"][0]["component"], "L")
        self.assertEqual(out_l["feedbacks"][0]["level"], 1)

        # 3. Major error on H jumps immediately to Level 2 on attempt 1, then Level 3 on attempt 2
        det_major = _det(
            feedback_status="correction_available",
            errors=[{
                "measurement_type": "handshape", "dimension": "handshape",
                "direction": "increased", "severity": "major", "status": "possible_error",
                "evidence_features": ["dominant_index_curvature"],
            }],
            handshape=(30, "possible_error", 4.0),
            location=(90, "ok", None),
            orientation=(95, "ok", None),
            movement=(90, "ok", None),
        )
        diag_major = safe_word_diagnosis(det_major, "HELLO")
        init = word_initial_levels(det_major, diag_major)
        self.assertEqual(init, {"H": 2})

        h_major = {}
        major_levels = []
        for _ in range(2):
            out_h = evaluate_attempt(
                h_major, "HELLO", det_major, mode="adaptive", version="V2",
                initial_levels=init, max_feedbacks=1,
                component_results=diag_major["results"],
                error_infos=word_error_infos(det_major, "HELLO"),
                wrong_threshold=WORD_WRONG_THRESHOLD,
            )
            h_major = out_h["history"]
            major_levels.append(out_h["feedbacks"][0]["level"])
        self.assertEqual(major_levels, [2, 3])

    def test_component_statuses_and_pair_fallback_hints(self):
        from feedback.word_feedback import word_component_statuses, word_fallback_hint

        statuses = word_component_statuses(WRONG_LOCATION, primary_component="L")
        self.assertEqual(statuses["L"], "error")
        self.assertEqual(statuses["M"], "warn")
        self.assertEqual(statuses["O"], "ok")

        pair_hint = word_fallback_hint("L", "THANK YOU", predicted_label="hello")
        self.assertIn("cằm", pair_hint)
        self.assertNotRegex(pair_hint, r"\d|trục|bước")

    def test_all_ten_frontend_words_have_tips_anchors_and_templates(self):
        from pathlib import Path
        from feedback.word_feedback import WORD_ANCHORS, WORD_TIPS

        tpl_dir = Path(__file__).resolve().parents[2] / "models" / "word_templates"
        for key in (
            "HELLO", "THANKYOU", "FINISH", "BOOK", "BYE", "HAPPY", "TALK", "PLEASE", "YES", "NO",
            "SAD", "AIRPLANE", "WATER", "HUNGRY",
        ):
            self.assertEqual(len(WORD_TIPS[key]), 3, f"{key} should have 3 WORD_TIPS")
            self.assertEqual(set(WORD_ANCHORS[key].keys()), {"H", "L", "O", "M"}, f"{key} missing anchors")
            self.assertTrue((tpl_dir / f"{key}.npz").is_file(), f"Missing {key}.npz")
            self.assertTrue((tpl_dir / f"{key}.scoring.json").is_file(), f"Missing {key}.scoring.json")


if __name__ == "__main__":
    unittest.main()
