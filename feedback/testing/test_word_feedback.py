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
        self.assertEqual(fb["hint"], "Đưa tay lên cao hơn một chút nhé.")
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
        steps = word_steps("thank you", "Đưa tay lên cao hơn một chút nhé.")
        self.assertEqual(steps[-1], "Đưa tay lên cao hơn một chút nhé.")
        self.assertGreater(len(steps), 1)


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


if __name__ == "__main__":
    unittest.main()
