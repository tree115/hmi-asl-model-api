"""Test câu riêng cho các cặp chữ chỉ có 1 đặc trưng phân biệt (R→U, T→S, S→T, E→S).

Chạy: python -m unittest feedback.testing.test_pair_hints -v
"""
import unittest

from feedback.feedback_generation import (
    FINGER_LANDMARKS,
    PAIR_HINTS,
    build_hint_details,
    generate_feedback,
)


def _info(similar_label, feature="index_pip_angle", delta=-20.0, z=5.0):
    return {
        "score": 40.0,
        "similar_label": similar_label,
        "deviations": [{"feature": feature, "finger": "index", "delta": delta,
                        "unit": "degree", "z_score": z}],
    }


class PairHintsTests(unittest.TestCase):
    def test_all_documented_pairs_present(self):
        self.assertTrue(
            {("R", "U"), ("T", "S"), ("S", "T"), ("E", "S")} <= set(PAIR_HINTS)
        )

    def test_m_and_n_confusable_pairs_say_where_the_thumb_goes(self):
        # M/N chỉ khác các chữ nắm tay khác ở chỗ đặt ngón cái: nói thẳng chỗ đó.
        for other in "ENSAT":
            hint, source, fingers = build_hint_details("H", _info(other), "M")
            self.assertEqual(source, "pair_library", other)
            self.assertIn("ngón cái", hint)
            self.assertIn("3 ngón", hint)
            self.assertEqual(fingers, {"thumb", "index", "middle", "ring"})
        for other in "MESAT":
            hint, source, fingers = build_hint_details("H", _info(other), "N")
            self.assertEqual(source, "pair_library", other)
            self.assertIn("2 ngón", hint)
            self.assertEqual(fingers, {"thumb", "index", "middle"})

    def test_pair_hint_used_over_aggregation(self):
        # Người học làm R, mục tiêu U -> key (predicted, target) = ("R", "U").
        hint, source, fingers = build_hint_details("H", _info("R"), "U")
        self.assertEqual(hint, PAIR_HINTS[("R", "U")]["hint"])
        self.assertEqual(source, "pair_library")
        self.assertEqual(fingers, set(PAIR_HINTS[("R", "U")]["fingers"]))

    def test_pair_hint_stable_across_deviations(self):
        # Cặp 1 đặc trưng: câu phải không đổi khi bộ lệch khác nhau giữa các tay.
        a, _, _ = build_hint_details("H", _info("T", feature="index_pip_angle", delta=-30), "S")
        b, _, _ = build_hint_details("H", _info("T", feature="thumb_index_dist", delta=0.2), "S")
        self.assertEqual(a, b)

    def test_no_pair_hint_without_similar_label_or_same_letter(self):
        self.assertNotEqual(build_hint_details("H", _info(None), "R")[1], "pair_library")
        self.assertNotEqual(build_hint_details("H", {"score": 40, "deviations": []}, "R")[1], "pair_library")
        # Classifier thấy chính chữ mục tiêu thì không có "giống chữ X".
        self.assertNotEqual(build_hint_details("H", _info("R"), "R")[1], "pair_library")

    def test_non_table_pair_keeps_old_behavior(self):
        hint, source, _ = build_hint_details("H", _info("W"), "A")
        self.assertNotEqual(source, "pair_library")

    def test_generated_feedback_highlights_pair_fingers(self):
        fb = generate_feedback("H", 1, _info("R"), "U")
        self.assertEqual(fb["hint_source"], "pair_library")
        self.assertEqual(
            fb["highlight_landmarks"],
            sorted(i for f in PAIR_HINTS[("R", "U")]["fingers"] for i in FINGER_LANDMARKS[f]),
        )
        # Gợi ý chung không biết ngón nào -> không tô.
        fb = generate_feedback("H", 1, {"score": 40, "deviations": []}, "R")
        self.assertEqual(fb["highlight_landmarks"], [])


if __name__ == "__main__":
    unittest.main()
