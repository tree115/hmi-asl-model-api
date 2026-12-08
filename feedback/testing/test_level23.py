"""Test nội dung Cấp 2 (khung xương mẫu) và Cấp 3 (các bước) của feedback.

Chạy: python -m unittest feedback.testing.test_level23 -v
"""
import unittest

import numpy as np

from feedback.feedback_generation import (
    SIGN_HANDSHAPE_TIPS,
    attach_level2_3,
    generate_feedback,
)

# Khung xương giả: cổ tay ở gốc, gốc ngón trỏ cách 1 đơn vị.
SKELETON = np.zeros((21, 3))
SKELETON[9] = (0.0, 1.0, 0.0)


def _info(dev_feature="index_pip_angle", delta=-20.0, z=6.0):
    return {
        "score": 40.0,
        "deviations": [{"feature": dev_feature, "finger": "index", "delta": delta,
                        "unit": "degree", "z_score": z}],
    }


class AttachLevel23Tests(unittest.TestCase):
    def test_level2_gets_reference_skeleton_and_level1_unchanged(self):
        l1 = generate_feedback("H", 1, _info(), target="B")
        l2 = generate_feedback("H", 2, _info(), target="B")
        attach_level2_3([l1, l2], "B", {"B": SKELETON})
        self.assertIsNone(l1["visual"])
        self.assertIsNone(l1["steps"])
        self.assertEqual(l2["visual"]["type"], "reference_skeleton")
        self.assertEqual(l2["visual"]["unit"], "palm_length")
        lm = l2["visual"]["landmarks"]
        self.assertEqual(len(lm), 21)
        self.assertTrue(all(len(p) == 3 for p in lm))

    def test_level3_gets_reference_skeleton_and_steps(self):
        fb = generate_feedback("H", 3, _info(), target="B")
        attach_level2_3([fb], "B", {"B": SKELETON})
        self.assertEqual(fb["visual"]["type"], "reference_skeleton")
        self.assertEqual(len(fb["visual"]["landmarks"]), 21)
        self.assertTrue(fb["steps"])

    def test_level2_without_skeleton_keeps_visual_null(self):
        fb = generate_feedback("H", 2, _info(), target="J", version="V2")
        attach_level2_3([fb], "J", {"B": SKELETON})
        self.assertIsNone(fb["visual"])
        attach_level2_3([fb], "J", None)
        self.assertIsNone(fb["visual"])

    def test_level3_m_and_n_use_fixed_followable_steps(self):
        # M/N: các bước cố định làm theo được, không ghép câu hình học từ số đo.
        for target, n_fingers in (("M", "ngón áp út"), ("N", "ngón giữa")):
            fb = generate_feedback("H", 3, _info(), target=target)
            attach_level2_3([fb], target, {})
            self.assertEqual(len(fb["steps"]), 4, target)
            self.assertEqual(fb["steps"][0], "Nắm tay lại.")
            self.assertIn("dưới", fb["steps"][1])
            self.assertIn(n_fingers, fb["steps"][2])
            self.assertIn("giữ yên", fb["steps"][3])
            self.assertEqual(len(set(fb["steps"])), 4)  # không bước nào lặp

    def test_level3_steps_start_from_tip_then_corrections(self):
        fb = generate_feedback("H", 3, _info(), target="B")
        attach_level2_3([fb], "B", {})
        self.assertEqual(
            fb["steps"],
            [SIGN_HANDSHAPE_TIPS["B"], "Hãy duỗi ngón trỏ thẳng hơn."],
        )

    def test_level3_movement_steps_include_tip_and_hint(self):
        info = {"score": None, "deviations": [], "motion": {"path_hand_widths": 0.05}}
        fb = generate_feedback("M", 3, info, target="J", version="V2")
        attach_level2_3([fb], "J", {})
        self.assertEqual(fb["steps"][0], SIGN_HANDSHAPE_TIPS["J"])
        self.assertIn("đứng yên", fb["steps"][1])
        self.assertTrue(all(s.endswith(".") for s in fb["steps"]))

    def test_steps_never_empty_even_without_tip_or_hint(self):
        fb = generate_feedback("O", 3, None, target="A")
        attach_level2_3([fb], "A", {})
        self.assertTrue(fb["steps"])
        self.assertIsInstance(fb["steps"], list)
        self.assertTrue(all(isinstance(s, str) for s in fb["steps"]))

    def test_level3_orientation_steps_use_hint_clauses(self):
        info = {"score": 40.0, "deviations": [], "angle_3d": {
            "accepted": False, "main_axis": "palm", "normal_deviation_deg": 45.0,
            "learner": {"palm": "hướng ra trước"}, "reference": {"palm": "úp xuống"},
        }}
        fb = generate_feedback("O", 3, info, target="B")
        attach_level2_3([fb], "B", {})
        self.assertEqual(fb["steps"], [fb["hint"]])


if __name__ == "__main__":
    unittest.main()
