"""Kiểm thử mô tả dễ đọc 4 thành phần. Chạy: python -m unittest features.testing.test_descriptors -v"""

import json
import unittest
from pathlib import Path

import numpy as np

from features import descriptors as ds

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/A_example.json").read_text(encoding="utf-8")
)


class FingerStateTests(unittest.TestCase):
    def test_hysteresis_stops_flicker_near_threshold(self):
        values = [125, 131, 126, 132, 127, 133, 126]  # quanh ngưỡng 128 của ngón trỏ
        raw = [int(v > 128) for v in values]
        self.assertGreater(sum(a != b for a, b in zip(raw, raw[1:])), 3)
        self.assertEqual(ds.hysteresis_states(values, 128), [0] * len(values))
        self.assertEqual(ds.hysteresis_states([100, 150, 125, 160], 128), [0, 1, 1, 1])

    def test_majority_vote_and_flip_counts(self):
        angles = np.full((7, 25), 20.0)
        angles[:, 2] = [125, 131, 126, 132, 127, 133, 126]
        angles[:, 4] = 175.0  # ngón giữa duỗi
        out = ds.finger_states(angles)
        self.assertEqual(out["vector"], [0, 0, 1, 0, 0])
        index = out["per_finger"]["index"]
        self.assertGreater(index["flips_raw"], index["flips_filtered"])

    def test_labels(self):
        self.assertEqual(ds.handshape_label([0, 1, 0, 0, 0]), "chỉ ngón trỏ")
        self.assertEqual(ds.handshape_label([1, 0, 0, 0, 1]), "chỉ ngón út, ngón cái duỗi ra")
        self.assertEqual(ds.handshape_label([0, 1, 0, 1, 0]), "duỗi ngón trỏ, ngón áp út")

    def test_fixture_a_is_a_fist(self):
        out = ds.describe_attempt([FIXTURE["landmarks"]] * 3, FIXTURE["image_width"], FIXTURE["image_height"])
        self.assertEqual(out["handshape"]["vector"][1:], [0, 0, 0, 0])

    def test_reference_states_from_template_mean(self):
        mean = np.full(46, 20 / 180)
        mean[[2, 4]] = 175 / 180
        self.assertEqual(ds.reference_finger_states(mean)["vector"], [0, 1, 1, 0, 0])


class MovementTests(unittest.TestCase):
    def hand_path(self, xs, ys):
        frames = []
        for x, y in zip(xs, ys):
            points = np.zeros((21, 3))
            points[:, 0], points[:, 1] = x, y
            points[9] = [x, y - 0.1, 0]  # lòng bàn tay dài 0.1
            frames.append(points)
        return frames

    def test_swipe_right_of_learner(self):
        xs = np.linspace(0.6, 0.3, 10)  # x giảm = sang phải người học (ảnh chưa lật)
        out = ds.movement(self.hand_path(xs, [0.5] * 10), np.arange(10) * 80)
        self.assertEqual(out["label"], "vuốt sang phải")
        self.assertLess(out["displacement"][0], -2.5)  # ~ -3 lòng bàn tay, bớt chút do làm mịn hai đầu
        self.assertGreater(out["mean_speed"], 0)
        self.assertGreater(out["motion_energy"], 0)

    def test_small_jitter_is_still(self):
        xs = 0.5 + np.array([0, 0.002, -0.002, 0.001, 0, -0.001])
        out = ds.movement(self.hand_path(xs, [0.5] * 6), np.arange(6) * 80)
        self.assertTrue(out["still"])
        self.assertEqual(out["label"], "đứng yên")

    def test_single_frame_jump_removed(self):
        xs = list(np.linspace(0.5, 0.52, 9))
        xs[4] = 0.95  # landmark lỗi một frame
        out = ds.movement(self.hand_path(xs, [0.5] * 9), np.arange(9) * 80)
        self.assertEqual(out["jumps_removed"], 1)
        self.assertLess(out["path_length"], 1.0)

    def test_curvature_of_turn(self):
        xs = [0.5, 0.5, 0.5, 0.5, 0.45, 0.4, 0.35]
        ys = [0.3, 0.35, 0.4, 0.45, 0.45, 0.45, 0.45]  # đi xuống rồi rẽ ngang (như chữ J)
        out = ds.movement(self.hand_path(xs, ys), np.arange(7) * 80)
        self.assertGreater(out["total_turn_deg"], 45)


if __name__ == "__main__":
    unittest.main()
