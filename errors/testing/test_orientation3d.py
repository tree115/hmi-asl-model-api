"""Kiểm thử hướng bàn tay 3D. Chạy: python -m unittest errors.testing.test_orientation3d -v"""

import json
import unittest
from pathlib import Path

import numpy as np

from errors import orientation3d as o3

FIXTURE = json.loads(
    (Path(__file__).parents[2] / "features/testing/fixtures/A_example.json").read_text(encoding="utf-8")
)


def flat_hand(normal_toward_camera=True):
    """Bàn tay phẳng, ngón chỉ lên, chiều của tay trong mẫu (tay phải)."""
    points = np.zeros((21, 3))
    points[0] = [0.5, 0.8, 0.0]
    # Tay phải, lòng bàn tay hướng camera, ảnh chưa lật: gốc ngón trỏ nằm BÊN PHẢI gốc ngón út
    # (đúng với 100% ảnh chữ B của ASL-HG).
    for i, x in zip((5, 9, 13, 17), (0.60, 0.54, 0.48, 0.42)):
        points[i] = [x, 0.55, 0.0]
    for i in range(21):
        if not points[i].any():
            points[i] = points[0]
    if not normal_toward_camera:
        points[:, 0] = 1.0 - points[:, 0]
    return points


class Orientation3DTests(unittest.TestCase):
    def test_flat_hand_palm_faces_camera_fingers_up(self):
        normal, up = o3.palm_axes(flat_hand(), 640, 480)
        self.assertEqual(o3.palm_label(normal), "lòng bàn tay hướng ra trước")
        self.assertEqual(o3.finger_label(up), "các ngón chỉ lên")
        self.assertLess(normal[2], -0.9)

    def test_back_of_hand_is_opposite(self):
        normal, _ = o3.palm_axes(flat_hand(normal_toward_camera=False), 640, 480)
        self.assertEqual(o3.palm_label(normal), "lòng bàn tay hướng vào người")

    def test_other_hand_mirrored_back(self):
        other = flat_hand(normal_toward_camera=False)
        normal, _ = o3.palm_axes(o3.to_template_hand(other, o3.OTHER_HAND), 640, 480)
        self.assertEqual(o3.palm_label(normal), "lòng bàn tay hướng ra trước")
        same, _ = o3.palm_axes(o3.to_template_hand(flat_hand(), o3.TEMPLATE_HAND), 640, 480)
        self.assertLess(o3.angle_deg(normal, same), 1.0)

    def test_compare_uses_degree_threshold(self):
        normal, up = o3.palm_axes(flat_hand(), 640, 480)
        template = {"normal": normal, "up": up, "thr_normal": 20.0, "thr_up": 20.0}
        self.assertTrue(o3.compare((normal, up), template)["accepted"])
        tilted = np.array([np.sin(np.radians(30)), 0.0, -np.cos(np.radians(30))])
        out = o3.compare((tilted, up), {**template, "normal": np.array([0.0, 0.0, -1.0])})
        self.assertFalse(out["accepted"])
        self.assertAlmostEqual(out["normal_deviation_deg"], 30.0, places=0)
        self.assertAlmostEqual(out["excess"], 1.5, places=1)
        self.assertEqual(out["main_axis"], "palm")

    def test_build_templates_signer_weighted_with_floor(self):
        hand = flat_hand()
        lm = np.stack([hand, hand, hand])
        tpl = o3.build_templates(lm, [(640, 480)] * 3, ["B", "B", "B"], ["p1", "p1", "p2"])
        self.assertEqual(tpl["B"]["thr_normal"], o3.ACCEPT_DEG_MIN)
        self.assertEqual(o3.palm_label(tpl["B"]["normal"]), "lòng bàn tay hướng ra trước")

    def test_attempt_axes_skips_missing_frames(self):
        frames = [(None, None), (FIXTURE["landmarks"], "Left")]
        axes = o3.attempt_axes(frames, FIXTURE["image_width"], FIXTURE["image_height"])
        self.assertIsNotNone(axes)
        self.assertIsNone(o3.attempt_axes([(None, None)], 640, 480))

    def test_euler_angles(self):
        angles = o3.euler_deg(np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0]))
        self.assertEqual(angles, {"roll": 0.0, "pitch": 0.0, "yaw": 0.0})


if __name__ == "__main__":
    unittest.main()
