"""POST /api/v1/ai/words/errors picks the per-word template and its calibration."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import api.main as m
from errors.error_detection_dynamic import read_scoring_sidecar

ROOT = Path(__file__).resolve().parents[2]
REPLAY = (
    ROOT / "testing/thankyou_test/thankyou_test_output"
    / "gtsignstudy4a.8039-thankyou-2023_01_25_22_15_23.521-0.landmarks.json"
)


def _body(target):
    raw = json.loads(REPLAY.read_text(encoding="utf-8"))
    return {
        "client_attempt_id": "test",
        "target_label": target,
        "fps": raw["fps"],
        "image_width": int(raw["image_width"]),
        "image_height": int(raw["image_height"]),
        "frames": [
            {k: f.get(k) for k in ("left_hand", "right_hand", "pose", "face")}
            for f in raw["frames"]
        ],
    }


class WordErrorApiTests(unittest.TestCase):
    def test_shipped_templates_load_their_calibration(self):
        # Hash-tied sidecars must survive a git checkout (mtime changes).
        for path in sorted((ROOT / "models/word_templates").glob("*.npz")):
            with self.subTest(template=path.name):
                self.assertIsNotNone(read_scoring_sidecar(path))

    def test_spaced_label_uses_its_word_template(self):
        response = TestClient(m.app).post("/api/v1/ai/words/errors", json=_body("thank you"))
        self.assertEqual(response.status_code, 200)
        detection = response.json()["error_detection"]
        self.assertGreater(detection["score"], 80)
        self.assertEqual(detection["errors"], [])

    def test_other_word_is_flagged(self):
        response = TestClient(m.app).post("/api/v1/ai/words/errors", json=_body("hello"))
        detection = response.json()["error_detection"]
        self.assertEqual(detection["feedback_status"], "correction_available")
        self.assertTrue(detection["errors"])

    def test_unknown_word_is_422(self):
        response = TestClient(m.app).post("/api/v1/ai/words/errors", json=_body("elephant"))
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"]["code"], "template_target_not_found")


if __name__ == "__main__":
    unittest.main()
