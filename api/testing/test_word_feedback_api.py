"""End-to-end API tests for POST /api/v1/ai/words/feedback."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

import api.main as m

ROOT = Path(__file__).resolve().parents[2]
THANKYOU_REPLAY = (
    ROOT
    / "testing/thankyou_test/thankyou_test_output"
    / "gtsignstudy4a.8039-thankyou-2023_01_25_22_15_23.521-0.landmarks.json"
)


def _word_payload(target, *, mode="adaptive", history=None, max_feedbacks=1, clear_hands=False):
    raw = json.loads(THANKYOU_REPLAY.read_text(encoding="utf-8"))
    frames = []
    for f in raw["frames"]:
        if clear_hands:
            frames.append({"left_hand": None, "right_hand": None, "pose": f.get("pose"), "face": f.get("face")})
        else:
            frames.append({k: f.get(k) for k in ("left_hand", "right_hand", "pose", "face")})
    return {
        "client_attempt_id": "word-test-1",
        "target_label": target,
        "fps": raw["fps"],
        "image_width": int(raw["image_width"]),
        "image_height": int(raw["image_height"]),
        "frames": frames,
        "mode": mode,
        "history": history or {},
        "max_feedbacks": max_feedbacks,
    }


class WordFeedbackApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(m.app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def test_word_capabilities_advertise_feedback_endpoint(self):
        r = self.client.get("/api/v1/ai/words/capabilities")
        self.assertEqual(r.status_code, 200)
        caps = r.json()
        self.assertEqual(caps["word_feedback_endpoint"], "/api/v1/ai/words/feedback")
        self.assertIn("HELLO", caps["calibrated_templates"])
        self.assertIn("THANKYOU", caps["calibrated_templates"])

    def test_correct_word_attempt_returns_correct_without_nitpicking(self):
        r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("thank you"))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "correct")
        self.assertTrue(body["is_correct"])
        self.assertEqual(body["recognition"]["predicted_label"], "thank you")
        self.assertEqual(body["feedbacks"], [])
        self.assertEqual(body["errors"], [])
        self.assertEqual(body["history"]["H"]["total_correct"], 1)

    def test_wrong_word_attempt_gives_single_kid_friendly_feedback(self):
        r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello"))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "has_errors")
        self.assertFalse(body["is_correct"])
        self.assertEqual(len(body["feedbacks"]), 1)
        fb = body["feedbacks"][0]
        self.assertIn(fb["level"], (1, 2))
        self.assertIn("thank you", fb["hint"])
        self.assertEqual(len(body["errors"]), 1)
        self.assertIn(body["diagnosis_source"], ("dynamic_templates", "safe_fallback"))

    def test_escalation_l1_l2_l3_with_visual_and_word_tips(self):
        history = {}
        bodies = []
        for _ in range(6):
            r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello", mode="adaptive", history=history))
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            bodies.append(body)
            history = body["history"]
        levels = [b["feedback_level"] for b in bodies]
        self.assertIn(levels[0], (1, 2))
        self.assertIn(2, levels)
        self.assertEqual(levels[-1], 3)

        l2_fb = next(b["feedbacks"][0] for b in bodies if b["feedback_level"] == 2)
        self.assertEqual(l2_fb["visual"]["type"], "reference_word_sequence")
        self.assertEqual(len(l2_fb["visual"]["frames"]), 12)
        self.assertIsNone(l2_fb["steps"])

        l3_fb = bodies[-1]["feedbacks"][0]
        self.assertEqual(l3_fb["level"], 3)
        self.assertEqual(l3_fb["visual"]["type"], "reference_word_sequence")
        self.assertTrue(l3_fb["steps"])
        self.assertTrue(any("trán" in s for s in l3_fb["steps"]))

    def test_fixed_mode_stays_level1_without_visual_or_steps(self):
        history = {}
        for _ in range(6):
            r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello", mode="fixed", history=history))
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["feedback_level"], 1)
            self.assertIsNone(body["feedbacks"][0]["visual"])
            self.assertIsNone(body["feedbacks"][0]["steps"])
            history = body["history"]

    def test_not_evaluated_preserves_history(self):
        initial = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello")).json()["history"]
        r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello", history=initial, clear_hands=True))
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "not_evaluated")
        self.assertEqual(body["reason"], "no_hand")
        self.assertIsNone(body["is_correct"])
        self.assertEqual(body["history"], initial)

    def test_word_without_template_falls_back_gracefully(self):
        # Pick any shipped target from GestureSign that has no word_templates/<WORD>.npz
        caps = self.client.get("/api/v1/ai/words/capabilities").json()
        no_tpl = next(
            lbl for lbl in caps["supported_targets"]
            if lbl.upper().replace(" ", "") not in caps["calibrated_templates"]
        )
        r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload(no_tpl))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "has_errors")
        self.assertEqual(body["diagnosis_source"], "classifier_only")
        self.assertEqual(len(body["feedbacks"]), 1)

    def test_word_reference_endpoint_returns_12_frames_for_calibrated_word(self):
        r = self.client.get("/api/v1/ai/words/reference/hello")
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["target_label"], "HELLO")
        self.assertEqual(body["visual"]["type"], "reference_word_sequence")
        self.assertEqual(len(body["visual"]["frames"]), 12)

        r404 = self.client.get("/api/v1/ai/words/reference/nonexistent_word")
        self.assertEqual(r404.status_code, 404)

    def test_uncertain_word_gives_gentle_hint_without_mutating_history(self):
        initial = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello")).json()["history"]
        orig_predict = m.app.state.word_engine.predict
        m.app.state.word_engine.predict = lambda frames, fps: ("uncertain", len(frames), [])
        try:
            r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello", history=initial))
        finally:
            m.app.state.word_engine.predict = orig_predict
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["status"], "not_evaluated")
        self.assertEqual(body["reason"], "uncertain")
        self.assertIsNone(body["is_correct"])
        self.assertEqual(body["history"], initial)
        self.assertEqual(len(body["feedbacks"]), 1)
        self.assertTrue(body["feedbacks"][0]["hint"])

    def test_per_component_adaptive_levels_on_rotation_and_repeat(self):
        orig_diag = m.safe_word_diagnosis
        seq = iter(("O", "M", "L", "H", "M", "M"))
        m.safe_word_diagnosis = lambda det, target: {
            "results": {c: c != comp for c in ("H", "L", "O", "M")},
            "suppressed": [],
            "specific": False,
            "diagnosis_source": "safe_fallback",
            "safe_hint": "Xem lại video mẫu rồi thử lần nữa nhé.",
            "safe_hint_source": "sign_library",
        } if (comp := next(seq)) else {}
        try:
            history = {}
            levels = []
            for _ in range(6):
                r = self.client.post(
                    "/api/v1/ai/words/feedback",
                    json=_word_payload("hello", mode="adaptive", history=history),
                )
                self.assertEqual(r.status_code, 200, r.text)
                body = r.json()
                history = body["history"]
                levels.append(body["feedback_level"])
        finally:
            m.safe_word_diagnosis = orig_diag

        # Rotating across O -> M -> L -> H keeps each new error at L1; repeating M twice escalates M to L2
        self.assertEqual(levels, [1, 1, 1, 1, 1, 2])

    def test_wrong_word_returns_4_component_statuses_without_numbers_in_hint(self):
        r = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello"))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        statuses = body.get("component_statuses")
        self.assertIsInstance(statuses, dict)
        self.assertEqual(set(statuses.keys()), {"H", "L", "O", "M"})
        for val in statuses.values():
            self.assertIn(val, ("ok", "warn", "error"))
        self.assertRegex(body["feedbacks"][0]["hint"], r"^[^\d]+$")

    def test_other_word_is_named_only_when_templates_agree(self):
        # THANKYOU clip practised as HELLO: classifier and both templates agree.
        body = self.client.post("/api/v1/ai/words/feedback", json=_word_payload("hello")).json()
        self.assertTrue(body["similar_sign"]["template_confirmed"])
        self.assertIn("thank you", body["feedbacks"][0]["hint"])

        # If the template check disagrees, do not tell the child it was another word.
        original = m.DynamicWordError.confirm_confusion
        m.DynamicWordError.confirm_confusion = staticmethod(lambda *a, **k: False)
        try:
            body = self.client.post(
                "/api/v1/ai/words/feedback", json=_word_payload("hello")
            ).json()
        finally:
            m.DynamicWordError.confirm_confusion = original
        self.assertIsNone(body["similar_sign"])
        self.assertNotIn("Hình như bạn đang làm từ", body["feedbacks"][0]["hint"])

        # If the templates cannot measure the clip, keep the classifier-only rule.
        m.DynamicWordError.confirm_confusion = staticmethod(lambda *a, **k: None)
        try:
            body = self.client.post(
                "/api/v1/ai/words/feedback", json=_word_payload("hello")
            ).json()
        finally:
            m.DynamicWordError.confirm_confusion = original
        self.assertIsNone(body["similar_sign"]["template_confirmed"])
        self.assertIn("thank you", body["feedbacks"][0]["hint"])

    def test_practice_suggestion_after_repeated_failures(self):
        history = {}
        suggestions = []
        for _ in range(5):
            body = self.client.post(
                "/api/v1/ai/words/feedback", json=_word_payload("hello", history=history)
            ).json()
            history = body["history"]
            suggestions.append(body["practice_suggestion"])
        self.assertIsNone(suggestions[0])
        last = suggestions[-1]
        self.assertIsNotNone(last)
        self.assertEqual(last["suggested_signs"][0], "BYE")
        self.assertNotRegex(last["message"], r"\d|%")

        correct = self.client.post(
            "/api/v1/ai/words/feedback", json=_word_payload("thank you")
        ).json()
        self.assertIsNone(correct.get("practice_suggestion"))


if __name__ == "__main__":
    unittest.main()
