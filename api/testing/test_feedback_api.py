"""Kiểm thử API /errors/detect và /feedback bằng mẫu chuẩn tổng hợp có kiểm soát.

Chạy: python -m unittest api.testing.test_feedback_api -v

Mẫu chuẩn được dựng từ chính fixture chữ A (classifier nhận ra là A), nên:
- target A -> classifier đúng -> "correct"
- target B -> classifier ra A (sai) + mẫu chuẩn B giống A nhưng góc PIP ngón trỏ
  lớn hơn 54° -> lỗi H từ so sánh đặc trưng, gợi ý duỗi ngón trỏ
- target C -> classifier sai, không có mẫu chuẩn C -> lỗi H chỉ từ classifier
- target K -> hình dạng như B nhưng mẫu hướng 3D xoay 90° -> báo hướng trước
Mẫu hướng 3D cũng dựng từ fixture (A, B: trùng hướng; D: xoay 30°, ngưỡng 20°).
Test kiểm tra luồng API, không phụ thuộc chất lượng mẫu chuẩn thật.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.main import app
from errors import orientation3d as o3
from errors.templates import save_templates
from features import feature_extraction as fe
from integration.backend_proxy import create_ai_router

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads(
    (ROOT / "features/testing/fixtures/A_example.json").read_text(encoding="utf-8")
)
INDEX_PIP = 2  # vị trí index_pip_angle trong vector 46 đặc trưng
ORIENT = 40  # đặc trưng hướng đầu tiên (40..43)


def fixture_features():
    normalized = fe.preprocess_hand(
        FIXTURE["landmarks"], FIXTURE["image_width"], FIXTURE["image_height"]
    )
    return fe.extract_static_phonological_features(normalized)


def fixture_axes():
    return o3.palm_axes(FIXTURE["landmarks"], FIXTURE["image_width"], FIXTURE["image_height"])


def rotate(v, axis, degrees):
    """Quay vectơ v quanh trục axis (Rodrigues)."""
    axis = np.asarray(axis) / np.linalg.norm(axis)
    t = np.radians(degrees)
    return v * np.cos(t) + np.cross(axis, v) * np.sin(t) + axis * np.dot(axis, v) * (1 - np.cos(t))


def attempt_body(target, frames=15, landmarks="fixture", **extra):
    lms = FIXTURE["landmarks"] if landmarks == "fixture" else landmarks
    return {
        "client_attempt_id": "test-1",
        "target_label": target,
        "image_width": FIXTURE["image_width"],
        "image_height": FIXTURE["image_height"],
        "frames": [
            {"handedness": "Right", "timestamp_ms": i * 80, "landmarks": lms}
            for i in range(frames)
        ],
        **extra,
    }


class FeedbackApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        x = fixture_features()
        std = np.full_like(x, 0.05)
        b_mean = x.copy()
        b_mean[INDEX_PIP] += 0.3  # 0.3 * 180 = 54°
        # D: hình dạng lệch nặng (z=6) + hướng lệch nhẹ (z=3) -> chỉ tính sai hình dạng.
        d_mean = b_mean.copy()
        d_mean[ORIENT] += 0.15
        path = Path(cls.tmp.name) / "templates.npz"
        save_templates(
            path, {"A": (x, std), "B": (b_mean, std), "D": (d_mean, std), "K": (b_mean, std)}
        )
        cls.old_env = os.environ.get("AI_ERROR_TEMPLATE_DATA")
        os.environ["AI_ERROR_TEMPLATE_DATA"] = str(path)

        normal, up = fixture_axes()
        same = {"normal": normal, "up": up, "thr_normal": 20.0, "thr_up": 20.0}
        o3_path = Path(cls.tmp.name) / "orientation3d.npz"
        o3.save_templates(o3_path, {
            "A": same, "B": same,
            "D": {**same, "normal": rotate(normal, up, 30)},  # lệch 30° / ngưỡng 20° = 1.5
            "K": {**same, "normal": rotate(normal, up, 90), "up": up},  # lệch 90° = 4.5
        })
        cls.old_o3_env = os.environ.get("AI_ORIENTATION3D_DATA")
        os.environ["AI_ORIENTATION3D_DATA"] = str(o3_path)

        # Khung xương mẫu tổng hợp cho các chữ dùng trong test (nội dung Cấp 2).
        hand = np.zeros((21, 3))
        hand[9] = (0.0, 1.0, 0.0)
        letters = ["A", "B", "D", "K"]
        skeleton_path = Path(cls.tmp.name) / "skeletons.npz"
        np.savez_compressed(
            skeleton_path, labels=np.array(letters),
            landmarks=np.stack([hand] * len(letters)),
        )
        cls.old_skeleton_env = os.environ.get("AI_SKELETON_DATA")
        os.environ["AI_SKELETON_DATA"] = str(skeleton_path)
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)
        if cls.old_env is None:
            os.environ.pop("AI_ERROR_TEMPLATE_DATA", None)
        else:
            os.environ["AI_ERROR_TEMPLATE_DATA"] = cls.old_env
        if cls.old_o3_env is None:
            os.environ.pop("AI_ORIENTATION3D_DATA", None)
        else:
            os.environ["AI_ORIENTATION3D_DATA"] = cls.old_o3_env
        if cls.old_skeleton_env is None:
            os.environ.pop("AI_SKELETON_DATA", None)
        else:
            os.environ["AI_SKELETON_DATA"] = cls.old_skeleton_env
        cls.tmp.cleanup()

    def post(self, target="B", **extra):
        r = self.client.post("/api/v1/ai/feedback", json=attempt_body(target, **extra))
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    # ---- capabilities / routes ----
    def test_capabilities_advertise_feedback(self):
        caps = self.client.get("/api/v1/ai/capabilities").json()
        self.assertEqual(caps["feedback_endpoint"], "/api/v1/ai/feedback")
        self.assertTrue(caps["adaptive_feedback"])
        self.assertTrue(caps["dynamic_word_recognition"])

    def test_word_endpoint_present_after_merge(self):
        self.assertEqual(self.client.post("/api/v1/ai/predict/word", json={}).status_code, 422)

    def test_backend_proxy_exposes_all_ai_routes(self):
        backend = FastAPI()
        backend.include_router(create_ai_router())
        paths = backend.openapi()["paths"]
        for path in (
            "/api/v1/ai/feedback",
            "/api/v1/ai/errors/detect",
            "/api/v1/ai/predict/attempt",
            "/api/v1/ai/predict/word",
            "/api/v1/ai/words/capabilities",
        ):
            self.assertIn(path, paths)

    # ---- /errors/detect (một khung hình) ----
    def test_detect_reports_status_and_uppercases_target(self):
        r = self.client.post("/api/v1/ai/errors/detect", json=dict(FIXTURE, target_label="a"))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["target_label"], "A")
        self.assertEqual(r.json()["status"], "evaluated")

    # ---- /feedback ----
    def test_correct_attempt(self):
        body = self.post("a")
        self.assertEqual(body["status"], "correct")
        self.assertTrue(body["is_correct"])
        self.assertEqual(body["recognition"]["predicted_label"], "A")
        self.assertEqual(body["feedbacks"], [])
        self.assertEqual(body["errors"], [])
        self.assertIsNone(body["feedback_level"])
        self.assertEqual(body["history"]["H"]["last_result"], "correct")

    def test_wrong_attempt_with_feature_diagnosis(self):
        body = self.post("b")
        self.assertEqual(body["status"], "has_errors")
        self.assertFalse(body["is_correct"])
        self.assertEqual(body["diagnosis_source"], "feature_templates")
        fb = body["feedbacks"][0]
        self.assertEqual((fb["component"], fb["error_type"], fb["level"]), ("H", "handshape", 1))
        self.assertEqual(fb["hint"], "Hình như bạn đang làm chữ A, chưa phải chữ B. Hãy duỗi ngón trỏ thẳng hơn.")
        self.assertEqual(body["feedback_level"], 1)
        err = body["errors"][0]
        self.assertEqual(err["type"], "handshape")
        self.assertIn(err["severity"], ("low", "medium", "high"))

    def test_only_most_deviant_component_counts_as_wrong(self):
        body = self.post("D")
        self.assertEqual(body["diagnosis_source"], "feature_templates")
        self.assertEqual(body["results"]["H"], "wrong")
        self.assertNotIn("O", body["results"])
        self.assertEqual(body["suppressed_components"], ["O"])
        self.assertEqual([fb["component"] for fb in body["feedbacks"]], ["H"])
        self.assertEqual([e["type"] for e in body["errors"]], ["handshape"])
        self.assertTrue(body["feedbacks"][0]["highlight_landmarks"])
        self.assertLessEqual(set(body["feedbacks"][0]["highlight_landmarks"]), set(range(21)))
        self.assertNotIn("O", body["history"])  # hướng không bị tăng cấp
        angle = body["detection"]["components"]["orientation"]["angle_3d"]
        self.assertFalse(angle["accepted"])
        self.assertAlmostEqual(angle["excess"], 1.5, places=1)
        self.assertEqual(body["feedback_version"], "feedback-l1-v6")

    def test_clear_3d_orientation_error_reported_first(self):
        body = self.post("K")
        self.assertEqual(body["results"]["O"], "wrong")
        self.assertEqual(body["suppressed_components"], ["H"])
        fb = body["feedbacks"][0]
        self.assertEqual(fb["component"], "O")
        self.assertIn("Hãy xoay cổ tay", fb["hint"])
        self.assertEqual(fb["highlight_landmarks"], [0, 1, 5, 9, 13, 17])

    def _post_with_a_orientation(self, degrees):
        """Classifier ra đúng A; mẫu hướng 3D của A xoay `degrees` quanh trục ngón."""
        normal, up = fixture_axes()
        path = Path(self.tmp.name) / f"o3_a_{degrees}.npz"
        o3.save_templates(path, {"A": {
            "normal": rotate(normal, up, degrees), "up": up, "thr_normal": 20.0, "thr_up": 20.0,
        }})
        saved = os.environ["AI_ORIENTATION3D_DATA"]
        os.environ["AI_ORIENTATION3D_DATA"] = str(path)
        try:
            return self.post("A")
        finally:
            os.environ["AI_ORIENTATION3D_DATA"] = saved

    def test_palm_flip_is_wrong_even_when_classifier_matches(self):
        # Mu bàn tay thay lòng bàn tay: classifier vẫn ra đúng chữ nhưng phải báo sai hướng.
        body = self._post_with_a_orientation(170)
        self.assertEqual(body["recognition"]["predicted_label"], "A")
        self.assertFalse(body["is_correct"])
        self.assertEqual(body["results"]["O"], "wrong")
        self.assertEqual(body["results"]["H"], "correct")
        self.assertEqual(body["diagnosis_source"], "feature_templates")
        fb = body["feedbacks"][0]
        self.assertEqual((fb["component"], fb["error_type"]), ("O", "orientation"))
        self.assertIn("Hãy xoay cổ tay", fb["hint"])
        self.assertEqual([e["type"] for e in body["errors"]], ["orientation"])
        self.assertIsNone(body["similar_sign"])

    def test_moderate_orientation_tilt_still_correct_when_classifier_matches(self):
        # Lệch 45° (quá ngưỡng chấm 20° nhưng chưa lật tay): giữ quy tắc tin classifier.
        body = self._post_with_a_orientation(45)
        self.assertFalse(body["detection"]["components"]["orientation"]["angle_3d"]["accepted"])
        self.assertTrue(body["is_correct"])
        self.assertEqual(body["feedbacks"], [])

    def test_3d_orientation_within_threshold_counts_correct(self):
        # Mẫu B trùng hướng với tay: hướng ĐÚNG dù 2D có lệch hay không.
        body = self.post("B")
        self.assertEqual(body["results"].get("O"), "correct")
        self.assertTrue(body["detection"]["components"]["orientation"]["angle_3d"]["accepted"])

    def test_similar_sign_and_descriptors(self):
        body = self.post("B")
        self.assertEqual(body["similar_sign"]["label"], "A")
        self.assertTrue(body["feedbacks"][0]["hint"].startswith("Hình như bạn đang làm chữ A, chưa phải chữ B."))
        learner = body["descriptors"]["learner"]
        self.assertEqual(len(learner["handshape"]["vector"]), 5)
        self.assertIn("palm", learner["orientation"])
        self.assertIsNone(learner["movement"])  # ký hiệu tĩnh
        self.assertIn("finger_mismatch", body["descriptors"]["reference"])
        self.assertIsNone(self.post("A")["similar_sign"])

    def test_jz_right_shape_without_motion_is_movement_error(self):
        frames = json.loads((ROOT / "integration/jz_example_request.json").read_text(encoding="utf-8"))
        still = frames["frames"][0]["landmarks"]
        for frame in frames["frames"]:
            frame["landmarks"] = still
        frames["target_label"] = "J"
        body = self.client.post("/api/v1/ai/feedback", json=frames).json()
        self.assertEqual(body["recognition"]["status"], "uncertain")
        self.assertEqual(body["status"], "has_errors")
        self.assertEqual(body["results"], {"M": "wrong"})
        self.assertIn("đứng yên", body["feedbacks"][0]["hint"])
        self.assertEqual(body["feedbacks"][0]["highlight_landmarks"], [17, 18, 19, 20])
        self.assertEqual(body["descriptors"]["learner"]["movement"]["label"], "đứng yên")

    def test_left_hand_is_mirrored_to_template_hand(self):
        mirrored = [[1.0 - x, y, z] for x, y, z in FIXTURE["landmarks"]]
        body = self.client.post("/api/v1/ai/feedback", json={
            **attempt_body("B", landmarks=mirrored),
            "frames": [{"handedness": "Left", "timestamp_ms": i * 80, "landmarks": mirrored}
                       for i in range(15)],
        }).json()
        if body["status"] != "not_evaluated":
            angle = body["detection"]["components"]["orientation"]["angle_3d"]
            self.assertTrue(angle["accepted"], angle)

    def test_wrong_attempt_without_template_uses_classifier(self):
        body = self.post("C")
        self.assertEqual(body["diagnosis_source"], "classifier_only")
        self.assertEqual(body["results"], {"H": "wrong"})
        self.assertEqual(body["feedbacks"][0]["hint_source"], "sign_library")

    def test_history_round_trip_escalates_only_in_adaptive(self):
        for mode, expected in (("adaptive", [1, 1, 2]), ("fixed", [1, 1, 1])):
            history, levels = {}, []
            for _ in range(3):
                body = self.post("B", mode=mode, history=history)
                levels.append(body["feedback_level"])
                history = body["history"]
            self.assertEqual(levels, expected, mode)

    # ---- nội dung Cấp 2/3 (visual / steps) ----
    def _escalate(self, target="B", rounds=3, mode="adaptive"):
        history, bodies = {}, []
        for _ in range(rounds):
            body = self.post(target, mode=mode, history=history)
            bodies.append(body)
            history = body["history"]
        return bodies

    def test_level2_includes_reference_skeleton(self):
        last = self._escalate()[-1]
        fb = last["feedbacks"][0]
        self.assertEqual(fb["level"], 2)
        self.assertEqual(last["feedback_level"], 2)
        visual = fb["visual"]
        self.assertEqual(visual["type"], "reference_skeleton")
        self.assertEqual(visual["unit"], "palm_length")
        self.assertEqual(len(visual["landmarks"]), 21)
        self.assertTrue(all(len(p) == 3 for p in visual["landmarks"]))

    def test_fixed_mode_never_gets_visual(self):
        for body in self._escalate(mode="fixed"):
            self.assertIsNone(body["feedbacks"][0]["visual"])

    def test_level3_includes_steps(self):
        last = self._escalate(rounds=6)[-1]["feedbacks"][0]
        self.assertEqual(last["level"], 3)
        self.assertTrue(last["steps"])
        self.assertTrue(all(isinstance(s, str) and s.endswith(".") for s in last["steps"]))
        # Cấp 3 cũng mang khung xương mẫu (điểm cuối animation tay mẫu ở FE).
        self.assertEqual(last["visual"]["type"], "reference_skeleton")
        self.assertEqual(len(last["visual"]["landmarks"]), 21)

    def test_jz_visual_stays_null(self):
        frames = json.loads((ROOT / "integration/jz_example_request.json").read_text(encoding="utf-8"))
        still = frames["frames"][0]["landmarks"]
        for frame in frames["frames"]:
            frame["landmarks"] = still
        frames["target_label"] = "J"
        history = {}
        for _ in range(3):
            body = self.client.post(
                "/api/v1/ai/feedback", json={**frames, "history": history}
            ).json()
            history = body["history"]
        self.assertEqual(body["feedbacks"][0]["level"], 2)
        self.assertIsNone(body["feedbacks"][0]["visual"])

    def test_missing_skeleton_data_keeps_visual_null(self):
        saved = os.environ["AI_SKELETON_DATA"]
        os.environ["AI_SKELETON_DATA"] = str(Path(self.tmp.name) / "missing.npz")
        try:
            last = self._escalate()[-1]["feedbacks"][0]
            self.assertEqual(last["level"], 2)
            self.assertIsNone(last["visual"])
        finally:
            os.environ["AI_SKELETON_DATA"] = saved

    # ---- log JSONL (AI_FEEDBACK_LOG) ----
    def test_feedback_log_writes_jsonl_per_request(self):
        log = Path(self.tmp.name) / "log.jsonl"
        saved = os.environ.get("AI_FEEDBACK_LOG")
        os.environ["AI_FEEDBACK_LOG"] = str(log)
        try:
            body = self.post("b")
            self.post("HELLO")  # not_evaluated cũng được ghi
        finally:
            if saved is None:
                os.environ.pop("AI_FEEDBACK_LOG", None)
            else:
                os.environ["AI_FEEDBACK_LOG"] = saved
        lines = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        self.assertEqual(first["target"], "B")
        self.assertEqual(first["mode"], body["mode"])
        self.assertEqual(first["status"], "has_errors")
        self.assertEqual(first["recognition"]["predicted_label"], "A")
        self.assertEqual(len(first["median_landmarks"]), 21)
        self.assertTrue(first["feedbacks"][0]["hint"])
        self.assertIn("history", first)
        self.assertTrue(first["detection_trimmed"]["handshape"]["n_deviations"] >= 1)
        second = json.loads(lines[1])
        self.assertEqual(second["status"], "not_evaluated")
        self.assertEqual(second["reason"], "unsupported_target")

    def test_not_evaluated_cases_keep_history(self):
        history = self.post("B")["history"]
        for target, extra, reason in (
            ("HELLO", {}, "unsupported_target"),
            ("B", {"landmarks": None}, "no_hand"),
        ):
            body = self.post(target, history=history, **extra)
            self.assertEqual(body["status"], "not_evaluated")
            self.assertEqual(body["reason"], reason)
            self.assertIsNone(body["is_correct"])
            self.assertEqual(body["errors"], [])
            self.assertEqual(body["history"], history)

    def test_missing_template_falls_back_to_classifier(self):
        saved = os.environ["AI_ERROR_TEMPLATE_DATA"]
        os.environ["AI_ERROR_TEMPLATE_DATA"] = str(Path(self.tmp.name) / "missing.npz")
        try:
            body = self.post("B")
            self.assertEqual(body["diagnosis_source"], "classifier_only")
            self.assertEqual(body["status"], "has_errors")
            self.assertEqual(self.post("A")["status"], "correct")
        finally:
            os.environ["AI_ERROR_TEMPLATE_DATA"] = saved

    # ---- lịch sử lỗi (tuần 6) ----
    def test_feedback_returns_history_summary(self):
        history = {}
        for _ in range(2):
            body = self.post("B", history=history)
            history = body["history"]
        rows = {r["component"]: r for r in body["history_summary"]}
        self.assertEqual(list(rows), ["H", "L", "O", "M"])
        self.assertEqual(rows["H"]["progress"], "not_improving")
        self.assertEqual(rows["H"]["recent"], ["wrong", "wrong"])
        self.assertEqual(rows["H"]["feedbacks_shown"], 2)
        self.assertEqual(rows["M"]["progress_label"], "Chưa có dữ liệu")

        body = self.post("A", history=history)
        h = {r["component"]: r for r in body["history_summary"]}["H"]
        self.assertEqual(h["progress"], "improving")
        self.assertEqual(h["corrections"], 1)
        self.assertEqual(body["history"]["H"]["fixed_after_level"], {"1": 1})

    def test_history_summary_endpoint(self):
        history = self.post("B")["history"]
        r = self.client.post("/api/v1/ai/feedback/history-summary", json={"history": history})
        self.assertEqual(r.status_code, 200)
        rows = {row["component"]: row for row in r.json()["rows"]}
        self.assertEqual(rows["H"]["progress"], "new_error")
        empty = self.client.post("/api/v1/ai/feedback/history-summary", json={}).json()
        self.assertTrue(all(row["progress"] == "no_data" for row in empty["rows"]))

    def test_old_history_format_accepted(self):
        old = {"H": {"level": 1, "wrong_streak": 1, "correct_streak": 0, "total_wrong": 1,
                     "total_correct": 0, "last_result": "wrong", "needs_review": False}}
        body = self.post("B", history=old)
        self.assertEqual(body["history"]["H"]["total_wrong"], 2)

    def test_invalid_requests_rejected(self):
        for body in (
            attempt_body("B", history={"H": {"level": 5}}),
            attempt_body("B", history={"X": {}}),
            attempt_body("B", mode="other"),
            attempt_body("B", frames=2),
        ):
            self.assertEqual(self.client.post("/api/v1/ai/feedback", json=body).status_code, 422)


if __name__ == "__main__":
    unittest.main()
