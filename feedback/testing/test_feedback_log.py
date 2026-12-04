"""Test ghi log JSONL tùy chọn (AI_FEEDBACK_LOG) cho /feedback.

Chạy: python -m unittest feedback.testing.test_feedback_log -v
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

from feedback.feedback_log import log_feedback, log_path


class FeedbackLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "log.jsonl"
        self._saved = os.environ.get("AI_FEEDBACK_LOG")
        os.environ.pop("AI_FEEDBACK_LOG", None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("AI_FEEDBACK_LOG", None)
        else:
            os.environ["AI_FEEDBACK_LOG"] = self._saved
        self.tmp.cleanup()

    def test_no_env_means_no_write(self):
        self.assertIsNone(log_path())
        self.assertFalse(log_feedback({"target": "B"}))
        self.assertFalse(self.log.exists())

    def test_env_set_appends_one_json_line_per_call(self):
        os.environ["AI_FEEDBACK_LOG"] = str(self.log)
        self.assertEqual(log_path(), str(self.log))
        self.assertTrue(log_feedback({"target": "B", "hint": "Hãy duỗi ngón trỏ thẳng hơn."}))
        self.assertTrue(log_feedback({"target": "A", "hint": None}))
        lines = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        first = json.loads(lines[0])
        self.assertEqual(first["target"], "B")
        self.assertEqual(first["hint"], "Hãy duỗi ngón trỏ thẳng hơn.")
        self.assertIsNone(json.loads(lines[1])["hint"])

    def test_unwritable_path_never_raises(self):
        os.environ["AI_FEEDBACK_LOG"] = self.tmp.name  # thư mục, không ghi được
        self.assertFalse(log_feedback({"target": "B"}))


if __name__ == "__main__":
    unittest.main()
