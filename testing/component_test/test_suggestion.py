"""Practice suggestions after repeated failures (adapted from Tuyền's suggest_test.py)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from features.suggestion import (
    DIFFICULTY,
    FAILED_ATTEMPTS_THRESHOLD,
    SUGGESTIONS,
    _compare_fingers,
    recommend_practice,
)

TEMPLATES = Path(__file__).resolve().parents[2] / "models" / "word_templates"


class SuggestionTests(unittest.TestCase):
    def test_no_suggestion_before_the_threshold(self):
        self.assertIsNone(recommend_practice("PLEASE", FAILED_ATTEMPTS_THRESHOLD))

    def test_similar_word_with_child_friendly_message(self):
        result = recommend_practice("please", FAILED_ATTEMPTS_THRESHOLD + 1)
        self.assertEqual(result["reason"], "similar_sign")
        self.assertEqual(result["suggested_signs"][0], "HAPPY")
        self.assertIn("HAPPY", result["message"])
        self.assertNotRegex(result["message"], r"\d|%")

    def test_alias_and_spaces_are_normalised(self):
        self.assertEqual(recommend_practice("thank you", 9)["target"], "THANKYOU")
        self.assertEqual(recommend_practice("plane", 9)["target"], "AIRPLANE")

    def test_unknown_word_gets_nothing(self):
        self.assertIsNone(recommend_practice("ZEBRA", 9))

    def test_missing_templates_still_give_the_pair(self):
        with tempfile.TemporaryDirectory() as empty:
            result = recommend_practice("HAPPY", 9, template_dir=empty)
        self.assertEqual(result["suggested_signs"][0], "PLEASE")
        self.assertIsNone(result["return_cue"])
        self.assertIsNone(result["return_hint"])

    def test_every_suggested_word_has_a_template(self):
        words = {word for pairs in SUGGESTIONS.values() for word, _ in pairs}
        words |= set(SUGGESTIONS) | set(DIFFICULTY)
        missing = sorted(word for word in words if not (TEMPLATES / f"{word}.npz").is_file())
        self.assertEqual(missing, [])

    def test_real_templates_give_valid_cues(self):
        for target in SUGGESTIONS:
            result = recommend_practice(target, 9)
            for key in ("shared_feature", "return_cue"):
                cue = result[key]
                if cue is not None:
                    self.assertIn(cue["phase"], ("start", "middle", "end"))
            if result["return_cue"]:
                self.assertIn(target, result["return_hint"])

    def test_finger_comparison_finds_shared_and_distinct_fingers(self):
        frames, fingers = 12, 5
        means = np.zeros((2, frames, fingers))
        means[0, :, 1] = 3.0  # target's index finger is much more curved
        stds = np.ones((2, frames, fingers))
        counts = np.full((2, frames, fingers), 5)
        shared, difference = _compare_fingers(means, stds, counts)
        self.assertIsNotNone(shared)
        self.assertNotEqual(shared["finger"], "index")
        self.assertEqual(difference["finger"], "index")
        self.assertEqual(difference["direction"], "more_curved")


if __name__ == "__main__":
    unittest.main()
