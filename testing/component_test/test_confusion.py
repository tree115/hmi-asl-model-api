"""Template confirmation of a classifier word mismatch (from Tuyền's confusion_test.py)."""

import unittest
from unittest.mock import patch

from errors.confusion import GROUPS, confusion_confirmed


def _detection(rmse, coverage=1.0):
    return {"components": {
        group: {"scoring_metrics": {"rmse": rmse, "tracking_coverage": coverage}}
        for group in GROUPS
    }}


def _templates(label):
    return {"labels": [label]}


class ConfusionTests(unittest.TestCase):
    def check(self, fits, target="HELLO", candidate="PRETEND"):
        def fake(sample, label, templates, **kwargs):
            return fits[label]

        with patch("errors.confusion.detect_errors", side_effect=fake):
            return confusion_confirmed(
                None, target, _templates(target), candidate, _templates(candidate)
            )

    def test_clip_that_fits_only_the_other_word_is_confirmed(self):
        self.assertTrue(self.check({"HELLO": _detection(3.0), "PRETEND": _detection(0.5)}))

    def test_clip_that_fits_both_words_is_not_called_the_other_word(self):
        self.assertFalse(self.check({"HELLO": _detection(0.9), "PRETEND": _detection(0.6)}))

    def test_clip_that_fits_neither_word_is_not_called_the_other_word(self):
        self.assertFalse(self.check({"HELLO": _detection(3.5), "PRETEND": _detection(2.0)}))

    def test_poor_tracking_gives_no_answer(self):
        self.assertIsNone(
            self.check({"HELLO": _detection(3.0), "PRETEND": _detection(0.5, coverage=0.5)})
        )

    def test_word_missing_from_its_template_gives_no_answer(self):
        with patch("errors.confusion.detect_errors") as detect:
            result = confusion_confirmed(
                None, "HELLO", _templates("HELLO"), "PRETEND", _templates("BOOK")
            )
        self.assertIsNone(result)
        detect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
