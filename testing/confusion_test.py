"""Exercise template confirmation with simulated word predictions, without inference."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from errors.confusion import GROUPS, detect_with_confusion


def simulated_detection(sample, target, templates, **kwargs):
    # Simulate a PRETEND clip that fits only the PRETEND template.
    rmse = 0.5 if target == "PRETEND" else 3.0
    return {"components": {
        group: {"scoring_metrics": {"rmse": rmse, "tracking_coverage": 1.0}}
        for group in GROUPS
    }}


def main():
    templates = {"labels": ["HELLO", "THANKYOU", "PRETEND"]}

    cases = [
        ("matches_target", "PRETEND", "recognized", "pretend", 0.98, True),
        ("actual_wrong_sign", "HELLO", "recognized", "pretend", 0.96, False),
        ("confident_wrong_prediction", "HELLO", "recognized", "thank you", 0.99, False),
        ("uncertain", "HELLO", "uncertain", None, None, None),
        ("no_hand_prediction", "HELLO", "no_hand", None, None, None),
    ]
    for case, target, status, sign, confidence, matches in cases:
        prediction = SimpleNamespace(status=status, predicted_sign=sign,
                                     model_confidence=confidence, matches_target=matches)
        with patch("errors.confusion.detect_errors", side_effect=simulated_detection):
            result = detect_with_confusion(None, target, templates, prediction)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if case == "actual_wrong_sign":
            assert set(result) == {"confusion"}
            assert result["confusion"] == {"predicted_sign": sign, "model_confidence": confidence}
        else:
            assert set(result) == {"error_detection"}


if __name__ == "__main__":
    main()
