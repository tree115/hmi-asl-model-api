"""Confirm a recognized word mismatch against both templates for the same clip."""

from math import isfinite

from errors.error_detection_dynamic import detect_errors


# Provisional operating points for the template RMSE, pending clip calibration.
GROUPS = ("handshape", "location", "trajectory")
MAX_CANDIDATE_RMSE = 1.5
MIN_MARGIN = 0.5
MIN_COVERAGE = 0.75


def _fit(detection):
    residuals = []
    for group in GROUPS:
        metrics = detection["components"].get(group, {}).get("scoring_metrics", {})
        error = metrics.get("rmse")
        coverage = metrics.get("tracking_coverage")
        if (error is None or not isfinite(error) or coverage is None
                or not isfinite(coverage) or coverage < MIN_COVERAGE):
            return None
        residuals.append(error)
    return residuals


def _label_key(label):
    return "".join(c for c in label.casefold() if c.isalnum())


def detect_with_confusion(sample, target, templates, prediction=None):
    labels = {_label_key(label): str(label) for label in templates["labels"]}
    target = labels.get(_label_key(target), target)
    candidate = None
    if prediction is not None and prediction.status == "recognized" and prediction.matches_target is False:
        candidate = labels.get(_label_key(prediction.predicted_sign))
    compare = candidate is not None and candidate != target
    result = detect_errors(sample, target, templates, include_metrics=compare)
    if compare:
        target_fit = _fit(result)
        for component in result["components"].values():
            component.pop("scoring_metrics", None)
        if target_fit is not None:
            other = detect_errors(sample, candidate, templates, use=GROUPS, include_metrics=True)
            fit = _fit(other)
            if (fit is not None and max(fit) <= MAX_CANDIDATE_RMSE
                    and sum(target_fit) - sum(fit) >= len(GROUPS) * MIN_MARGIN):
                return {"confusion": {"predicted_sign": prediction.predicted_sign,
                                      "model_confidence": prediction.model_confidence}}
    return {"error_detection": result}
