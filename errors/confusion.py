"""Confirm a recognized word mismatch against both word templates for the same clip.

The classifier may say "this looks like WATER" while the learner practises
THANKYOU. Before telling a child they made another word, check that the clip
fits the other word's template clearly better than the target's template, on
the same components (handshape, location, trajectory).

Idea and operating points: Tuyền (errors/confusion.py on Tuyen-dynamic).
Adapted to one template file per word (models/word_templates/<WORD>.npz).
"""

from math import isfinite

from errors.error_detection_dynamic import detect_errors


GROUPS = ("handshape", "location", "trajectory")
# Provisional operating points for the template RMSE (see eval in GHI_CHU_TIEP_TUC.md).
MAX_CANDIDATE_RMSE = 1.5
MIN_MARGIN = 0.5
MIN_COVERAGE = 0.75


def template_fit(detection):
    """Per-group template RMSE, or None when a group is missing or poorly tracked."""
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


def _has_label(templates, label):
    return label in [str(item) for item in templates["labels"]]


def _fit(sample, label, templates):
    return template_fit(detect_errors(sample, label, templates, use=GROUPS, include_metrics=True))


def confusion_confirmed(sample, target, target_templates, candidate, candidate_templates):
    """True / False when both fits are measurable, otherwise None."""
    if not (_has_label(target_templates, target) and _has_label(candidate_templates, candidate)):
        return None
    target_fit = _fit(sample, target, target_templates)
    candidate_fit = _fit(sample, candidate, candidate_templates)
    if target_fit is None or candidate_fit is None:
        return None
    return bool(
        max(candidate_fit) <= MAX_CANDIDATE_RMSE
        and sum(target_fit) - sum(candidate_fit) >= len(GROUPS) * MIN_MARGIN
    )
