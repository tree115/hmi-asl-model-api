"""Measure detector coverage with landmark perturbations on held-out PopSign signers."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.gesturesign_features import landmarks as lm
from errors.error_detection_dynamic import detect_errors
from errors.feature_sample import InsufficientHandDataError, build_dynamic_templates, fit_scoring_calibration
from testing import dataset_test


def _move_hands(frames, record, edit):
    moved = frames.copy()
    scale = np.array([record["image_width"], record["image_height"]])
    left = frames[:, lm.pose(lm.POSE_LEFT_SHOULDER), :2]
    right = frames[:, lm.pose(lm.POSE_RIGHT_SHOULDER), :2]
    width = np.linalg.norm((right - left) * scale, axis=1) / scale[1]
    center = (left + right) / 2
    for start in (lm.LEFT_HAND_START, lm.RIGHT_HAND_START):
        hand = moved[:, start : start + lm.N_HAND, :2]
        valid = np.isfinite(hand[:, 0]).all(axis=1) & np.isfinite(center).all(axis=1)
        if not valid.any():
            continue
        if edit == "amplitude":
            relative = hand[valid, 0] - center[valid]
            displacement = -0.55 * (relative - relative[0])
        else:
            displacement = np.zeros((valid.sum(), 2))
            displacement[:, 1] = width[valid] * (-0.18 if edit == "up" else 0.18)
        hand[valid] += displacement[:, None, :]
    return moved


def _perturbations(frames, record):
    for edit in ("up", "down", "amplitude"):
        yield edit, _move_hands(frames, record, edit), record
    yield "speed", frames, {**record, "fps": record["fps"] * 1.6}
    early, middle, late = np.array_split(frames, 3)
    yield "phase_order", np.concatenate((late, middle, early)), record


def _target_hit(edit, feature):
    parts = feature.split("__")
    family = parts[1] if len(parts) == 3 else ""
    if edit in {"up", "down"}:
        return (
            family in {"face_offset", "shoulder_offset", "torso_offset"}
            or (not family and "wrist" in feature)
        ) and feature.endswith("_y")
    if edit == "amplitude":
        return family in {"amplitude", "path_length"}
    if edit == "speed":
        return family == "phase_time"
    return family == "phase_order"


def _has_score(result):
    return any(component["score"] is not None for component in result["components"].values())


def _detect(sample, templates, *, experimental=True):
    hits = {}
    result = detect_errors(
        sample, sample["label"], templates, geometric_hits=hits,
        experimental_generated=experimental,
    )
    return result, {feature for group in hits.values() for feature in group}


def benchmark(label, held_out_signers=5):
    paths = dataset_test._paths_for_label(label)
    metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
    with np.load(paths.clips_path, allow_pickle=False) as archive:
        clips = [(record, archive[record["array_key"]]) for record in metadata["clips"]]
    by_signer = defaultdict(list)
    for record, frames in clips:
        try:
            sample = dataset_test._make_popsign_sample(frames, record, label)
        except InsufficientHandDataError:
            continue
        by_signer[sample["signer_id"]].append((record, frames, sample))
    if len(by_signer) < held_out_signers + 6:
        raise ValueError(f"{label} needs at least {held_out_signers + 6} usable signers")
    signers = sorted(by_signer)
    held_out = set(np.random.default_rng(42).choice(signers, held_out_signers, replace=False))
    training = [
        sample for signer in signers if signer not in held_out
        for _, _, sample in by_signer[signer]
    ]
    target_frames = dataset_test.TARGET_FRAMES
    templates = build_dynamic_templates(training, target_frames, schema_version=2)
    spread = {}
    fit_scoring_calibration(training, target_frames, geometric_spread=spread)
    templates["geometric_spread"] = spread
    counts = defaultdict(lambda: {"attempts": 0, "evaluable": 0, "new_any": 0, "new_target": 0})
    for signer in sorted(held_out):
        for record, frames, original in by_signer[signer]:
            clean, clean_hits = _detect(original, templates)
            clean_counts = counts["clean"]
            clean_counts["attempts"] += 1
            clean_counts["evaluable"] += _has_score(clean)
            clean_counts["new_any"] += bool(clean_hits)
            _, validated_hits = _detect(original, templates, experimental=False)
            clean_counts["existing_detector_alerts"] = (
                clean_counts.get("existing_detector_alerts", 0) + bool(validated_hits)
            )
            for edit, changed, changed_record in _perturbations(frames, record):
                count = counts[edit]
                count["attempts"] += 1
                try:
                    sample = dataset_test._make_popsign_sample(changed, changed_record, label)
                except InsufficientHandDataError:
                    continue
                result, hits = _detect(sample, templates)
                count["evaluable"] += _has_score(result)
                new = hits - clean_hits
                count["new_any"] += bool(new)
                count["new_target"] += any(_target_hit(edit, feature) for feature in new)
    return {
        "training_clips": len(training),
        "held_out_signers": len(held_out),
        "stable_generated_measurements": sum(
            "__" in feature for group in spread.get(label, {}).values() for feature in group
        ),
        "results": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="*", default=["THANKYOU", "HELLO"])
    args = parser.parse_args()
    for label in args.labels:
        print(json.dumps({label.upper(): benchmark(label.upper())}, ensure_ascii=False), flush=True)
