"""Train and evaluate J/Z templates from signer-labeled videos or landmarks.

Run python -m errors.jz_sample MANIFEST OUTPUT.npz [--report REPORT.json].
The manifest is a JSON list of objects with label (J, Z, or I), signer_id,
handedness (Left or Right), and path relative to the manifest. Paths can
refer to videos or JSON objects with image_width, image_height and frames.
Each JSON frame has timestamp_ms, landmarks, and optionally pose. Label I
is used only as a negative control.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from errors.error_detectionjz import build_jz_templates, detect_jz_errors, save_jz_templates
from features.feature_extractionjz import DEFAULT_TARGET_FRAMES, extract_jz_features

_TARGETS = ("J", "Z")
_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg"}


def _read_video(path, *, collect_handedness=False):
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("cannot open video")
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("invalid video FPS")
        landmarks = []
        hand_votes = Counter()
        with mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                hand = result.multi_hand_landmarks
                landmarks.append([(p.x, p.y, p.z) for p in hand[0].landmark] if hand else None)
                if collect_handedness and hand and result.multi_handedness:
                    classification = result.multi_handedness[0].classification[0]
                    hand_votes[classification.label] += 1
    finally:
        capture.release()
    options = dict(image_width=width, image_height=height, fps=fps)
    if collect_handedness:
        options["hand_votes"] = hand_votes
    return landmarks, None, options


def _read_landmarks(path):
    clip = json.loads(path.read_text(encoding="utf-8-sig"))
    frames = clip["frames"]
    options = dict(
        image_width=clip["image_width"],
        image_height=clip["image_height"],
        image_mirrored=clip.get("image_mirrored", False),
    )
    # Use the shoulder axis when pose is available throughout the segment.
    if any(frame.get("pose") is not None for frame in frames):
        options["pose"] = [
            np.asarray(frame["pose"])[:13, :2] if frame.get("pose") is not None
            else np.full((13, 2), np.nan)
            for frame in frames
        ]
    return [frame.get("landmarks") for frame in frames], [
        frame["timestamp_ms"] for frame in frames
    ], options


def extract_video_features(
    path,
    label,
    target_frames=DEFAULT_TARGET_FRAMES,
    *,
    handedness=None,
    image_mirrored=False,
):
    """Extract one video with the same decoder and feature pipeline as template training."""
    landmarks, timestamps, options = _read_video(Path(path))
    return extract_jz_features(
        landmarks,
        timestamps,
        label=label,
        target_frames=target_frames,
        handedness=handedness,
        image_mirrored=image_mirrored,
        **options,
    )


def load_samples(manifest, target_frames=DEFAULT_TARGET_FRAMES, *, excluded_input=None):
    """Extract each clip once, keeping its label separate for cross-label scoring."""
    manifest = Path(manifest)
    excluded = Path(excluded_input).resolve() if excluded_input is not None else None
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list):
        raise ValueError("manifest must be a JSON list")
    samples = []
    seen = set()
    for index, entry in enumerate(entries, 1):
        try:
            label = entry["label"].strip().upper()
            signer = str(entry["signer_id"]).strip() if entry["signer_id"] is not None else ""
            handedness = entry.get("handedness")
            handedness = handedness.strip().title() if handedness is not None else None
            image_mirrored = entry.get("image_mirrored", False)
            path = (manifest.parent / entry["path"]).resolve()
            if (
                label not in (*_TARGETS, "I")
                or not signer
                or handedness not in ("Left", "Right")
                or not isinstance(image_mirrored, bool)
            ):
                raise ValueError("expected a J/Z/I label, signer_id and Left/Right handedness")
            if path == excluded:
                continue
            if path in seen:
                raise ValueError("clip path appears more than once")
            reader = _read_landmarks if path.suffix.lower() == ".json" else _read_video
            landmarks, times, options = reader(path)
            if reader is _read_landmarks and "image_mirrored" not in entry:
                image_mirrored = options.get("image_mirrored", False)
            options["image_mirrored"] = image_mirrored
            features = extract_jz_features(
                landmarks, times, target_frames=target_frames,
                handedness=handedness, **options,
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"manifest entry {index}: {exc}") from exc
        seen.add(path)
        samples.append({
            "label": label, "signer_id": signer,
            "handedness": handedness,
            "image_mirrored": image_mirrored,
            "clip": entry["path"], "features": features,
        })
    return samples


def build_reference_template_from_directory(
    directory,
    output,
    label,
    *,
    target_frames=DEFAULT_TARGET_FRAMES,
    handedness=None,
    image_mirrored=False,
    report_path=None,
    excluded_input=None,
):
    """Build an uncalibrated template from usable videos in one label directory."""
    label = label.strip().upper() if isinstance(label, str) else label
    if label not in _TARGETS:
        raise ValueError("label must be J or Z")
    if handedness is not None and handedness not in ("Left", "Right"):
        raise ValueError("handedness must be Left or Right")
    if not isinstance(image_mirrored, bool):
        raise ValueError("image_mirrored must be a boolean")

    directory, output = Path(directory), Path(output)
    report_path = Path(report_path) if report_path else output.with_suffix(".report.json")
    if not directory.is_dir():
        raise ValueError(f"reference directory does not exist: {directory}")
    if len({directory.resolve(), output.resolve(), report_path.resolve()}) != 3:
        raise ValueError("reference directory, template and report paths must differ")
    excluded = Path(excluded_input).resolve() if excluded_input is not None else None

    samples = []
    reference_videos = []
    reference_errors = []
    for path in sorted(
        item for item in directory.rglob("*")
        if item.is_file() and item.suffix.lower() in _VIDEO_EXTENSIONS
    ):
        if excluded is not None and path.resolve() == excluded:
            continue
        try:
            features = extract_video_features(
                path,
                label,
                target_frames,
                handedness=handedness,
                image_mirrored=image_mirrored,
            )
        except (OSError, ValueError) as exc:
            reference_errors.append({"video": str(path), "error": str(exc)})
            continue
        samples.append({"label": label, "features": features})
        reference_videos.append(str(path.resolve()))

    if not samples:
        raise ValueError(f"no usable {label} reference videos in {directory}")

    templates = build_jz_templates(samples)
    templates["preprocessing"] = {
        "handedness_normalized": handedness is not None,
        "coordinate_system": "unmirrored_image_axes",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_jz_templates(output, templates)
    report = {
        "build_mode": "uncalibrated_reference_only",
        "label": label,
        "target_frames": target_frames,
        "reference_count": len(reference_videos),
        "reference_videos": reference_videos,
        "reference_errors": reference_errors,
        "preprocessing": {
            "handedness": handedness,
            "image_mirrored": image_mirrored,
            "coordinate_system": "unmirrored_image_axes",
        },
        "calibrated": False,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return templates, report


def _weighted_quantile(rows, quantile):
    counts = Counter(row["signer_id"] for row in rows)
    ordered = sorted(rows, key=lambda row: row["score"])
    weight = np.asarray([1 / counts[row["signer_id"]] for row in ordered])
    cdf = (np.cumsum(weight) - weight / 2) / weight.sum()
    return float(np.interp(quantile, cdf, [row["score"] for row in ordered]))


def _score_clip(sample, targets, templates):
    # The clip's ground truth stays outside the feature mapping.
    features = {**sample["features"], "label": None}
    return {target: detect_jz_errors(features, target, templates)["score"]
            for target in targets}


def train_and_evaluate(samples, *, positive_quantile=0.10):
    """Fit final templates and calibrate cutoffs on held-out signers."""
    if not 0 < positive_quantile < 0.5:
        raise ValueError("positive_quantile must be between 0 and 0.5")
    samples = list(samples)
    if any(sample.get("label") not in (*_TARGETS, "I")
           or not sample.get("signer_id") for sample in samples):
        raise ValueError("every sample needs a J/Z/I label and a signer_id")
    positive = [sample for sample in samples if sample["label"] in _TARGETS]
    signer_counts = {
        label: len({s["signer_id"] for s in positive if s["label"] == label})
        for label in _TARGETS
    }
    if min(signer_counts.values()) < 2:
        raise ValueError("leave-one-signer-out requires at least two signers for each of J and Z")

    held_out = []
    for signer in sorted({s["signer_id"] for s in samples}):
        training = [s for s in positive if s["signer_id"] != signer]
        templates = build_jz_templates(training)
        for sample in samples:
            if sample["signer_id"] != signer:
                continue
            label = sample["label"]
            targets = ("J",) if label == "I" else _TARGETS
            scores = _score_clip(sample, targets, templates)
            other = next((target for target in targets if target != label), None)
            preferred = (
                other if label in scores and other and scores[other] > scores[label]
                else None
            )
            for target, score in scores.items():
                held_out.append({
                    "clip": sample.get("clip"), "signer_id": signer,
                    "label": label, "template": target, "score": score,
                    "preferred_other_label": preferred,
                })

    thresholds = {}
    for target in _TARGETS:
        correct = [row for row in held_out if row["label"] == row["template"] == target]
        thresholds[target] = _weighted_quantile(correct, positive_quantile)
    comparisons = {}
    for label, target in (("J", "J"), ("Z", "Z"), ("J", "Z"), ("Z", "J"), ("I", "J")):
        rows = [row for row in held_out if row["label"] == label and row["template"] == target]
        cutoff = thresholds[target]
        comparisons[f"{label}_vs_{target}"] = {
            "samples": len(rows),
            "median_score": _weighted_quantile(rows, 0.5) if rows else None,
            "min_score": min((row["score"] for row in rows), default=None),
            "max_score": max((row["score"] for row in rows), default=None),
            "accepted": sum(row["score"] >= cutoff for row in rows),
        }

    templates = build_jz_templates(positive)
    templates["score_thresholds"] = thresholds
    report = {
        "evaluation": "leave_one_signer_out",
        "positive_quantile": positive_quantile,
        "signer_counts": signer_counts,
        "score_thresholds": thresholds,
        "comparisons": comparisons,
        "held_out_scores": held_out,
    }
    return templates, report


def build_template_archive(manifest, output, *, report_path=None,
                           target_frames=DEFAULT_TARGET_FRAMES, positive_quantile=0.10,
                           excluded_input=None):
    """Train, calibrate and save the archive and its evaluation report."""
    manifest, output = Path(manifest), Path(output)
    report_path = Path(report_path) if report_path else output.with_suffix(".report.json")
    if output.suffix.lower() != ".npz":
        raise ValueError("output must have a .npz extension")
    if len({manifest.resolve(), output.resolve(), report_path.resolve()}) != 3:
        raise ValueError("manifest, template and report paths must be distinct")
    samples = load_samples(manifest, target_frames, excluded_input=excluded_input)
    templates, report = train_and_evaluate(samples, positive_quantile=positive_quantile)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_jz_templates(output, templates)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return templates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="Output template archive (.npz)")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--target-frames", type=int, default=DEFAULT_TARGET_FRAMES)
    parser.add_argument("--positive-quantile", type=float, default=0.10)
    args = parser.parse_args(argv)
    report_path = args.report or args.output.with_suffix(".report.json")
    try:
        build_template_archive(
            args.manifest, args.output, report_path=report_path,
            target_frames=args.target_frames, positive_quantile=args.positive_quantile,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.output} and {report_path}")


if __name__ == "__main__":
    main()

