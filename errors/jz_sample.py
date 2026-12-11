"""Train and evaluate J/Z templates from signer-labeled videos or landmarks.

Run python -m errors.jz_sample MANIFEST OUTPUT.npz [--report REPORT.json].
The manifest is a JSON list of objects with label (J, Z, or I), signer_id,
handedness (Left or Right), and path relative to the manifest. Paths can
refer to videos or JSON objects with image_width, image_height and frames.
Each JSON frame has timestamp_ms, landmarks, and optionally pose. Label I
is used only as a negative control.

For a mixed J reference template, pass the video directory in place of
MANIFEST and add --image-directory DIR --image-fps FPS. For an image-only
J template, pass the image root in place of MANIFEST and use --images-only
--image-fps FPS.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from errors.error_detectionjz import build_jz_templates, detect_jz_errors, save_jz_templates
from features.feature_extractionjz import DEFAULT_TARGET_FRAMES, extract_jz_features

_TARGETS = ("J", "Z")
_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg"}

_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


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


def _j_image_sequences(directory):
    for clip in sorted(directory.iterdir()):
        if not clip.is_dir() or not re.fullmatch(r"J_clip[0-9]+_frames", clip.name):
            continue
        for sequence in sorted(clip.iterdir()):
            if sequence.is_dir() and re.fullmatch(r"J[1-9][0-9]*", sequence.name):
                yield sequence


def _read_image_sequence(directory, fps):
    import cv2
    import mediapipe as mp

    images = sorted(
        ((int(match[1]), path) for path in directory.iterdir()
         if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
         and (match := re.fullmatch(r"frame_([0-9]+)", path.stem))),
        key=lambda item: item[0],
    )
    if not images:
        raise ValueError("no numbered frame images")
    landmarks = []
    dimensions = None
    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        for _, path in images:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot read frame: {path.name}")
            if dimensions is None:
                dimensions = image.shape[:2]
            elif image.shape[:2] != dimensions:
                raise ValueError(f"inconsistent frame dimensions: {path.name}")
            result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            hand = result.multi_hand_landmarks
            landmarks.append([(p.x, p.y, p.z) for p in hand[0].landmark] if hand else None)
    height, width = dimensions
    timestamps = [(index - images[0][0]) * 1000.0 / fps for index, _ in images]
    return landmarks, timestamps, dict(image_width=width, image_height=height, fps=fps)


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
    if handedness == "auto":
        landmarks, timestamps, options = _read_video(path, collect_handedness=True)
        votes = options.pop("hand_votes")
        if votes["Left"] == votes["Right"]:
            raise ValueError("ambiguous_reference_handedness")
        handedness = "Left" if (votes["Left"] > votes["Right"]) == image_mirrored else "Right"
    else:
        landmarks, timestamps, options = _reference_landmarks(Path(path), label)
    return extract_jz_features(
        landmarks,
        timestamps,
        label=label,
        target_frames=target_frames,
        handedness=handedness,
        image_mirrored=image_mirrored,
        **options,
    )


def _reference_landmarks(path, label):
    dataset = Path(__file__).resolve().parents[1] / "dataset"
    source_dir = dataset / "raw" / "video" / label
    if not path.resolve().is_relative_to(source_dir):
        return _read_video(path)
    relative = path.resolve().relative_to(source_dir)
    cache = dataset / "processed" / label / relative.with_name(relative.name + ".jz.npz")
    stat = path.stat()
    signature = [stat.st_size, stat.st_mtime_ns]
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if data["source_signature"].tolist() == signature:
                options = {k: float(data[k]) for k in ("fps", "image_width", "image_height")}
                return data["landmarks"], None, options

    landmarks, timestamps, options = _read_video(path)
    points = np.full((len(landmarks), 21, 3), np.nan, dtype=np.float32)
    for index, hand in enumerate(landmarks):
        if hand is not None:
            points[index] = hand
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, landmarks=points, source_signature=signature, **options)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return points, timestamps, options


def load_samples(manifest, target_frames=DEFAULT_TARGET_FRAMES, *, excluded_input=None):
    """Extract each clip once, keeping its label separate for cross-label scoring."""
    manifest = Path(manifest)
    excluded = Path(excluded_input).resolve() if excluded_input is not None else None
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list):
        raise ValueError("manifest must be a JSON list")
    samples = []
    seen = set()
    fingerprints = {}
    pending = [entry.get("path") for entry in entries if isinstance(entry, dict) and not entry.get("signer_id")]
    if pending:
        raise ValueError(f"Verified signer_id required for {len(pending)} clips: {pending}")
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
                or handedness not in ("Left", "Right", "Auto")
                or not isinstance(image_mirrored, bool)
            ):
                raise ValueError("expected a J/Z/I label, signer_id and Left/Right handedness")
            if path == excluded:
                continue
            if path in seen:
                raise ValueError("clip path appears more than once")
            reader = _read_landmarks if path.suffix.lower() == ".json" else _read_video
            with path.open("rb") as source:
                digest = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            fingerprint = digest.digest()
            if fingerprint in fingerprints:
                raise ValueError(f"duplicate content with {fingerprints[fingerprint]}")
            fingerprints[fingerprint] = path
            if handedness == "Auto":
                if reader is not _read_video:
                    raise ValueError("automatic handedness requires a video")
                landmarks, times, options = _read_video(path, collect_handedness=True)
                votes = options.pop("hand_votes")
                if votes["Left"] == votes["Right"]:
                    raise ValueError("ambiguous handedness; specify Left or Right")
                handedness = "Left" if (votes["Left"] > votes["Right"]) == image_mirrored else "Right"
            else:
                landmarks, times, options = reader(path)
            if reader is _read_landmarks and "image_mirrored" not in entry:
                image_mirrored = options.get("image_mirrored", False)
            options["image_mirrored"] = image_mirrored
            # Each candidate has its own signing fingertip and motion window.
            # Keep the held-out clip's ground truth out of candidate extraction.
            by_target = {
                target: extract_jz_features(
                    landmarks, times, label=target, target_frames=target_frames,
                    handedness=handedness, **options,
                )
                for target in (("J",) if label == "I" else _TARGETS)
            }
            features = by_target["J" if label == "I" else label]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"manifest entry {index}: {exc}") from exc
        seen.add(path)
        samples.append({
            "label": label, "signer_id": signer,
            "handedness": handedness,
            "image_mirrored": image_mirrored,
            "clip": entry["path"], "features": features, "features_by_target": by_target,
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
    image_directory=None,
    image_fps=None,
):
    """Build an uncalibrated reference template from videos and optional J images."""
    label = label.strip().upper() if isinstance(label, str) else label
    if label not in _TARGETS:
        raise ValueError("label must be J or Z")
    if handedness == "auto" and image_directory is not None:
        raise ValueError("automatic handedness requires video references")
    if handedness is not None and handedness not in ("Left", "Right", "auto"):
        raise ValueError("handedness must be Left or Right")
    if not isinstance(image_mirrored, bool):
        raise ValueError("image_mirrored must be a boolean")

    directory = Path(directory) if directory is not None else None
    output = Path(output)
    report_path = Path(report_path) if report_path else output.with_suffix(".report.json")
    if directory is not None and not directory.is_dir():
        raise ValueError(f"reference directory does not exist: {directory}")
    if output.resolve() == report_path.resolve() or (
        directory is not None and directory.resolve() in {output.resolve(), report_path.resolve()}
    ):
        raise ValueError("reference directory, template and report paths must differ")
    excluded = Path(excluded_input).resolve() if excluded_input is not None else None

    if image_directory is not None:
        image_directory = Path(image_directory)
        if label != "J" or not image_directory.is_dir():
            raise ValueError("image_directory must be an existing directory for label J")
        if image_fps is None or not np.isfinite(image_fps) or image_fps <= 0:
            raise ValueError("image_fps must be positive and finite when using image sequences")
    elif image_fps is not None:
        raise ValueError("image_fps requires image_directory")
    elif directory is None:
        raise ValueError("a video or image directory is required")

    samples = []
    reference_videos = []
    reference_errors = []
    signer_map = {}
    if directory is not None and (directory / "signers.json").is_file():
        signer_map = json.loads((directory / "signers.json").read_text(encoding="utf-8-sig"))
        if not isinstance(signer_map, dict) or any(
            not isinstance(signer, str) or not signer.strip() for signer in signer_map.values()
        ):
            raise ValueError("signers.json must map relative video paths to non-empty signer IDs")
    video_paths = directory.rglob("*") if directory is not None else ()
    paths = sorted(
        item for item in video_paths
        if item.is_file() and item.suffix.lower() in _VIDEO_EXTENSIONS
        and item.resolve() != excluded
    )
    for index, path in enumerate(paths, 1):
        print(f"[{label} {index}/{len(paths)}] {path.name}", flush=True)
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
        clip = path.relative_to(directory).as_posix()
        sample = {"label": label, "features": features, "clip": clip}
        single_signer_dir = Path(__file__).resolve().parents[1] / "dataset/raw/video/Z"
        if clip in signer_map:
            sample["signer_id"] = signer_map[clip].strip()
        elif not signer_map and label == "Z" and path.parent.resolve() == single_signer_dir:
            # The flat Z dataset contains repetitions from one known person.
            sample["signer_id"] = "Z-reference-signer"
        samples.append(sample)
        reference_videos.append(str(path.resolve()))

    if directory is not None and not reference_videos:
        raise ValueError(f"no usable {label} reference videos in {directory}")

    reference_image_sequences = []
    if image_directory is not None:
        for sequence in _j_image_sequences(image_directory):
            if sequence.resolve() == excluded:
                continue
            try:
                landmarks, times, options = _read_image_sequence(sequence, image_fps)
                features = extract_jz_features(
                    landmarks, times, label=label, target_frames=target_frames,
                    handedness=handedness, image_mirrored=image_mirrored, **options,
                )
            except (OSError, ValueError) as exc:
                reference_errors.append({"image_sequence": str(sequence), "error": str(exc)})
                continue
            samples.append({"label": label, "features": features})
            reference_image_sequences.append(str(sequence.resolve()))
        if not reference_image_sequences:
            raise ValueError(f"no usable numbered J image sequences in {image_directory}: {reference_errors}")

    evaluation = None
    if all(s.get("signer_id") for s in samples) and len({s["signer_id"] for s in samples}) >= 2:
        templates, evaluation = train_and_evaluate(samples)
    else:
        templates = build_jz_templates(samples)
    if directory is not None and (directory / "stroke_marks.json").is_file():
        marks = json.loads((directory / "stroke_marks.json").read_text(encoding="utf-8-sig"))
        templates["labels"][label]["stroke_marks"] = marks
    templates["preprocessing"] = {
        "handedness_normalized": handedness is not None,
        "coordinate_system": "unmirrored_image_axes",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_jz_templates(output, templates)
    report = {
        "build_mode": "signer_calibrated" if evaluation else "uncalibrated_reference_only",
        "label": label,
        "target_frames": target_frames,
        "reference_count": len(samples),
        "identified_signer_count": templates["labels"][label]["signer_count"],
        "reference_videos": reference_videos,
        "reference_errors": reference_errors,
        "preprocessing": {
            "handedness": handedness,
            "image_mirrored": image_mirrored,
            "coordinate_system": "unmirrored_image_axes",
        },
        "calibrated": evaluation is not None,
    }
    if image_directory is not None:
        report["reference_image_sequences"] = reference_image_sequences
        report["image_fps"] = image_fps
    if evaluation is not None:
        report["signer_evaluation"] = evaluation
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
    candidates = sample.get("features_by_target", {})
    return {target: detect_jz_errors({**candidates.get(target, sample["features"]), "label": None}, target, templates)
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
    if not positive:
        raise ValueError("At least one J or Z reference is required")
    eligible = {label for label, count in signer_counts.items() if count >= 2}
    if not eligible:
        raise ValueError("LOSO requires at least two verified signers for a target label")

    held_out = []
    warning_rows = []
    for signer in sorted({s["signer_id"] for s in samples}):
        training = [s for s in positive if s["signer_id"] != signer]
        if not training or not eligible:
            continue
        templates = build_jz_templates(training)
        for sample in samples:
            if sample["signer_id"] != signer:
                continue
            label = sample["label"]
            targets = ("J",) if label == "I" else _TARGETS
            targets = tuple(target for target in targets if target in eligible)
            results = _score_clip(sample, targets, templates)
            scores = {target: result["score"] for target, result in results.items()
                      if result.get("score") is not None}
            if label in results:
                result = results[label]
                warning_rows.append((label, signer, result["status"],
                                     {issue["kind"] for issue in result.get("learner_feedback") or []}))
            other = next((target for target in targets if target != label), None)
            preferred = (
                other if label in scores and other in scores and scores[other] > scores[label]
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
        if target not in eligible:
            continue
        correct = [row for row in held_out if row["label"] == row["template"] == target]
        if correct:
            thresholds[target] = _weighted_quantile(correct, positive_quantile)
    comparisons = {}
    for label, target in (("J", "J"), ("Z", "Z"), ("J", "Z"), ("Z", "J"), ("I", "J")):
        rows = [row for row in held_out if row["label"] == label and row["template"] == target]
        cutoff = thresholds.get(target)
        comparisons[f"{label}_vs_{target}"] = {
            "samples": len(rows),
            "median_score": _weighted_quantile(rows, 0.5) if rows else None,
            "min_score": min((row["score"] for row in rows), default=None),
            "max_score": max((row["score"] for row in rows), default=None),
            "accepted": sum(row["score"] >= cutoff for row in rows) if cutoff is not None else None,
        }

    templates = build_jz_templates(positive)
    templates["score_thresholds"] = thresholds
    rates = []
    for label in sorted(eligible):
        for fold in [*sorted({row[1] for row in warning_rows if row[0] == label}), None]:
            rows = [row for row in warning_rows if row[0] == label and (fold is None or row[1] == fold)]
            scored = [row for row in rows if row[2] == "ok"]
            for kind in ("handshape", "orientation", "direction", "size", "rhythm"):
                count = sum(kind in row[3] for row in scored)
                rates.append({"label": label, "held_out_signer": fold, "warning_type": kind,
                              "total_clips": len(rows), "scored_clips": len(scored),
                              "retry_clips": len(rows) - len(scored), "clips_warned": count,
                              "displayed_warning_rate": count / len(scored) if scored else None})
    report = {
        "evaluation": "leave_one_signer_out",
        "positive_quantile": positive_quantile,
        "signer_counts": signer_counts,
        "score_thresholds": thresholds,
        "comparisons": comparisons,
        "held_out_scores": held_out,
        "warning_rates_by_type": rates,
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
    parser.add_argument("manifest", type=Path, help="Manifest JSON, J video directory, or image root with --images-only")
    image_source = parser.add_mutually_exclusive_group()
    image_source.add_argument("--image-directory", type=Path, help="SignAlphaSet J image root for mixed training")
    image_source.add_argument("--images-only", action="store_true", help="Build J using only the positional image root")
    parser.add_argument("--image-fps", type=float, help="FPS used to extract the image frames")
    parser.add_argument("output", type=Path, help="Output template archive (.npz)")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--target-frames", type=int, default=DEFAULT_TARGET_FRAMES)
    parser.add_argument("--positive-quantile", type=float, default=0.10)
    args = parser.parse_args(argv)
    report_path = args.report or args.output.with_suffix(".report.json")
    try:
        if args.images_only or args.image_directory is not None:
            build_reference_template_from_directory(
                None if args.images_only else args.manifest,
                args.output, "J", report_path=report_path,
                target_frames=args.target_frames,
                image_directory=args.manifest if args.images_only else args.image_directory,
                image_fps=args.image_fps,
            )
        elif args.manifest.is_dir() and args.manifest.name.upper() in _TARGETS:
            if args.image_fps is not None:
                parser.error("--image-fps requires an image source")
            build_reference_template_from_directory(
                args.manifest, args.output, args.manifest.name.upper(),
                target_frames=args.target_frames, report_path=report_path,
            )
        else:
            if args.image_fps is not None:
                parser.error("--image-fps requires --image-directory or --images-only")
            build_template_archive(
                args.manifest, args.output, report_path=report_path,
                target_frames=args.target_frames, positive_quantile=args.positive_quantile,
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.output} and {report_path}")


if __name__ == "__main__":
    main()

