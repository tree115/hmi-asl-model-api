"""Test J/Z template-deviation detection with a landmark JSON or a video."""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from errors.error_detectionjz import (
    SCHEMA_VERSION,
    _sequence_score,
    detect_jz_errors,
    load_jz_templates,
)
from errors.jz_sample import (
    _reference_landmarks,
    _read_video,
    build_reference_template_from_directory,
    build_template_archive,
    load_samples,
    train_and_evaluate,
)
from errors.jz_coaching import RETRY
from features.feature_extractionjz import (
    DEFAULT_TARGET_FRAMES,
    TrackingError,
    extract_jz_features,
)

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg"}
LABEL_PATTERN = re.compile(r"(?<![A-Za-z])([JZ])(?![A-Za-z])", re.IGNORECASE)
DEFAULT_DATASET = ROOT / "dataset" / "raw" / "video"
DEFAULT_TEST_VIDEO_INDEX = (
    0  # Zero-based index in the label's test folder, sorted by filename.
)
OUTPUT_DIR = Path(__file__).resolve().parent / "test_JZ_output"
DEFAULT_TEMPLATE_DIR = ROOT / "dataset" / "jz_templates"


def _label_from_path(video_path, dataset_dir=None):
    video_path = video_path.resolve()
    if dataset_dir is not None:
        dataset_dir = dataset_dir.resolve()
        try:
            folders = (
                dataset_dir.name,
                *video_path.relative_to(dataset_dir).parts[:-1],
            )
        except ValueError:
            folders = tuple(parent.name for parent in video_path.parents)
    else:
        folders = tuple(parent.name for parent in video_path.parents)
    for folder in reversed(folders):
        label = folder.upper().removesuffix("_TEST")
        if label in {"J", "Z"}:
            return label
    match = LABEL_PATTERN.search(video_path.stem)
    return match.group(1).upper() if match else None


def _save_video_landmarks(
    video_path, json_path, label, handedness, image_mirrored, *, infer_handedness
):
    landmarks, _, video = _read_video(
        video_path, collect_handedness=infer_handedness and handedness is None
    )
    if infer_handedness and handedness is None:
        votes = video["hand_votes"]
        left, right = votes["Left"], votes["Right"]
        if left != right:
            # MediaPipe Hands reports handedness assuming a mirrored image.
            handedness = "Left" if (left > right) == image_mirrored else "Right"
    frame_interval_ms = 1000.0 / video["fps"]
    _write_report(
        json_path,
        {
            "target_label": label,
            "image_width": video["image_width"],
            "image_height": video["image_height"],
            "handedness": handedness,
            "image_mirrored": image_mirrored,
            "frames": [
                {"timestamp_ms": index * frame_interval_ms, "landmarks": points}
                for index, points in enumerate(landmarks)
            ],
        },
    )


def _read_request(json_path):
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read landmark JSON {json_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Landmark JSON must contain a request object")

    # Keep every timestamp and frame index, including rejected observations.
    for frame in payload.get("frames") or []:
        if not isinstance(frame, dict):
            raise ValueError("Each frame must be an object")
        confidence = frame.get("landmark_confidence")
        points = frame.get("landmarks")
        if confidence is not None:
            if not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
                raise ValueError("landmark_confidence must be between 0 and 1")
            if confidence < 0.6:
                frame["landmarks"] = None
                continue
        if points is not None:
            coords = np.asarray(points, dtype=float)
            if coords.ndim != 2 or coords.shape[0] != 21 or coords.shape[1] < 2:
                raise ValueError("Each tracked frame must contain 21 image landmarks")
            if not np.all((coords[:, :2] >= 0) & (coords[:, :2] <= 1)):
                frame["landmarks"] = None
    return payload


def _resolve_handedness(payload, handedness_override=None):
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Landmark JSON must contain a frames list")

    hands = set()
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame {index} must be an object")
        frame_hand = frame.get("handedness")
        if frame.get("landmarks") is not None and frame_hand is not None:
            hands.add(str(frame_hand).strip().title())
    if len(hands) > 1:
        raise ValueError("Input changes handedness during the clip")
    handedness = (
        handedness_override or payload.get("handedness") or next(iter(hands), None)
    )
    if handedness is not None:
        handedness = str(handedness).strip().title()
        if handedness not in ("Left", "Right"):
            raise ValueError("handedness must be Left or Right")
        if hands and handedness not in hands:
            raise ValueError("Input handedness metadata conflicts with the override")
    return handedness


def _extract_json_features(
    payload,
    target_frames,
    *,
    label=None,
    handedness=None,
    image_mirrored=None,
    normalize_handedness=True,
):
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Landmark JSON must contain a frames list")

    landmarks = []
    timestamps_ms = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame {index} must be an object")
        landmarks.append(frame.get("landmarks"))
        timestamps_ms.append(frame.get("timestamp_ms"))

    if not landmarks or sum(hand is not None for hand in landmarks) < 0.85 * len(
        landmarks
    ):
        raise TrackingError("insufficient_hand_coverage")

    handedness = _resolve_handedness(payload, handedness)
    if image_mirrored is None:
        image_mirrored = payload.get("image_mirrored", False)
    pose = None
    if any(frame.get("pose") is not None for frame in frames):
        pose = [
            (
                np.asarray(frame["pose"], dtype=float)[:13, :2]
                if frame.get("pose") is not None
                else np.full((13, 2), np.nan)
            )
            for frame in frames
        ]
    return extract_jz_features(
        landmarks,
        timestamps_ms,
        label=label or payload.get("target_label"),
        image_width=payload.get("image_width"),
        image_height=payload.get("image_height"),
        target_frames=target_frames,
        handedness=handedness if normalize_handedness else None,
        image_mirrored=image_mirrored,
        pose=pose,
    )


def _cache_path():
    return DEFAULT_TEMPLATE_DIR / f"jz_templates_sample_v{SCHEMA_VERSION}.npz"


def _default_template_path(label, *, build=False):
    shared = _cache_path()
    if build or shared.is_file():
        return shared
    labels = (label,) if label else ("J", "Z")
    existing = [
        DEFAULT_TEMPLATE_DIR / f"jz_template_{item.lower()}_v{SCHEMA_VERSION}.npz"
        for item in labels
    ]
    available = [path for path in existing if path.is_file()]
    return available[0] if len(available) == 1 else shared


def _check_report_path(output_path, input_path, template_path, manifest):
    protected = [
        template_path,
        template_path.with_suffix(".report.json"),
        input_path,
        manifest,
    ]
    if output_path.resolve() in {
        path.resolve() for path in protected if path is not None
    }:
        raise ValueError(
            "--output must differ from the input, manifest and template files"
        )


def _prepare_template(
    path,
    label,
    target_frames,
    *,
    manifest=None,
    reference_directory=None,
    reference_only=False,
    image_directory=None,
    image_fps=None,
    handedness=None,
    image_mirrored=False,
    force_rebuild=False,
    input_path=None,
):
    reused = path.is_file() and not force_rebuild
    if image_directory is not None:
        if label != "J":
            raise ValueError("--image-directory requires target label J")
        if reused:
            raise ValueError(
                "Use --rebuild-template to include images in an existing archive"
            )
    training_report = path.with_suffix(".report.json")
    if reused:
        templates = load_jz_templates(path)
        if target_frames is not None and templates["target_frames"] != target_frames:
            raise ValueError("--target-frames does not match the saved template")
        print(f"Using saved template: {path}")
    else:
        if not reference_only and manifest is None:
            raise ValueError(
                f"Template needs to be built at {path}; pass --manifest "
                "or use --reference-only"
            )
        if input_path is not None and input_path.resolve() in {
            path.resolve(),
            training_report.resolve(),
        }:
            raise ValueError("Template files must differ from the input clip")
        if reference_only:
            if reference_directory is None:
                raise ValueError("--reference-only requires a reference directory")
            if reference_directory == DEFAULT_DATASET:
                reference_directory = reference_directory / label
            templates, _ = build_reference_template_from_directory(
                reference_directory,
                path,
                label,
                target_frames=target_frames or DEFAULT_TARGET_FRAMES,
                handedness=handedness or ("auto" if image_directory is None else None),
                image_mirrored=image_mirrored,
                excluded_input=input_path,
                image_directory=image_directory,
                image_fps=image_fps,
            )
        else:
            templates = build_template_archive(
                manifest,
                path,
                target_frames=target_frames or DEFAULT_TARGET_FRAMES,
                excluded_input=input_path,
            )
        print(f"Saved template: {path}")
    if label is not None and label not in templates["labels"]:
        raise ValueError(f"Template archive has no reference for {label}: {path}")
    return templates, {
        "path": str(path),
        "available": True,
        "reused": reused,
        "labels": sorted(templates["labels"]),
        "preprocessing": templates.get("preprocessing"),
        "training_report": str(training_report) if training_report.is_file() else None,
    }


def _feature_summary(features):
    movement = {}
    for finger, track in features["movement"].items():
        movement[finger] = {
            "trajectory_shape": list(track["trajectory"].shape),
            "corner_count": track["large_turn_count"],
            "path_length_palm": track["path_length"],
            "signed_turn_radians": track["signed_turn_radians"],
            "absolute_turn_radians": track["absolute_turn_radians"],
            "endpoint": track["endpoint"].tolist(),
        }
    return {
        "version": features["feature_version"],
        "preprocessing": features["preprocessing"],
        "handshape_shape": list(features["handshape"].shape),
        "orientation_shape": list(features["orientation_sequence"].shape),
        "orientation_reference": features["orientation_delta_reference"],
        "input_frames": [
            features["segment_start_frame"],
            features["segment_end_frame"],
        ],
        "duration_seconds": features["duration_seconds"],
        "hand_coverage": features["hand_coverage"],
        "interpolated_frames": features["interpolated_frames"],
        "unobserved_frames": np.asarray(
            features.get("unobserved_frames", []), dtype=int
        ).tolist(),
        "movement": movement,
    }


def _hand_review(
    input_path, reference_video, issue, payload, points, ref, stats, output_path
):
    """Overlay both clips at the template step flagged for this component."""
    import cv2

    group = issue["cause_group"]
    sequence = (
        ref["handshape"] if group == "handshape" else ref["orientation_image_sequence"]
    )
    observed = ~np.isin(ref["source_frames"], ref.get("unobserved_frames", []))
    if not observed.any():
        raise ValueError("Reference video has no observed frames in the scoring window")
    _, _, matches = _sequence_score(
        sequence, stats[f"{group}_mean"], stats[f"{group}_std"], observed
    )
    steps = matches[issue["template_step"]]
    ref_index = int(ref["source_frames"][steps[len(steps) // 2]])
    index = issue["input_frames"][0]
    panels = []
    for path, frame_index, hand in (
        (input_path, index, payload["frames"][index]["landmarks"]),
        (reference_video, ref_index, points[ref_index]),
    ):
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, image = capture.read()
        finally:
            capture.release()
        if not ok or hand is None:
            raise ValueError(
                f"Missing frame or landmarks: {path.name}, frame {frame_index}"
            )
        h, w = image.shape[:2]
        xy = np.asarray(hand, dtype=float)[:, :2] * [w, h]
        if not np.isfinite(xy).all():
            raise ValueError(
                f"Incomplete hand landmarks: {path.name}, frame {frame_index}"
            )
        for number, pt in enumerate(xy.round().astype(int)):
            pos = tuple(map(int, pt))
            cv2.circle(image, pos, 3, (0, 220, 255), -1)
            cv2.putText(
                image, str(number), pos, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1
            )
        panel = cv2.resize(image, (max(1, round(w * 360 / h)), 360))
        cv2.putText(
            panel,
            f"{path.name} #{frame_index}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        panels.append(panel)
    preview = output_path.with_suffix(
        ".hand_review.jpg" if group == "handshape" else ".orientation_review.jpg"
    )
    if not cv2.imwrite(str(preview), np.hstack(panels)):
        raise OSError(f"Could not write {preview}")
    return {
        "issue": issue["id"],
        "code": issue["code"],
        "template_step": issue["template_step"],
        "input_frame": index,
        "reference_frame": ref_index,
        "reference_video": str(reference_video),
        "image": str(preview),
    }


def _evaluate_input(
    input_path,
    dataset_dir,
    output_path,
    label_override,
    target_frames,
    template_path=None,
    force_rebuild=False,
    *,
    handedness=None,
    manifest=None,
    reference_only=False,
    image_directory=None,
    image_fps=None,
    image_mirrored=None,
    review_reference=None,
):
    suffix = input_path.suffix.lower()
    payload = None
    if suffix == ".json":
        payload = _read_request(input_path)
        label = label_override or str(payload.get("target_label", "")).strip().upper()
        input_type = "landmark_json"
    elif suffix in VIDEO_EXTENSIONS:
        label = label_override or _label_from_path(input_path, dataset_dir)
        input_type = "video"
    else:
        raise ValueError(
            f"Unsupported input type {suffix!r}; use landmark JSON or video"
        )
    if label not in {"J", "Z"}:
        raise ValueError("Could not determine target label; use --label J or --label Z")

    effective_handedness = (
        _resolve_handedness(payload, handedness) if payload is not None else handedness
    )
    effective_image_mirrored = (
        image_mirrored
        if image_mirrored is not None
        else payload.get("image_mirrored", False) if payload is not None else False
    )
    path = template_path or (
        DEFAULT_TEMPLATE_DIR / f"jz_planar_{label.lower()}.npz"
        if reference_only
        else _default_template_path(label, build=manifest is not None or force_rebuild)
    )
    _check_report_path(output_path, input_path, path, manifest)
    landmark_json = None
    if input_type == "video":
        landmark_json = output_path.with_suffix(".landmarks.json")
        _check_report_path(landmark_json, input_path, path, manifest)
        if landmark_json.resolve() == output_path.resolve():
            raise ValueError("The landmark JSON must differ from the detector report")
    templates, cache = _prepare_template(
        path,
        label,
        target_frames,
        manifest=manifest,
        reference_directory=dataset_dir,
        reference_only=reference_only,
        image_directory=image_directory,
        image_fps=image_fps,
        handedness=handedness,
        image_mirrored=effective_image_mirrored,
        force_rebuild=force_rebuild,
        input_path=input_path,
    )
    frames = templates["target_frames"]
    normalize_handedness = templates["preprocessing"]["handedness_normalized"]
    try:
        if payload is None:
            _save_video_landmarks(
                input_path,
                landmark_json,
                label,
                effective_handedness,
                effective_image_mirrored,
                infer_handedness=normalize_handedness,
            )
            print(f"Landmark JSON: {landmark_json}")
            payload = _read_request(landmark_json)
        features = _extract_json_features(
            payload,
            frames,
            label=label,
            handedness=effective_handedness,
            image_mirrored=effective_image_mirrored,
            normalize_handedness=normalize_handedness,
        )
    except TrackingError as exc:
        summary = None
        detection = {
            "status": "retry",
            "reason": "tracking_error",
            "detail": str(exc),
            "message": RETRY,
            "score": None,
            "learner_feedback": [],
        }
    else:
        summary = _feature_summary(features)
        if normalize_handedness and (summary["preprocessing"]["handedness"] is None):
            raise ValueError(
                "The J/Z template requires handedness. Supply --handedness Left or Right."
            )
        detection = detect_jz_errors(features, label, templates)
    report = {
        "input": str(input_path),
        "input_type": input_type,
        "target_label": label,
        "template_cache": cache,
        "detection": detection,
        "features": summary,
    }
    if landmark_json is not None:
        report["landmark_json"] = str(landmark_json)
    if summary is not None:
        first, last = summary["input_frames"]
        clip_frames = payload["frames"]
        report["scoring_window"] = {
            "finger": "pinky" if label == "J" else "index",
            "landmark_index": int(features["landmark_index"]),
            "input_frames": [first, last],
            "timestamp_ms": [clip_frames[i]["timestamp_ms"] for i in (first, last)],
            "frames_before": first,
            "frames_after": len(clip_frames) - last - 1,
        }
    if detection["status"] == "retry":
        report["feedback"] = detection.copy()
    elif detection.get("learner_feedback") is not None:
        report["feedback"] = {
            "label": label,
            "status": "ok",
            "feedback_mode": "reference_only",
            "score": detection["planar_reference_score"],
            "learner_feedback": detection["learner_feedback"],
            "quality": detection["quality"],
        }
        report["timing_review"] = {
            "reference_steps": np.asarray(
                templates["labels"][label]["stroke_marks"]
            ).tolist(),
            "reference_step_count": frames,
            "displayed_rhythm_warnings": [
                {
                    **item,
                    "timestamp_ms": [
                        payload["frames"][i]["timestamp_ms"]
                        for i in item["input_frames"]
                    ],
                }
                for item in detection["learner_feedback"]
                if item.get("kind") == "rhythm"
            ],
        }
    if review_reference is not None:
        ref = None
        for group, key in (
            ("handshape", "hand_review"),
            ("orientation", "orientation_review"),
        ):
            issue = next(
                (i for i in detection.get("issues", []) if i["cause_group"] == group),
                None,
            )
            if issue is None or input_type != "video":
                report[key] = {
                    "status": "unavailable",
                    "reason": f"requires_video_and_{group}_issue",
                }
                continue
            if (
                group == "orientation"
                and detection["measurements"]["orientation_reference"] == "shoulders"
            ):
                report[key] = {
                    "status": "unavailable",
                    "reason": "reference_video_has_no_shoulder_landmarks",
                }
                continue
            try:
                if ref is None:
                    points, timestamps, options = _reference_landmarks(
                        review_reference, label
                    )
                    ref = extract_jz_features(
                        points,
                        timestamps,
                        label=label,
                        target_frames=templates["target_frames"],
                        **features["preprocessing"],
                        **options,
                    )
                report[key] = _hand_review(
                    input_path,
                    review_reference,
                    issue,
                    payload,
                    points,
                    ref,
                    templates["labels"][label],
                    output_path,
                )
            except (ValueError, OSError) as exc:
                report[key] = {"status": "unavailable", "reason": str(exc)}
    _write_report(output_path, report)
    return report


def _write_report(output_path, report):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Test J/Z deviation detection with a landmark JSON or video."
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Evaluate held-out signers and report displayed warning rates (default manifest: j_signers.json).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input landmark JSON or video (default: select by DEFAULT_TEST_VIDEO_INDEX).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Dataset root used to infer the target label from a video path.",
    )
    parser.add_argument(
        "--label",
        choices=("J", "Z", "j", "z"),
        help="Target label for scoring or checking a saved template.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON report destination. Video landmarks are saved beside it as *.landmarks.json.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        help=f"Template archive (defaults under {DEFAULT_TEMPLATE_DIR.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="J/Z training manifest for errors.jz_sample when creating a template.",
    )
    parser.add_argument(
        "--rebuild-template",
        action="store_true",
        help="Rebuild the archive from --manifest or --reference-only data.",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Build an uncalibrated single-label template from videos in --dataset.",
    )
    parser.add_argument(
        "--image-directory",
        type=Path,
        help="SignAlphaSet J image root to include with --reference-only.",
    )
    parser.add_argument(
        "--image-fps",
        type=float,
        help="FPS used to extract frames in --image-directory.",
    )
    parser.add_argument(
        "--template-only",
        action="store_true",
        help="Build or verify a template without scoring an input clip.",
    )
    parser.add_argument(
        "--handedness",
        choices=("Left", "Right"),
        help="Physical hand used; inferred for video when the template requires it.",
    )
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument(
        "--image-mirrored",
        dest="image_mirrored",
        action="store_true",
        help="Input image coordinates came from a horizontally mirrored image.",
    )
    mirror_group.add_argument(
        "--image-unmirrored",
        dest="image_mirrored",
        action="store_false",
        help="Input image coordinates came from an unmirrored image.",
    )
    parser.set_defaults(image_mirrored=None)
    parser.add_argument(
        "--target-frames",
        type=int,
        help=f"Number of frames for a new template (default {DEFAULT_TARGET_FRAMES}).",
    )
    parser.add_argument(
        "--review-reference",
        type=Path,
        help="Same-sign reference video with matching hand and mirror convention for handshape and orientation reviews.",
    )
    args = parser.parse_args(argv)

    input_path = args.input.resolve() if args.input else None
    dataset_dir = args.dataset.resolve()
    output_path = (
        args.output.resolve() if args.output else OUTPUT_DIR / "template_report.json"
    )
    template_path = args.template.resolve() if args.template else None
    label = args.label.upper() if args.label else None
    manifest = args.manifest.resolve() if args.manifest else None
    if args.loso:
        if (
            input_path
            or template_path
            or args.template_only
            or args.reference_only
            or args.rebuild_template
            or label
            or args.image_directory
            or args.image_fps
            or args.review_reference
            or args.handedness
            or args.image_mirrored is not None
        ):
            parser.error("--loso accepts --manifest, --target-frames and --output")
        frames = (
            args.target_frames
            if args.target_frames is not None
            else DEFAULT_TARGET_FRAMES
        )
        if frames < 12:
            parser.error("--target-frames must be at least 12")
        manifest = manifest or DEFAULT_TEMPLATE_DIR / "j_signers.json"
        output_path = (
            args.output.resolve()
            if args.output
            else OUTPUT_DIR / "loso_warning_rates.json"
        )
        if output_path == manifest or output_path.suffix.lower() != ".json":
            parser.error(
                "--output must be a JSON report distinct from the signer manifest"
            )
        try:
            samples = load_samples(manifest, frames)
            if any(
                (manifest.parent / sample["clip"]).resolve() == output_path
                for sample in samples
            ):
                parser.error("--output must differ from the input clips")
            _, evaluation = train_and_evaluate(samples)
            _write_report(output_path, evaluation)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print("Label  Held-out signer  Warning type  Warned/scored  Retry  Rate")
        for row in evaluation["warning_rates_by_type"]:
            rate = row["displayed_warning_rate"]
            percent = "n/a" if rate is None else f"{rate:.1%}"
            print(
                f"{row['label']}  {row['held_out_signer'] or '(all)'}  {row['warning_type']}  "
                f"{row['clips_warned']}/{row['scored_clips']}  {row['retry_clips']}  {percent}"
            )
        print(f"JSON report: {output_path}")
        return 0
    # Without a manifest or an explicit archive, build/reuse a reference for
    # this label from raw/video/<label>, independently of older shared archives.
    if manifest is None and template_path is None:
        args.reference_only = True
    if args.image_directory is not None and not args.reference_only:
        parser.error("--image-directory requires --reference-only")
    if (args.image_directory is None) != (args.image_fps is None):
        parser.error("--image-directory and --image-fps must be used together")
    if args.image_directory is not None and template_path is None:
        parser.error("--image-directory requires --template for the mixed archive")
    if args.reference_only and manifest is not None:
        parser.error("--reference-only cannot be combined with --manifest")
    if template_path is not None and template_path.suffix.lower() != ".npz":
        parser.error("--template must have a .npz extension")
    if args.target_frames is not None and args.target_frames < 12:
        parser.error("--target-frames must be at least 12")

    try:
        if args.template_only:
            if args.reference_only and label is None:
                parser.error("--reference-only requires --label J or --label Z")
            path = template_path or (
                DEFAULT_TEMPLATE_DIR / f"jz_planar_{label.lower()}.npz"
                if args.reference_only
                else _default_template_path(
                    label, build=manifest is not None or args.rebuild_template
                )
            )
            _check_report_path(output_path, input_path, path, manifest)
            _, cache = _prepare_template(
                path,
                label,
                args.target_frames,
                manifest=manifest,
                reference_directory=dataset_dir,
                reference_only=args.reference_only,
                image_directory=args.image_directory,
                image_fps=args.image_fps,
                handedness=args.handedness,
                image_mirrored=args.image_mirrored or False,
                force_rebuild=args.rebuild_template,
                input_path=input_path,
            )
            _write_report(output_path, {"status": "ok", "template_cache": cache})
            print(f"JSON report: {output_path}")
            return 0

        if input_path is None:
            label = label or "J"
            test_dir = DEFAULT_DATASET / "test" / f"{label}_test"
            if not test_dir.is_dir():
                test_dir = DEFAULT_DATASET.parent / "test" / f"{label}_test"
            inputs = sorted(
                p
                for p in test_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not inputs:
                parser.error(f"No test videos found in {test_dir}")
            if not 0 <= DEFAULT_TEST_VIDEO_INDEX < len(inputs):
                parser.error(
                    f"DEFAULT_TEST_VIDEO_INDEX must be 0..{len(inputs) - 1} for {test_dir}"
                )
            input_path = inputs[DEFAULT_TEST_VIDEO_INDEX]
            print(
                f"Selected test video [{DEFAULT_TEST_VIDEO_INDEX}]: {input_path.name}"
            )
        if not input_path.is_file():
            parser.error(f"Input file does not exist: {input_path}")
        if args.output is None:
            prefix = label or _label_from_path(input_path, dataset_dir)
            name = f"{prefix}_{input_path.stem}" if prefix else input_path.stem
            output_path = OUTPUT_DIR / f"{name}.error_detection.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = _evaluate_input(
            input_path,
            dataset_dir,
            output_path,
            label,
            args.target_frames,
            template_path,
            args.rebuild_template,
            handedness=args.handedness,
            manifest=manifest,
            reference_only=args.reference_only,
            image_directory=args.image_directory,
            image_fps=args.image_fps,
            image_mirrored=args.image_mirrored,
            review_reference=args.review_reference,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"JSON report: {output_path}")
    if "scoring_window" in report:
        window = report["scoring_window"]
        first, last = window["input_frames"]
        print(
            f"{report['target_label']} ({window['finger']}): input frames {first}..{last}, "
            f"{window['frames_after']} trailing frames outside window"
        )
    return 0 if report["detection"]["status"] == "ok" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "Interrupted. Completed J/Z landmark caches can be reused on the next run.",
            file=sys.stderr,
        )
        raise SystemExit(130) from None
