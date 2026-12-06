"""Build per-label templates and score held-out PopSign attempts."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# finish_test.py is in testing/finish_test/, so the project root is two
# directory levels above its parent: hmi-asl-model-api/
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.gesturesign_features import landmarks as lm
from errors.error_detection_dynamic import (
    SCHEMA_VERSION_V2,
    load_templates,
)
from errors.feature_sample import (
    InsufficientHandDataError,
    build_dynamic_templates,
    fit_bad_rmse,
    make_feature_sample,
    save_templates,
)
from features.landmark_extraction import extract_video_landmarks
from testing.popsign_scoring import (
    TEMPLATE_AGGREGATION_METHOD,
    detect_sample as _detect_sample,
    load_scoring_calibration,
    print_replay_scores,
)

# PopSign videos are separated into two groups under dataset/raw:
#   dataset/raw/video/<label>/      -> videos used to build the template
#   dataset/raw/test/<label>_test/  -> held-out videos used only for testing
DATASET_ROOT = ROOT / "dataset" / "raw"
TEMPLATE_VIDEO_ROOT = DATASET_ROOT / "video"
TEST_VIDEO_ROOT = DATASET_ROOT / "test"
TESTING_ROOT = DATASET_ROOT / "test"
DEFAULT_TARGET_LABEL = "FINISH"
DEFAULT_TEST_VIDEO_INDEX = 0
DEFAULT_TOP_K = 5
# Stems of intentionally incorrect attempts with saved .landmarks.json files.
# Keep the clips used for evaluation out of this list.
# Temporary negative examples: wrong-sign clips stored as landmark replays.
BAD_CALIBRATION_CLIPS = ["tuyen4", "thankyou2"]
TARGET_FRAMES = 32
TEMPLATE_METHOD = "popsign_all_clips_v6_body_scaled_anchor_class"
DEFAULT_IMAGE_MIRRORED = False
POPSIGN_PREPROCESS_OPTIONS = {
    "max_gap": 8,
    "motion_threshold": 0.1,
    "max_missing_ratio": 0.7,
}


@dataclass(frozen=True)
class DatasetPaths:
    label: str
    video_dir: Path
    test_video_dir: Path
    test_output_dir: Path
    template_path: Path
    template_metadata_path: Path
    clips_path: Path
    clips_metadata_path: Path


def _paths_for_label(label):
    normalized = str(label).strip().upper()
    if not normalized or not normalized.isascii() or not normalized.isalpha():
        raise ValueError("Label must contain ASCII letters only")
    slug = normalized.lower()
    return DatasetPaths(
        label=normalized,
        video_dir=TEMPLATE_VIDEO_ROOT / slug,
        test_video_dir=TEST_VIDEO_ROOT / f"{slug}_test",
        test_output_dir=TESTING_ROOT / f"{slug}_test_output",
        template_path=TESTING_ROOT / f"popsign_{slug}_template_v2.npz",
        template_metadata_path=TESTING_ROOT / f"popsign_{slug}_template_metadata.json",
        clips_path=TESTING_ROOT / f"popsign_{slug}_landmarks.npz",
        clips_metadata_path=TESTING_ROOT / f"popsign_{slug}_landmarks.json",
    )


# Backward-compatible aliases for the original HELLO replay helper.
_DEFAULT_PATHS = _paths_for_label(DEFAULT_TARGET_LABEL)
VIDEO_DIR = _DEFAULT_PATHS.video_dir
TEST_VIDEO_DIR = _DEFAULT_PATHS.test_video_dir
TEST_OUTPUT_DIR = _DEFAULT_PATHS.test_output_dir
TEMPLATE_PATH = _DEFAULT_PATHS.template_path
TEMPLATE_METADATA_PATH = _DEFAULT_PATHS.template_metadata_path
POPSIGN_CLIPS_PATH = _DEFAULT_PATHS.clips_path
POPSIGN_CLIPS_METADATA_PATH = _DEFAULT_PATHS.clips_metadata_path
REPETITIONS_PATH = POPSIGN_CLIPS_PATH
REPETITIONS_METADATA_PATH = POPSIGN_CLIPS_METADATA_PATH


REPLAY_LANDMARK_GROUPS = (
    ("face", lm.FACE_START, lm.N_FACE),
    ("left_hand", lm.LEFT_HAND_START, lm.N_HAND),
    ("pose", lm.POSE_START, lm.N_POSE),
    ("right_hand", lm.RIGHT_HAND_START, lm.N_HAND),
)


def _save_video_replay(video_path, replay_path, target_label, image_mirrored):
    frames, fps, width, height = extract_video_landmarks(
        video_path, image_mirrored=image_mirrored
    )
    samples = []
    for frame in frames:
        sample = {}
        for group, start, count in REPLAY_LANDMARK_GROUPS:
            points = frame[start : start + count]
            valid = np.isfinite(points).all(axis=1)
            sample[group] = (
                [
                    point.tolist() if detected else None
                    for point, detected in zip(points, valid)
                ]
                if valid.any()
                else None
            )
        samples.append(sample)

    replay = {
        "client_attempt_id": video_path.stem,
        "source_video": video_path.relative_to(ROOT).as_posix(),
        "target_label": target_label,
        "image_mirrored": image_mirrored,
        "fps": fps,
        "image_width": width,
        "image_height": height,
        "frames": samples,
    }
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(json.dumps(replay, allow_nan=False) + "\n", encoding="utf-8")


def _replay_landmarks(replay):
    if not isinstance(replay, dict):
        raise ValueError("Replay JSON must contain a JSON object")

    points = replay.get("points")
    clips = replay.get("clips")
    if isinstance(points, list) and isinstance(clips, list) and clips:
        clip = clips[0]
        if not isinstance(clip, dict):
            raise ValueError("Replay clip must be an object")
        samples = clip.get("frames")
        if not isinstance(samples, list) or not samples:
            raise ValueError("Replay clip must contain at least one frame")

        frames = []
        for frame_index, sample in enumerate(samples):
            if not isinstance(sample, list) or len(sample) != len(points) * 2:
                value_count = len(sample) if isinstance(sample, list) else "invalid"
                raise ValueError(
                    f"Replay frame {frame_index} has {value_count} values; "
                    f"expected {len(points) * 2}"
                )
            frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
            for point_index, (x, y) in zip(points, zip(sample[::2], sample[1::2])):
                if (
                    not isinstance(point_index, int)
                    or not 0 <= point_index < lm.N_POINTS
                ):
                    raise ValueError(
                        f"Replay contains invalid landmark index: {point_index}"
                    )
                if x is not None and y is not None:
                    frame[point_index] = (float(x), float(y), 0.0)
            frames.append(frame)
        return np.stack(frames), clip

    samples = replay.get("frames")
    if not isinstance(samples, list) or not samples:
        raise ValueError(
            "Replay JSON must contain either points and clips or word-request frames"
        )

    fps = replay.get("fps")
    label = replay.get("target_label")
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("Word replay must contain a positive finite fps")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Word replay must contain a non-empty target_label")

    frames = []
    for frame_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"Word replay frame {frame_index} must be an object")
        frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
        for group, start, count in REPLAY_LANDMARK_GROUPS:
            landmarks = sample.get(group)
            if landmarks is None:
                continue
            if not isinstance(landmarks, list) or len(landmarks) != count:
                raise ValueError(
                    f"Word replay frame {frame_index} {group} must contain "
                    f"{count} landmarks"
                )
            for point_index, point in enumerate(landmarks):
                if point is None:
                    continue
                if not isinstance(point, (list, tuple)) or len(point) != 3:
                    raise ValueError(
                        f"Word replay frame {frame_index} {group}[{point_index}] "
                        "must be null or an [x, y, z] coordinate"
                    )
                coordinates = np.asarray(point, dtype=np.float32)
                if not np.isfinite(coordinates).all():
                    raise ValueError(
                        f"Word replay frame {frame_index} {group}[{point_index}] "
                        "contains a non-finite coordinate"
                    )
                frame[start + point_index] = coordinates
        frames.append(frame)

    clip = {
        "id": replay.get("client_attempt_id", "word_request"),
        "sign": label,
        "fps": float(fps),
    }
    return np.stack(frames), clip


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _apply_motion_review_policy(detection):
    components = detection.get("components", {})
    candidates = [
        item
        for item in detection.get("review_candidates", [])
        if item.get("component") in {"movement", "trajectory"}
    ]
    strong = [
        item
        for item in candidates
        if float(item.get("geometric_threshold") or 0) > 0
        and abs(float(item.get("delta") or 0))
        >= 3.0 * float(item["geometric_threshold"])
    ]
    trajectories = [
        item for item in candidates if item.get("component") == "trajectory"
    ]
    velocity_or_timing = [
        item for item in candidates if item.get("component") == "movement"
    ]
    corroborated = []
    for path_item in trajectories:
        step = path_item.get("time_step")
        if int(path_item.get("observed_consecutive_frames", 0)) < 4 or step is None:
            continue
        peers = [
            item
            for item in velocity_or_timing
            if (
                "__phase_time__" in item.get("feature", "")
                and float(item.get("geometric_threshold") or 0) > 0
                and abs(float(item.get("delta") or 0))
                >= 3.0 * float(item["geometric_threshold"])
            )
            or (
                item.get("time_step") is not None
                and abs(int(item["time_step"]) - int(step)) <= 5
            )
        ]
        if peers:
            corroborated.extend([path_item, *peers])
    for item in corroborated:
        item["cross_signal_corroboration"] = True
        item["status"] = "possible_error"
        item["reason"] = "cross_signal_motion_corroboration"

    caps = []
    for group in ("movement", "trajectory"):
        component = components.get(group)
        group_confirmed = [
            item for item in corroborated if item.get("component") == group
        ]
        group_strong = [item for item in strong if item.get("component") == group]
        if not component or not (group_confirmed or group_strong):
            continue
        cap = 60.0 if group_confirmed else 70.0
        caps.append(cap)
        component["score"] = min(float(component.get("score", cap)), cap)
        component["motion_evidence_score_cap"] = cap
        if group_confirmed:
            component["status"] = "possible_error"
            component["confirmed_features"] = sorted(
                {item["feature"] for item in group_confirmed}
            )
        else:
            component["status"] = "different_but_acceptable"
            component["fit_confidence"] = "low"
            component.setdefault("review_reasons", []).append("strong_motion_deviation")

    if corroborated:
        detection["status"] = "possible_error"
    if caps and isinstance(detection.get("score"), (int, float)):
        detection["score"] = min(detection["score"], min(caps))
    for profile in detection.get("scoring_profiles", []):
        if caps and isinstance(profile.get("score"), (int, float)):
            profile["score"] = min(profile["score"], min(caps))
    return detection


def _make_replay_sample(
    frames,
    clip,
    image_width,
    image_height,
    *,
    assumed_dimensions,
    target_label=None,
):
    label = (
        clip.get("sign")
        or clip.get("label")
        or clip.get("target_label")
        or target_label
    )
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Replay clip must identify its target label")
    if target_label is not None and label.strip().upper() != target_label.upper():
        raise ValueError(
            f"Replay label {label!r} does not match requested target {target_label!r}"
        )
    sample = make_feature_sample(
        frames,
        fps=float(clip["fps"]),
        label=label.strip().upper(),
        signer_id=str(clip.get("id", "replay")),
        target_frames=TARGET_FRAMES,
        image_width=image_width,
        image_height=image_height,
        preprocess_options=POPSIGN_PREPROCESS_OPTIONS,
        schema_version=SCHEMA_VERSION_V2,
    )
    sample["image_dimensions"] = {
        "width": image_width,
        "height": image_height,
        "aspect_ratio": round(float(image_width / image_height), 4),
        "assumed": assumed_dimensions,
    }
    return sample


def _detect_replay(
    frames,
    clip,
    templates,
    image_width,
    image_height,
    *,
    assumed_dimensions=True,
    calibration=None,
    top_k=DEFAULT_TOP_K,
    target_label=None,
):
    sample = _make_replay_sample(
        frames,
        clip,
        image_width,
        image_height,
        assumed_dimensions=assumed_dimensions,
        target_label=target_label,
    )
    return _detect_sample(sample, templates, calibration, top_k)


def _popsign_video_paths(paths):
    return sorted(path for path in paths.video_dir.glob("*.mp4") if path.is_file())


def _signer_id_from_path(video_path, target_label):
    parts = video_path.stem.split("-", 2)
    if len(parts) < 2 or not parts[0] or parts[1].lower() != target_label.lower():
        raise ValueError(
            f"PopSign filename must start with '<signer>-{target_label}-': {video_path}"
        )
    return parts[0]


def _make_popsign_sample(frames, record, target_label):
    sample = make_feature_sample(
        frames,
        fps=record["fps"],
        label=target_label,
        signer_id=record["signer_id"],
        handedness=record.get("handedness"),
        target_frames=TARGET_FRAMES,
        image_width=record["image_width"],
        image_height=record["image_height"],
        preprocess_options=POPSIGN_PREPROCESS_OPTIONS,
        schema_version=SCHEMA_VERSION_V2,
    )
    sample["source_video"] = record["video"]
    sample["array_key"] = record["array_key"]
    sample["image_dimensions"] = {
        "width": record["image_width"],
        "height": record["image_height"],
        "aspect_ratio": round(float(record["image_width"] / record["image_height"]), 4),
        "assumed": False,
    }
    return sample


def _save_popsign_clips(records, paths):
    arrays = {}
    clips = []
    for index, record in enumerate(records):
        array_key = f"frames_{index:04d}"
        arrays[array_key] = record["frames"]
        clips.append(
            {
                "array_key": array_key,
                "video": record["video"],
                "signer_id": record["signer_id"],
                "handedness": record["handedness"],
                "image_mirrored": record["image_mirrored"],
                "label": paths.label,
                "repetition": 1,
                "start_frame": 0,
                "end_frame": len(record["frames"]),
                "source_frame_count": len(record["frames"]),
                "fps": record["fps"],
                "image_width": record["image_width"],
                "image_height": record["image_height"],
            }
        )
    np.savez_compressed(paths.clips_path, **arrays)
    paths.clips_metadata_path.write_text(
        json.dumps(
            {
                "method": TEMPLATE_METHOD,
                "target_label": paths.label,
                "image_mirrored": records[0]["image_mirrored"],
                "clips": clips,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _save_template_metadata(
    paths,
    video_dimensions,
    video_paths,
    template_sample_count,
    template_video_count,
    template_signer_count,
    image_mirrored,
):
    paths.template_metadata_path.write_text(
        json.dumps(
            {
                "method": TEMPLATE_METHOD,
                "target_label": paths.label,
                "schema_version": SCHEMA_VERSION_V2,
                "target_frames": TARGET_FRAMES,
                "video_dimensions": _jsonable(video_dimensions),
                "video_paths": [str(path.relative_to(ROOT)) for path in video_paths],
                "source_video_count": len(video_paths),
                "template_video_count": template_video_count,
                "template_sample_count": template_sample_count,
                "template_signer_count": template_signer_count,
                "aggregation_method": TEMPLATE_AGGREGATION_METHOD,
                "image_mirrored": image_mirrored,
                "preprocess_options": POPSIGN_PREPROCESS_OPTIONS,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _has_popsign_template(video_paths, paths, image_mirrored):
    if not (
        paths.template_path.is_file()
        and paths.template_metadata_path.is_file()
        and paths.clips_path.is_file()
        and paths.clips_metadata_path.is_file()
    ):
        return False
    metadata = json.loads(paths.template_metadata_path.read_text(encoding="utf-8"))
    clips_metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
    return (
        metadata.get("method") == TEMPLATE_METHOD
        and metadata.get("target_label") == paths.label
        and metadata.get("schema_version") == SCHEMA_VERSION_V2
        and metadata.get("target_frames") == TARGET_FRAMES
        and metadata.get("aggregation_method") == TEMPLATE_AGGREGATION_METHOD
        and metadata.get("image_mirrored") is image_mirrored
        and metadata.get("preprocess_options") == POPSIGN_PREPROCESS_OPTIONS
        and metadata.get("video_paths")
        == [str(path.relative_to(ROOT)) for path in video_paths]
        and clips_metadata.get("method") == TEMPLATE_METHOD
        and clips_metadata.get("target_label") == paths.label
        and clips_metadata.get("image_mirrored") is image_mirrored
    )


def _load_cached_popsign_samples(video_paths, paths, image_mirrored):
    if not (
        paths.template_metadata_path.is_file()
        and paths.clips_path.is_file()
        and paths.clips_metadata_path.is_file()
    ):
        return None

    template_metadata = json.loads(
        paths.template_metadata_path.read_text(encoding="utf-8")
    )
    clips_metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
    expected_videos = [str(path.relative_to(ROOT)) for path in video_paths]
    clips = clips_metadata.get("clips", [])
    cached_videos = [clip.get("video") for clip in clips]
    if not (
        template_metadata.get("method") == TEMPLATE_METHOD
        and template_metadata.get("target_label") == paths.label
        and template_metadata.get("video_paths") == expected_videos
        and template_metadata.get("image_mirrored") is image_mirrored
        and clips_metadata.get("method") == TEMPLATE_METHOD
        and clips_metadata.get("target_label") == paths.label
        and clips_metadata.get("image_mirrored") is image_mirrored
        and clips
        and len(clips) == template_metadata.get("template_video_count")
        and all(video in expected_videos for video in cached_videos)
    ):
        return None

    records = []
    samples = []
    with np.load(paths.clips_path, allow_pickle=False) as archive:
        for clip in clips:
            record = dict(clip)
            record["frames"] = archive[record["array_key"]]
            record["image_mirrored"] = image_mirrored
            try:
                sample = _make_popsign_sample(record["frames"], record, paths.label)
            except InsufficientHandDataError:
                continue
            records.append(record)
            samples.append(sample)
    if not samples:
        return None
    return records, samples


def _load_scoring_calibration(
    paths, templates, *, plot_candidate=None, candidate_label="unlabelled attempt"
):
    return load_scoring_calibration(
        paths,
        templates,
        _make_popsign_sample,
        template_method=TEMPLATE_METHOD,
        target_frames=TARGET_FRAMES,
        plot_candidate=plot_candidate,
        candidate_label=candidate_label,
    )


def _apply_bad_calibration(templates, baselines, test_video, paths):
    bad_samples = []
    for stem in dict.fromkeys(BAD_CALIBRATION_CLIPS):
        if stem == test_video.stem:
            continue
        path = paths.test_output_dir / f"{stem}.landmarks.json"
        replay = json.loads(path.read_text(encoding="utf-8-sig"))
        frames, clip = _replay_landmarks(replay)
        # Calibration clips are evaluated against the template currently being
        # built. Older replay files may still contain a label such as HELLO;
        # normalize both supported label fields to the current target label.
        clip = dict(clip)
        clip["sign"] = paths.label
        clip["target_label"] = paths.label
        bad_samples.append(
            _make_replay_sample(
                frames,
                clip,
                replay["image_width"],
                replay["image_height"],
                assumed_dimensions=False,
                target_label=paths.label,
            )
        )
    return fit_bad_rmse(bad_samples, templates, baselines)


def _available_labels():
    labels = []
    if not DATASET_ROOT.is_dir():
        return labels
    for video_dir in sorted(DATASET_ROOT.iterdir()):
        if not video_dir.is_dir() or video_dir.name.endswith("_test"):
            continue
        test_dir = DATASET_ROOT / f"{video_dir.name}_test"
        if (
            video_dir.name.isascii()
            and video_dir.name.isalpha()
            and any(video_dir.glob("*.mp4"))
            and test_dir.is_dir()
            and any(test_dir.glob("*.mp4"))
        ):
            labels.append(video_dir.name.upper())
    return labels


def _run_label(paths, test_video_index, top_k, image_mirrored):
    test_videos = sorted(
        path for path in paths.test_video_dir.glob("*.mp4") if path.is_file()
    )
    if not test_videos:
        raise FileNotFoundError(f"No MP4 clips found in {paths.test_video_dir}")
    if not 0 <= test_video_index < len(test_videos):
        raise ValueError(
            f"Test video index for {paths.label} must be between 0 and "
            f"{len(test_videos) - 1}"
        )
    test_video = test_videos[test_video_index]
    paths.test_output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = paths.test_output_dir / f"{test_video.stem}.landmarks.json"
    output_path = paths.test_output_dir / f"{test_video.stem}.error_detection.json"

    video_paths = _popsign_video_paths(paths)
    if _has_popsign_template(video_paths, paths, image_mirrored):
        templates = load_templates(paths.template_path)
        if int(templates["schema_version"]) != SCHEMA_VERSION_V2:
            raise ValueError(
                f"{paths.template_path} must use feature schema v{SCHEMA_VERSION_V2}"
            )
        if int(templates["target_frames"]) != TARGET_FRAMES:
            raise ValueError(
                f"{paths.template_path} must use target_frames={TARGET_FRAMES}"
            )
        if paths.label not in [str(label) for label in templates["labels"].tolist()]:
            raise ValueError(
                f"{paths.template_path} does not contain a {paths.label} template"
            )
        template_metadata = json.loads(
            paths.template_metadata_path.read_text(encoding="utf-8")
        )
        if int(np.asarray(templates["sample_counts"]).sum()) != int(
            template_metadata["template_sample_count"]
        ):
            raise ValueError(
                f"{paths.template_path} sample count does not match its metadata"
            )
        if int(np.asarray(templates["signer_counts"]).sum()) != int(
            template_metadata["template_signer_count"]
        ):
            raise ValueError(
                f"{paths.template_path} signer count does not match its metadata"
            )
    else:
        if not video_paths:
            raise FileNotFoundError(f"No PopSign MP4 clips found in {paths.video_dir}")
        cached_samples = _load_cached_popsign_samples(
            video_paths, paths, image_mirrored
        )
        if cached_samples is None:
            training_samples = []
            clip_records = []
            for video_path in video_paths:
                frames, fps, width, height = extract_video_landmarks(
                    video_path, image_mirrored=image_mirrored
                )
                record = {
                    "array_key": f"frames_{len(clip_records):04d}",
                    "video": str(video_path.relative_to(ROOT)),
                    "signer_id": _signer_id_from_path(video_path, paths.label),
                    "fps": fps,
                    "image_width": width,
                    "image_height": height,
                    "frames": frames,
                    "image_mirrored": image_mirrored,
                }
                try:
                    sample = _make_popsign_sample(frames, record, paths.label)
                except InsufficientHandDataError as exc:
                    print(f"Skipping {video_path.name}: {exc}")
                    continue
                record["handedness"] = sample["handedness"]
                clip_records.append(record)
                training_samples.append(sample)
            _save_popsign_clips(clip_records, paths)
        else:
            clip_records, training_samples = cached_samples

        if not training_samples:
            raise ValueError(
                f"No usable hand-landmark samples were found in {paths.video_dir}"
            )

        templates = build_dynamic_templates(
            training_samples,
            target_frames=TARGET_FRAMES,
            schema_version=SCHEMA_VERSION_V2,
        )
        save_templates(paths.template_path, templates)
        template_video_dimensions = [
            (record["image_width"], record["image_height"]) for record in clip_records
        ]
        _save_template_metadata(
            paths,
            template_video_dimensions,
            video_paths,
            int(np.asarray(templates["sample_counts"]).sum()),
            len(clip_records),
            int(np.asarray(templates["signer_counts"]).sum()),
            image_mirrored,
        )
        template_metadata = json.loads(
            paths.template_metadata_path.read_text(encoding="utf-8")
        )

    _save_video_replay(test_video, replay_path, paths.label, image_mirrored)
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    replay_frames, clip = _replay_landmarks(replay)
    replay_sample = _make_replay_sample(
        replay_frames,
        clip,
        replay["image_width"],
        replay["image_height"],
        assumed_dimensions=False,
        target_label=paths.label,
    )
    calibration = _apply_bad_calibration(
        templates,
        _load_scoring_calibration(
            paths,
            templates,
            plot_candidate=replay_sample,
            candidate_label=test_video.stem,
        ),
        test_video,
        paths,
    ).get(paths.label)
    if calibration:
        for component in ("movement", "trajectory"):
            baseline = calibration.get(component)
            if baseline:
                print(
                    f"[{paths.label}] baseline {component}: "
                    f"base_rmse={baseline.get('base_rmse'):.4f}, "
                    f"p90_rmse={baseline.get('p90_rmse'):.4f}, "
                    f"expected_outlier_rate={baseline.get('expected_outlier_rate'):.4f}"
                )
    detection = _detect_sample(replay_sample, templates, calibration, top_k)
    trajectory = detection.get("components", {}).get("trajectory", {})
    alignment = trajectory.get("alignment_diagnostics", {})
    if alignment:
        print(
            f"[{paths.label}] trajectory comparison="
            f"{trajectory.get('comparison')} "
            f"band_ratio={alignment.get('band_ratio')} "
            f"constrained_dtw_distance={alignment.get('constrained_dtw_distance')} "
            f"score={trajectory.get('score')}"
        )
    for group in ("trajectory", "movement"):
        component = detection["components"].get(group, {})
        fit_key = (
            "trajectory_path_fit" if group == "trajectory" else "movement_velocity_fit"
        )
        landmark_fit = component.get(fit_key)
        if landmark_fit:
            print(
                f"[{paths.label}] {group} landmark_score={landmark_fit['score']:.1f} "
                f"before_motion={landmark_fit['score_before_motion_comparison']:.1f} "
                f"component_score={component['score']}"
            )
        phase = component.get("wrist_phase_fit")
        if phase:
            directional_phases = sum(p["direction_reliable"] for p in phase["phases"])
            print(
                f"[{paths.label}] {group} wrist phase {phase['phase']}/{phase['phase_count']} "
                f"distance={phase['distance']:.4f} tolerance={phase['applied_tolerance']:.4f} "
                f"directional_phases={directional_phases}/{len(phase['phases'])} "
                f"envelope_score={phase['envelope_score']:.1f} "
                f"wrist_sequence_score={phase['score']:.1f} component_score={component['score']}"
            )
    output = {
        "template": str(paths.template_path.relative_to(ROOT)),
        "template_summary": {
            "source_video_count": template_metadata["source_video_count"],
            "template_video_count": template_metadata["template_video_count"],
            "template_sample_count": template_metadata["template_sample_count"],
            "template_signer_count": template_metadata["template_signer_count"],
        },
        "scoring_calibration": calibration,
        "trajectory_scoring": {
            "comparison": trajectory.get("comparison"),
            "alignment_diagnostics": alignment,
            "wrist_phase_fit": trajectory.get("wrist_phase_fit"),
            "trajectory_path_fit": trajectory.get("trajectory_path_fit"),
        },
        "replay": [
            {
                "source": replay_path.relative_to(ROOT).as_posix(),
                "source_video": replay["source_video"],
                "clip_id": clip["id"],
                "scenario": "video_dimensions",
                "error_detection": detection,
            },
        ],
    }

    output_path.write_text(
        json.dumps(
            _jsonable(output),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[{paths.label}] Landmark JSON: {replay_path}")
    print_replay_scores(
        paths.label, output_path, output["replay"][0]["error_detection"]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build per-label ASL templates and score held-out attempts."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--label",
        help="One ASCII-letter label to evaluate (default: HELLO)",
    )
    selection.add_argument(
        "--all-labels",
        action="store_true",
        help="Evaluate labels that have both training and *_test PopSign folders",
    )
    parser.add_argument(
        "--test-video-index",
        type=int,
        help="Sorted held-out video index; defaults to 6 for one label and 0 for all",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Maximum deviations per component (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--image-mirrored",
        action="store_true",
        default=DEFAULT_IMAGE_MIRRORED,
        help="Set when source videos were mirrored before landmark extraction",
    )
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    if args.all_labels:
        labels = _available_labels()
        if not labels:
            raise FileNotFoundError(
                f"No labels with training and test clips were found in {DATASET_ROOT}"
            )
        default_index = 0
    else:
        labels = [args.label or DEFAULT_TARGET_LABEL]
        default_index = DEFAULT_TEST_VIDEO_INDEX

    test_video_index = (
        args.test_video_index if args.test_video_index is not None else default_index
    )
    for label in labels:
        _run_label(
            _paths_for_label(label),
            test_video_index,
            args.top_k,
            args.image_mirrored,
        )


if __name__ == "__main__":
    main()
