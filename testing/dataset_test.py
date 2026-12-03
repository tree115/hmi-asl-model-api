"""Build HELLO templates from all usable dataset videos and score the replay."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.gesturesign_features import landmarks as lm
from errors.error_detection_dynamic import (
    SCHEMA_VERSION_V2,
    WEIGHTS_V2,
    detect_errors,
    load_templates,
)
from errors.feature_sample import (
    InsufficientHandDataError,
    build_dynamic_templates,
    make_feature_sample,
    save_templates,
)
from features.landmark_extraction import extract_video_landmarks

VIDEO_DIR = ROOT / "dataset" / "popsign" / "hello"
TEST_VIDEO_DIR = VIDEO_DIR.with_name("hello_test")
TEST_VIDEO_INDEX = 6  # Select one video from the sorted list, starting at 0.
TEST_OUTPUT_DIR = Path(__file__).resolve().parent / "hello_test_output"
TEMPLATE_PATH = Path(__file__).resolve().parent / "popsign_hello_template_v2.npz"
TEMPLATE_METADATA_PATH = (
    Path(__file__).resolve().parent / "popsign_hello_template_metadata.json"
)
POPSIGN_CLIPS_PATH = Path(__file__).resolve().parent / "popsign_hello_landmarks.npz"
POPSIGN_CLIPS_METADATA_PATH = (
    Path(__file__).resolve().parent / "popsign_hello_landmarks.json"
)
# Kept as aliases for hello_template_test.py, which reads saved raw clips.
REPETITIONS_PATH = POPSIGN_CLIPS_PATH
REPETITIONS_METADATA_PATH = POPSIGN_CLIPS_METADATA_PATH
TARGET_FRAMES = 32
TARGET_LABEL = "HELLO"
TEMPLATE_METHOD = "popsign_all_clips_v1"
POPSIGN_PREPROCESS_OPTIONS = {
    "max_gap": 8,
    "motion_threshold": 0.1,
    "max_missing_ratio": 0.7,
}


REPLAY_LANDMARK_GROUPS = (
    ("face", lm.FACE_START, lm.N_FACE),
    ("left_hand", lm.LEFT_HAND_START, lm.N_HAND),
    ("pose", lm.POSE_START, lm.N_POSE),
    ("right_hand", lm.RIGHT_HAND_START, lm.N_HAND),
)


def _save_video_replay(video_path, replay_path):
    frames, fps, width, height = extract_video_landmarks(video_path)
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
        "target_label": TARGET_LABEL,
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


def _detect_sample(sample, templates):
    target = sample["label"]
    detection = detect_errors(sample, target, templates)
    components = detection["components"]
    core_groups = ("handshape", "orientation", "location")
    core_weights = {group: WEIGHTS_V2[group] for group in core_groups}
    core_score_values = [components[group]["score"] for group in core_groups]
    core_score = (
        round(
            float(np.average(core_score_values, weights=list(core_weights.values()))), 1
        )
        if all(value is not None for value in core_score_values)
        else None
    )
    return {
        "components": components,
        "required_components": detection["required_components"],
        "missing_required_components": detection["missing_required_components"],
        "scoring_profiles": [
            {
                "name": "full",
                "weights": {group: WEIGHTS_V2[group] for group in components},
                "score": detection["score"],
            },
            {
                "name": "phonological_core",
                "weights": core_weights,
                "score": core_score,
            },
        ],
        "dtw_distance": detection["dtw_distance"],
        "deviation_policy": detection["deviation_policy"],
        "quality": {
            **detection["quality"],
            "status": (
                "insufficient_tracking"
                if detection.get("errors")
                else "partial" if detection["missing_required_components"] else "usable"
            ),
            "image_dimensions": sample.get("image_dimensions"),
        },
    }


def _detect_replay(
    frames, clip, templates, image_width, image_height, *, assumed_dimensions=True
):
    sample = make_feature_sample(
        frames,
        fps=float(clip["fps"]),
        label=str(clip.get("sign", TARGET_LABEL)).upper(),
        signer_id=str(clip.get("id", "replay")),
        target_frames=TARGET_FRAMES,
        image_width=image_width,
        image_height=image_height,
        schema_version=SCHEMA_VERSION_V2,
    )
    sample["image_dimensions"] = {
        "width": image_width,
        "height": image_height,
        "aspect_ratio": round(float(image_width / image_height), 4),
        "assumed": assumed_dimensions,
    }
    return _detect_sample(sample, templates)


def _popsign_video_paths():
    return sorted(path for path in VIDEO_DIR.glob("*.mp4") if path.is_file())


def _signer_id_from_path(video_path):
    parts = video_path.stem.split("-", 2)
    if len(parts) < 2 or not parts[0] or parts[1].lower() != TARGET_LABEL.lower():
        raise ValueError(
            f"PopSign filename must start with '<signer>-{TARGET_LABEL}-': {video_path}"
        )
    return parts[0]


def _make_popsign_sample(frames, record):
    sample = make_feature_sample(
        frames,
        fps=record["fps"],
        label=TARGET_LABEL,
        signer_id=record["signer_id"],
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


def _save_popsign_clips(records):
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
                "label": TARGET_LABEL,
                "repetition": 1,
                "start_frame": 0,
                "end_frame": len(record["frames"]),
                "source_frame_count": len(record["frames"]),
                "fps": record["fps"],
                "image_width": record["image_width"],
                "image_height": record["image_height"],
            }
        )
    np.savez_compressed(POPSIGN_CLIPS_PATH, **arrays)
    POPSIGN_CLIPS_METADATA_PATH.write_text(
        json.dumps(
            {
                "method": TEMPLATE_METHOD,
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
    video_dimensions, video_paths, template_sample_count, template_video_count
):
    TEMPLATE_METADATA_PATH.write_text(
        json.dumps(
            {
                "method": TEMPLATE_METHOD,
                "schema_version": SCHEMA_VERSION_V2,
                "target_frames": TARGET_FRAMES,
                "video_dimensions": _jsonable(video_dimensions),
                "video_paths": [str(path.relative_to(ROOT)) for path in video_paths],
                "source_video_count": len(video_paths),
                "template_video_count": template_video_count,
                "template_sample_count": template_sample_count,
                "preprocess_options": POPSIGN_PREPROCESS_OPTIONS,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _has_popsign_template(video_paths):
    if not (
        TEMPLATE_PATH.is_file()
        and TEMPLATE_METADATA_PATH.is_file()
        and POPSIGN_CLIPS_PATH.is_file()
        and POPSIGN_CLIPS_METADATA_PATH.is_file()
    ):
        return False
    metadata = json.loads(TEMPLATE_METADATA_PATH.read_text(encoding="utf-8"))
    clips_metadata = json.loads(POPSIGN_CLIPS_METADATA_PATH.read_text(encoding="utf-8"))
    return (
        metadata.get("method") == TEMPLATE_METHOD
        and metadata.get("schema_version") == SCHEMA_VERSION_V2
        and metadata.get("target_frames") == TARGET_FRAMES
        and metadata.get("preprocess_options") == POPSIGN_PREPROCESS_OPTIONS
        and metadata.get("video_paths")
        == [str(path.relative_to(ROOT)) for path in video_paths]
        and clips_metadata.get("method") == TEMPLATE_METHOD
    )


def main():
    test_videos = sorted(
        path for path in TEST_VIDEO_DIR.glob("*.mp4") if path.is_file()
    )
    if not test_videos:
        raise FileNotFoundError(f"No MP4 clips found in {TEST_VIDEO_DIR}")
    if not 0 <= TEST_VIDEO_INDEX < len(test_videos):
        raise ValueError(
            f"TEST_VIDEO_INDEX must be between 0 and {len(test_videos) - 1}"
        )
    test_video = test_videos[TEST_VIDEO_INDEX]
    replay_path = TEST_OUTPUT_DIR / f"{test_video.stem}.landmarks.json"
    output_path = TEST_OUTPUT_DIR / f"{test_video.stem}.error_detection.json"

    video_paths = _popsign_video_paths()
    if _has_popsign_template(video_paths):
        templates = load_templates(TEMPLATE_PATH)
        if int(templates["schema_version"]) != SCHEMA_VERSION_V2:
            raise ValueError(
                f"{TEMPLATE_PATH} must use feature schema v{SCHEMA_VERSION_V2}"
            )
        if int(templates["target_frames"]) != TARGET_FRAMES:
            raise ValueError(f"{TEMPLATE_PATH} must use target_frames={TARGET_FRAMES}")
        if TARGET_LABEL not in [str(label) for label in templates["labels"].tolist()]:
            raise ValueError(
                f"{TEMPLATE_PATH} does not contain a {TARGET_LABEL} template"
            )
        template_metadata = json.loads(
            TEMPLATE_METADATA_PATH.read_text(encoding="utf-8")
        )
        if int(np.asarray(templates["sample_counts"]).sum()) != int(
            template_metadata["template_sample_count"]
        ):
            raise ValueError(
                f"{TEMPLATE_PATH} sample count does not match its metadata"
            )
    else:
        if not video_paths:
            raise FileNotFoundError(f"No PopSign MP4 clips found in {VIDEO_DIR}")
        training_samples = []
        clip_records = []
        for video_path in video_paths:
            frames, fps, width, height = extract_video_landmarks(video_path)
            record = {
                "array_key": f"frames_{len(clip_records):04d}",
                "video": str(video_path.relative_to(ROOT)),
                "signer_id": _signer_id_from_path(video_path),
                "fps": fps,
                "image_width": width,
                "image_height": height,
                "frames": frames,
            }
            try:
                sample = _make_popsign_sample(frames, record)
            except InsufficientHandDataError as exc:
                print(f"Skipping {video_path.name}: {exc}")
                continue
            clip_records.append(record)
            training_samples.append(sample)

        if not training_samples:
            raise ValueError(
                f"No usable hand-landmark samples were found in {VIDEO_DIR}"
            )

        # Preserve raw landmark sequences for every source clip.
        _save_popsign_clips(clip_records)
        templates = build_dynamic_templates(
            training_samples,
            target_frames=TARGET_FRAMES,
            schema_version=SCHEMA_VERSION_V2,
        )
        save_templates(TEMPLATE_PATH, templates)
        template_video_dimensions = [
            (record["image_width"], record["image_height"]) for record in clip_records
        ]
        _save_template_metadata(
            template_video_dimensions,
            video_paths,
            int(np.asarray(templates["sample_counts"]).sum()),
            len(clip_records),
        )
        template_metadata = json.loads(
            TEMPLATE_METADATA_PATH.read_text(encoding="utf-8")
        )

    _save_video_replay(test_video, replay_path)
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    replay_frames, clip = _replay_landmarks(replay)
    output = {
        "template": str(TEMPLATE_PATH.relative_to(ROOT)),
        "template_summary": {
            "source_video_count": template_metadata["source_video_count"],
            "template_video_count": template_metadata["template_video_count"],
            "template_sample_count": template_metadata["template_sample_count"],
        },
        "replay": [
            {
                "source": replay_path.relative_to(ROOT).as_posix(),
                "source_video": replay["source_video"],
                "clip_id": clip["id"],
                "scenario": "video_dimensions",
                "error_detection": _detect_replay(
                    replay_frames,
                    clip,
                    templates,
                    replay["image_width"],
                    replay["image_height"],
                    assumed_dimensions=False,
                ),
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
    print(f"Landmark JSON: {replay_path}")
    print(f"Error detection JSON: {output_path}")


if __name__ == "__main__":
    main()
