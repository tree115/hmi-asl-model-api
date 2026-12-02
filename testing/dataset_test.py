"""Build HELLO templates from dataset videos and score the published replay."""

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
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
    build_popsign_templates,
    make_feature_sample,
    save_templates,
)

VIDEO_DIR = ROOT / "dataset" / "popsign" / "hello"
REPLAY_PATH = ROOT / "integration" / "gesturesign_hello_replay.json"
OUTPUT_PATH = Path(__file__).resolve().parent / "popsign_hello_error_detection.json"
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
TEMPLATE_METHOD = "popsign_signer_split_v1"
VALIDATION_SIGNERS = ("4a.7007", "4a.8012")
RANDOM_SEED = 42
POPSIGN_PREPROCESS_OPTIONS = {
    "max_gap": 8,
    "motion_threshold": 0.1,
    "max_missing_ratio": 0.7,
}


def _copy_landmarks(destination, source, start, count):
    if source is None:
        return
    if len(source.landmark) != count:
        raise ValueError(
            f"Expected {count} landmarks at offset {start}, "
            f"received {len(source.landmark)}"
        )
    for index, point in enumerate(source.landmark):
        destination[start + index] = (point.x, point.y, point.z)


def _extract_video_landmarks(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open video: {video_path}")

    width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(width) or width <= 0 or not np.isfinite(height) or height <= 0:
        capture.release()
        raise ValueError(f"Invalid video dimensions for {video_path}")
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Invalid video FPS for {video_path}")

    frames = []
    try:
        with mp.solutions.holistic.Holistic(model_complexity=2) as holistic:
            while True:
                success, image = capture.read()
                if not success:
                    break

                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = holistic.process(rgb_image)
                frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
                _copy_landmarks(frame, result.face_landmarks, lm.FACE_START, lm.N_FACE)
                _copy_landmarks(
                    frame, result.left_hand_landmarks, lm.LEFT_HAND_START, lm.N_HAND
                )
                _copy_landmarks(
                    frame, result.pose_landmarks, lm.POSE_START, lm.N_POSE
                )
                _copy_landmarks(
                    frame, result.right_hand_landmarks, lm.RIGHT_HAND_START, lm.N_HAND
                )
                frames.append(frame)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"No frames were decoded from {video_path}")
    return np.stack(frames), fps, width, height


def _replay_landmarks(replay):
    points = replay.get("points")
    clips = replay.get("clips")
    if not isinstance(points, list) or not isinstance(clips, list) or not clips:
        raise ValueError("Replay JSON must contain a points list and at least one clip")

    clip = clips[0]
    samples = clip.get("frames")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Replay clip must contain at least one frame")

    frames = []
    for frame_index, sample in enumerate(samples):
        if len(sample) != len(points) * 2:
            raise ValueError(
                f"Replay frame {frame_index} has {len(sample)} values; "
                f"expected {len(points) * 2}"
            )
        frame = np.full((lm.N_POINTS, 3), np.nan, dtype=np.float32)
        for point_index, (x, y) in zip(points, zip(sample[::2], sample[1::2])):
            if not isinstance(point_index, int) or not 0 <= point_index < lm.N_POINTS:
                raise ValueError(f"Replay contains invalid landmark index: {point_index}")
            if x is not None and y is not None:
                frame[point_index] = (float(x), float(y), 0.0)
        frames.append(frame)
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
        round(float(np.average(core_score_values, weights=list(core_weights.values()))), 1)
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
                "insufficient_tracking" if detection.get("errors")
                else "partial" if detection["missing_required_components"]
                else "usable"
            ),
            "image_dimensions": sample.get("image_dimensions"),
        },
    }


def _detect_replay(frames, clip, templates, image_width, image_height):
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
        "assumed": True,
    }
    return _detect_sample(sample, templates)


def _popsign_video_paths():
    return sorted(
        path
        for path in VIDEO_DIR.glob("*.mp4")
        if path.is_file()
    )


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
    training_video_dimensions, video_paths, training_sample_count, validation_samples
):
    TEMPLATE_METADATA_PATH.write_text(
        json.dumps(
            {
                "method": TEMPLATE_METHOD,
                "schema_version": SCHEMA_VERSION_V2,
                "target_frames": TARGET_FRAMES,
                "video_dimensions": _jsonable(training_video_dimensions),
                "video_paths": [str(path.relative_to(ROOT)) for path in video_paths],
                "validation_signers": list(VALIDATION_SIGNERS),
                "validation_videos": [
                    sample["source_video"] for sample in validation_samples
                ],
                "training_sample_count": training_sample_count,
                "validation_sample_count": len(validation_samples),
                "seed": RANDOM_SEED,
                "preprocess_options": POPSIGN_PREPROCESS_OPTIONS,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _load_training_dimensions(metadata):
    dimensions = np.asarray(metadata.get("video_dimensions"), dtype=float)
    if (
        dimensions.ndim != 2
        or dimensions.shape[1] != 2
        or dimensions.shape[0] == 0
        or not np.isfinite(dimensions).all()
        or (dimensions <= 0).any()
    ):
        raise ValueError(f"Invalid video dimensions in {TEMPLATE_METADATA_PATH}")
    return dimensions


def _load_cached_validation_samples(template_metadata):
    clips_metadata = json.loads(
        POPSIGN_CLIPS_METADATA_PATH.read_text(encoding="utf-8")
    )
    clips = clips_metadata.get("clips")
    if not isinstance(clips, list):
        raise ValueError(f"Invalid clip list in {POPSIGN_CLIPS_METADATA_PATH}")
    clips_by_path = {clip.get("video"): clip for clip in clips}
    validation_videos = template_metadata.get("validation_videos")
    if not isinstance(validation_videos, list) or not validation_videos:
        raise ValueError("Template metadata has no held-out validation videos")

    samples = []
    with np.load(POPSIGN_CLIPS_PATH, allow_pickle=False) as archive:
        for video_path in validation_videos:
            record = clips_by_path.get(video_path)
            if record is None:
                raise ValueError(
                    f"Validation video {video_path!r} is absent from clip metadata"
                )
            array_key = record.get("array_key")
            if array_key not in archive.files:
                raise ValueError(f"Clip archive has no landmark array {array_key!r}")
            frames = archive[array_key].copy()
            samples.append(_make_popsign_sample(frames, record))
    return samples


def _has_popsign_template(video_paths):
    if not (
        TEMPLATE_PATH.is_file()
        and TEMPLATE_METADATA_PATH.is_file()
        and POPSIGN_CLIPS_PATH.is_file()
        and POPSIGN_CLIPS_METADATA_PATH.is_file()
    ):
        return False
    metadata = json.loads(TEMPLATE_METADATA_PATH.read_text(encoding="utf-8"))
    clips_metadata = json.loads(
        POPSIGN_CLIPS_METADATA_PATH.read_text(encoding="utf-8")
    )
    return (
        metadata.get("method") == TEMPLATE_METHOD
        and metadata.get("schema_version") == SCHEMA_VERSION_V2
        and metadata.get("target_frames") == TARGET_FRAMES
        and metadata.get("validation_signers") == list(VALIDATION_SIGNERS)
        and metadata.get("seed") == RANDOM_SEED
        and metadata.get("preprocess_options") == POPSIGN_PREPROCESS_OPTIONS
        and metadata.get("video_paths")
        == [str(path.relative_to(ROOT)) for path in video_paths]
        and clips_metadata.get("method") == TEMPLATE_METHOD
    )


def main():
    video_paths = _popsign_video_paths()
    if _has_popsign_template(video_paths):
        templates = load_templates(TEMPLATE_PATH)
        if int(templates["schema_version"]) != SCHEMA_VERSION_V2:
            raise ValueError(
                f"{TEMPLATE_PATH} must use feature schema v{SCHEMA_VERSION_V2}"
            )
        if int(templates["target_frames"]) != TARGET_FRAMES:
            raise ValueError(
                f"{TEMPLATE_PATH} must use target_frames={TARGET_FRAMES}"
            )
        if TARGET_LABEL not in [str(label) for label in templates["labels"].tolist()]:
            raise ValueError(
                f"{TEMPLATE_PATH} does not contain a {TARGET_LABEL} template"
            )
        template_metadata = json.loads(
            TEMPLATE_METADATA_PATH.read_text(encoding="utf-8")
        )
        validation_samples = _load_cached_validation_samples(template_metadata)
    else:
        if not video_paths:
            raise FileNotFoundError(f"No PopSign MP4 clips found in {VIDEO_DIR}")
        training_samples = []
        clip_records = []
        for video_path in video_paths:
            frames, fps, width, height = _extract_video_landmarks(video_path)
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
        templates, validation_samples = build_popsign_templates(
            training_samples,
            validation_signers=VALIDATION_SIGNERS,
            target_frames=TARGET_FRAMES,
            schema_version=SCHEMA_VERSION_V2,
            seed=RANDOM_SEED,
        )
        save_templates(TEMPLATE_PATH, templates)
        held_signers = set(VALIDATION_SIGNERS)
        training_video_dimensions = [
            (record["image_width"], record["image_height"])
            for record in clip_records
            if record["signer_id"] not in held_signers
        ]
        _save_template_metadata(
            training_video_dimensions,
            video_paths,
            int(np.asarray(templates["sample_counts"]).sum()),
            validation_samples,
        )
        template_metadata = json.loads(
            TEMPLATE_METADATA_PATH.read_text(encoding="utf-8")
        )

    training_dimensions = _load_training_dimensions(template_metadata)
    validation_results = [
        {
            "source": sample["source_video"],
            "signer_id": sample["signer_id"],
            "scenario": "held_out_validation",
            "error_detection": _detect_sample(sample, templates),
        }
        for sample in validation_samples
    ]
    replay = json.loads(REPLAY_PATH.read_text(encoding="utf-8-sig"))
    replay_frames, clip = _replay_landmarks(replay)
    median_width, median_height = np.median(training_dimensions, axis=0)
    output = {
        "template": str(TEMPLATE_PATH.relative_to(ROOT)),
        "split": {
            "training_sample_count": template_metadata["training_sample_count"],
            "validation_sample_count": len(validation_results),
            "validation_signers": list(VALIDATION_SIGNERS),
            "seed": RANDOM_SEED,
        },
        "validation": validation_results,
        "replay": [
            {
                "source": str(REPLAY_PATH.relative_to(ROOT)),
                "signer_id": clip.get("signer_id"),
                "clip_id": clip.get("id"),
                "scenario": "square_aspect_assumption",
                "error_detection": _detect_replay(
                    replay_frames, clip, templates, 1.0, 1.0
                ),
            },
            {
                "source": str(REPLAY_PATH.relative_to(ROOT)),
                "signer_id": clip.get("signer_id"),
                "clip_id": clip.get("id"),
                "scenario": "median_training_video_dimensions",
                "error_detection": _detect_replay(
                    replay_frames,
                    clip,
                    templates,
                    float(median_width),
                    float(median_height),
                ),
            },
        ],
    }

    OUTPUT_PATH.write_text(
        json.dumps(
            _jsonable(output),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"JSON output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
