"""Score one saved HELLO repetition through the same query pipeline."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testing.dataset_test import (
    REPETITIONS_METADATA_PATH,
    REPETITIONS_PATH,
    TARGET_FRAMES,
    TEMPLATE_METADATA_PATH,
    TEMPLATE_METHOD,
    TEMPLATE_PATH,
    _detect_replay,
    _jsonable,
)
from errors.error_detection_dynamic import SCHEMA_VERSION_V2, load_templates

TARGET_LABEL = "HELLO"
SEGMENT_INDEX = 0
OUTPUT_PATH = Path(__file__).resolve().parent / "hello_template_test_output.json"


def main():
    required_paths = (
        TEMPLATE_PATH,
        TEMPLATE_METADATA_PATH,
        REPETITIONS_PATH,
        REPETITIONS_METADATA_PATH,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run dataset_test.py first; missing files: " + ", ".join(missing)
        )

    template_metadata = json.loads(
        TEMPLATE_METADATA_PATH.read_text(encoding="utf-8")
    )
    repetitions_metadata = json.loads(
        REPETITIONS_METADATA_PATH.read_text(encoding="utf-8")
    )
    if template_metadata.get("method") != TEMPLATE_METHOD:
        raise ValueError(f"{TEMPLATE_PATH} is not a repetition-based template")
    if repetitions_metadata.get("method") != TEMPLATE_METHOD:
        raise ValueError(
            f"{REPETITIONS_METADATA_PATH} does not match the template method"
        )

    templates = load_templates(TEMPLATE_PATH)
    if int(templates["schema_version"]) != SCHEMA_VERSION_V2:
        raise ValueError(f"{TEMPLATE_PATH} must use schema v{SCHEMA_VERSION_V2}")
    if int(templates["target_frames"]) != TARGET_FRAMES:
        raise ValueError(f"{TEMPLATE_PATH} must use target_frames={TARGET_FRAMES}")
    if TARGET_LABEL not in [str(label) for label in templates["labels"].tolist()]:
        raise ValueError(f"{TEMPLATE_PATH} does not contain {TARGET_LABEL}")

    segments = repetitions_metadata.get("segments")
    if not isinstance(segments, list) or not 0 <= SEGMENT_INDEX < len(segments):
        raise ValueError(
            f"SEGMENT_INDEX={SEGMENT_INDEX} is outside the saved repetition list"
        )
    segment = segments[SEGMENT_INDEX]
    required_segment_fields = (
        "array_key",
        "video",
        "start_frame",
        "end_frame",
        "fps",
        "image_width",
        "image_height",
    )
    missing_fields = [key for key in required_segment_fields if key not in segment]
    if missing_fields:
        raise ValueError(
            f"Saved repetition metadata is missing: {', '.join(missing_fields)}"
        )

    with np.load(REPETITIONS_PATH, allow_pickle=False) as archive:
        array_key = segment["array_key"]
        if array_key not in archive.files:
            raise ValueError(f"Saved repetition data has no array {array_key!r}")
        frames = archive[array_key].copy()

    clip = {
        "id": f"{Path(segment['video']).stem}-rep{SEGMENT_INDEX + 1}",
        "sign": TARGET_LABEL,
        "fps": float(segment["fps"]),
    }
    detection = _detect_replay(
        frames,
        clip,
        templates,
        float(segment["image_width"]),
        float(segment["image_height"]),
    )

    output = {
        "target": TARGET_LABEL,
        "source_video": segment["video"],
        "repetition": SEGMENT_INDEX + 1,
        "source_frame_range": [
            int(segment["start_frame"]),
            int(segment["end_frame"]),
        ],
        "template": str(TEMPLATE_PATH.relative_to(ROOT)),
        "error_detection": detection,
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
