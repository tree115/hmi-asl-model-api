"""Print both practice suggestions after four consecutive unsuccessful attempts."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from features.suggestion import ALIASES, ARCHIVE, DIFFICULTY, recommend_practice
from errors.feature_sample import make_feature_sample
from features.landmark_extraction import extract_video_landmarks
from features.feature_extraction import V2_CURVATURE_COLUMNS

PREPROCESS_OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}


def extract_pretend_landmarks(video_path, *, image_mirrored=False):
    """Extract raw MediaPipe landmarks from one PRETEND video."""
    return extract_video_landmarks(video_path, image_mirrored=image_mirrored)


def extract_pretend_features(
    video_path,
    *,
    signer_id=None,
    target_frames=32,
    image_mirrored=False,
    preprocess_options=None,
):
    """Extract a schema-v2 feature sample from one PRETEND video.

    The returned dictionary is directly compatible with ``build_dynamic_templates``.
    """
    frames, fps, width, height = extract_pretend_landmarks(
        video_path, image_mirrored=image_mirrored
    )
    options = dict(PREPROCESS_OPTIONS)
    options.update(preprocess_options or {})
    return make_feature_sample(
        frames,
        fps,
        "PRETEND",
        signer_id=signer_id,
        target_frames=target_frames,
        preprocess_options=options,
        image_width=width,
        image_height=height,
        schema_version=2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Schema v2 template archive")
    parser.add_argument("--failed-attempts", type=int, default=4)
    parser.add_argument(
        "--target", type=str.upper, choices=(*DIFFICULTY, *ALIASES), default="PLANE"
    )
    args = parser.parse_args()
    archive = args.archive if args.archive is not None else ARCHIVE
    if args.archive is not None and not archive.is_file():
        parser.error(f"Không tìm thấy file template {archive}")

    suggestion = recommend_practice(
        args.target, args.failed_attempts, archive_path=archive
    )
    print(json.dumps(suggestion, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
