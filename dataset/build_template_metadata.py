"""Build per-word templates from raw PopSign videos in dataset/raw/video/<WORD>/.

    python dataset/build_template_metadata.py            # every word folder
    python dataset/build_template_metadata.py hello book # some words

Each word is written to models/word_templates/<WORD>.npz, the file the API
reads. A word is rebuilt only when its videos change (SHA-256 per video, kept
in dataset/template_manifest.json), so git checkouts do not trigger rebuilds.

Landmarks of every video are cached in dataset/processed/<WORD>/<video>.npz.

The template is written without a .scoring.json calibration sidecar. For the
four calibrated words use scripts/rebuild_word_templates.py instead.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

DATASET = Path(__file__).resolve().parent
ROOT = DATASET.parent
sys.path.insert(0, str(ROOT))

from errors.error_detection_dynamic import SCHEMA_VERSION_V2  # noqa: E402
from errors.feature_sample import (  # noqa: E402
    InsufficientHandDataError,
    build_dynamic_templates,
    make_feature_sample,
    save_templates,
)
from features.landmark_extraction import extract_video_landmarks  # noqa: E402

VIDEO_ROOT = DATASET / "raw" / "video"
MANIFEST = DATASET / "template_manifest.json"
OUTPUT_DIR = ROOT / "models" / "word_templates"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov"}
OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}
TARGET_FRAMES = 32


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def landmark_path(video):
    return DATASET / "processed" / video.parent.name.upper() / f"{video.name}.npz"


def signer_of(video, label):
    """PopSign names clips <signer>-<word>-...; other clips get their own id."""
    signer, sep, rest = video.stem.partition("-")
    if sep and signer and rest.lower().startswith(label.lower()):
        return signer
    return video.stem


def load_or_extract_landmarks(video, digest):
    cached = landmark_path(video)
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as archive:
            if "source_digest" in archive.files and archive["source_digest"].item() == digest:
                return (
                    archive["landmarks"],
                    float(archive["fps"]),
                    float(archive["image_width"]),
                    float(archive["image_height"]),
                )
    frames, fps, width, height = extract_video_landmarks(video, image_mirrored=False)
    cached.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cached.parent, suffix=".tmp", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                landmarks=frames,
                fps=fps,
                image_width=width,
                image_height=height,
                label=video.parent.name.upper(),
                source_video=video.relative_to(DATASET).as_posix(),
                source_digest=digest,
                image_mirrored=False,
            )
        temporary.replace(cached)
    finally:
        temporary.unlink(missing_ok=True)
    return frames, fps, width, height


def build_label(label, videos, digests):
    samples = []
    for video in videos:
        frames, fps, width, height = load_or_extract_landmarks(video, digests[video.name])
        try:
            samples.append(
                make_feature_sample(
                    frames,
                    fps,
                    label,
                    signer_id=signer_of(video, label),
                    target_frames=TARGET_FRAMES,
                    preprocess_options=OPTIONS,
                    image_width=width,
                    image_height=height,
                    schema_version=SCHEMA_VERSION_V2,
                )
            )
        except InsufficientHandDataError as exc:
            print(f"[{label}] skip {video.name}: {exc}")
    if not samples:
        raise ValueError(f"No usable clips for {label}")
    return build_dynamic_templates(samples, TARGET_FRAMES, schema_version=SCHEMA_VERSION_V2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("words", nargs="*", help="word folders to build (default: all)")
    parser.add_argument("--force", action="store_true", help="replace calibrated templates too")
    args = parser.parse_args(argv)
    wanted = {word.upper() for word in args.words}

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    if not VIDEO_ROOT.is_dir():
        parser.error(f"no video folder: {VIDEO_ROOT}")
    for folder in sorted(p for p in VIDEO_ROOT.iterdir() if p.is_dir()):
        label = folder.name.upper()
        if wanted and label not in wanted:
            continue
        videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
        if not videos:
            continue
        digests = {video.name: file_digest(video) for video in videos}
        output = OUTPUT_DIR / f"{label}.npz"
        if manifest.get(label) == digests and output.is_file():
            print(f"[{label}] up to date")
            continue
        if output.with_suffix(".scoring.json").is_file() and not args.force:
            print(f"[{label}] skip: calibrated template exists (use --force to replace it)")
            continue
        template = build_label(label, videos, digests)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        save_templates(output, template)
        output.with_suffix(".scoring.json").unlink(missing_ok=True)  # stale calibration
        manifest[label] = digests
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[{label}] {int(template['sample_counts'][0])}/{len(videos)} clips -> {output}")


if __name__ == "__main__":
    main()
