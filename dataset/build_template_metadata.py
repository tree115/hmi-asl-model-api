"""Build or update the shared PopSign template archive from raw/video/<sign>."""

# do tải riêng lẻ từng video tự nên xây dựng hàm tổng hợp feature đã trích xuất
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

DATASET = Path(__file__).resolve().parent
sys.path.insert(0, str(DATASET.parent))

from errors.error_detection_dynamic import SCHEMA_VERSION_V2
from errors.feature_sample import (
    InsufficientHandDataError,
    build_dynamic_templates,
    make_feature_sample,
)
from features.landmark_extraction import extract_video_landmarks

VIDEO_ROOT = DATASET / "raw" / "video"
OUTPUT = DATASET / "template_metadata.npz"
SHARED = {
    "schema_version",
    "template_statistics_version",
    "feature_count",
    "target_frames",
    "handedness_classes",
}
OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}
TARGET_FRAMES = 32


def landmark_path(video):
    return DATASET / "processed" / video.parent.name / f"{video.stem}.npz"


def extract_and_save_landmarks(video):
    frames, fps, width, height = extract_video_landmarks(video, image_mirrored=False)
    output = landmark_path(video)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp:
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
                image_mirrored=False,
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return frames, fps, width, height


def build_label(label, videos):
    samples = []
    for video in videos:
        signer, sep, rest = video.stem.partition("-")
        if not sep or not signer or not rest.lower().startswith(label.lower() + "-"):
            raise ValueError(f"Expected PopSign name <signer>-{label}-...: {video}")
        frames, fps, width, height = extract_and_save_landmarks(video)
        try:
            samples.append(
                make_feature_sample(
                    frames,
                    fps,
                    label,
                    signer_id=signer,
                    target_frames=TARGET_FRAMES,
                    preprocess_options=OPTIONS,
                    image_width=width,
                    image_height=height,
                    schema_version=SCHEMA_VERSION_V2,
                )
            )
        except InsufficientHandDataError as exc:
            print(f"Skipping {video.name}: {exc}")
    if not samples:
        raise ValueError(f"No usable clips for {label}")
    return build_dynamic_templates(
        samples, TARGET_FRAMES, schema_version=SCHEMA_VERSION_V2
    )


def update_archive(label, template, fingerprint):
    # Lock only the read/merge/replace so independent labels cannot lose updates.
    lock = OUTPUT.with_suffix(".lock")
    with lock.open("x"):
        pass
    try:
        arrays = {key: np.asarray(value) for key, value in template.items()}
        manifest = {}
        if OUTPUT.exists():
            with np.load(OUTPUT, allow_pickle=False) as old:
                manifest = json.loads(old["source_manifest"].item())
                if set(old.files) != set(arrays) | {"source_manifest"}:
                    raise ValueError("Template fields differ from the existing archive")
                keep = old["labels"] != label
                for key, value in arrays.items():
                    if key in SHARED:
                        if not np.array_equal(old[key], value):
                            raise ValueError(f"Incompatible template field: {key}")
                    else:
                        arrays[key] = np.concatenate((old[key][keep], value), axis=0)
        manifest[label] = fingerprint
        arrays["source_manifest"] = np.asarray(json.dumps(manifest))
        with NamedTemporaryFile(dir=DATASET, suffix=".npz", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            np.savez_compressed(temporary, **arrays)
            temporary.replace(OUTPUT)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        lock.unlink()


def main():
    manifest = {}
    if OUTPUT.exists():
        with np.load(OUTPUT, allow_pickle=False) as archive:
            manifest = json.loads(archive["source_manifest"].item())
    for folder in sorted(VIDEO_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        videos = sorted(folder.glob("*.mp4"))
        if not videos:
            continue
        label = folder.name.upper()
        fingerprint = []
        for video in videos:
            stat = video.stat()
            fingerprint.append([video.name, stat.st_size, stat.st_mtime_ns])
        if manifest.get(label) == fingerprint:
            for video in videos:
                if not landmark_path(video).is_file():
                    extract_and_save_landmarks(video)
            continue
        template = build_label(label, videos)
        update_archive(label, template, fingerprint)
        print(
            f"{label}: {int(template['sample_counts'][0])}/{len(videos)} clips -> {OUTPUT}"
        )


if __name__ == "__main__":
    main()
