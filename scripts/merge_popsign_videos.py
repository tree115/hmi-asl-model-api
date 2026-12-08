"""Extract landmarks from downloaded PopSign MP4 videos and merge into testing/<word>_test/.

Usage:
    .venv/Scripts/python.exe -u scripts/merge_popsign_videos.py
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.gesturesign import GestureSign  # noqa: E402
from ai.gesturesign_features import landmarks as lm  # noqa: E402
from errors.error_detection_dynamic import SCHEMA_VERSION_V2  # noqa: E402
from errors.feature_sample import InsufficientHandDataError, make_feature_sample  # noqa: E402
from features.landmark_extraction import extract_video_landmarks  # noqa: E402

WORDS = ("hello", "thankyou", "finish", "book", "bye", "happy", "talk", "please", "yes", "no", "sad", "airplane", "water", "hungry")
PREPROCESS_OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}
TARGET_FRAMES = 32
HAND_CONVENTION = "holistic_unswapped_v1"


def _infer_handedness(frames):
    left_count = int(
        np.isfinite(frames[:, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND, 0])
        .any(axis=1)
        .sum()
    )
    right_count = int(
        np.isfinite(frames[:, lm.RIGHT_HAND_START : lm.RIGHT_HAND_START + lm.N_HAND, 0])
        .any(axis=1)
        .sum()
    )
    if right_count > left_count:
        return "right"
    if left_count > right_count:
        return "left"
    return "right" if right_count > 0 else "unknown"


def _to_word_frames(points_seq):
    out = []
    for row in points_seq:
        kwargs = {}
        for part, start in lm.TYPE_OFFSETS.items():
            block = row[start : start + lm.TYPE_SIZES[part]]
            if not np.isfinite(block).any():
                kwargs[part] = None
            else:
                kwargs[part] = [
                    (float(p[0]), float(p[1]), float(p[2]))
                    if np.isfinite(p).all()
                    else None
                    for p in block
                ]
        out.append(SimpleNamespace(**kwargs))
    return out


def _signer_of(video_path, word):
    signer, sep, rest = video_path.stem.partition("-")
    if sep and signer and rest.lower().startswith(word.lower()):
        return signer
    return video_path.stem


def merge_word(word, gs, max_new=None):
    label = word.upper()
    folder = ROOT / "testing" / f"{word}_test"
    meta_path = folder / f"popsign_{word}_landmarks.json"
    npz_path = folder / f"popsign_{word}_landmarks.npz"
    folder.mkdir(parents=True, exist_ok=True)
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"label": label, "hand_convention": HAND_CONVENTION, "clips": []}
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
    else:
        arrays = {}

    existing_names = {
        Path(c["video"].replace("\\", "/")).name
        for c in meta["clips"]
        if c.get("video")
    }
    videos_root = ROOT / "dataset" / "popsign"
    candidates = sorted(
        p
        for p in videos_root.rglob("*.mp4")
        if p.parent.name.lower() == word.lower()
        and p.stat().st_size > 0
        and p.name not in existing_names
    )
    if max_new is not None:
        candidates = candidates[:max_new]
    if not candidates:
        print(f"[{label}] no new videos to merge (existing={len(meta['clips'])})", flush=True)
        return 0, 0, 0

    next_index = len(meta["clips"])
    added = 0
    gs_checked = 0
    gs_matched = 0
    for video in candidates:
        try:
            frames, fps, width, height = extract_video_landmarks(video, image_mirrored=False)
            handedness = _infer_handedness(frames)
            signer_id = _signer_of(video, word)
            # Verify V2 preprocessing accepts this clip cleanly
            make_feature_sample(
                frames,
                fps=fps,
                label=label,
                signer_id=signer_id,
                handedness=handedness,
                target_frames=TARGET_FRAMES,
                image_width=width,
                image_height=height,
                preprocess_options=PREPROCESS_OPTIONS,
                schema_version=SCHEMA_VERSION_V2,
            )
        except (InsufficientHandDataError, ValueError, OSError) as exc:
            print(f"[{label}] skip {video.name}: {exc}", flush=True)
            continue

        if gs_checked < 5:
            status, _, guesses = gs.predict(_to_word_frames(frames), fps)
            gs_checked += 1
            pred = guesses[0][0] if status == "recognized" and guesses else None
            if pred and "".join(ch for ch in pred.upper() if ch.isalnum()) == label:
                gs_matched += 1
            print(f"[{label}] sanity check {video.name}: status={status} pred={pred}", flush=True)

        array_key = f"frames_{next_index:04d}"
        while array_key in arrays:
            next_index += 1
            array_key = f"frames_{next_index:04d}"
        next_index += 1

        arrays[array_key] = frames.astype(np.float32)
        meta["clips"].append(
            {
                "array_key": array_key,
                "video": video.relative_to(ROOT).as_posix(),
                "signer_id": signer_id,
                "handedness": handedness,
                "image_mirrored": False,
                "label": label,
                "repetition": 1,
                "start_frame": 0,
                "end_frame": int(len(frames)),
                "source_frame_count": int(len(frames)),
                "fps": float(fps),
                "image_width": float(width),
                "image_height": float(height),
            }
        )
        added += 1
        existing_names.add(video.name)

    if added:
        meta["hand_convention"] = HAND_CONVENTION
        np.savez_compressed(npz_path, **arrays)
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    signers = len({c["signer_id"] for c in meta["clips"]})
    print(
        f"[{label}] merged +{added} clips -> total={len(meta['clips'])} clips, {signers} signers "
        f"(GestureSign sanity {gs_matched}/{gs_checked})",
        flush=True,
    )
    return added, gs_matched, gs_checked


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("words", nargs="*", default=list(WORDS))
    parser.add_argument("--max-new", type=int, default=None)
    args = parser.parse_args()
    gs = GestureSign()
    for word in args.words:
        merge_word(word.lower(), gs, max_new=args.max_new)


if __name__ == "__main__":
    main()
