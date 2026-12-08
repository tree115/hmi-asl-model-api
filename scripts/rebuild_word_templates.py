"""Rebuild the PopSign word templates from the stored template landmarks.

No source videos are needed: each testing/<word>_test folder keeps the
landmarks of every template clip (popsign_<word>_landmarks.npz + .json).

    python scripts/rebuild_word_templates.py              # all words
    python scripts/rebuild_word_templates.py hello book   # some words
    python scripts/rebuild_word_templates.py --fix-swapped-hands

--fix-swapped-hands converts landmarks extracted before the handedness fix
(features/landmark_extraction.py swapped Holistic's left/right hands on
unmirrored video). It swaps the hand groups, flips each clip's recorded
handedness, and marks the archive so it is never swapped twice. The same
conversion is applied to the replay attempts in <word>_test_output/.

The rebuilt template and its scoring sidecar are written next to the
landmarks and copied to models/word_templates/<WORD>.npz for the API.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.gesturesign_features import landmarks as lm  # noqa: E402
from errors.error_detection_dynamic import SCHEMA_VERSION_V2  # noqa: E402
from errors.feature_sample import (  # noqa: E402
    InsufficientHandDataError,
    build_dynamic_templates,
    make_feature_sample,
    save_templates,
)
from testing.popsign_scoring import load_scoring_calibration  # noqa: E402

WORDS = ("hello", "thankyou", "finish", "book", "bye", "happy", "talk", "please", "yes", "no", "sad", "airplane", "water", "hungry")
TARGET_FRAMES = 32
TEMPLATE_METHOD = "popsign_all_clips_v6_body_scaled_anchor_class"
PREPROCESS_OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}
HAND_CONVENTION = "holistic_unswapped_v1"
API_TEMPLATE_DIR = ROOT / "models" / "word_templates"

_LEFT = slice(lm.LEFT_HAND_START, lm.LEFT_HAND_START + lm.N_HAND)
_RIGHT = slice(lm.RIGHT_HAND_START, lm.RIGHT_HAND_START + lm.N_HAND)


def _paths(word):
    folder = ROOT / "testing" / f"{word}_test"
    return SimpleNamespace(
        label=word.upper(),
        folder=folder,
        replay_dir=folder / f"{word}_test_output",
        template_path=folder / f"popsign_{word}_template_v2.npz",
        template_metadata_path=folder / f"popsign_{word}_template_metadata.json",
        clips_path=folder / f"popsign_{word}_landmarks.npz",
        clips_metadata_path=folder / f"popsign_{word}_landmarks.json",
    )


def _swap_hand_arrays(frames):
    frames = np.array(frames, copy=True)
    frames[:, _LEFT], frames[:, _RIGHT] = frames[:, _RIGHT].copy(), frames[:, _LEFT].copy()
    return frames


def _fix_template_clips(paths):
    metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
    if metadata.get("hand_convention") == HAND_CONVENTION:
        print(f"[{paths.label}] template landmarks already converted")
        return
    with np.load(paths.clips_path, allow_pickle=False) as archive:
        arrays = {key: _swap_hand_arrays(archive[key]) for key in archive.files}
    for clip in metadata["clips"]:
        if clip.get("handedness") in ("left", "right"):
            clip["handedness"] = "right" if clip["handedness"] == "left" else "left"
    metadata["hand_convention"] = HAND_CONVENTION
    np.savez_compressed(paths.clips_path, **arrays)
    paths.clips_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[{paths.label}] swapped hands in {len(arrays)} template clips")


def _fix_replays(paths):
    for path in sorted(paths.replay_dir.glob("*.landmarks.json")):
        replay = json.loads(path.read_text(encoding="utf-8-sig"))
        if replay.get("hand_convention") == HAND_CONVENTION or replay.get("image_mirrored"):
            continue
        if not isinstance(replay.get("frames"), list):
            continue
        for frame in replay["frames"]:
            frame["left_hand"], frame["right_hand"] = frame.get("right_hand"), frame.get("left_hand")
        for key in ("handedness", "detected_handedness"):
            if replay.get(key) in ("left", "right", "Left", "Right"):
                side = replay[key]
                replay[key] = {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}[side]
        replay["hand_convention"] = HAND_CONVENTION
        path.write_text(json.dumps(replay, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[{paths.label}] swapped hands in replay {path.name}")


def _make_sample(frames, record, label):
    return make_feature_sample(
        frames,
        fps=record["fps"],
        label=label,
        signer_id=record["signer_id"],
        handedness=record.get("handedness"),
        target_frames=TARGET_FRAMES,
        image_width=record["image_width"],
        image_height=record["image_height"],
        preprocess_options=PREPROCESS_OPTIONS,
        schema_version=SCHEMA_VERSION_V2,
    )


def rebuild(word):
    paths = _paths(word)
    metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
    samples, used = [], []
    with np.load(paths.clips_path, allow_pickle=False) as archive:
        for record in metadata["clips"]:
            try:
                samples.append(_make_sample(archive[record["array_key"]], record, paths.label))
                used.append(record)
            except InsufficientHandDataError as exc:
                print(f"[{paths.label}] skip {record['array_key']}: {exc}")
    templates = build_dynamic_templates(samples, target_frames=TARGET_FRAMES, schema_version=SCHEMA_VERSION_V2)
    save_templates(paths.template_path, templates)

    previous = {}
    if paths.template_metadata_path.is_file():
        previous = json.loads(paths.template_metadata_path.read_text(encoding="utf-8"))
    paths.template_metadata_path.write_text(
        json.dumps(
            {
                **previous,
                "method": TEMPLATE_METHOD,
                "target_label": paths.label,
                "schema_version": SCHEMA_VERSION_V2,
                "target_frames": TARGET_FRAMES,
                "template_video_count": len(used),
                "template_sample_count": int(np.asarray(templates["sample_counts"]).sum()),
                "template_signer_count": int(np.asarray(templates["signer_counts"]).sum()),
                "preprocess_options": PREPROCESS_OPTIONS,
                "hand_convention": metadata.get("hand_convention"),
                "rebuilt_from": "stored_template_landmarks",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    sidecar = paths.template_path.with_suffix(".scoring.json")
    sidecar.unlink(missing_ok=True)  # force a fresh calibration for the new template
    load_scoring_calibration(
        paths, templates, _make_sample, template_method=TEMPLATE_METHOD, target_frames=TARGET_FRAMES
    )

    API_TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(paths.template_path, API_TEMPLATE_DIR / f"{paths.label}.npz")
    shutil.copyfile(sidecar, API_TEMPLATE_DIR / f"{paths.label}.scoring.json")
    print(
        f"[{paths.label}] template: {len(used)} clips, "
        f"{int(np.asarray(templates['signer_counts']).sum())} signers -> {API_TEMPLATE_DIR / paths.label}.npz"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("words", nargs="*", help=f"subset of {', '.join(WORDS)} (default: all)")
    parser.add_argument("--fix-swapped-hands", action="store_true")
    args = parser.parse_args(argv)
    unknown = set(args.words) - set(WORDS)
    if unknown:
        parser.error(f"unknown words: {', '.join(sorted(unknown))}")
    for word in args.words or WORDS:
        if args.fix_swapped_hands:
            _fix_template_clips(_paths(word))
            _fix_replays(_paths(word))
        rebuild(word)


if __name__ == "__main__":
    main()
