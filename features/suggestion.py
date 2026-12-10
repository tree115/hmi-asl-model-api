"""Feature-based coaching for a curated pair. Call after the lesson retry threshold."""

from pathlib import Path
from functools import lru_cache
import random

import numpy as np

from errors.feature_sample import make_feature_sample
from features.landmark_extraction import extract_video_landmarks
from features.feature_extraction import V2_CURVATURE_COLUMNS


ARCHIVE = Path(__file__).resolve().parents[1] / "dataset" / "template_metadata.npz"
PRACTICE_GROUPS = {
    "flat_hand": ("THANKYOU", "PLEASE", "HAPPY"),
    "chest_location": ("PLEASE", "HAPPY", "HUNGRY"),
    "near_mouth_or_chin": ("THANKYOU", "WATER"),
}
SUGGESTIONS = {
    "PLEASE": (("HAPPY", "tay phẳng trên ngực"), ("HUNGRY", "cùng vùng ngực")),
    "HAPPY": (("PLEASE", "tay phẳng trên ngực"), ("HUNGRY", "cùng vùng ngực")),
    "HUNGRY": (("HAPPY", "cùng vùng ngực"), ("PLEASE", "cùng vùng ngực")),
    "THANKYOU": (("WATER", "chạm vùng cằm"), ("HELLO", "tay phẳng đưa ra từ mặt")),
    "WATER": (("THANKYOU", "chạm vùng cằm"), ("HELLO", "tay gần mặt")),
    "HELLO": (("BYE", "bàn tay mở, vẫy"), ("THANKYOU", "tay phẳng đưa ra từ mặt")),
    "BYE": (("HELLO", "bàn tay mở, vẫy"), ("FINISH", "bàn tay mở")),
    "FINISH": (("BYE", "bàn tay mở"), ("SAD", "hai tay mở")),
    "SAD": (("FINISH", "hai tay mở"), ("HAPPY", "cùng vùng mặt/ngực")),
    "AIRPLANE": (("BYE", "tay đưa ra xa"), ("THANKYOU", "tay đưa ra ngoài")),
}
ALIASES = {"PLANE": "AIRPLANE", "DONE": "FINISH", "THANK YOU": "THANKYOU"}
# Editable lesson levels (1 = easy, 3 = hard). These are provisional.
DIFFICULTY = {
    "HELLO": 1, "THANKYOU": 1, "BYE": 1, "PLEASE": 1,
    "HAPPY": 2, "HUNGRY": 2, "WATER": 2, "SAD": 2,
    "AIRPLANE": 3, "FINISH": 3,
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PREPROCESS_OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}


# Provisional settings for this pair, pending calibration on held-out signers.
MIN_CLIPS = 3
MIN_VALID_SIGNERS = 2
SHARED_MAX = 0.5
DIFFERENT_MIN = 1.5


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


def recommend_practice(target, failed_attempts, threshold=3, *, archive_path=ARCHIVE):
    """Compare dominant-hand finger curvature across three phases of both templates.

    Prototype thresholds use pooled template standard deviations. A missing cue
    means the templates did not support that explanation at these thresholds.
    """
    target = target.strip().upper()
    target = ALIASES.get(target, target)
    if failed_attempts <= threshold:
        return None
    candidates = SUGGESTIONS.get(target)
    if candidates:
        partner = candidates[0][0]
        shared = difference = None
        path = Path(archive_path)
        if path.is_file():
            shared, difference = _pair_hints(target, partner, path, path.stat().st_mtime_ns)
        return {"target": target, "reason": "similar_sign",
                "suggested_signs": [sign for sign, _ in candidates],
                "suggestions": [{"sign": sign, "similarity": similarity}
                                for sign, similarity in candidates],
                "practice_features": [feature for feature, members in PRACTICE_GROUPS.items()
                                      if target in members and partner in members],
                "shared_feature": dict(shared) if shared else None,
                "return_cue": dict(difference) if difference else None}
    if target not in DIFFICULTY:
        return None
    easier = [sign for sign, level in DIFFICULTY.items() if level == 1 and level < DIFFICULTY[target]]
    if not easier:
        return None
    warmup = random.choice(easier)
    return {"target": target, "suggested_signs": [warmup], "reason": "easier_warmup",
            "shared_feature": None, "return_cue": None}


@lru_cache(maxsize=64)
def _pair_hints(target, partner, archive_path, archive_revision):
    with np.load(archive_path, allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 2:
            raise ValueError("Expected a schema v2 dynamic template archive")
        labels = [str(label).strip().upper() for label in archive["labels"]]
        if target not in labels or partner not in labels or "sample_counts" not in archive:
            return None, None
        rows = [labels.index(target), labels.index(partner)]
        if np.any(archive["sample_counts"][rows] < MIN_CLIPS):
            return None, None
        columns = V2_CURVATURE_COLUMNS[:5]
        means = archive["means"][:, :, columns]
        stds = archive["stds"][:, :, columns]
        counts = archive["valid_counts"][:, :, columns]

    return _compare_fingers(means[rows], stds[rows], counts[rows])


def _compare_fingers(means, stds, counts):
    scale = np.sqrt(np.mean(stds ** 2, axis=0))
    valid = (counts >= MIN_VALID_SIGNERS).all(axis=0) & np.isfinite(means).all(axis=0)
    valid &= np.isfinite(scale) & (scale > 0)
    delta = np.divide(means[0] - means[1], scale,
                      out=np.zeros_like(scale), where=valid)
    shared = difference = None
    phases = np.array_split(np.arange(scale.shape[0]), 3)
    best_gap = float("inf")
    best_separation = 0.0
    for phase, frames in zip(("start", "middle", "end"), phases):
        for column, finger in enumerate(FINGERS):
            observed = valid[frames, column]
            if not observed.any() or observed.mean() < 0.75:
                continue
            values = delta[frames[observed], column]
            # Require agreement across most of the phase, including direction.
            low, high = np.percentile(values, [10, 90])
            gap = float(max(abs(low), abs(high)))
            if gap <= SHARED_MAX and gap < best_gap:
                best_gap = gap
                shared = {"phase": phase, "finger": finger}
            separation = float(max(low, -high))
            if separation >= DIFFERENT_MIN and separation > best_separation:
                best_separation = separation
                direction = "more_curved" if low > 0 else "less_curved"
                difference = {"phase": phase, "finger": finger, "direction": direction}

    return shared, difference
