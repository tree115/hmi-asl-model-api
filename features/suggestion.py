"""Suggest a related or easier word after repeated unsuccessful attempts.

Idea, word pairs and difficulty levels: Tuyền (features/suggestion.py on
Tuyen-dynamic). Adapted to one template per word (models/word_templates) and
given child-friendly Vietnamese messages. Pairs and levels are provisional.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from features.feature_extraction_dynamic import V2_CURVATURE_COLUMNS


TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "models" / "word_templates"
# Suggest from the 4th unsuccessful attempt in a row.
FAILED_ATTEMPTS_THRESHOLD = 3

PRACTICE_GROUPS = {
    "flat_hand": ("THANKYOU", "PLEASE", "HAPPY"),
    "chest_location": ("PLEASE", "HAPPY", "HUNGRY"),
    "near_mouth_or_chin": ("THANKYOU", "WATER"),
}
# target -> ((related word, what the two share), ...); the first is the main partner.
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
# Lesson levels (1 = easy, 3 = hard). Provisional.
DIFFICULTY = {
    "HELLO": 1, "THANKYOU": 1, "BYE": 1, "PLEASE": 1,
    "HAPPY": 2, "HUNGRY": 2, "WATER": 2, "SAD": 2,
    "AIRPLANE": 3, "FINISH": 3,
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_NAMES = {"thumb": "cái", "index": "trỏ", "middle": "giữa", "ring": "áp út", "pinky": "út"}
PHASE_NAMES = {"start": "lúc đầu", "middle": "ở giữa", "end": "lúc cuối"}

# Provisional settings for the finger comparison, pending held-out calibration.
MIN_CLIPS = 3
MIN_VALID_SIGNERS = 2
SHARED_MAX = 0.5
DIFFERENT_MIN = 1.5


def canonical(word):
    key = str(word).strip().upper()
    key = ALIASES.get(key, key)
    return "".join(ch for ch in key if ch.isalnum())


def recommend_practice(target, failed_attempts, threshold=FAILED_ATTEMPTS_THRESHOLD, *,
                       template_dir=TEMPLATE_DIR):
    """Return a practice suggestion after more than ``threshold`` failed attempts, else None."""
    target = canonical(target)
    if failed_attempts <= threshold:
        return None
    candidates = SUGGESTIONS.get(target)
    if candidates:
        partner, similarity = candidates[0]
        shared, difference = _pair_hints(target, partner, Path(template_dir))
        message = f"Thử tập từ {partner} một chút nhé, hai từ giống nhau: {similarity}."
        return {
            "target": target,
            "reason": "similar_sign",
            "suggested_signs": [sign for sign, _ in candidates],
            "suggestions": [{"sign": sign, "similarity": text} for sign, text in candidates],
            "practice_features": [
                feature for feature, members in PRACTICE_GROUPS.items()
                if target in members and partner in members
            ],
            "shared_feature": shared,
            "return_cue": difference,
            "message": message,
            "return_hint": _return_hint(target, difference),
        }
    level = DIFFICULTY.get(target)
    easier = [sign for sign, value in DIFFICULTY.items()
              if level is not None and value == 1 and value < level]
    if not easier:
        return None
    # Deterministic: rotate through the easy words with the attempt count.
    warmup = easier[failed_attempts % len(easier)]
    return {
        "target": target,
        "reason": "easier_warmup",
        "suggested_signs": [warmup],
        "suggestions": [{"sign": warmup, "similarity": None}],
        "practice_features": [],
        "shared_feature": None,
        "return_cue": None,
        "message": f"Mình khởi động với từ {warmup} dễ hơn nhé, rồi quay lại từ {target}.",
        "return_hint": None,
    }


def _return_hint(target, difference):
    if not difference:
        return None
    action = "gập" if difference["direction"] == "more_curved" else "duỗi"
    return (f"Khi quay lại từ {target}, nhớ {action} ngón "
            f"{FINGER_NAMES[difference['finger']]} {PHASE_NAMES[difference['phase']]} nhé.")


def _pair_hints(target, partner, template_dir):
    paths = [template_dir / f"{target}.npz", template_dir / f"{partner}.npz"]
    if not all(path.is_file() for path in paths):
        return None, None
    signature = tuple((str(path), path.stat().st_mtime_ns) for path in paths)
    return _pair_hints_cached(signature)


@lru_cache(maxsize=64)
def _pair_hints_cached(signature):
    columns = V2_CURVATURE_COLUMNS[:5]
    means, stds, counts = [], [], []
    for path, _ in signature:
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["schema_version"]) != 2 or "valid_counts" not in archive.files:
                return None, None
            if "sample_counts" in archive.files and archive["sample_counts"][0] < MIN_CLIPS:
                return None, None
            means.append(archive["means"][0][:, columns])
            stds.append(archive["stds"][0][:, columns])
            counts.append(archive["valid_counts"][0][:, columns])
    if means[0].shape != means[1].shape:
        return None, None
    return _compare_fingers(np.stack(means), np.stack(stds), np.stack(counts))


def _compare_fingers(means, stds, counts):
    """Find a finger state both words share and one that tells them apart.

    ``delta`` > 0 means the target's finger is more curved than the partner's.
    """
    scale = np.sqrt(np.mean(stds ** 2, axis=0))
    valid = (counts >= MIN_VALID_SIGNERS).all(axis=0) & np.isfinite(means).all(axis=0)
    valid &= np.isfinite(scale) & (scale > 0)
    delta = np.divide(means[0] - means[1], scale, out=np.zeros_like(scale), where=valid)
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
