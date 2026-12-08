"""Quantitative evaluator for dynamic word error detection and feedback.

Usage:
    .venv/Scripts/python.exe -u scripts/eval_word_detector.py --mode benchmark
    .venv/Scripts/python.exe -u scripts/eval_word_detector.py --mode folder --dir path/to/clips --manifest labels.csv
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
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
from errors.error_detection_dynamic import (  # noqa: E402
    SCHEMA_VERSION_V2,
    detect_errors,
    load_templates,
    read_scoring_sidecar,
)
from errors.feature_sample import (  # noqa: E402
    _loo_geometric_spread,
    build_dynamic_templates,
    make_feature_sample,
)
from features.landmark_extraction import extract_video_landmarks  # noqa: E402
from feedback.word_feedback import primary_word_component, word_key  # noqa: E402

WORDS = ("hello", "thankyou", "finish", "book")
PREPROCESS_OPTIONS = {"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7}
TARGET_FRAMES = 32


def _to_word_frames(points_seq):
    frames = []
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
        frames.append(SimpleNamespace(**kwargs))
    return frames


def _load_word_clips(word):
    label = word.upper()
    folder = ROOT / "testing" / f"{word}_test"
    meta = json.loads((folder / f"popsign_{word}_landmarks.json").read_text(encoding="utf-8"))
    archive = np.load(folder / f"popsign_{word}_landmarks.npz", allow_pickle=False)
    clips = []
    for rec in meta["clips"]:
        arr = archive[rec["array_key"]].astype(np.float32)
        sample = make_feature_sample(
            arr,
            fps=rec["fps"],
            label=label,
            signer_id=rec["signer_id"],
            handedness=rec.get("handedness"),
            target_frames=TARGET_FRAMES,
            image_width=rec["image_width"],
            image_height=rec["image_height"],
            preprocess_options=PREPROCESS_OPTIONS,
            schema_version=SCHEMA_VERSION_V2,
        )
        clips.append((rec, arr, sample))
    return clips


def _confirmed_errors(detection):
    return [
        e for e in (detection or {}).get("errors") or []
        if e.get("status") == "possible_error"
    ]


def _predict_gesturesign(gs, arr, fps):
    status, _, guesses = gs.predict(_to_word_frames(arr), fps)
    pred = word_key(guesses[0][0]) if status == "recognized" and guesses else None
    conf = guesses[0][1] if status == "recognized" and guesses else None
    return status, pred, conf


def _shoulder_width_norm(frames):
    left = frames[:, lm.pose(lm.POSE_LEFT_SHOULDER), :2]
    right = frames[:, lm.pose(lm.POSE_RIGHT_SHOULDER), :2]
    valid = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    if not valid.any():
        return 0.25
    widths = np.linalg.norm(right[valid] - left[valid], axis=1)
    widths = widths[widths > 1e-4]
    return float(np.median(widths)) if widths.size else 0.25


def _active_hand_slices(frames):
    slices = []
    for start, elbow_idx, wrist_idx in (
        (lm.LEFT_HAND_START, 13, 15),
        (lm.RIGHT_HAND_START, 14, 16),
    ):
        hand = frames[:, start : start + lm.N_HAND, :2]
        if np.isfinite(hand).any():
            slices.append((start, lm.pose(elbow_idx), lm.pose(wrist_idx)))
    return slices


def perturb_handshape(frames):
    """Curl fingers sharply into a tight fist while keeping wrist position and arm pose fixed."""
    out = frames.copy()
    chains = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    for start, _, _ in _active_hand_slices(out):
        hand = out[:, start : start + lm.N_HAND, :]
        for t in range(len(hand)):
            wrist = hand[t, 0]
            if not np.isfinite(wrist).all():
                continue
            palm_pts = hand[t, [5, 9, 13, 17]]
            if not np.isfinite(palm_pts).all():
                continue
            palm_center = palm_pts.mean(axis=0)
            palm_size = float(np.mean(np.linalg.norm(palm_pts[:, :2] - wrist[:2], axis=1)))
            if not np.isfinite(palm_size) or palm_size < 1e-5:
                continue
            for chain in chains:
                mcp = hand[t, chain[0]]
                if not np.isfinite(mcp).all():
                    continue
                if chain[0] == 1:
                    target = hand[t, 17] if np.isfinite(hand[t, 17]).all() else palm_center
                    hand[t, 3] = 0.5 * mcp + 0.5 * palm_center
                    hand[t, 4] = target
                else:
                    seg = 0.35 * palm_size
                    dir_out = mcp - wrist
                    norm = np.linalg.norm(dir_out[:2])
                    u = dir_out / max(norm, 1e-6)
                    inward = wrist - palm_center
                    inward = inward / max(np.linalg.norm(inward[:2]), 1e-6)
                    pip = mcp + u * (0.45 * seg)
                    dip = pip + inward * (0.55 * seg)
                    tip = mcp + inward * (0.45 * seg)
                    hand[t, chain[1]] = pip
                    hand[t, chain[2]] = dip
                    hand[t, chain[3]] = tip
    return out


def perturb_location(frames, dy_shoulders=0.45):
    """Shift active hand(s) and corresponding pose wrist downward by dy * shoulder_width."""
    out = frames.copy()
    sw = _shoulder_width_norm(out)
    dy = dy_shoulders * sw
    for start, elbow_pose, wrist_pose in _active_hand_slices(out):
        out[:, start : start + lm.N_HAND, 1] += dy
        out[:, wrist_pose, 1] += dy
        out[:, elbow_pose, 1] += 0.35 * dy
    return out


def perturb_orientation(frames, angle_deg=35.0):
    """Change arm/elbow orientation strongly while preserving wrist trajectory and handshape."""
    out = frames.copy()
    sw = _shoulder_width_norm(out)
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    for start, elbow_pose, wrist_pose in _active_hand_slices(out):
        shoulder_pose = lm.pose(11) if elbow_pose == lm.pose(13) else lm.pose(12)
        for t in range(len(out)):
            sh = out[t, shoulder_pose, :2]
            el = out[t, elbow_pose, :2]
            wr = out[t, wrist_pose, :2]
            if np.isfinite(sh).all() and np.isfinite(el).all() and np.isfinite(wr).all():
                mid = 0.5 * (sh + wr)
                vec = wr - sh
                perp = np.array([-vec[1], vec[0]], dtype=np.float32)
                n = np.linalg.norm(perp)
                if n > 1e-5:
                    perp = perp / n
                    sign = -1.0 if np.dot(el - mid, perp) >= 0 else 1.0
                    out[t, elbow_pose, :2] = mid + sign * (0.95 * sw) * perp
            hand = out[t, start : start + lm.N_HAND, :2]
            if np.isfinite(hand[0]).all():
                wrist_xy = hand[0].copy()
                hand[:, :] = ((hand - wrist_xy) @ rot.T) + wrist_xy
    return out


def perturb_movement_reverse(frames):
    """Reverse sequence in time (reverses motion direction & phase order)."""
    return frames[::-1].copy()


def perturb_movement_freeze(frames):
    """Freeze clip at its midpoint valid hand frame (active pose, zero motion)."""
    out = frames.copy()
    valid = np.flatnonzero(
        np.isfinite(out[:, lm.LEFT_HAND_START : lm.LEFT_HAND_START + lm.N_HAND, 0]).any(axis=1)
        | np.isfinite(out[:, lm.RIGHT_HAND_START : lm.RIGHT_HAND_START + lm.N_HAND, 0]).any(axis=1)
    )
    anchor_idx = int(valid[len(valid) // 2]) if valid.size else 0
    out[:] = out[anchor_idx : anchor_idx + 1]
    return out


def _loso_residuals_by_signer(samples, target_label):
    residuals_by_signer = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, sample in enumerate(samples):
        train = [s for j, s in enumerate(samples) if j != i]
        fold = build_dynamic_templates(
            train, target_frames=TARGET_FRAMES, schema_version=SCHEMA_VERSION_V2
        )
        res = {}
        detect_errors(sample, target_label, fold, geometric_residuals=res)
        signer = sample["signer_id"]
        for group, feats in res.items():
            for feat, val in feats.items():
                residuals_by_signer[signer][group][feat].append(val)
    return residuals_by_signer


def _eval_word_worker(args):
    word, max_perturb_per_word = args
    W = word.upper()
    gs = GestureSign()
    clips = _load_word_clips(word)
    tpl_path = ROOT / "models" / "word_templates" / f"{W}.npz"
    tpl = load_templates(str(tpl_path))
    cal = (read_scoring_sidecar(str(tpl_path)) or {}).get("calibration", {}).get(W)

    other_templates = {
        other.upper(): (
            load_templates(str(ROOT / "models" / "word_templates" / f"{other.upper()}.npz")),
            (read_scoring_sidecar(str(ROOT / "models" / "word_templates" / f"{other.upper()}.npz")) or {})
            .get("calibration", {})
            .get(other.upper()),
        )
        for other in WORDS
        if other != word
    }

    signers = {r["signer_id"] for r, _, _ in clips}
    gs_preds = {}
    in_fp = in_tot = 0
    for rec, arr, s in clips:
        in_tot += 1
        det = detect_errors(s, W, tpl, calibration=cal)
        if _confirmed_errors(det):
            in_fp += 1
        gs_preds[rec["array_key"]] = _predict_gesturesign(gs, arr, rec["fps"])

    # True LOSO
    samples = [s for _, _, s in clips]
    res_by_signer = _loso_residuals_by_signer(samples, W)
    by_signer = defaultdict(list)
    for rec, arr, s in clips:
        by_signer[s["signer_id"]].append((rec, arr, s))

    loso_fp = loso_tot = pipe_loso_fp = pipe_loso_tot = 0
    loso_fp_types = Counter()
    for signer, signer_clips in by_signer.items():
        train = [s for s in samples if s["signer_id"] != signer]
        if len({s["signer_id"] for s in train}) < 5:
            continue
        fold = build_dynamic_templates(
            train, target_frames=TARGET_FRAMES, schema_version=SCHEMA_VERSION_V2
        )
        fold["geometric_spread"] = {
            W: _loo_geometric_spread(res_by_signer, exclude_signer=signer)
        }
        for rec, arr, s in signer_clips:
            loso_tot += 1
            det = detect_errors(s, W, fold, calibration=cal)
            errs = _confirmed_errors(det)
            if errs:
                loso_fp += 1
                for e in errs:
                    loso_fp_types[(W, e.get("measurement_type"), e.get("dimension"))] += 1
            status, pred, _ = gs_preds[rec["array_key"]]
            if status == "recognized":
                pipe_loso_tot += 1
                if pred != W:
                    pipe_loso_fp += 1

    # Cross-word
    cross_hit = cross_tot = pipe_cross_hit = pipe_cross_tot = 0
    for rec, arr, s in clips:
        status, pred, _ = gs_preds[rec["array_key"]]
        for W_tgt, (o_tpl, o_cal) in other_templates.items():
            cross_tot += 1
            det = detect_errors(s, W_tgt, o_tpl, calibration=o_cal)
            if _confirmed_errors(det):
                cross_hit += 1
            if status == "recognized":
                pipe_cross_tot += 1
                if pred != W_tgt:
                    pipe_cross_hit += 1

    # Perturbations
    seen_signers = set()
    picked = []
    for rec, arr, _ in clips:
        if rec["signer_id"] not in seen_signers:
            picked.append((rec, arr))
            seen_signers.add(rec["signer_id"])
        if len(picked) >= max_perturb_per_word:
            break
    if len(picked) < max_perturb_per_word:
        picked_keys = {r["array_key"] for r, _ in picked}
        for rec, arr, _ in clips:
            if rec["array_key"] not in picked_keys:
                picked.append((rec, arr))
            if len(picked) >= max_perturb_per_word:
                break

    perturbations = (
        ("H_fist", "H", perturb_handshape),
        ("L_lower", "L", perturb_location),
        ("O_elbow", "O", perturb_orientation),
        ("M_reverse", "M", perturb_movement_reverse),
        ("M_freeze", "M", perturb_movement_freeze),
    )
    pert_stats = {}
    for name, expected_comp, fn in perturbations:
        total = flagged = exact = in_conf = 0
        dist = Counter()
        for rec, arr in picked:
            p_arr = fn(arr)
            try:
                p_sample = make_feature_sample(
                    p_arr,
                    fps=rec["fps"],
                    label=W,
                    signer_id=rec["signer_id"],
                    handedness=rec.get("handedness"),
                    target_frames=TARGET_FRAMES,
                    image_width=rec["image_width"],
                    image_height=rec["image_height"],
                    preprocess_options=PREPROCESS_OPTIONS,
                    schema_version=SCHEMA_VERSION_V2,
                )
            except Exception:
                continue
            total += 1
            det = detect_errors(p_sample, W, tpl, calibration=cal)
            errs = _confirmed_errors(det)
            if errs:
                flagged += 1
                results, suppressed = primary_word_component(det)
                wrong_comps = [c for c, ok in results.items() if not ok]
                primary = wrong_comps[0] if wrong_comps else None
                if primary:
                    dist[primary] += 1
                else:
                    dist["not_usable"] += 1
                if primary == expected_comp:
                    exact += 1
                if primary == expected_comp or expected_comp in suppressed:
                    in_conf += 1
        pert_stats[name] = {
            "expected": expected_comp,
            "total": total,
            "flagged": flagged,
            "exact": exact,
            "in_conf": in_conf,
            "dist": dist,
        }

    print(f"  [done] {W}: clips={len(clips)}, signers={len(signers)}, in_fp={in_fp}/{in_tot}, loso_fp={loso_fp}/{loso_tot}", flush=True)
    return {
        "word": W,
        "clips": len(clips),
        "signers": len(signers),
        "in_fp": in_fp,
        "in_tot": in_tot,
        "loso_fp": loso_fp,
        "loso_tot": loso_tot,
        "pipe_loso_fp": pipe_loso_fp,
        "pipe_loso_tot": pipe_loso_tot,
        "loso_fp_types": loso_fp_types,
        "cross_hit": cross_hit,
        "cross_tot": cross_tot,
        "pipe_cross_hit": pipe_cross_hit,
        "pipe_cross_tot": pipe_cross_tot,
        "pert_stats": pert_stats,
    }


def run_benchmark(max_perturb_per_word=12, workers=4):
    print(f"Running parallel benchmark (workers={workers}, max_perturb={max_perturb_per_word})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_word_worker, [(w, max_perturb_per_word) for w in WORDS]))

    print("\n=== 1. DATASET SUMMARY ===")
    for r in results:
        print(f"  {r['word']:8s}: {r['clips']:3d} clips, {r['signers']:2d} unique signers")

    in_fp = sum(r["in_fp"] for r in results)
    in_tot = sum(r["in_tot"] for r in results)
    loso_fp = sum(r["loso_fp"] for r in results)
    loso_tot = sum(r["loso_tot"] for r in results)
    pipe_loso_fp = sum(r["pipe_loso_fp"] for r in results)
    pipe_loso_tot = sum(r["pipe_loso_tot"] for r in results)
    all_fp_types = Counter()
    for r in results:
        all_fp_types.update(r["loso_fp_types"])

    print("\n=== 2. IN-SAMPLE & TRUE LEAVE-ONE-SIGNER-OUT (LOSO) SAME-WORD FP ===")
    print(f"  In-sample detector FP:          {in_fp}/{in_tot} ({100*in_fp/max(in_tot,1):.1f}%)")
    print(f"  True LOSO detector FP:          {loso_fp}/{loso_tot} ({100*loso_fp/max(loso_tot,1):.1f}%)")
    print(f"  True LOSO pipeline (cls-first): {pipe_loso_fp}/{pipe_loso_tot} ({100*pipe_loso_fp/max(pipe_loso_tot,1):.1f}%)")
    print("  LOSO FP by word:", {r["word"]: f"{r['loso_fp']}/{r['loso_tot']}" for r in results})
    if all_fp_types:
        print("  Top LOSO FP types:", all_fp_types.most_common(10))

    cross_hit = sum(r["cross_hit"] for r in results)
    cross_tot = sum(r["cross_tot"] for r in results)
    pipe_cross_hit = sum(r["pipe_cross_hit"] for r in results)
    pipe_cross_tot = sum(r["pipe_cross_tot"] for r in results)
    print("\n=== 3. CROSS-WORD DETECTION ===")
    print(f"  Detector alone cross-word hit:    {cross_hit}/{cross_tot} ({100*cross_hit/max(cross_tot,1):.1f}%)")
    print(f"  Classifier-first cross-word hit:  {pipe_cross_hit}/{pipe_cross_tot} ({100*pipe_cross_hit/max(pipe_cross_tot,1):.1f}%)")

    print("\n=== 4. CONTROLLED SYNTHETIC PERTURBATIONS (H / L / O / M) ===")
    for name in ("H_fist", "L_lower", "O_elbow", "M_reverse", "M_freeze"):
        exp = results[0]["pert_stats"][name]["expected"]
        total = sum(r["pert_stats"][name]["total"] for r in results)
        flagged = sum(r["pert_stats"][name]["flagged"] for r in results)
        exact = sum(r["pert_stats"][name]["exact"] for r in results)
        in_conf = sum(r["pert_stats"][name]["in_conf"] for r in results)
        dist = Counter()
        for r in results:
            dist.update(r["pert_stats"][name]["dist"])
        recall = 100 * flagged / max(total, 1)
        pin_acc = 100 * exact / max(total, 1)
        pin_cond = 100 * exact / max(flagged, 1)
        print(
            f"  {name:10s} (exp={exp}): total={total:2d} | flagged={flagged:2d} ({recall:5.1f}%) | "
            f"primary=={exp}: {exact:2d}/{total:2d} ({pin_acc:5.1f}%, cond={pin_cond:5.1f}%) | "
            f"in_confirmed={in_conf:2d} | dist={dict(dist)}"
        )


def _load_folder_item(path):
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        frames_list = raw.get("frames", [])
        points = np.full((len(frames_list), lm.N_POINTS, 3), np.nan, dtype=np.float32)
        for idx, frame in enumerate(frames_list):
            for part, start in lm.TYPE_OFFSETS.items():
                vals = frame.get(part)
                if vals is not None:
                    points[idx, start : start + lm.TYPE_SIZES[part]] = [
                        p if p is not None else (np.nan, np.nan, np.nan) for p in vals
                    ]
        return points, float(raw["fps"]), float(raw["image_width"]), float(raw["image_height"])
    return extract_video_landmarks(path, image_mirrored=False)


def run_folder(folder, manifest):
    gs = GestureSign()
    templates_cache = {}
    cals_cache = {}
    with Path(manifest).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fp = correct_n = fn = wrong_n = pin_ok = pin_n = 0
    for row in rows:
        item_path = Path(folder) / row["video_or_json"]
        target = word_key(row["target"])
        is_correct = str(row["is_correct"]).strip().lower() in {"1", "true", "yes"}
        wrong_comp = row.get("wrong_component", "").strip().upper()
        frames, fps, w, h = _load_folder_item(item_path)
        if target not in templates_cache:
            npz = ROOT / "models" / "word_templates" / f"{target}.npz"
            templates_cache[target] = load_templates(str(npz))
            cals_cache[target] = (read_scoring_sidecar(str(npz)) or {}).get("calibration", {}).get(target)
        sample = make_feature_sample(
            frames, fps=fps, label=target, signer_id=row.get("signer_id") or "eval",
            target_frames=TARGET_FRAMES, image_width=w, image_height=h,
            preprocess_options=PREPROCESS_OPTIONS, schema_version=SCHEMA_VERSION_V2,
        )
        status, pred, _ = _predict_gesturesign(gs, frames, fps)
        det = detect_errors(sample, target, templates_cache[target], calibration=cals_cache[target])
        errs = _confirmed_errors(det)
        flagged_wrong = (status == "recognized" and pred != target) or bool(errs)
        if is_correct:
            correct_n += 1
            if flagged_wrong:
                fp += 1
        else:
            wrong_n += 1
            if not flagged_wrong:
                fn += 1
            if wrong_comp in {"H", "L", "O", "M"}:
                pin_n += 1
                results, _ = primary_word_component(det)
                primary = next((c for c, ok in results.items() if not ok), None)
                if primary == wrong_comp:
                    pin_ok += 1
    print(f"Folder evaluation ({len(rows)} items):")
    print(f"  False positive rate (correct): {fp}/{correct_n}")
    print(f"  Miss rate (wrong):             {fn}/{wrong_n}")
    print(f"  Pinpointing accuracy (H/L/O/M): {pin_ok}/{pin_n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("benchmark", "folder"), default="benchmark")
    parser.add_argument("--dir", help="Folder of videos/JSONs for --mode folder")
    parser.add_argument("--manifest", help="CSV manifest for --mode folder")
    parser.add_argument("--max-perturb", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "folder":
        if not args.dir or not args.manifest:
            parser.error("--dir and --manifest are required for --mode folder")
        run_folder(args.dir, args.manifest)
    else:
        run_benchmark(max_perturb_per_word=args.max_perturb, workers=args.workers)


if __name__ == "__main__":
    main()
