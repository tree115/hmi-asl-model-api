"""Run with python -m testing.hello_evaluation.replay from the repository root."""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from errors.error_detection_dynamic import WEIGHTS_V2, load_templates, read_scoring_sidecar
from testing.dataset_test import TESTING_ROOT, _make_replay_sample, _replay_landmarks
from testing.popsign_scoring import detect_sample

OUTPUT = Path(__file__).resolve().parent


def strip_plot(rows):
    groups = [
        ("yes", "Acceptable (provisional)"),
        ("no", "Altered single-stroke controls"),
        ("uncertain", "Uncertain"),
        ("unrated", "Wrong sign controls"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for y, (status, label) in enumerate(groups):
        samples = [row for row in rows if row["trajectory_ok"] == status and row["trajectory_rmse"] is not None]
        for i, row in enumerate(samples):
            offset = (i - (len(samples) - 1) / 2) * 0.13
            x = row["trajectory_rmse"]
            name = row["clip"].split("-")[0].replace("gtsignstudy4a.", "")
            ax.scatter(x, y + offset, color="tab:red" if row["trajectory_flag"] else "tab:blue")
            ax.annotate(name, (x, y + offset), xytext=(5, 0), textcoords="offset points", fontsize=8)
    ax.set_yticks(range(len(groups)), [label for _, label in groups])
    ax.set_xlabel("Trajectory RMSE (lower = closer to HELLO template)")
    ax.set_title("HELLO replays | red = trajectory flagged, blue = no trajectory flag")
    ax.margins(x=0.16, y=0.15)
    ax.grid(axis="x", alpha=0.2)
    omitted = sum(row["trajectory_rmse"] is None for row in rows)
    fig.text(0.99, 0.01, f"Missing trajectory RMSE: {omitted}", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUTPUT / "trajectory_strip.png", dpi=160)
    plt.close(fig)


def main():
    path = TESTING_ROOT / "popsign_hello_template_v2.npz"
    templates = load_templates(path)
    sidecar = read_scoring_sidecar(path)
    if sidecar is None:
        raise ValueError("Rebuild the HELLO template calibration with testing/dataset_test.py")
    calibration = sidecar["calibration"]["HELLO"]
    rows = []
    with (OUTPUT / "labels.csv").open(encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))
    for entry in labels:
        replay = json.loads((TESTING_ROOT / entry["replay"]).read_text(encoding="utf-8-sig"))
        frames, clip = _replay_landmarks(replay)
        if entry["scenario"] == "reverse":
            frames = frames[::-1].copy()
        elif entry["scenario"] == "repeat":
            frames = np.concatenate([frames, frames])
        sample = _make_replay_sample(
            frames, {**clip, "sign": "HELLO"}, replay["image_width"], replay["image_height"],
            assumed_dimensions=False, target_label="HELLO",
        )
        detection = detect_sample(sample, templates, calibration)
        components = detection["components"]
        weights = [WEIGHTS_V2[g] for g in components]
        scores = [c["score"] for c in components.values()]
        average = np.average(scores, weights=weights) if None not in scores else None
        count = detection.get("confirmed_component_count", 0)
        old_cap = (100, 85, 70, 60)[min(count, 3)]
        trajectory = components["trajectory"]
        rows.append({
            **entry, "trajectory_rmse": trajectory.get("scoring_metrics", {}).get("rmse"),
            "trajectory_flag": (trajectory["status"] == "possible_error"
                                if trajectory["score"] is not None else None),
            "status": detection["status"], "feedback_status": detection["feedback_status"],
            "errors": "|".join(e["measurement_type"] if isinstance(e, dict) else e for e in detection["errors"]),
            "component_count_cap_counterfactual": round(min(old_cap, average), 1) if average is not None else None,
            "weighted_mean": round(float(average), 1) if average is not None else None,
            "family_confidence": json.dumps(detection.get("aggregation_family_confidence"), sort_keys=True),
            "new_cap": detection.get("confirmed_component_score_cap"), "new_score": detection["score"],
        })
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    strip_plot(rows)


if __name__ == "__main__":
    main()
