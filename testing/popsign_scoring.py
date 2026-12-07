"""Score PopSign replays and reuse calibration across the per-label test runners."""

from html import escape
import json
from pathlib import Path

import numpy as np

from errors.error_detection_dynamic import (
    WEIGHTS_V2,
    aggregate_v2_score,
    detect_errors,
    file_digest,
    read_scoring_sidecar,
    _FEATURES,
)
from errors.feature_sample import fit_scoring_calibration
from errors.threshold_config import SCORING_CACHE_VERSION
from features.feature_extraction_dynamic import V2_FEATURE_PROFILE


TEMPLATE_AGGREGATION_METHOD = (
    f"signer_balanced_wrist_phases_dtw_band_20_{V2_FEATURE_PROFILE}_curvature_range_body_scaled_anchor_class_d_clip_loo"
)
CURVATURE_PLOT_FEATURES = (
    "dominant_index_curvature",
    "dominant_middle_curvature",
    "dominant_ring_curvature",
)


def _curvature_clip_medians(sample):
    features = np.asarray(sample.get("features"), dtype=float)
    if features.ndim != 2:
        raise ValueError("Curvature plot samples must contain a 2D feature array")
    feature_indices = {
        metadata["feature"]: index
        for index, metadata in _FEATURES[2].items()
    }
    validity = sample.get("feature_validity")
    if validity is not None:
        validity = np.asarray(validity)
        if validity.shape != features.shape or validity.dtype != bool:
            raise ValueError("Curvature plot feature_validity must match features")

    medians = {}
    for feature in CURVATURE_PLOT_FEATURES:
        index = feature_indices[feature]
        values = features[:, index]
        valid = np.isfinite(values) & (values != 0)
        if validity is not None:
            valid &= validity[:, index]
        if valid.any():
            medians[feature] = float(np.median(values[valid]))
    return medians


def write_curvature_distribution_plot(
    samples, candidate_sample, candidate_label, output_path
):
    """Write an SVG strip/box plot without assigning a class to the candidate."""
    distributions = {
        feature: []
        for feature in CURVATURE_PLOT_FEATURES
    }
    for sample in samples:
        medians = _curvature_clip_medians(sample)
        for feature, value in medians.items():
            distributions[feature].append(value)
    if not any(distributions.values()):
        raise ValueError("No valid curvature values are available for plotting")
    candidate = _curvature_clip_medians(candidate_sample)

    width, height = 900, 500
    left, top, plot_height = 90, 55, 330
    bottom = top + plot_height
    x_positions = (200, 450, 700)
    y = lambda value: top + (3.0 - value) * plot_height / 2.0
    label = escape(str(candidate_sample.get("label", "target")))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<title>{label} curvature feature distributions</title>",
        "<desc>Per-clip medians for template clips and an unlabelled attempt.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="450" y="30" text-anchor="middle" font-size="18" font-family="sans-serif">{label} curvature per clip (template assumed correct; attempt unlabelled)</text>',
    ]
    for tick in (1.0, 1.5, 2.0, 2.5, 3.0):
        tick_y = y(tick)
        parts.extend(
            (
                f'<line x1="{left}" y1="{tick_y:.1f}" x2="850" y2="{tick_y:.1f}" stroke="#dddddd"/>',
                f'<text x="{left - 12}" y="{tick_y + 4:.1f}" text-anchor="end" font-size="12" font-family="sans-serif">{tick:g}</text>',
            )
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333"/>'
    )
    for x, feature in zip(x_positions, CURVATURE_PLOT_FEATURES):
        values = np.asarray(distributions[feature], dtype=float)
        if values.size:
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            parts.extend(
                (
                    f'<line x1="{x}" y1="{y(float(values.min())):.1f}" x2="{x}" y2="{y(float(values.max())):.1f}" stroke="#2463a6" stroke-width="2"/>',
                    f'<line x1="{x - 12}" y1="{y(float(values.min())):.1f}" x2="{x + 12}" y2="{y(float(values.min())):.1f}" stroke="#2463a6"/>',
                    f'<line x1="{x - 12}" y1="{y(float(values.max())):.1f}" x2="{x + 12}" y2="{y(float(values.max())):.1f}" stroke="#2463a6"/>',
                    f'<rect x="{x - 25}" y="{y(float(q3)):.1f}" width="50" height="{max(1.0, y(float(q1)) - y(float(q3))):.1f}" fill="#dbeafe" stroke="#2463a6"/>',
                    f'<line x1="{x - 25}" y1="{y(float(median)):.1f}" x2="{x + 25}" y2="{y(float(median)):.1f}" stroke="#174378" stroke-width="2"/>',
                )
            )
            for index, value in enumerate(values):
                jitter = ((index * 37) % 25) - 12
                parts.append(
                    f'<circle cx="{x + jitter}" cy="{y(float(value)):.1f}" r="3" fill="#2463a6" fill-opacity="0.62"/>'
                )
        value = candidate.get(feature)
        if value is not None:
            candidate_x = x + 34
            candidate_y = y(value)
            parts.append(
                f'<path d="M {candidate_x - 6} {candidate_y - 6} L {candidate_x + 6} {candidate_y + 6} M {candidate_x - 6} {candidate_y + 6} L {candidate_x + 6} {candidate_y - 6}" stroke="#b45309" stroke-width="3"/>'
            )
        parts.append(
            f'<text x="{x}" y="{bottom + 28}" text-anchor="middle" font-size="13" font-family="sans-serif">{escape(feature.replace("dominant_", "", 1).replace("_curvature", ""))}</text>'
        )
    parts.extend(
        (
            '<circle cx="260" cy="455" r="4" fill="#2463a6"/>',
            '<text x="272" y="459" font-size="12" font-family="sans-serif">template clips (assumed correct)</text>',
            '<path d="M 560 449 L 572 461 M 560 461 L 572 449" stroke="#b45309" stroke-width="3"/>',
            f'<text x="580" y="459" font-size="12" font-family="sans-serif">{escape(candidate_label)} (unlabelled)</text>',
            "</svg>",
        )
    )
    Path(output_path).write_text("\n".join(parts) + "\n", encoding="utf-8")


def detect_sample(sample, templates, calibration=None, top_k=5, *, include_sample_handedness=False):
    detection = detect_errors(
        sample,
        sample["label"],
        templates,
        calibration=calibration,
        include_metrics=bool(calibration),
        top_k=top_k,
    )
    if include_sample_handedness:
        detection["handedness"] = sample["handedness"]
    components = detection["components"]
    full_weights = {group: WEIGHTS_V2[group] for group in components}
    if calibration:
        legacy_scores = [
            item.get("legacy_score", item["score"]) for item in components.values()
        ]
        detection["legacy_score"] = (
            round(
                float(np.average(legacy_scores, weights=list(full_weights.values()))), 1
            )
            if all(score is not None for score in legacy_scores)
            else None
        )
    core_groups = ("handshape", "orientation", "location", "trajectory")
    core_weights = {group: WEIGHTS_V2[group] for group in core_groups}
    core_score = aggregate_v2_score(components, core_weights)
    return {
        **detection,
        "scoring_profiles": [
            {
                "name": "full",
                "weights": full_weights,
                "score": detection["score"],
            },
            {
                "name": "phonological_core",
                "weights": core_weights,
                "score": core_score,
            },
        ],
        "quality": {
            **detection["quality"],
            "status": (
                "insufficient_tracking"
                if detection.get("tracking_issue")
                else "partial" if detection["missing_required_components"] else "usable"
            ),
            "image_dimensions": sample.get("image_dimensions"),
        },
    }


def print_replay_scores(label, output_path, detection):
    scores = " | ".join(f"{p['name']}={p['score']}" for p in detection["scoring_profiles"])
    print(f"[{label}] {output_path.name} | {scores}")
    handshape_metrics = detection["components"].get("handshape", {}).get(
        "scoring_metrics", {}
    )
    index_curvature = handshape_metrics.get("index_curvature_diagnostic")
    if index_curvature is not None:
        print(
            f"[{label}] dominant_index_curvature "
            f"z={index_curvature['z_score']:.2f} "
            f"d={index_curvature['normalized_distance']:.4f} "
            f"(max |z|={index_curvature['max_abs_z_score']:.2f}, "
            f"max d={index_curvature['max_normalized_distance']:.4f})"
        )
    print(f"[{label}] Error detection JSON: {output_path}")


def load_scoring_calibration(
    paths,
    templates,
    make_sample,
    *,
    template_method,
    target_frames,
    plot_candidate=None,
    candidate_label="unlabelled attempt",
):
    path = paths.template_path.with_suffix(".scoring.json")
    sources = (paths.template_path, paths.clips_path, paths.clips_metadata_path)
    fingerprint = [
        template_method,
        TEMPLATE_AGGREGATION_METHOD,
        *[file_digest(source) for source in sources],
    ]
    cache = read_scoring_sidecar(paths.template_path, fingerprint=fingerprint)

    def load_samples():
        metadata = json.loads(paths.clips_metadata_path.read_text(encoding="utf-8"))
        with np.load(paths.clips_path, allow_pickle=False) as archive:
            return [
                make_sample(archive[record["array_key"]], record, paths.label)
                for record in metadata["clips"]
            ]

    def write_plot(samples):
        if plot_candidate is not None:
            write_curvature_distribution_plot(
                samples,
                plot_candidate,
                candidate_label,
                paths.template_path.with_suffix(".curvature.svg"),
            )

    if cache is not None and isinstance(cache.get("calibration"), dict):
        templates["geometric_spread"] = cache["geometric_spread"]
        if plot_candidate is not None:
            write_plot(load_samples())
        return cache["calibration"]

    samples = load_samples()
    print(
        f"Fitting scoring calibration with leave-one-clip-out folds from {len(samples)} clips"
    )
    spread = {}
    calibration = fit_scoring_calibration(
        samples, target_frames, geometric_spread=spread
    )
    templates["geometric_spread"] = spread
    write_plot(samples)
    path.write_text(
        json.dumps(
            {
                "version": SCORING_CACHE_VERSION,
                "sources": fingerprint,
                "template_sha256": file_digest(sources[0]),
                "calibration": calibration,
                "geometric_spread": spread,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return calibration
