"""Localize planar feedback on the signing fingertip's DTW path."""
import numpy as np
from itertools import product

from errors.error_detection_dynamic import _dtw_path
from ai.motion import fit_z
from features.jz_planar import j_geometry


def track(sequence, label):
    return sequence[:, :2] if label == "J" else sequence[:, 2:4]


def stroke_marks(path, label):
    n = len(path)
    if label == "J":
        low, _, _ = j_geometry(path[2:-2])
        return [0, low + 2, n - 1]

    def residual(a, b):
        points = path[a:b + 1] - path[a]
        vector = points[-1]
        t = np.clip(points @ vector / max(vector @ vector, 1e-8), 0, 1)
        return np.sum((points - t[:, None] * vector) ** 2)

    costs = {(a, b): residual(a, b) for a in range(n) for b in range(a + 2, n)}
    _, i, j = min((costs[0, i] + costs[i, j] + costs[j, n-1], i, j)
                  for i in range(2, n-4) for j in range(i+2, n-2))
    return [0, i, j, n-1]


def profile(rows, label, medoid):
    seq = medoid["planar"]["sequence"]
    aspect = np.concatenate([r["planar"]["aspect"] for r in rows])
    return dict(planar_reference=seq, stroke_marks=stroke_marks(track(seq, label), label),
                aspect_limits=np.quantile(aspect, [.05, .95]) * [.7, 1.35])


RETRY = "Hãy đặt tay thẳng về phía camera, giữ cả bàn tay trong khung rồi quay lại."


def _timing_bounds(path, label, kept, frames, marks, matches):
    """Bracket DTW boundaries with observed geometry and one source frame of uncertainty."""
    if label == "J":
        low, descent, hook = j_geometry(path[kept])
        if descent <= 0 or hook <= 0 or low in (0, len(kept)-1):
            return None
        geometry = [0, low, len(kept)-1]
    else:
        if not fit_z(path[kept])["matched"]:
            return None
        geometry = stroke_marks(path[kept], label)
    bounds = []
    for step, candidate in zip(marks, geometry):
        alternatives = [*matches[step], kept[candidate]]
        lo, hi = min(alternatives), max(alternatives)
        near = kept[(frames[kept] >= frames[lo]-1) & (frames[kept] <= frames[hi]+1)]
        bounds.append((int(near[0]), int(near[-1])))
    return bounds


def _robust_pace(bounds, i, expected):
    # Use the same selected boundary for a stroke and the whole duration.
    differences = []
    for boundaries in product(*bounds):
        if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
            return 0.
        fraction = (boundaries[i+1]-boundaries[i]) / (boundaries[-1]-boundaries[0])
        differences.append(fraction - expected)
    if min(differences) <= 0 <= max(differences):
        return 0.
    return min(differences, key=abs)


def feedback(features, reference, label):
    planar = features["planar"]
    lo, hi = reference["aspect_limits"]
    aspect = planar["aspect"]
    if features["hand_coverage"] < .85 or np.mean((aspect >= lo) & (aspect <= hi)) < .85:
        return None
    actual, expected = planar["sequence"], reference["planar_reference"]
    path, ref = track(actual, label), track(expected, label)
    frames = np.asarray(features["source_frames"])
    missing = np.asarray(features.get("unobserved_frames", []))
    kept = np.flatnonzero(~np.isin(frames, missing))
    if len(np.unique(frames[kept])) < 3:
        return None
    pairs, _ = _dtw_path(path[kept], ref, np.ones(2))
    q, r = np.asarray(pairs).T
    q = kept[q]
    cross = path[q, 0]*ref[r, 1] - path[q, 1]*ref[r, 0]
    angle = np.clip(np.arctan2(cross.sum(), (path[q]*ref[r]).sum()),
                    -np.deg2rad(8), np.deg2rad(8))
    c, s = np.cos(angle), np.sin(angle)
    path = path @ np.array([[c, s], [-s, c]])
    pairs, _ = _dtw_path(path[kept], ref, np.ones(2))
    matches = [[] for _ in ref]
    for a, b in pairs:
        matches[b].append(kept[a])
    marks = reference["stroke_marks"]
    mapped = [int(np.median(matches[k])) for k in marks]
    mapped[0], mapped[-1] = kept[0], kept[-1]
    bounds = _timing_bounds(path, label, kept, frames, marks, matches)
    issues = []

    def add(rank, magnitude, message, a, b, kind):
        if magnitude > 1:
            issues.append((rank, -float(magnitude), dict(message=message, kind=kind,
                          input_frames=[int(frames[a]), int(frames[b])])))

    for at_start in (True, False):
        steps = np.arange(len(ref)) if at_start else np.arange(len(ref)-1, -1, -1)
        anchors = []
        for k in steps[:max(3, len(ref)//5)]:
            a = int(matches[k][len(matches[k])//2])
            if anchors and frames[a] == frames[anchors[-1][1]]:
                continue
            anchors.append((k, a))
            if len(anchors) == 3:
                break
        if len(anchors) < 3:
            continue
        ks, samples = np.array(sorted(anchors)).T
        first, last = samples[0], samples[-1]
        if np.any((missing >= frames[first]) & (missing <= frames[last])):
            continue
        for col, name in enumerate(("cái", "trỏ", "giữa", "áp út", "út"), 4):
            delta = actual[samples, col] - expected[ks, col]
            for sign, action in ((-1, "duỗi thêm"), (1, "gập thêm")):
                add(0, min(sign*delta)/.45, f"Ngón {name} cần {action}.", first, last, "handshape")
        if features["preprocessing"]["handedness"] and np.all(actual[samples,-1]*expected[ks,-1] < -.8):
            add(1, 2, "Kiểm tra mặt lòng bàn tay so với mẫu.", first, last, "orientation")
    for i, (u, v, a, b) in enumerate(zip(marks, marks[1:], mapped, mapped[1:])):
        name = (("xuống", "cong") if label == "J" else ("ngang đầu", "chéo", "ngang cuối"))[i]
        observed = kept[(kept >= a) & (kept <= b)]
        if len(np.unique(frames[observed])) < 3:
            continue
        x, y = path[b]-path[a], ref[v]-ref[u]
        cosine = x@y / max(np.linalg.norm(x)*np.linalg.norm(y), 1e-8)
        add(1, (1-cosine)/.5, f"Kiểm tra hướng nét {name}.", a, b, "direction")
        length = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        delta = length(path[observed])-length(ref[u:v+1])
        size = "ngắn" if delta < 0 else "dài"
        add(2, abs(delta)/max(.2, .35*length(ref[u:v+1])), f"Nét {name} quá {size}.", a, b, "size")
        if bounds is None:
            continue
        pace = _robust_pace(bounds, i, (v-u)/(len(ref)-1))
        tempo = "chậm" if pace > 0 else "nhanh"
        add(3, abs(pace)/.18, f"Nét {name} quá {tempo} so với toàn động tác.", a, b, "rhythm")
    result = {}
    for _, _, item in sorted(issues, key=lambda x: x[:2]):
        result.setdefault("rhythm" if item["kind"] == "rhythm" else item["message"], item)
    peak = max((-negative for _, negative, _ in issues), default=0.)
    return list(result.values())[:2], round(100 / (1 + max(0., peak - 1)), 1)
