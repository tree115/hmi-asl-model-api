"""Mẫu chuẩn phát hiện lỗi từ NHIỀU người, mỗi người trọng số như nhau.

Ba bước (chạy riêng vì cần hai môi trường khác nhau):

1. extract  (cần mediapipe + cv2): ảnh -> landmark + 46 đặc trưng, kèm mã người.
       python -m scripts.multisigner_templates extract --images <thư mục có A/, B/...> \
           --source aslhg --out aslhg.features.npz [--signer-regex ... | --blocks 10]
2. build    (môi trường API): gộp nhiều nguồn, lọc mẫu sai, tính mẫu chuẩn.
       python -m scripts.multisigner_templates build --inputs aslhg.features.npz grass.features.npz \
           --out data/error_templates.npz
3. evaluate (môi trường API): giữ lại một người để thử (leave-one-signer-out), so với mẫu cũ.
       python -m scripts.multisigner_templates evaluate --inputs ... --baseline data/error_templates.npz
4. orient3d-build / orient3d-evaluate: mẫu hướng 3D (errors/orientation3d.py) từ nguồn đầu
   tiên có landmark (ASL-HG), và so luật chấm hướng 3D với luật z-score 2D.
       python -m scripts.multisigner_templates orient3d-build --inputs aslhg.features.npz            --out data/orientation3d_templates.npz
       python -m scripts.multisigner_templates orient3d-evaluate --inputs aslhg.features.npz            danras.features.npz grass.features.npz

Vì sao trọng số theo người: grassknoted có 200-480 ảnh mỗi chữ nhưng của một người. Gộp
thẳng ảnh thì mẫu chuẩn vẫn bị người đó chi phối và độ lệch chuẩn quá hẹp (khác biệt bình
thường giữa các bàn tay bị coi là lỗi). Ở đây: trung bình từng người trước, rồi trung bình
giữa người; phương sai = trung bình phương sai trong từng người + phương sai giữa người.

Lọc mẫu sai (người tham gia làm sai chữ) bằng hai lớp:
- classifier ONNX (huấn luyện trên dữ liệu khác) phải nhận đúng chữ, độ tin cậy >= --min-conf;
  chỉ áp dụng cho nguồn có landmark (grassknoted cũ chỉ còn đặc trưng nên bỏ qua lớp này);
- đồng thuận: mẫu có > 10% đặc trưng lệch |z| > 3 so với mẫu chuẩn gộp bị loại.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from errors.error_detection_static import FEATURE_COUNT, GROUPS, STD_MIN, detect_errors, load_templates
from errors.templates import save_templates
from features import feature_extraction as fe

STATIC = list("ABCDEFGHIKLMNOPQRSTUVWXY")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Cặp (làm chữ a, mục tiêu b) mà thành phần khác nhau đã biết theo ngữ âm ASL.
# Dùng để đo mẫu chuẩn có chỉ ĐÚNG thành phần sai không.
KNOWN_PAIRS = {
    "O": [("H", "U"), ("U", "H"), ("P", "K"), ("K", "P"), ("Q", "G"), ("G", "Q")],
    "H": [("A", "S"), ("S", "A"), ("A", "E"), ("E", "A"), ("M", "N"), ("N", "M"), ("U", "V"),
          ("V", "U"), ("R", "U"), ("U", "R"), ("C", "O"), ("O", "C"), ("B", "A"), ("A", "B"),
          ("D", "F"), ("F", "D"), ("I", "Y"), ("Y", "I"), ("L", "D"), ("W", "V"), ("T", "A")],
}


# ---------------------------------------------------------------- extract
def _signer_of(path, idx_in_class, n_in_class, regex, blocks):
    if regex:
        m = re.search(regex, path.name)
        return m.group(1) if m else "unknown"
    if blocks:
        return f"P{min(blocks - 1, idx_in_class * blocks // max(n_in_class, 1)) + 1:02d}"
    return "S1"


def cmd_extract(args):
    import cv2
    import mediapipe as mp

    root = Path(args.images)
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.upper() in STATIC + ["J", "Z"])
    if not dirs:
        sys.exit(f"Không thấy thư mục chữ cái trong {root}")
    X, y, signer, paths, L, WH = [], [], [], [], [], []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        for d in dirs:
            files = sorted(f for f in d.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
            reasons = Counter()
            for i, f in enumerate(files):
                img = cv2.imread(str(f))
                if img is None:
                    reasons["unreadable"] += 1
                    continue
                if args.max_side and max(img.shape[:2]) > args.max_side:
                    s = args.max_side / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.multi_hand_landmarks:
                    reasons["no_hand"] += 1
                    continue
                lm = np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark], float)
                h, w = img.shape[:2]
                try:
                    feat = fe.extract_static_phonological_features(fe.preprocess_hand(lm, w, h))
                except ValueError:
                    reasons["invalid"] += 1
                    continue
                X.append(feat); y.append(d.name.upper()); L.append(lm); WH.append((w, h)); paths.append(str(f))
                signer.append(f"{args.source}:{_signer_of(f, i, len(files), args.signer_regex, args.blocks)}")
            print(f"{d.name:>3}: dùng {len(files) - sum(reasons.values())}/{len(files)}  bỏ {dict(reasons)}", flush=True)
    np.savez_compressed(args.out, X=np.array(X), y=np.array(y), signer=np.array(signer),
                        paths=np.array(paths), L=np.array(L), WH=np.array(WH))
    print(f"Đã lưu {len(X)} mẫu, {len(set(signer))} người -> {args.out}")


# ---------------------------------------------------------------- load + filter
def load_inputs(paths):
    """Gộp các file .features.npz. File cũ (grassknoted) không có signer/L -> một người."""
    parts = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        n = len(d["y"])
        name = Path(p).name.split(".")[0]
        parts.append({
            "X": d["X"].astype(float),
            "y": np.char.upper(d["y"].astype(str)),
            "signer": d["signer"].astype(str) if "signer" in d.files else np.full(n, f"{name}:S1"),
            "L": d["L"] if "L" in d.files else None,
            "WH": d["WH"] if "WH" in d.files else None,
        })
    return parts


def classifier_filter(parts, min_conf):
    """Giữ mẫu mà classifier ONNX nhận đúng chữ (chỉ nguồn có landmark)."""
    from ai.onnx_alphabet import OnnxAlphabetClassifier

    clf = OnnxAlphabetClassifier()
    for part in parts:
        keep = np.ones(len(part["y"]), bool)
        if part["L"] is not None:
            feats = np.array([clf.features(l.tolist(), int(w), int(h)) for l, (w, h) in zip(part["L"], part["WH"])])
            proba = np.concatenate([clf.predict_proba(feats[i:i + 128]) for i in range(0, len(feats), 128)])
            pred = np.array(clf.labels)[proba.argmax(1)]
            keep = (pred == part["y"]) & (proba.max(1) >= min_conf)
        part["keep_clf"] = keep
    return parts


def concat(parts, mask_key=None):
    sel = [(p, p[mask_key] if mask_key else np.ones(len(p["y"]), bool)) for p in parts]
    X = np.concatenate([p["X"][m] for p, m in sel])
    y = np.concatenate([p["y"][m] for p, m in sel])
    s = np.concatenate([p["signer"][m] for p, m in sel])
    return X, y, s


# ---------------------------------------------------------------- templates
# "std": trung bình + độ lệch chuẩn. "mad": trung vị + MAD x 1.4826 (ý tưởng nhánh Tuyen), ít bị
# ảnh làm sai lẫn trong dữ liệu kéo lệch hơn. Đặt bằng --spread.
SPREAD = "std"
MAD_TO_STD = 1.4826


def _center_spread(rows, how):
    if how == "mad":
        center = np.median(rows, 0)
        return center, MAD_TO_STD * np.median(np.abs(rows - center), 0)
    return rows.mean(0), rows.std(0)


def signer_weighted(X, y, s, min_per_signer=5, spread=None):
    """{chữ: (tâm, độ phân tán)} trọng số đều theo người."""
    how = spread or SPREAD
    floor = STD_MIN
    out = {}
    for c in np.unique(y):
        centers, spreads = [], []
        for sig in np.unique(s[y == c]):
            Xs = X[(y == c) & (s == sig)]
            Xs = Xs[np.isfinite(Xs).all(1)]
            if len(Xs) < min_per_signer:
                continue
            center, within = _center_spread(Xs, how)
            centers.append(center); spreads.append(within)
        if not centers:
            continue
        centers, spreads = np.array(centers), np.array(spreads)
        mean, between = _center_spread(centers, how)
        std = np.sqrt((spreads ** 2).mean(0) + between ** 2)
        out[str(c)] = (mean, np.maximum(std, floor))
    return out


def consensus_mask(X, y, s, z_outlier=3.0, max_ratio=0.1):
    tpl = signer_weighted(X, y, s)
    keep = np.ones(len(y), bool)
    for c, (m, sd) in tpl.items():
        idx = np.where(y == c)[0]
        z = np.abs(X[idx] - m) / sd
        keep[idx] = (z > z_outlier).mean(1) < max_ratio
    return keep


def build(X, y, s):
    keep = consensus_mask(X, y, s)
    return signer_weighted(X[keep], y[keep], s[keep]), keep


# ---------------------------------------------------------------- evaluate
def _flags(x, target, tpl):
    det = detect_errors(x, target, tpl)
    return {g: bool(v["deviations"]) for g, v in det["components"].items()}, det


def _primary(det):
    from feedback.feedback_generation import primary_component_results
    res, _ = primary_component_results(det)
    wrong = [c for c, ok in res.items() if not ok]
    return wrong[0] if wrong else None


def evaluate_on(samples_X, samples_y, tpl):
    """Báo nhầm trên mẫu ĐÚNG + độ chính xác chọn thành phần trên các cặp đã biết."""
    fp_any, fp_comp, n = 0, Counter(), 0
    for x, c in zip(samples_X, samples_y):
        if c not in tpl:
            continue
        flags, _ = _flags(x, c, tpl)
        n += 1
        fp_any += any(flags.values())
        for g, f in flags.items():
            fp_comp[g] += f
    pair_hit, pair_n = Counter(), Counter()
    by_letter = defaultdict(list)
    for x, c in zip(samples_X, samples_y):
        by_letter[c].append(x)
    for comp, pairs in KNOWN_PAIRS.items():
        for a, b in pairs:
            if b not in tpl:
                continue
            for x in by_letter.get(a, []):
                _, det = _flags(x, b, tpl)
                pair_n[comp] += 1
                pair_hit[comp] += _primary(det) == comp
    return {
        "n_correct_samples": n,
        "false_alarm_any": fp_any / n if n else None,
        "false_alarm_by_component": {g: fp_comp[g] / n for g in GROUPS} if n else {},
        "pair_component_accuracy": {c: pair_hit[c] / pair_n[c] for c in pair_n if pair_n[c]},
        "pair_n": dict(pair_n),
    }


def cmd_build(args):
    parts = classifier_filter(load_inputs(args.inputs), args.min_conf)
    X, y, s = concat(parts, "keep_clf")
    y_mask = np.isin(y, STATIC)
    X, y, s = X[y_mask], y[y_mask], s[y_mask]
    tpl, keep = build(X, y, s)
    save_templates(args.out, tpl)
    per_letter = {c: int(len(set(s[keep & (y == c)]))) for c in STATIC}
    print(json.dumps({"letters": len(tpl), "samples_used": int(keep.sum()), "signers": len(set(s)),
                      "signers_per_letter": per_letter}, ensure_ascii=False))


def cmd_evaluate(args):
    parts = classifier_filter(load_inputs(args.inputs), args.min_conf)
    X, y, s = concat(parts, "keep_clf")
    m = np.isin(y, STATIC)
    X, y, s = X[m], y[m], s[m]
    holdout = sorted(sig for sig in set(s) if not args.holdout_prefix or sig.startswith(args.holdout_prefix))
    baseline = load_templates(args.baseline) if args.baseline else None
    rows = []
    for h in holdout:
        test = s == h
        tpl, _ = build(X[~test], y[~test], s[~test])
        row = {"held_out": h, "new": evaluate_on(X[test], y[test], tpl)}
        if baseline:
            row["baseline"] = evaluate_on(X[test], y[test], baseline)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def avg(key, sub=None):
        vals = []
        for r in rows:
            v = r.get(key, {})
            v = v.get("false_alarm_any") if sub is None else v.get("pair_component_accuracy", {}).get(sub)
            if v is not None:
                vals.append(v)
        return round(float(np.mean(vals)), 3) if vals else None

    summary = {"held_out_signers": len(rows)}
    for key in ("new", "baseline"):
        if rows and key in rows[0]:
            summary[key] = {"false_alarm_any": avg(key), "pair_acc_H": avg(key, "H"), "pair_acc_O": avg(key, "O")}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    if args.report:
        Path(args.report).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- hướng 3D
def _orient_source(parts):
    """Nguồn đầu tiên (ASL-HG): mọi ảnh cùng một tay (MediaPipe gán "Left" cho 959/960 ảnh thử)."""
    first = parts[0]
    if first["L"] is None:
        sys.exit("Nguồn đầu tiên phải có landmark (L, WH)")
    keep = first["keep_clf"] & np.isin(first["y"], STATIC)
    return first, keep


def cmd_orient3d_build(args):
    from errors import orientation3d as o3

    first, keep = _orient_source(classifier_filter(load_inputs(args.inputs[:1]), args.min_conf))
    idx = np.where(keep)[0]
    tpl = o3.build_templates(first["L"][idx], first["WH"][idx], first["y"][idx], first["signer"][idx])
    o3.save_templates(args.out, tpl)
    print(json.dumps({c: {"palm": o3.palm_label(t["normal"]), "fingers": o3.finger_label(t["up"]),
                          "thr_normal": round(t["thr_normal"], 1), "thr_up": round(t["thr_up"], 1)}
                      for c, t in tpl.items()}, ensure_ascii=False, indent=1))


def cmd_orient3d_evaluate(args):
    """LOSO trên từng người của nguồn đầu tiên: báo nhầm hướng trên mẫu đúng, và chỉ đúng
    thành phần ở KNOWN_PAIRS, luật 2D (z-score) vs luật 3D với vài ngưỡng excess."""
    import copy

    import feedback.feedback_generation as fg
    from errors import orientation3d as o3

    parts = classifier_filter(load_inputs(args.inputs), args.min_conf)
    first, keep = _orient_source(parts)
    others = [(p, p["keep_clf"] & np.isin(p["y"], STATIC)) for p in parts[1:]]
    axes = []
    for points, (w, h) in zip(first["L"], first["WH"]):
        try:
            axes.append(o3.palm_axes(points, w, h))
        except ValueError:
            axes.append(None)
    ratios = [1.0, 1.5, 2.0]

    def primary(det, ratio):
        det = copy.deepcopy(det)
        if ratio is None:
            det["components"]["orientation"].pop("angle_3d", None)
        else:
            fg.ORIENTATION_FIRST_EXCESS = ratio
        res, _ = fg.primary_component_results(det)
        wrong = [c for c, ok in res.items() if not ok]
        return wrong[0] if wrong else None

    rows = defaultdict(list)
    saved = fg.ORIENTATION_FIRST_EXCESS
    for signer in sorted(set(first["signer"][keep])):
        test, train = keep & (first["signer"] == signer), keep & (first["signer"] != signer)
        X = np.concatenate([first["X"][train]] + [p["X"][m] for p, m in others])
        y = np.concatenate([first["y"][train]] + [p["y"][m] for p, m in others])
        s = np.concatenate([first["signer"][train]] + [p["signer"][m] for p, m in others])
        tpl, _ = build(X, y, s)
        ti = np.where(train)[0]
        o3t = o3.build_templates(first["L"][ti], first["WH"][ti], first["y"][ti], first["signer"][ti])
        idx = [i for i in np.where(test)[0] if axes[i] is not None]

        def det_for(i, target):
            det = detect_errors(first["X"][i], target, tpl)
            det["components"]["orientation"]["angle_3d"] = o3.compare(axes[i], o3t[target])
            return det

        old, new = [], []
        for i in idx:
            comp = det_for(i, first["y"][i])["components"]["orientation"]
            old.append(bool(comp["deviations"]))
            new.append(not comp["angle_3d"]["accepted"])
        rows["false_alarm_O_2d"].append(np.mean(old))
        rows["false_alarm_O_3d"].append(np.mean(new))
        hits = defaultdict(list)
        for comp, pairs in KNOWN_PAIRS.items():
            for a, b in pairs:
                for i in (i for i in idx if first["y"][i] == a):
                    det = det_for(i, b)
                    hits[f"pair_{comp}_2d"].append(primary(det, None) == comp)
                    for r in ratios:
                        hits[f"pair_{comp}_3d_excess{r}"].append(primary(det, r) == comp)
        for key, values in hits.items():
            rows[key].append(np.mean(values))
        print(signer, json.dumps({k: round(float(v[-1]), 3) for k, v in rows.items()}), flush=True)
    fg.ORIENTATION_FIRST_EXCESS = saved
    print("SUMMARY " + json.dumps({k: round(float(np.mean(v)), 3) for k, v in rows.items()}))


# ---------------------------------------------------------------- skeleton (khung xương Cấp 2)
def median_skeletons(L, y, s, letters=None):
    """{chữ: (21,3) trung vị landmark các người, cổ tay ở gốc, đơn vị = chiều dài lòng bàn tay}.

    Chuẩn hoá giống cmd_render: p = L - L[0] rồi chia cho độ dài 2D cổ tay -> gốc ngón trỏ,
    nên x,y ở FE chỉ cần nhân với chiều dài lòng bàn tay của người học và đặt tại cổ tay
    của họ (z của MediaPipe chỉ là độ sâu tương đối, giữ lại để log)."""
    y = np.char.upper(y.astype(str))
    s = s.astype(str)
    out = {}
    for c in letters or STATIC:
        per_signer = []
        for sig in sorted(set(s[y == c])):
            pts = []
            for k in np.where((y == c) & (s == sig))[0]:
                p = L[k] - L[k][0]
                sc = np.linalg.norm(p[9, :2]) or 1
                pts.append(p / sc)
            if pts:
                per_signer.append(np.median(pts, 0))
        if per_signer:
            out[str(c)] = np.median(per_signer, 0)
    return out


def cmd_skeleton_build(args):
    """Khung xương trung vị từng chữ (nội dung Cấp 2) -> npz cho API nạp (AI_SKELETON_DATA)."""
    parts = [p for p in load_inputs(args.inputs) if p["L"] is not None]
    skipped = len(args.inputs) - len(parts)
    if not parts:
        sys.exit("Không nguồn nào có landmark (L); chạy lại extract cho nguồn cũ")
    L = np.concatenate([p["L"] for p in parts])
    y = np.concatenate([p["y"] for p in parts])
    s = np.concatenate([p["signer"] for p in parts])
    m = np.isin(y, STATIC)
    out = median_skeletons(L[m], y[m], s[m], letters=args.letters or STATIC)
    if not out:
        sys.exit("Không tạo được khung xương nào từ các nguồn đã cho")
    labels = sorted(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, labels=np.array(labels),
                        landmarks=np.stack([out[c] for c in labels]))
    print(json.dumps({"letters": len(labels),
                      "signers_per_letter": {c: int(len(set(s[y == c]))) for c in labels},
                      "skipped_sources_no_landmarks": skipped}, ensure_ascii=False))


# ---------------------------------------------------------------- render (kiểm tra bằng mắt)
def cmd_render(args):
    """Vẽ khung xương trung bình (landmark đã chuẩn hoá) của từng chữ, theo từng người."""
    import cv2

    d = np.load(args.input, allow_pickle=False)
    L, y, s = d["L"], np.char.upper(d["y"].astype(str)), d["signer"].astype(str)
    conn = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    signers = sorted(set(s))
    cell = 120
    for c in args.letters or STATIC:
        canvas = np.full((cell + 24, cell * (len(signers) + 1), 3), 255, np.uint8)
        allp = []
        for j, sig in enumerate(signers):
            idx = np.where((y == c) & (s == sig))[0]
            if not len(idx):
                continue
            pts = []
            for k in idx:
                p = L[k][:, :2] - L[k][0, :2]
                sc = np.linalg.norm(p[9]) or 1
                pts.append(p / sc)
            p = np.median(pts, 0); allp.append(p)
            _draw(cv2, canvas, p, j * cell, cell, conn)
            cv2.putText(canvas, sig.split(":")[-1], (j * cell + 4, cell + 18), 0, .45, (0, 0, 0), 1)
        if allp:
            _draw(cv2, canvas, np.median(allp, 0), len(signers) * cell, cell, conn, (40, 40, 200))
            cv2.putText(canvas, "median", (len(signers) * cell + 4, cell + 18), 0, .45, (40, 40, 200), 1)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        # cv2.imwrite không ghi được đường dẫn có ký tự Unicode trên Windows.
        ok, buf = cv2.imencode(".png", canvas)
        if ok:
            (Path(args.out_dir) / f"{c}.png").write_bytes(buf.tobytes())
    print("Đã vẽ vào", args.out_dir)


def _draw(cv2, canvas, p, x0, cell, conn, color=(60, 60, 60)):
    q = p - p.min(0)
    q = q / (q.max() or 1) * (cell - 20) + 10
    q = q.astype(int)
    for a, b in conn:
        cv2.line(canvas, (x0 + q[a, 0], q[a, 1]), (x0 + q[b, 0], q[b, 1]), color, 2)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--images", required=True); e.add_argument("--source", required=True)
    e.add_argument("--out", required=True); e.add_argument("--signer-regex"); e.add_argument("--blocks", type=int)
    e.add_argument("--max-side", type=int, default=1280)
    for name in ("build", "evaluate"):
        p = sub.add_parser(name); p.add_argument("--inputs", nargs="+", required=True)
        p.add_argument("--min-conf", type=float, default=0.6)
        if name == "build":
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--baseline"); p.add_argument("--holdout-prefix", default="aslhg:"); p.add_argument("--report")
        p.add_argument("--spread", choices=("std", "mad"), default="std")
    r = sub.add_parser("render"); r.add_argument("--input", required=True); r.add_argument("--out-dir", required=True)
    r.add_argument("--letters", nargs="*")
    k = sub.add_parser("skeleton-build"); k.add_argument("--inputs", nargs="+", required=True)
    k.add_argument("--out", required=True); k.add_argument("--letters", nargs="*")
    for name in ("orient3d-build", "orient3d-evaluate"):
        p = sub.add_parser(name); p.add_argument("--inputs", nargs="+", required=True)
        p.add_argument("--min-conf", type=float, default=0.6)
        if name == "orient3d-build":
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    global SPREAD
    SPREAD = getattr(args, "spread", SPREAD)
    {"extract": cmd_extract, "build": cmd_build, "evaluate": cmd_evaluate, "render": cmd_render,
     "skeleton-build": cmd_skeleton_build,
     "orient3d-build": cmd_orient3d_build, "orient3d-evaluate": cmd_orient3d_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
