"""Đọc file JSON do trang thu dữ liệu (collector/index.html) xuất ra.

Mỗi file là của một người tham gia (schema "signora-collector-v1"). Mỗi mẫu đã có
đủ trường để gửi thẳng tới /api/v1/ai/predict/attempt (xem to_attempt_request).

Chạy:
    python -m scripts.collector_data data/collected/            # thống kê số mẫu
    python -m scripts.collector_data data/collected/ --predict  # chạy model, in độ chính xác

--predict gọi API ngay trong tiến trình (không cần bật server).
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "signora-collector-v1"
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def load_collector_files(paths):
    """Đọc các file/thư mục JSON, trả danh sách mẫu (mỗi mẫu có thêm 'participant').

    Bỏ qua mẫu trùng id (khi một người gửi lại file đã xuất trước đó).
    """
    files = []
    for p in map(Path, paths):
        files.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])

    samples, seen = [], set()
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"{f}: không phải file collector ({data.get('schema')!r})")
        if data.get("mirrored") is not False:
            raise ValueError(f"{f}: landmark phải là khung gốc (mirrored: false)")
        session = str(data["participant"]).upper()
        # Từ bản 3.0: participant_code là mã trang tự sinh một lần cho mỗi trình duyệt, nên nhiều phiên
        # (file) trên cùng trình duyệt gộp lại theo mã này. Không có mã thì mỗi phiên là một người.
        participant = str(data.get("participant_code") or session).upper()
        info = data.get("info") or {}
        for s in data["samples"]:
            if s["id"] in seen:
                continue
            seen.add(s["id"])
            samples.append({**s, "participant": participant, "session": session, "info": info,
                            "source_file": f.name})
    return samples


def to_attempt_request(sample):
    """Chuyển một mẫu thành body cho POST /api/v1/ai/predict/attempt."""
    return {
        "client_attempt_id": sample["id"][:80],
        "target_label": sample["letter"],
        "image_width": sample["image_width"],
        "image_height": sample["image_height"],
        "coordinate_space": "mediapipe_image_normalized_v1",
        "mirrored": False,
        "frames": [
            {
                "handedness": f.get("handedness"),
                "timestamp_ms": f["timestamp_ms"],
                "landmarks": f.get("landmarks"),
            }
            for f in sample["frames"]
        ],
    }


def summarize(samples):
    """Bảng số mẫu theo người tham gia x chữ cái."""
    table = defaultdict(Counter)
    for s in samples:
        table[s["participant"]][s["letter"]] += 1
    return {p: dict(c) for p, c in sorted(table.items())}


def predict_all(samples):
    """Chạy /predict/attempt cho từng mẫu, trả danh sách kết quả."""
    from fastapi.testclient import TestClient

    from api.main import app

    results = []
    with TestClient(app) as client:
        for s in samples:
            r = client.post("/api/v1/ai/predict/attempt", json=to_attempt_request(s))
            body = r.json() if r.status_code == 200 else {}
            results.append(
                {
                    "id": s["id"],
                    "participant": s["participant"],
                    "letter": s["letter"],
                    "http_status": r.status_code,
                    "status": body.get("status", "http_error"),
                    "predicted": body.get("predicted_label"),
                    "correct": body.get("matches_target") is True,
                }
            )
    return results


def _print_counts(samples):
    table = summarize(samples)
    print(f"{len(samples)} mẫu, {len(table)} người tham gia\n")
    print("Người  " + " ".join(f"{l:>3}" for l in LETTERS) + "  Tổng")
    for p, counts in table.items():
        row = " ".join(f"{counts.get(l, 0):>3}" for l in LETTERS)
        print(f"{p:<6} {row}  {sum(counts.values()):>4}")
    sizes = Counter((s["image_width"], s["image_height"]) for s in samples)
    hands = Counter(
        f.get("handedness") for s in samples for f in s["frames"] if f.get("landmarks")
    )
    print("\nKích thước camera:", dict(sizes))
    print("Tay (theo khung):", dict(hands))
    people = {}
    for s in samples:
        people.setdefault(s["participant"], s.get("info") or {})
    print("Người theo thiết bị:", dict(Counter(str(i.get("device", "?")) for i in people.values())))


def _print_accuracy(results):
    def acc(rows):
        return sum(r["correct"] for r in rows) / len(rows) if rows else 0.0

    print(f"\nĐộ chính xác chung: {acc(results):.1%} ({sum(r['correct'] for r in results)}/{len(results)})")
    print("Trạng thái:", dict(Counter(r["status"] for r in results)))
    for key, title in (("participant", "Theo người"), ("letter", "Theo chữ")):
        groups = defaultdict(list)
        for r in results:
            groups[r[key]].append(r)
        print(f"\n{title}:")
        for k in sorted(groups):
            rows = groups[k]
            wrong = Counter(r["predicted"] for r in rows if not r["correct"] and r["predicted"])
            extra = f"  hay nhầm: {dict(wrong.most_common(3))}" if wrong else ""
            print(f"  {k:<6} {acc(rows):6.1%}  ({len(rows)} mẫu){extra}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="File JSON hoặc thư mục chứa file JSON")
    parser.add_argument("--predict", action="store_true", help="Chạy model và in độ chính xác")
    parser.add_argument("--out", help="Ghi kết quả từng mẫu ra file JSON (cùng --predict)")
    args = parser.parse_args(argv)

    samples = load_collector_files(args.paths)
    _print_counts(samples)
    if args.predict:
        results = predict_all(samples)
        _print_accuracy(results)
        if args.out:
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
