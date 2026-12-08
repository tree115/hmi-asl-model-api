"""Mô tả dễ đọc 4 thành phần của một lượt thử (hình dạng, hướng, vị trí, chuyển động).

Không dùng để quyết định đúng/sai (việc đó do classifier + error detection). Dùng để:
- hiển thị/ghi log: "ngón [cái, trỏ, giữa, áp út, út] = [0, 1, 0, 0, 0] (chỉ ngón trỏ)";
- so với mẫu của chữ mục tiêu và đưa vào báo cáo.

Lọc nhiễu:
- Trạng thái duỗi/gập từng ngón dùng ngưỡng trễ (hysteresis): đang gập thì phải vượt
  ngưỡng + HYSTERESIS_DEG mới thành duỗi, đang duỗi thì phải xuống dưới ngưỡng -
  HYSTERESIS_DEG mới thành gập; rồi lấy trạng thái chiếm đa số trên các frame.
- Quỹ đạo: bỏ điểm nhảy (dịch chuyển giữa hai frame > JUMP_FACTOR lần trung vị), lọc
  trung vị 3 điểm rồi trung bình trượt 3 điểm; dịch chuyển nhỏ hơn STILL_HAND_WIDTHS
  bàn tay coi như đứng yên.
"""

import numpy as np

from features import feature_extraction as fe

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_VI = {
    "thumb": "ngón cái",
    "index": "ngón trỏ",
    "middle": "ngón giữa",
    "ring": "ngón áp út",
    "pinky": "ngón út",
}

# (chỉ số góc trong 25 góc của calc_angles_per_frame, ngưỡng duỗi tính bằng độ).
# Ngón cái: góc cổ tay - gốc - đầu ngón cái [0, 1, 4]; ngón khác: góc gốc - khớp giữa -
# đầu ngón [5, 6, 8]... (180 = thẳng). Ngưỡng chọn trên ảnh ASL-HG (10 người) theo trạng
# thái chuẩn của chữ cái ASL; độ chính xác cân bằng: cái 0.965, trỏ 0.999, giữa 0.981,
# áp út 0.999, út 0.993 (chọn và đo trên cùng dữ liệu).
FINGER_RULES = {
    "thumb": (1, 140.0),
    "index": (2, 128.0),
    "middle": (4, 120.0),
    "ring": (6, 150.0),
    "pinky": (8, 150.0),
}
HYSTERESIS_DEG = 10.0

STILL_HAND_WIDTHS = 0.15
JUMP_FACTOR = 4.0

_SHAPE_NAMES = {
    (0, 0, 0, 0): "nắm tay",
    (1, 1, 1, 1): "duỗi cả bốn ngón",
    (1, 0, 0, 0): "chỉ ngón trỏ",
    (1, 1, 0, 0): "duỗi ngón trỏ và ngón giữa",
    (1, 1, 1, 0): "duỗi ngón trỏ, ngón giữa và ngón áp út",
    (0, 1, 1, 1): "duỗi ngón giữa, ngón áp út và ngón út",
    (0, 0, 0, 1): "chỉ ngón út",
}


# ---------------------------------------------------------------- hình dạng
def finger_angles(landmarks, width, height):
    """25 góc (độ) của một frame; ValueError nếu landmark không dùng được."""
    points = fe.preprocess_hand(landmarks, width, height)
    return fe.calc_angles_per_frame(np.asarray(points)[None])[0] * 180.0


def hysteresis_states(values, threshold, margin=HYSTERESIS_DEG):
    """Chuỗi góc -> chuỗi 0/1 có trễ, để ngón ở sát ngưỡng không nhấp nháy."""
    states = []
    state = None
    for value in values:
        if state is None:
            state = int(value > threshold)
        elif state == 0 and value > threshold + margin:
            state = 1
        elif state == 1 and value < threshold - margin:
            state = 0
        states.append(state)
    return states


def finger_states(angle_frames):
    """angle_frames: (frames, 25) độ -> {"vector": [5 số 0/1], "per_finger": {...}}."""
    angle_frames = np.asarray(angle_frames, dtype=float)
    per_finger = {}
    vector = []
    for finger in FINGERS:
        column, threshold = FINGER_RULES[finger]
        values = angle_frames[:, column]
        states = hysteresis_states(values, threshold)
        extended = int(sum(states) * 2 > len(states)) if states else 0
        raw = [int(v > threshold) for v in values]
        per_finger[finger] = {
            "extended": extended,
            "median_angle_deg": round(float(np.median(values)), 1),
            "threshold_deg": threshold,
            # Số lần đổi trạng thái nếu không có hysteresis vs có: cho thấy lọc nhiễu có tác dụng.
            "flips_raw": int(np.sum(np.diff(raw) != 0)) if len(raw) > 1 else 0,
            "flips_filtered": int(np.sum(np.diff(states) != 0)) if len(states) > 1 else 0,
        }
        vector.append(extended)
    return {"vector": vector, "label": handshape_label(vector), "per_finger": per_finger}


def handshape_label(vector):
    thumb, *others = vector
    name = _SHAPE_NAMES.get(tuple(others))
    if name is None:
        stretched = [FINGER_VI[f] for f, v in zip(FINGERS[1:], others) if v]
        name = "duỗi " + ", ".join(stretched)
    return name + (", ngón cái duỗi ra" if thumb else "")


def reference_finger_states(template_mean):
    """Trạng thái ngón của mẫu chuẩn (mean 46 đặc trưng; góc đã chia 180)."""
    angles = np.asarray(template_mean, dtype=float)[:25] * 180.0
    vector = [int(angles[FINGER_RULES[f][0]] > FINGER_RULES[f][1]) for f in FINGERS]
    return {
        "vector": vector,
        "label": handshape_label(vector),
        "median_angle_deg": {f: round(float(angles[FINGER_RULES[f][0]]), 1) for f in FINGERS},
    }


# ---------------------------------------------------------------- vị trí
def location(points_frames):
    """Vị trí cổ tay và tâm lòng bàn tay trong khung hình (0..1), kèm nhãn ô 3x3.

    Tọa độ ảnh chưa lật: x nhỏ = bên trái ảnh = phía tay PHẢI của người học.
    Chưa có đầu/ngực (màn luyện chữ cái chỉ gửi landmark bàn tay) nên không so được với cơ thể.
    """
    points = np.asarray(points_frames, dtype=float)
    wrist = np.median(points[:, 0, :2], axis=0)
    palm = np.median(points[:, [0, 5, 9, 13, 17], :2].mean(axis=1), axis=0)
    col = ["phải", "giữa", "trái"][min(2, int(palm[0] * 3))]
    row = ["trên", "giữa", "dưới"][min(2, int(palm[1] * 3))]
    label = "giữa khung hình" if (col, row) == ("giữa", "giữa") else f"{row}, phía {col} của bạn"
    if col == "giữa" and row != "giữa":
        label = f"{row}, chính giữa"
    return {
        "wrist": [round(float(v), 3) for v in wrist],
        "palm_center": [round(float(v), 3) for v in palm],
        "label": label,
    }


# ---------------------------------------------------------------- chuyển động
def _drop_jumps(track, times):
    if len(track) < 4:
        return track, times
    steps = np.linalg.norm(np.diff(track, axis=0), axis=1)
    typical = np.median(steps)
    if typical <= 1e-9:
        return track, times
    keep = np.ones(len(track), bool)
    # Điểm nhảy: tới nó xa VÀ rời nó cũng xa (một frame landmark lỗi), không phải chuyển động thật.
    for i in range(1, len(track) - 1):
        if steps[i - 1] > JUMP_FACTOR * typical and steps[i] > JUMP_FACTOR * typical:
            keep[i] = False
    return track[keep], times[keep]


def _smooth(track):
    if len(track) < 3:
        return track
    padded = np.pad(track, ((1, 1), (0, 0)), mode="edge")
    med = np.stack([np.median(padded[i:i + 3], axis=0) for i in range(len(track))])
    padded = np.pad(med, ((1, 1), (0, 0)), mode="edge")
    return np.stack([padded[i:i + 3].mean(axis=0) for i in range(len(track))])


def movement(points_frames, timestamps_ms, landmark=0, width=1, height=1):
    """Số đo chuyển động của một điểm (mặc định cổ tay), đơn vị = số lần chiều dài
    lòng bàn tay (cổ tay -> gốc ngón giữa), thời gian = giây."""
    points = np.asarray(points_frames, dtype=float)[:, :, :2] * [width, height]
    times = np.asarray(timestamps_ms, dtype=float) / 1000.0
    scale = float(np.median(np.linalg.norm(points[:, 9] - points[:, 0], axis=1)))
    if len(points) < 3 or scale <= 1e-6:
        return None
    track = points[:, landmark] / scale
    raw_n = len(track)
    track, times = _drop_jumps(track, times)
    track = _smooth(track)
    dt = np.diff(times)
    if len(track) < 3 or (dt <= 0).any():
        return None
    velocity = np.diff(track, axis=0) / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    acceleration = np.diff(velocity, axis=0) / dt[1:, None]
    seg = np.diff(track, axis=0)
    path = float(np.linalg.norm(seg, axis=1).sum())
    displacement = track[-1] - track[0]
    # Độ cong: tổng góc đổi hướng (độ) trên quãng đường, bỏ đoạn quá ngắn (đứng yên).
    moving = np.linalg.norm(seg, axis=1) > 0.02
    headings = np.arctan2(seg[moving, 1], seg[moving, 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(headings)))) if len(headings) > 1 else np.array([])
    still = path < STILL_HAND_WIDTHS
    return {
        "point": landmark,
        "frames_used": int(len(track)),
        "jumps_removed": int(raw_n - len(track)),
        "displacement": [round(float(v), 3) for v in displacement],
        "path_length": round(path, 3),
        "mean_speed": round(float(speed.mean()), 3),
        "peak_speed": round(float(speed.max()), 3),
        "mean_acceleration": round(float(np.linalg.norm(acceleration, axis=1).mean()), 3) if len(acceleration) else 0.0,
        # Năng lượng chuyển động: tổng bình phương tốc độ x thời gian.
        "motion_energy": round(float((speed ** 2 * dt).sum()), 3),
        "total_turn_deg": round(float(np.degrees(turn.sum())), 1),
        "curvature_deg_per_unit": round(float(np.degrees(turn.sum()) / path), 1) if path > 1e-6 else 0.0,
        "still": bool(still),
        "label": "đứng yên" if still else direction_label(displacement, path),
    }


def direction_label(displacement, path):
    dx, dy = displacement
    net = float(np.hypot(dx, dy))
    if path > 0 and net < 0.4 * path:
        return "di chuyển rồi quay lại gần chỗ cũ"
    # Ảnh chưa lật: x tăng = sang phía tay TRÁI người học.
    horizontal = "sang trái" if dx > 0 else "sang phải"
    vertical = "xuống" if dy > 0 else "lên"
    if abs(dx) > 2 * abs(dy):
        return f"vuốt {horizontal}"
    if abs(dy) > 2 * abs(dx):
        return f"đi {vertical}"
    return f"đi chéo {vertical} {horizontal}"


# ---------------------------------------------------------------- gộp
def describe_attempt(frames, width, height, timestamps_ms=None, motion_point=0):
    """frames: danh sách landmark (21x3) hoặc None. -> dict 4 thành phần (None nếu không có tay)."""
    usable = [(i, np.asarray(f, dtype=float)) for i, f in enumerate(frames) if f is not None]
    angles, kept = [], []
    for i, points in usable:
        try:
            angles.append(finger_angles(points, width, height))
            kept.append((i, points))
        except ValueError:
            continue
    if not kept:
        return None
    points = np.stack([p for _, p in kept])
    out = {
        "frames_used": len(kept),
        "handshape": finger_states(np.asarray(angles)),
        "location": location(points),
        "movement": None,
    }
    if timestamps_ms is not None and len(kept) >= 3:
        times = [timestamps_ms[i] for i, _ in kept]
        out["movement"] = movement(points, times, motion_point, width, height)
    return out
