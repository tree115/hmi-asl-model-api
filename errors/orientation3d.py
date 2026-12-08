"""Hướng bàn tay 3D: vectơ pháp tuyến lòng bàn tay + hướng các ngón, so với mẫu bằng GÓC (độ).

Bổ sung cho 4 đặc trưng hướng 2D trong feature_extraction (chỉ dùng x, y). Ở đây dùng cả z
của MediaPipe để biết lòng bàn tay hướng ra trước, úp xuống hay quay ngang, và chấm theo
ngưỡng góc như các paper đánh giá ký hiệu (lệch <= 20° thì đạt).

Hệ tọa độ: landmark chuẩn hóa của MediaPipe trên ảnh CHƯA lật gương; x tăng sang phải ảnh,
y tăng xuống dưới, z tăng ra xa camera (z cùng tỉ lệ với x). Nhân x, z với chiều rộng và y
với chiều cao ảnh để ba trục cùng đơn vị pixel.

Tay trái/phải: hai tay là ảnh gương của nhau nên pháp tuyến tính bằng tích có hướng bị đảo
chiều. Mẫu chuẩn (ASL-HG) là tay phải: ảnh chữ B có gốc ngón trỏ bên phải gốc ngón út (100%).
FE (MediaPipe Tasks trên video chưa lật) gắn nhãn "Right" cho tay phải thật: thử trên app ngày
29/11/2026, tay phải làm B lòng bàn tay hướng camera bị báo "hướng vào người" khi còn dùng "Left".
(MediaPipe bản cũ dùng để trích ASL-HG lại gắn "Left", nên không dùng nhãn của bản cũ.)
Khung có nhãn khác TEMPLATE_HAND được lật trục x trước khi tính, để so cùng chiều.
"""

import os

import numpy as np

# Nhãn FE gửi cho tay cùng chiều với mẫu chuẩn (tay phải). Nếu thử trên camera thật thấy hướng
# bị đảo (làm B lòng bàn tay hướng camera mà bị báo "hướng vào người"), đặt AI_TEMPLATE_HANDEDNESS=Left.
TEMPLATE_HAND = os.environ.get("AI_TEMPLATE_HANDEDNESS", "Right")
OTHER_HAND = "Left" if TEMPLATE_HAND == "Right" else "Right"
# Ngưỡng tối thiểu theo paper; chữ nào người làm đúng vẫn dao động nhiều hơn (C, O, P, Q...)
# thì dùng phân vị 95 của chính chữ đó (lưu trong file mẫu).
ACCEPT_DEG_MIN = 20.0
PALM_POINTS = (0, 5, 9, 17)


def to_template_hand(landmarks, handedness):
    """Lật trục x nếu tay khác chiều với tay trong mẫu chuẩn."""
    points = np.asarray(landmarks, dtype=float).copy()
    if handedness and handedness != TEMPLATE_HAND:
        points[:, 0] = 1.0 - points[:, 0]
    return points


def palm_axes(landmarks, width, height):
    """-> (normal, up): vectơ đơn vị pháp tuyến hướng RA KHỎI lòng bàn tay, và hướng
    từ cổ tay tới gốc ngón giữa (hướng các ngón). ValueError nếu không tính được."""
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("cần 21 landmark (x, y, z) hữu hạn")
    pixels = points * np.array([width, height, width], dtype=float)
    up = pixels[9] - pixels[0]
    across = pixels[17] - pixels[5]
    # Với tay phải (nhãn "Left"), across x up hướng ra MU bàn tay: kiểm tra trên ASL-HG,
    # chữ B (lòng bàn tay hướng camera) cho z > 0 nên đổi dấu.
    normal = -np.cross(across, up)
    n_norm, u_norm = np.linalg.norm(normal), np.linalg.norm(up)
    if n_norm < 1e-6 or u_norm < 1e-6:
        raise ValueError("bàn tay quá nhỏ hoặc bị che")
    return normal / n_norm, up / u_norm


def mean_direction(vectors):
    v = np.asarray(vectors, dtype=float).mean(axis=0)
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        raise ValueError("các hướng triệt tiêu nhau")
    return v / norm


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def euler_deg(normal, up):
    """Góc dễ đọc (độ), tính trong hệ ảnh chưa lật:
    roll: hướng các ngón trong mặt phẳng ảnh (0 = chỉ lên, dương = nghiêng sang phải ảnh);
    pitch: các ngón chúi về phía camera (dương) hay ra xa (âm);
    yaw: lòng bàn tay quay sang ngang so với hướng thẳng vào camera (0 = nhìn thẳng camera).
    """
    roll = np.degrees(np.arctan2(up[0], -up[1]))
    pitch = np.degrees(np.arcsin(np.clip(-up[2], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(normal[0], -normal[2]))
    return {"roll": round(float(roll), 1), "pitch": round(float(pitch), 1), "yaw": round(float(yaw), 1)}


# Nhãn theo trục trội. Không nói trái/phải vì tay đã được lật về chiều của mẫu và chiều
# trái/phải của camera còn chưa kiểm tra trên người thật; "sang ngang" luôn đúng.
_PALM_LABELS = {
    ("z", -1): "lòng bàn tay hướng ra trước",
    ("z", 1): "lòng bàn tay hướng vào người",
    ("y", 1): "lòng bàn tay úp xuống",
    ("y", -1): "lòng bàn tay ngửa lên",
    ("x", 1): "lòng bàn tay quay sang ngang",
    ("x", -1): "lòng bàn tay quay sang ngang",
}
_FINGER_LABELS = {
    ("y", -1): "các ngón chỉ lên",
    ("y", 1): "các ngón chỉ xuống",
    ("x", 1): "các ngón chỉ sang ngang",
    ("x", -1): "các ngón chỉ sang ngang",
    ("z", -1): "các ngón chỉ về phía camera",
    ("z", 1): "các ngón chỉ vào người",
}


def _label(vector, table):
    axis = int(np.argmax(np.abs(vector)))
    return table[("xyz"[axis], 1 if vector[axis] > 0 else -1)]


def palm_label(normal):
    return _label(normal, _PALM_LABELS)


def finger_label(up):
    return _label(up, _FINGER_LABELS)


def describe(normal, up):
    return {
        "palm_normal": [round(float(v), 3) for v in normal],
        "finger_direction": [round(float(v), 3) for v in up],
        "angles_deg": euler_deg(normal, up),
        "palm": palm_label(normal),
        "fingers": finger_label(up),
    }


def attempt_axes(frames, width, height):
    """Trung bình hướng trên các frame có tay. frames: [(landmarks, handedness)].
    Trả None nếu không frame nào dùng được."""
    normals, ups = [], []
    for landmarks, handedness in frames:
        if landmarks is None:
            continue
        try:
            n, u = palm_axes(to_template_hand(landmarks, handedness), width, height)
        except ValueError:
            continue
        normals.append(n)
        ups.append(u)
    if not normals:
        return None
    try:
        return mean_direction(normals), mean_direction(ups)
    except ValueError:
        return None


# ---------------------------------------------------------------- mẫu chuẩn
def build_templates(landmarks, sizes, labels, signers):
    """Mỗi chữ: hướng trung bình (mỗi người trọng số như nhau) + ngưỡng góc.

    Ngưỡng = max(ACCEPT_DEG_MIN, phân vị 95 góc lệch của các mẫu làm đúng)."""
    out = {}
    axes = []
    for points, (w, h) in zip(landmarks, sizes):
        try:
            axes.append(palm_axes(points, w, h))
        except ValueError:
            axes.append(None)
    labels = np.asarray(labels)
    signers = np.asarray(signers)
    for letter in sorted(set(labels.tolist())):
        idx = [i for i in np.where(labels == letter)[0] if axes[i] is not None]
        if not idx:
            continue
        per_signer_n, per_signer_u = [], []
        for signer in sorted(set(signers[idx].tolist())):
            own = [i for i in idx if signers[i] == signer]
            per_signer_n.append(mean_direction([axes[i][0] for i in own]))
            per_signer_u.append(mean_direction([axes[i][1] for i in own]))
        normal, up = mean_direction(per_signer_n), mean_direction(per_signer_u)
        dn = [angle_deg(axes[i][0], normal) for i in idx]
        du = [angle_deg(axes[i][1], up) for i in idx]
        out[letter] = {
            "normal": normal,
            "up": up,
            "thr_normal": max(ACCEPT_DEG_MIN, float(np.percentile(dn, 95))),
            "thr_up": max(ACCEPT_DEG_MIN, float(np.percentile(du, 95))),
        }
    return out


def save_templates(path, templates):
    letters = sorted(templates)
    np.savez_compressed(
        path,
        labels=np.array(letters),
        normal=np.array([templates[c]["normal"] for c in letters]),
        up=np.array([templates[c]["up"] for c in letters]),
        thr_normal=np.array([templates[c]["thr_normal"] for c in letters]),
        thr_up=np.array([templates[c]["thr_up"] for c in letters]),
        template_hand=np.array(TEMPLATE_HAND),
    )


def load_templates(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            str(c): {"normal": n, "up": u, "thr_normal": float(tn), "thr_up": float(tu)}
            for c, n, u, tn, tu in zip(
                data["labels"], data["normal"], data["up"], data["thr_normal"], data["thr_up"]
            )
        }


def compare(axes, template):
    """-> dict gắn vào detection["components"]["orientation"]["angle_3d"]."""
    normal, up = axes
    d_normal = angle_deg(normal, template["normal"])
    d_up = angle_deg(up, template["up"])
    excess = max(d_normal / template["thr_normal"], d_up / template["thr_up"])
    return {
        "normal_deviation_deg": round(d_normal, 1),
        "finger_deviation_deg": round(d_up, 1),
        "threshold_normal_deg": round(template["thr_normal"], 1),
        "threshold_finger_deg": round(template["thr_up"], 1),
        "accepted": bool(excess <= 1.0),
        # > 1: vượt ngưỡng; 2 = lệch gấp đôi ngưỡng.
        "excess": round(float(excess), 2),
        "main_axis": "palm" if d_normal / template["thr_normal"] >= d_up / template["thr_up"] else "fingers",
        "learner": describe(normal, up),
        "reference": describe(template["normal"], template["up"]),
    }
