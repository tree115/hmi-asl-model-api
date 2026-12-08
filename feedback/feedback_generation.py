"""Feedback Generation: biến kết quả error detection + cấp độ thành nội dung phản hồi.

Input (do FeedbackManager truyền vào):
    component:  "H" | "L" | "O" | "M"  (thành phần lỗi)
    level:      1 | 2 | 3              (từ feedback_adaptation)
    error_info: phần "components[<group>]" trong JSON của error detection,
                ví dụ {"score": 40.0, "deviations": [{"feature": ..., "delta": ...}]}
    target:     chữ/từ mục tiêu, ví dụ "A"
    version:    "V1" (ký hiệu tĩnh) | "V2" (ký hiệu động)

Output: dict JSON-serializable để manager gửi lên FE (xem generate_feedback).

Cấp 1 (text + gợi ý sửa ngắn) do generate_feedback sinh; Cấp 2/3 (khung xương mẫu)
và Cấp 3 (các bước) điền bằng attach_level2_3 sau khi manager chọn được cấp.

Không dùng LLM: nội dung sinh theo quy tắc cố định để kết quả tái hiện được và
so sánh công bằng giữa điều kiện Fixed và Adaptive (báo cáo mục 5.4).
"""

COMPONENTS = ("H", "L", "O", "M")

# Tên nhóm trong JSON error detection -> mã thành phần dùng ở adaptation.
GROUP_TO_COMPONENT = {
    "handshape": "H",
    "location": "L",
    "orientation": "O",
    "movement": "M",
}
COMPONENT_TO_GROUP = {v: k for k, v in GROUP_TO_COMPONENT.items()}

# ---------- Cấp 1: câu báo thành phần sai ----------
# Người học là trẻ em: mở đầu khích lệ, câu ngắn, không thuật ngữ.
LEVEL1_MESSAGES = {
    "V1": {
        "H": "Gần được rồi! Hình bàn tay chưa giống mẫu.",
        "L": "Gần được rồi! Tay bạn chưa đúng chỗ.",
        "O": "Gần được rồi! Lòng bàn tay chưa đúng hướng.",
        # V1 không đánh giá chuyển động.
    },
    "V2": {
        "H": "Gần được rồi! Hình bàn tay chưa giống mẫu.",
        "L": "Gần được rồi! Tay bạn chưa đúng chỗ.",
        "O": "Gần được rồi! Lòng bàn tay chưa đúng hướng.",
        "M": "Gần được rồi! Tay bạn di chuyển chưa đúng.",
    },
}

# Gợi ý chung khi không có chi tiết sai lệch nào dùng được.
GENERIC_HINTS = {
    "H": "So từng ngón tay với tay mẫu rồi làm lại nhé.",
    "L": "Đặt tay vào chỗ giống tay mẫu nhé.",
    "O": "Xoay cổ tay để lòng bàn tay giống tay mẫu nhé.",
    "M": "Xem lại mẫu rồi di chuyển tay giống mẫu nhé.",
}

# Mô tả ngắn cách tạo hình tay cho các chữ cái tĩnh ASL (V1).
SIGN_HANDSHAPE_TIPS = {
    "A": "Nắm tay lại, ngón cái áp sát bên cạnh ngón trỏ.",
    "B": "Duỗi thẳng bốn ngón và khép sát nhau, ngón cái gập ngang lòng bàn tay.",
    "C": "Cong các ngón và ngón cái để bàn tay tạo thành hình chữ C.",
    "D": "Duỗi thẳng ngón trỏ, các ngón còn lại cong lại chạm vào đầu ngón cái.",
    "E": "Gập cong các đầu ngón xuống, ngón cái gập ngang phía dưới các đầu ngón.",
    "F": "Chạm đầu ngón trỏ vào ngón cái thành vòng tròn, ba ngón còn lại duỗi thẳng.",
    "G": "Duỗi ngón trỏ và ngón cái song song nằm ngang, các ngón còn lại nắm lại.",
    "H": "Duỗi ngón trỏ và ngón giữa khép sát, nằm ngang; các ngón còn lại nắm lại.",
    "I": "Duỗi thẳng ngón út, các ngón còn lại nắm lại.",
    "K": "Duỗi ngón trỏ và ngón giữa hướng lên thành chữ V, ngón cái đặt giữa hai ngón.",
    "L": "Duỗi ngón trỏ hướng lên và ngón cái sang ngang để tạo chữ L.",
    "M": "Nắm tay, đặt ngón cái nằm dưới ngón trỏ, ngón giữa và ngón áp út.",
    "N": "Nắm tay, đặt ngón cái nằm dưới ngón trỏ và ngón giữa.",
    "O": "Cong tất cả các ngón chạm vào đầu ngón cái để tạo thành chữ O.",
    "P": "Tạo hình giống chữ K nhưng hướng các ngón xuống dưới.",
    "Q": "Tạo hình giống chữ G nhưng hướng ngón trỏ và ngón cái xuống dưới.",
    "R": "Bắt chéo ngón giữa lên trên ngón trỏ, các ngón còn lại nắm lại.",
    "S": "Nắm tay, ngón cái vắt ngang phía trước các ngón.",
    "T": "Nắm tay, kẹp ngón cái vào giữa ngón trỏ và ngón giữa.",
    "U": "Duỗi ngón trỏ và ngón giữa khép sát nhau, hướng lên.",
    "V": "Duỗi ngón trỏ và ngón giữa tách ra thành chữ V.",
    "W": "Duỗi ngón trỏ, ngón giữa và ngón áp út tách ra thành chữ W.",
    "X": "Cong ngón trỏ như móc câu, các ngón còn lại nắm lại.",
    "Y": "Duỗi ngón cái và ngón út, các ngón còn lại nắm lại.",
    # J/Z (V2): hình tay giữ nguyên trong lúc vẽ.
    "J": "Tạo hình chữ I (chỉ duỗi ngón út, các ngón khác nắm lại) rồi dùng đầu ngón út vẽ chữ J.",
    "Z": "Chỉ duỗi ngón trỏ, các ngón khác nắm lại, rồi dùng đầu ngón trỏ vẽ chữ Z.",
}

# Câu cố định cho các cặp chữ chỉ có 1 đặc trưng phân biệt (R→U, T→S, S→T, E→S):
# gom theo ngón không ổn định giữa các tay (thử 40 tay ASL-HG), nên nói thẳng chỗ hai
# chữ khác nhau. Key = (classifier nhận ra, chữ mục tiêu); fingers = ngón liên quan.
PAIR_HINTS = {
    ("R", "U"): {
        "hint": "Hãy duỗi thẳng ngón trỏ và ngón giữa, khép sát nhau và không bắt chéo ngón giữa.",
        "fingers": ("index", "middle"),
    },
    ("T", "S"): {
        "hint": "Hãy vắt ngón cái ra trước, đè lên mặt các ngón đã nắm lại, thay vì kẹp ngón cái giữa ngón trỏ và ngón giữa.",
        "fingers": ("thumb", "index", "middle"),
    },
    ("S", "T"): {
        "hint": "Hãy kẹp ngón cái vào giữa ngón trỏ và ngón giữa, thay vì vắt ngón cái ngang trước các ngón.",
        "fingers": ("thumb", "index", "middle"),
    },
    ("E", "S"): {
        "hint": "Hãy nắm các ngón sát lại và vắt ngón cái ngang phía trước các ngón.",
        "fingers": ("thumb", "index", "middle", "ring", "pinky"),
    },
}

# M và N chỉ khác các chữ nắm tay khác (A, E, S, T, và nhau) ở CHỖ ĐẶT NGÓN CÁI. Gom theo số
# đo ra câu kiểu "tách đầu ngón cái và đầu ngón áp út" đúng hình học nhưng trẻ không biết phải
# làm gì, nên với mọi chữ hay nhầm sang M/N nói thẳng: giấu ngón cái dưới mấy ngón.
_M_THUMB = {
    "hint": "Giấu ngón cái xuống dưới 3 ngón: trỏ, giữa, áp út nhé!",
    "fingers": ("thumb", "index", "middle", "ring"),
}
_N_THUMB = {
    "hint": "Giấu ngón cái xuống dưới 2 ngón: trỏ và giữa nhé!",
    "fingers": ("thumb", "index", "middle"),
}
PAIR_HINTS.update({(other, "M"): _M_THUMB for other in "ENSAT"})
PAIR_HINTS.update({(other, "N"): _N_THUMB for other in "MESAT"})

# Cấp 3: các bước cố định, làm theo được từng bước (thay vì ghép câu từ số đo).
SIGN_STEPS = {
    "M": (
        "Nắm tay lại.",
        "Luồn ngón cái vào dưới ngón trỏ, ngón giữa và ngón áp út.",
        "Để đầu ngón cái ló ra giữa ngón áp út và ngón út.",
        "Đưa tay vào giữa khung và giữ yên.",
    ),
    "N": (
        "Nắm tay lại.",
        "Luồn ngón cái vào dưới ngón trỏ và ngón giữa.",
        "Để đầu ngón cái ló ra giữa ngón giữa và ngón áp út.",
        "Đưa tay vào giữa khung và giữ yên.",
    ),
}

FINGER_NAMES = {
    "thumb": "ngón cái",
    "index": "ngón trỏ",
    "middle": "ngón giữa",
    "ring": "ngón áp út",
    "pinky": "ngón út",
}

# Các góc đo độ "mở" giữa hai ngón (lớn hơn = tách xa hơn),
# khác với góc khớp (180° = khớp duỗi thẳng, nhỏ hơn = gập).
SPREAD_ANGLE_FEATURES = {
    "thumb_index_spread_angle",
    "index_pinky_spread_angle",
    "ring_pinky_angle",
    "index_middle_angle",
    "thumb_pinky_angle",
    "index_pinky_angle",
}

# Bỏ qua sai lệch quá nhỏ để không đưa ra hướng dẫn vô nghĩa.
MIN_DELTA = {"degree": 5.0, "palm_ratio": 0.05, "unitless": 0.05}


def _finger_pair(code):
    """'thumb_index' -> ('ngón cái', 'ngón trỏ')."""
    first, _, second = (code or "").partition("_")
    return FINGER_NAMES.get(first, first), FINGER_NAMES.get(second, second)


def _handshape_hint(dev):
    feature = dev.get("feature", "")
    delta = dev.get("delta")
    finger = dev.get("finger")
    unit = dev.get("unit")
    if delta is None or abs(delta) < MIN_DELTA.get(unit, 0.0):
        return None

    if unit == "degree":
        if feature in SPREAD_ANGLE_FEATURES:
            a, b = _finger_pair(finger)
            if delta > 0:
                return f"Hãy khép {a} và {b} lại gần nhau hơn."
            return f"Hãy tách {a} và {b} ra xa nhau hơn."
        name = FINGER_NAMES.get(finger, finger)
        # Góc khớp nhỏ hơn mẫu -> đang gập nhiều hơn mẫu.
        if delta < 0:
            return f"Hãy duỗi {name} thẳng hơn."
        return f"Hãy gập {name} lại nhiều hơn."

    if unit == "palm_ratio":
        if feature.startswith("wrist_"):
            name = FINGER_NAMES.get(finger, finger)
            # Đầu ngón gần cổ tay hơn mẫu -> ngón đang co lại.
            if delta < 0:
                return f"Hãy duỗi {name} ra xa hơn."
            return f"Hãy co {name} lại gần lòng bàn tay hơn."
        a, b = _finger_pair(finger)
        if delta > 0:
            return f"Hãy đưa đầu {a} và đầu {b} lại gần nhau hơn."
        return f"Hãy tách đầu {a} và đầu {b} ra xa nhau hơn."

    return None


def _orientation_hint(dev):
    feature = dev.get("feature", "")
    delta = dev.get("delta")
    ref = dev.get("reference")
    actual = dev.get("actual")
    if delta is None or abs(delta) < MIN_DELTA["unitless"]:
        return None

    if feature == "palm_roll_sin":
        # roll > 0: các ngón chỉ sang phải trong ảnh camera (chưa lật gương),
        # tức sang phía tay TRÁI của người học. Giả định bàn tay hướng lên.
        if delta > 0:
            return "Hãy nghiêng các đầu ngón tay sang phía tay phải của bạn một chút."
        return "Hãy nghiêng các đầu ngón tay sang phía tay trái của bạn một chút."
    if feature == "palm_roll_cos":
        if delta < 0:
            return "Hãy dựng bàn tay thẳng đứng hơn, giống hình mẫu."
        return "Hãy nghiêng bàn tay nhiều hơn, giống hình mẫu."
    if feature.startswith("palm_horizontal_axis"):
        if ref is not None and actual is not None and ref * actual < 0:
            return "Hãy lật cổ tay lại: có thể bạn đang để ngược mặt lòng bàn tay so với mẫu."
        return "Hãy xoay cổ tay nhẹ để lòng bàn tay hướng giống hình mẫu."
    return None


def _location_hint(dev):
    feature = dev.get("feature", "")
    delta = dev.get("delta")
    if delta is None or abs(delta) < MIN_DELTA["unitless"]:
        return None
    # Tọa độ ảnh: x tăng sang phải ảnh (= phía tay trái người học), y tăng xuống dưới.
    if feature == "wrist_x":
        side = "phải" if delta > 0 else "trái"
        return f"Hãy dịch cổ tay sang phía tay {side} của bạn một chút."
    if feature == "wrist_y":
        return "Hãy nâng cổ tay lên cao hơn." if delta > 0 else "Hãy hạ cổ tay xuống thấp hơn."
    return None


_HINT_BUILDERS = {"H": _handshape_hint, "O": _orientation_hint, "L": _location_hint}

# ---------- Gom nhiều sai lệch hình dạng tay thành một gợi ý ----------
# Khi người học sai cả bàn tay (ví dụ nắm tay chữ A trong khi mẫu là B), error
# detection thấy hàng chục đặc trưng lệch ở cả 4 ngón. Chỉ nhắc đặc trưng lệch
# nhất ("duỗi ngón trỏ") thì lượt sau người học vẫn sai các ngón khác. Vì vậy mỗi
# đặc trưng lệch được quy về một "việc cần làm" trên một ngón, cộng |z| theo việc,
# rồi nói gọn các ngón cùng việc trong một câu.

FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")

# Chỉ số landmark MediaPipe Hands của từng ngón (0 là cổ tay).
FINGER_LANDMARKS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}
PALM_LANDMARKS = [0, 1, 5, 9, 13, 17]
WRIST_LANDMARKS = [0]

# Việc phụ chỉ được nói kèm khi đủ mạnh so với việc chính, để lời nhắc tập trung.
SECOND_ACTION_RATIO = 0.5
# Trong một việc, bỏ ngón có tổng |z| quá nhỏ so với ngón lệch nhất.
FINGER_KEEP_RATIO = 0.3
MAX_ACTIONS = 2

# Góc giữa ngón cái và một ngón khác: lớn hơn mẫu = ngón cái đang xa ngón đó hơn.
_THUMB_SPREAD = {
    "thumb_index_spread_angle": "index",
    "thumb_pinky_angle": "pinky",
}


def _vote(dev):
    """Một sai lệch hình dạng -> (việc, ngón hoặc cặp ngón) hoặc None.

    Việc: extend/bend (một ngón), thumb_toward/thumb_away (ngón cái với ngón khác),
    close/spread (hai ngón không phải ngón cái).
    """
    feature = dev.get("feature", "")
    delta = dev.get("delta")
    finger = dev.get("finger") or ""
    unit = dev.get("unit")
    if delta is None or abs(delta) < MIN_DELTA.get(unit, 0.0):
        return None

    if feature in _THUMB_SPREAD:
        return ("thumb_toward" if delta > 0 else "thumb_away"), _THUMB_SPREAD[feature]
    if finger in FINGER_NAMES:
        if unit == "degree":
            # Góc khớp nhỏ hơn mẫu -> ngón đang gập nhiều hơn mẫu.
            return ("extend" if delta < 0 else "bend"), finger
        if unit == "palm_ratio" and feature.startswith("wrist_"):
            # Đầu ngón gần cổ tay hơn mẫu -> ngón đang co lại.
            return ("extend" if delta < 0 else "bend"), finger
        return None

    first, _, second = finger.partition("_")
    if first not in FINGER_NAMES or second not in FINGER_NAMES:
        return None
    if first == "thumb":
        # Khoảng cách đầu ngón cái - đầu ngón khác (hoặc góc mở) lớn hơn mẫu -> xa quá.
        return ("thumb_toward" if delta > 0 else "thumb_away"), second
    return ("close" if delta > 0 else "spread"), (first, second)


def _join(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " và " + names[-1]


def _finger_list(fingers):
    return _join(FINGER_NAMES[f] for f in sorted(fingers, key=FINGER_ORDER.index))


def _render_action(action, targets):
    if action == "extend":
        return f"duỗi thẳng {_finger_list(targets)}"
    if action == "bend":
        return f"gập {_finger_list(targets)} lại"
    if action == "thumb_toward":
        return f"đưa đầu ngón cái lại gần {_finger_list(targets)}"
    if action == "thumb_away":
        return f"đưa ngón cái ra xa {_finger_list(targets)}"
    pairs = [f"{FINGER_NAMES[a]} với {FINGER_NAMES[b]}" for a, b in targets]
    if action == "close":
        return f"khép {_join(pairs)} sát nhau hơn"
    return f"tách {_join(pairs)} ra xa nhau hơn"


def _target_fingers(action, target):
    if action in ("close", "spread"):
        return set(target)
    if action in ("thumb_toward", "thumb_away"):
        return {"thumb", target}
    return {target}


def aggregate_handshape(deviations):
    """Gom các sai lệch hình dạng -> (hint, fingers) hoặc None nếu không dùng được.

    fingers: tập ngón được nhắc trong hint (để FE tô trên tay người học).
    Với đúng 1 sai lệch dùng được, giữ câu gợi ý cũ của _handshape_hint.
    """
    usable = [(dev, _vote(dev)) for dev in deviations]
    usable = [(dev, vote) for dev, vote in usable if vote]
    if not usable:
        return None
    if len(usable) == 1:
        dev, (action, target) = usable[0]
        hint = _handshape_hint(dev)
        return (hint, _target_fingers(action, target)) if hint else None

    # Tổng |z| theo (việc, ngón).
    weight = {}
    for dev, key in usable:
        weight[key] = weight.get(key, 0.0) + abs(dev.get("z_score") or 1.0)

    # Một ngón chỉ nhận một việc: duỗi hoặc gập, lại gần hoặc ra xa, khép hoặc tách.
    opposite = {"extend": "bend", "bend": "extend", "thumb_toward": "thumb_away",
                "thumb_away": "thumb_toward", "close": "spread", "spread": "close"}
    weight = {
        (action, target): w for (action, target), w in weight.items()
        if w >= weight.get((opposite[action], target), 0.0)
    }

    # Ngón đã được bảo duỗi/gập thì độ khép/tách liên quan tới ngón đó phần lớn là
    # hệ quả (ngón gập thì đầu ngón lại gần ngón bên cạnh), không nhắc riêng.
    # Chỉ bỏ khi việc duỗi/gập của ngón đó lệch mạnh hơn chính độ khép/tách.
    moved = {}
    for (a, t), w in weight.items():
        if a in ("extend", "bend"):
            moved[t] = w
    weight = {
        (a, t): w for (a, t), w in weight.items()
        if not (a in ("close", "spread") and max(moved.get(f, 0.0) for f in t) > w)
    }
    # Ngón cái: câu "đưa đầu ngón cái lại gần ngón X" đã chỉ rõ chỗ đặt; độ gập/duỗi
    # ngón cái và việc "ra xa ngón Y" đi theo nó, nói thêm thì thừa và dễ rối.
    actions = {a for a, _ in weight}
    if actions & {"thumb_toward", "thumb_away"}:
        drop_away = "thumb_toward" in actions
        weight = {
            (a, t): w for (a, t), w in weight.items()
            if not (a in ("extend", "bend") and t == "thumb")
            and not (drop_away and a == "thumb_away")
        }

    groups = {}
    for (action, target), w in weight.items():
        groups.setdefault(action, {})[target] = w
    ranked = sorted(groups.items(), key=lambda item: -max(item[1].values()))
    top = max(ranked[0][1].values())

    clauses, fingers = [], set()
    for action, targets in ranked[:MAX_ACTIONS]:
        best = max(targets.values())
        if clauses and best < SECOND_ACTION_RATIO * top:
            break
        kept = [t for t, w in targets.items() if w >= FINGER_KEEP_RATIO * best]
        if action in ("close", "spread"):
            # Nhiều cặp ngón trong một câu khó làm theo: chỉ giữ cặp lệch nhất.
            kept = [max(kept, key=targets.get)]
        clauses.append(_render_action(action, kept))
        for t in kept:
            fingers |= _target_fingers(action, t)

    hint = ". ".join(c[0].upper() + c[1:] for c in clauses) + "."
    return "Hãy " + hint[0].lower() + hint[1:], fingers


def highlight_landmarks(component, fingers=None, target=None):
    """Chỉ số landmark (MediaPipe Hands) FE nên tô trên tay người học."""
    if component == "H":
        if not fingers:
            return []
        return sorted(i for f in fingers for i in FINGER_LANDMARKS.get(f, []))
    if component == "O":
        return list(PALM_LANDMARKS)
    if component == "L":
        return list(WRIST_LANDMARKS)
    if component == "M":
        return list(MOTION_LANDMARKS.get((target or "").upper(), []))
    return []


def orientation3d_hint(angle):
    """Gợi ý hướng từ góc 3D (errors/orientation3d.compare); None nếu trong ngưỡng."""
    if not angle or angle.get("accepted", True):
        return None
    learner, reference = angle.get("learner") or {}, angle.get("reference") or {}
    key = "palm" if angle.get("main_axis") == "palm" else "fingers"
    want, have = reference.get(key), learner.get(key)
    if not want:
        return None
    verb = "xoay cổ tay" if key == "palm" else "xoay bàn tay"
    if have and have != want:
        return f"Hãy {verb} để {want} (bạn đang để {have})."
    # Không nêu số độ: người học là trẻ em, số đo không giúp biết phải làm gì.
    return f"Hãy {verb} thêm một chút để {want} rõ hơn."


# Ngưỡng trong ai/motion.py (trajectory_rules_v4) để nhận ra J; đơn vị = bề rộng bàn tay.
_J_RULES = (
    ("path_hand_widths", 0.55, "Hãy vẽ chữ J to hơn: kéo đầu ngón út một đường dài hơn."),
    ("descent", 0.20, "Hãy kéo đầu ngón út xuống dưới trước khi móc."),
    ("hook", 0.12, "Ở cuối nét, hãy móc đầu ngón út sang ngang rõ hơn."),
)
MOTION_LANDMARKS = {"J": [17, 18, 19, 20], "Z": [5, 6, 7, 8]}
# Quãng đường (bề rộng bàn tay) dưới mức này coi như chưa vẽ gì.
STILL_PATH = 0.15


def movement_hint(error_info, target):
    """Gợi ý chuyển động J/Z theo số đo quỹ đạo (motion_details.measurements[target])."""
    motion = (error_info or {}).get("motion") or {}
    path = motion.get("path_hand_widths")
    if path is not None and path < STILL_PATH and target in ("J", "Z"):
        finger = "ngón út" if target == "J" else "ngón trỏ"
        return f"Tay bạn gần như đứng yên: hãy giữ hình tay và dùng đầu {finger} vẽ chữ {target}."
    if target == "J":
        for key, minimum, hint in _J_RULES:
            value = motion.get(key)
            if value is not None and value < minimum:
                return hint
    if target == "Z":
        strokes = motion.get("three_strokes") or {}
        if strokes and not strokes.get("matched", True):
            return "Hãy dùng đầu ngón trỏ vẽ đủ 3 nét: ngang, chéo xuống, rồi ngang."
    return None


def build_hint_details(component, error_info=None, target=None):
    """Trả về (hint, source, fingers). fingers: các ngón được nhắc (chỉ với H)."""
    if (error_info or {}).get("word_hint"):
        # Từ (ký hiệu động): gợi ý đã chọn sẵn trong feedback/word_feedback.py.
        return error_info["word_hint"], error_info.get("word_hint_source", "generic"), set()
    deviations = (error_info or {}).get("deviations") or []
    if component == "H":
        # Cặp 1 đặc trưng phân biệt: câu cố định ổn định hơn gom theo ngón.
        pair = PAIR_HINTS.get(
            ((error_info or {}).get("similar_label") or "", (target or "").upper())
        )
        if pair:
            return pair["hint"], "pair_library", set(pair["fingers"])
        aggregated = None
        focus = set((error_info or {}).get("focus_features") or ())
        if focus:
            # Người học đang làm chữ kia của một cặp dễ nhầm: chỉ nhắc chỗ hai chữ khác nhau
            # (errors/pair_features.py), các lệch khác thường là hệ quả hoặc nhiễu.
            aggregated = aggregate_handshape([d for d in deviations if d.get("feature") in focus])
        aggregated = aggregated or aggregate_handshape(deviations)
        if aggregated:
            return aggregated[0], "deviation", aggregated[1]
    elif component == "O" and orientation3d_hint((error_info or {}).get("angle_3d")):
        return orientation3d_hint(error_info["angle_3d"]), "deviation", set()
    elif component == "M" and movement_hint(error_info, (target or "").upper()):
        return movement_hint(error_info, target.upper()), "deviation", set()
    else:
        builder = _HINT_BUILDERS.get(component)
        if builder:
            for dev in deviations:
                hint = builder(dev)
                if hint:
                    return hint, "deviation", set()

    if component == "H" and target and target.upper() in SIGN_HANDSHAPE_TIPS:
        return SIGN_HANDSHAPE_TIPS[target.upper()], "sign_library", set()

    return GENERIC_HINTS[component], "generic", set()


def build_hint(component, error_info=None, target=None):
    """Trả về (hint, source). source cho biết gợi ý lấy từ đâu (để log/đánh giá)."""
    hint, source, _ = build_hint_details(component, error_info, target)
    return hint, source


def generate_feedback(component, level, error_info=None, target=None, version="V1"):
    """Sinh nội dung phản hồi cho MỘT thành phần đang sai.

    Trả về None nếu thành phần không áp dụng cho phiên bản (ví dụ M ở V1).
    """
    if component not in COMPONENTS:
        raise ValueError(f"Thành phần không hợp lệ: {component!r}")
    if version not in LEVEL1_MESSAGES:
        raise ValueError(f"Phiên bản không hợp lệ: {version!r}")
    if level not in (1, 2, 3):
        raise ValueError(f"Cấp độ phải là 1, 2 hoặc 3, nhận {level!r}")

    message = LEVEL1_MESSAGES[version].get(component)
    if message is None:
        return None

    hint, hint_source, fingers = build_hint_details(component, error_info, target)
    deviations = (error_info or {}).get("deviations") or []

    return {
        "component": component,
        "level": level,
        "message": message,
        "hint": hint,
        "hint_source": hint_source,
        "details": deviations[0] if deviations else None,
        # Tô các điểm này trên khung xương tay người học. Hình dạng: các ngón được
        # nhắc trong hint; hướng: lòng bàn tay; vị trí: cổ tay. Rỗng khi hint chung.
        "highlight_landmarks": (
            highlight_landmarks(component, fingers, target)
            if hint_source in ("deviation", "pair_library") else []
        ),
        # Cấp 2/3 điền sau bằng attach_level2_3 (cần khung xương mẫu, xem main.py).
        "visual": None,
        "steps": None,
    }


def level3_steps(fb, target):
    """Các bước Cấp 3: câu tạo hình mẫu (H/M) trước, rồi từng việc trong hint."""
    from feedback.word_feedback import WORD_TIPS, word_key, word_steps

    wkey = word_key(target)
    if wkey in WORD_TIPS:
        return word_steps(wkey, fb.get("hint"))

    target = (target or "").upper()
    if target in SIGN_STEPS and fb.get("component") == "H":
        return list(SIGN_STEPS[target])
    steps = []
    tip = SIGN_HANDSHAPE_TIPS.get(target)
    if tip and fb.get("component") in ("H", "M"):
        steps.append(tip)
    hint = fb.get("hint") or ""
    if hint and hint not in steps:
        steps.extend(
            clause.strip() if clause.strip().endswith(".") else clause.strip() + "."
            for clause in hint.split(". ")
            if clause.strip()
        )
    if not steps:
        steps.append(tip or GENERIC_HINTS.get(fb.get("component"), fb.get("message") or ""))
    return steps


def attach_level2_3(feedbacks, target, skeletons=None, word_skeletons=None):
    """Điền nội dung Cấp 2/3 (khung xương mẫu) và Cấp 3 (các bước) vào feedbacks.

    feedbacks: list dict do evaluate_attempt trả về (sửa tại chỗ); skeletons:
    {chữ: (21,3) khung xương mẫu} của api.main.reference_skeletons; word_skeletons:
    {WORD_KEY: {"type": "reference_word_sequence", ...}} cho từ động. Thiếu
    thì visual giữ null, FE hiển thị text như Cấp 1.
    Cấp 3 cũng có visual: FE dùng làm điểm cuối animation tay mẫu, không phải
    nhớ lại khung xương từ lượt Cấp 2 trước (và vẫn có khi vào thẳng Cấp 3)."""
    from feedback.word_feedback import word_key

    skeleton = (skeletons or {}).get((target or "").upper())
    word_seq = (word_skeletons or {}).get(word_key(target))
    for fb in feedbacks:
        if fb.get("level") in (2, 3):
            if skeleton is not None:
                fb["visual"] = {
                    "type": "reference_skeleton",
                    "unit": "palm_length",
                    "landmarks": [[float(v) for v in p] for p in skeleton],
                }
            elif word_seq is not None:
                fb["visual"] = word_seq
        if fb.get("level") == 3:
            fb["steps"] = level3_steps(fb, target)
    return feedbacks


def component_results_from_detection(detection, threshold_score=None):
    """Chuyển JSON error detection -> {"H": True/False, ...} cho feedback_adaptation.

    Quy tắc: một thành phần SAI khi có ít nhất một đặc trưng lệch |z| > 2
    (error detection chỉ đưa vào "deviations" những đặc trưng như vậy), hoặc
    khi điểm thành phần thấp hơn threshold_score (nếu truyền vào).

    Trả về {} khi không đánh giá được (no_hand, thiếu dữ liệu): theo báo cáo
    mục 4.2.3 lượt này không được tính đúng/sai và không cập nhật lịch sử.
    """
    # errors: no_hand / invalid_landmarks / unsupported_target
    if not detection or detection.get("errors"):
        return {}

    results = {}
    for group, info in (detection.get("components") or {}).items():
        component = GROUP_TO_COMPONENT.get(group)
        if component is None or info is None or info.get("score") is None:
            continue
        wrong = bool(info.get("deviations"))
        if threshold_score is not None and info["score"] < threshold_score:
            wrong = True
        results[component] = not wrong
    return results


def _worst_z(info):
    return max((abs(d.get("z_score") or 0) for d in (info or {}).get("deviations") or []), default=0.0)


def _strength(info):
    """Độ lệch của một thành phần: 'strength' (trung bình |z| 2 đặc trưng lệch nhất)
    nếu error detection có trả, không thì |z| lớn nhất."""
    value = (info or {}).get("strength")
    return float(value) if value is not None else _worst_z(info)


# Hướng sai làm các ngón trông khác đi trên ảnh 2D (co ngắn phối cảnh), nên đặc trưng
# hình dạng cũng lệch theo. Vì vậy hướng lệch rõ (>= ngưỡng này) thì báo hướng trước.
# Ngưỡng chọn bằng leave-one-signer-out trên ASL-HG (10 người): hướng 26% -> 71% chỉ
# đúng, hình dạng giữ 98%; kết quả gần như không đổi với ngưỡng 4..8.
ORIENTATION_FIRST_STRENGTH = 4.0


# Khi có góc 3D (errors/orientation3d.py), hướng được chấm theo ngưỡng góc thay cho z-score
# 2D: lệch vượt ngưỡng thì báo hướng trước nếu excess (góc lệch / ngưỡng) >= giá trị này.
# Chọn bằng leave-one-signer-out trên ASL-HG: chỉ đúng lỗi hướng 71% -> 99.9%, hình dạng
# 97.6% -> 97.7% (excess 1.0: hình dạng tụt còn 89%; 1.5..2.0 gần như như nhau).
ORIENTATION_FIRST_EXCESS = 2.0


# Classifier gần như không phân biệt lòng/mu bàn tay (chữ B mu tay hướng camera vẫn ra B
# ~99%), nên khi classifier xác nhận đúng chữ vẫn phải xét góc 3D. Chỉ tính SAI khi pháp
# tuyến lòng bàn tay lệch quá ngưỡng này (lật hẳn, vd mu tay thay lòng tay ~170°) — xa hơn
# nhiều so với ngưỡng chấm 20° — để không quay lại tình trạng báo nhầm của phát hiện lỗi.
PALM_FLIP_DEG = 90.0


def palm_flipped(angle_3d):
    """True khi góc 3D cho thấy lòng bàn tay lật ngược so với mẫu (>= PALM_FLIP_DEG)."""
    if not angle_3d:
        return False
    return float(angle_3d.get("normal_deviation_deg") or 0.0) >= PALM_FLIP_DEG


def _orientation_flags(info, strength):
    """-> (lệch?, báo trước?) cho thành phần hướng."""
    angle = (info or {}).get("angle_3d")
    if angle is not None:
        deviated = not angle.get("accepted", True)
        return deviated, deviated and angle.get("excess", 0.0) >= ORIENTATION_FIRST_EXCESS
    deviated = bool((info or {}).get("deviations"))
    return deviated, deviated and strength >= ORIENTATION_FIRST_STRENGTH


def primary_component_results(detection):
    """Kết luận đúng/sai khi classifier ĐÃ xác nhận lượt thử là sai.

    Mẫu chuẩn hiện còn báo nhầm nhiều (thường đánh dấu sai cả 2-3 thành phần dù
    người học chỉ sai một). Vì vậy chỉ tính SAI một thành phần chính:
    - hướng lệch rõ -> hướng. Có góc 3D: vượt ngưỡng góc (excess >= ORIENTATION_FIRST_EXCESS);
      không có: strength >= ORIENTATION_FIRST_STRENGTH;
    - không thì thành phần có strength lớn nhất (hoà thì điểm thấp hơn).
    Không dùng điểm thành phần để so: điểm là trung bình trên số đặc trưng của nhóm
    (hình dạng 40, hướng 4, vị trí 2), nên một đặc trưng lệch nhẹ ở nhóm nhỏ làm điểm
    tụt mạnh hơn một ngón gập sai hẳn ở nhóm hình dạng. Thành phần khác:
    - không có đặc trưng lệch -> ĐÚNG (như component_results_from_detection);
      với hướng có góc 3D: góc trong ngưỡng -> ĐÚNG dù đặc trưng 2D lệch;
    - có lệch nhưng không phải nặng nhất -> "bỏ qua": không đưa vào kết quả, nên
      không cập nhật lịch sử, không tăng cấp, không sinh feedback.

    Trả về (results, suppressed). results rỗng khi không có thành phần nào lệch
    (bên gọi tự quyết định mặc định, ví dụ hình dạng tay).
    """
    if not detection or detection.get("errors"):
        return {}, []
    flagged, results = [], {}
    for group, info in (detection.get("components") or {}).items():
        component = GROUP_TO_COMPONENT.get(group)
        if component is None or info is None or info.get("score") is None:
            continue
        strength = _strength(info)
        if component == "O":
            deviated, first = _orientation_flags(info, strength)
        else:
            deviated, first = bool(info.get("deviations")), False
        if deviated:
            flagged.append((not first, -strength, info["score"], component))
        else:
            results[component] = True
    if not flagged:
        return {}, []
    flagged.sort()
    results[flagged[0][-1]] = False
    return results, [item[-1] for item in flagged[1:]]


def error_infos_from_detection(detection):
    """{"H": components["handshape"], ...} để truyền vào generate_feedback."""
    infos = {}
    for group, info in ((detection or {}).get("components") or {}).items():
        component = GROUP_TO_COMPONENT.get(group)
        if component is not None:
            infos[component] = info
    return infos


# Chỉ nói "giống chữ X" khi classifier khá chắc; dưới mức này dễ nói sai chữ.
SIMILAR_SIGN_MIN_CONFIDENCE = 0.6


def similar_sign(target, predicted, confidence):
    """Classifier nhận ra chữ khác -> {"label", "confidence", "message"}; None nếu không đủ chắc.

    Hữu ích nhất với các cặp dễ nhầm (A/S/E, M/N, U/V): người học biết mình đang ra
    chữ nào, rồi đọc hint để biết phải sửa ngón nào.
    """
    target = (target or "").upper()
    predicted = (predicted or "").upper()
    if not predicted or predicted == target or confidence is None:
        return None
    if confidence < SIMILAR_SIGN_MIN_CONFIDENCE:
        return None
    return {
        "label": predicted,
        "confidence": round(float(confidence), 3),
        "message": f"Hình như bạn đang làm chữ {predicted}, chưa phải chữ {target}.",
    }
