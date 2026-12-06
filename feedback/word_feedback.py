"""Feedback cho TỪ (ký hiệu động: HELLO, THANK YOU, ...).

Nối kết quả error detection của từ (errors/error_detection_dynamic.py) vào cùng
luồng adaptation -> generation như chữ cái tĩnh. JSON của detection từ khác JSON
chữ cái ở ba chỗ, nên KHÔNG dùng thẳng component_results_from_detection:

1. "deviations" của từ luôn có phần tử (kể cả lượt đúng): đó là các đặc trưng
   "cần xem lại", chưa phải lỗi. Lỗi đã xác nhận = thành phần có status
   "possible_error" (và mục tương ứng trong "errors" có status "possible_error").
2. "errors" của từ là danh sách LỖI (rỗng = không có lỗi), còn ở chữ cái
   "errors" là lý do không chấm được (no_hand...). Lượt không chấm được ở từ
   được báo bằng feedback_status == "insufficient_data".
3. Từ có thêm nhóm "trajectory" (đường đi) và "duration": đường đi tính vào M
   (chuyển động); thời lượng không tính (trẻ làm nhanh/chậm không phải lỗi).
"""

COMPONENTS = ("H", "L", "O", "M")

WORD_GROUP_TO_COMPONENT = {
    "handshape": "H",
    "location": "L",
    "orientation": "O",
    "movement": "M",
    "trajectory": "M",
}

# measurement_type của một mục trong detection["errors"] -> thành phần.
MEASUREMENT_TO_COMPONENT = {
    "handshape": "H",
    "orientation": "O",
    "arm_posture": "O",
    "shoulder_relative_position": "L",
    "hand_face_relation": "L",
    "hand_to_hand_relation": "L",
    "trajectory": "M",
    "movement_velocity": "M",
    "movement_timing": "M",
}

# Cách làm từng từ, để gợi ý chung và các bước Cấp 3. Viết cho trẻ em: câu ngắn,
# không thuật ngữ. Key = nhãn đã chuẩn hoá (bỏ khoảng trắng, viết hoa).
WORD_TIPS = {
    "HELLO": (
        "Duỗi thẳng các ngón tay và khép sát nhau.",
        "Đặt đầu ngón tay cạnh trán, giống chào kiểu chú bộ đội.",
        "Đưa tay ra xa khỏi trán.",
    ),
    "THANKYOU": (
        "Duỗi thẳng các ngón tay và khép sát nhau.",
        "Chạm đầu ngón tay vào cằm.",
        "Đưa tay ra phía trước, hơi chúc xuống.",
    ),
    "FINISH": (
        "Xòe cả hai bàn tay, lòng bàn tay hướng vào người.",
        "Giơ hai tay lên trước ngực.",
        "Xoay mạnh cổ tay để lòng bàn tay quay ra ngoài.",
    ),
    "BOOK": (
        "Áp hai lòng bàn tay vào nhau trước ngực.",
        "Mở hai tay ra như mở một quyển sách.",
    ),
}

GENERIC_WORD_HINTS = {
    "H": "So hình bàn tay của bạn với tay mẫu rồi làm lại nhé.",
    "L": "Đặt tay vào đúng chỗ giống tay mẫu nhé.",
    "O": "Xoay bàn tay giống tay mẫu nhé.",
    "M": "Xem lại tay mẫu di chuyển thế nào rồi làm theo nhé.",
}


def word_key(label):
    """'thank you' / 'THANK-YOU' -> 'THANKYOU'."""
    return "".join(ch for ch in str(label or "").upper() if ch.isalnum())


def word_detection_usable(detection):
    """False khi detection không đủ dữ liệu để chấm (thiếu tay, quá ngắn...)."""
    return bool(
        detection
        and detection.get("components")
        and detection.get("feedback_status") != "insufficient_data"
        and detection.get("score") is not None
    )


def _group_strength(info):
    """Độ lệch của một nhóm: |z| lớn nhất trong các đặc trưng đã xác nhận."""
    confirmed = [
        d for d in (info or {}).get("deviations") or []
        if d.get("status") == "possible_error"
    ]
    return max((abs(d.get("z_score") or 0.0) for d in confirmed), default=0.0)


def word_component_results(detection):
    """{"H": True/False, ...}: thành phần SAI khi detection xác nhận lỗi.

    "needs_review" / "different_but_acceptable" không tính là sai: mẫu chuẩn của
    từ chỉ có khoảng 30 clip nên lệch nhẹ là bình thường. Trả {} khi không chấm được.
    """
    if not word_detection_usable(detection):
        return {}
    results = {}
    for group, info in detection["components"].items():
        component = WORD_GROUP_TO_COMPONENT.get(group)
        if component is None or not info or info.get("score") is None:
            continue
        wrong = info.get("status") == "possible_error"
        results[component] = results.get(component, True) and not wrong
    return results


def primary_word_component(detection):
    """(results, suppressed) khi classifier đã thấy lượt này SAI từ.

    Giống chữ cái: chỉ tính SAI một thành phần chính để không dồn 3-4 lỗi lên trẻ.
    - Có thành phần detection xác nhận lỗi: chọn cái lệch nặng nhất (|z| lớn nhất,
      hoà thì điểm thấp hơn).
    - Không có: chọn thành phần điểm thấp nhất (detection thấy lệch nhiều nhất).
    Thành phần lệch khác bị "bỏ qua" (suppressed): không cập nhật lịch sử.
    """
    if not word_detection_usable(detection):
        return {}, []
    scores, confirmed = {}, {}
    for group, info in detection["components"].items():
        component = WORD_GROUP_TO_COMPONENT.get(group)
        if component is None or not info or info.get("score") is None:
            continue
        scores[component] = min(scores.get(component, 100.0), float(info["score"]))
        if info.get("status") == "possible_error":
            confirmed[component] = max(confirmed.get(component, 0.0), _group_strength(info))
    if not scores:
        return {}, []
    if confirmed:
        ranked = sorted(confirmed, key=lambda c: (-confirmed[c], scores[c]))
    else:
        ranked = sorted(scores, key=lambda c: scores[c])
    primary = ranked[0]
    results = {c: c != primary for c in scores if c == primary or c not in confirmed}
    return results, [c for c in ranked[1:] if c in confirmed]


def _confirmed_errors(detection, component):
    return [
        e for e in (detection or {}).get("errors") or []
        if e.get("status") == "possible_error"
        and MEASUREMENT_TO_COMPONENT.get(e.get("measurement_type")) == component
    ]


def word_hint(error):
    """Câu gợi ý dễ hiểu cho trẻ từ một lỗi đã xác nhận; None nếu không nói cụ thể được."""
    measurement, dimension = error.get("measurement_type"), error.get("dimension")
    direction = error.get("direction")
    if dimension == "thumb_configuration":
        return (
            "Mở ngón cái ra thêm một chút nhé."
            if direction == "closer"
            else "Khép ngón cái sát các ngón khác hơn nhé."
        )
    if measurement == "handshape":
        if direction == "increased":
            return "Duỗi thẳng các ngón tay thêm nhé."
        if direction == "decreased":
            return "Gập các ngón tay lại thêm nhé."
        return None
    if measurement == "shoulder_relative_position":
        return {
            "lower": "Đưa tay lên cao hơn một chút nhé.",
            "higher": "Hạ tay xuống thấp hơn một chút nhé.",
        }.get(direction)
    if measurement == "hand_face_relation" and dimension == "distance":
        return {
            "farther": "Đưa tay lại gần mặt hơn nhé.",
            "closer": "Đưa tay ra xa mặt hơn một chút nhé.",
        }.get(direction)
    if measurement == "hand_to_hand_relation":
        return "Đặt hai tay gần nhau giống tay mẫu nhé."
    if measurement in ("orientation", "arm_posture"):
        return "Xoay bàn tay giống tay mẫu nhé."
    if measurement == "trajectory":
        return "Di chuyển tay theo đúng đường đi của tay mẫu nhé."
    if measurement == "movement_velocity":
        return "Di chuyển tay đều và rõ ràng hơn, giống tay mẫu nhé."
    if measurement == "movement_timing":
        return "Làm từng bước của động tác theo đúng thứ tự như tay mẫu nhé."
    return None


def word_error_infos(detection, target):
    """{"H": error_info, ...} cho generate_feedback.

    "deviations" để rỗng: các builder gợi ý của chữ cái đọc tên đặc trưng chữ cái
    tĩnh (góc khớp ngón...) và sẽ sinh câu sai với đặc trưng của từ. Gợi ý của từ
    đi qua "word_hint" (feedback_generation.build_hint_details dùng trước tiên).
    """
    infos = {}
    key = word_key(target)
    for group, info in ((detection or {}).get("components") or {}).items():
        component = WORD_GROUP_TO_COMPONENT.get(group)
        if component is None or not info:
            continue
        current = infos.setdefault(component, {"score": info.get("score"), "deviations": [], "groups": []})
        if info.get("score") is not None:
            current["score"] = min(current["score"] if current["score"] is not None else 100.0, info["score"])
        current["groups"].append(group)
    for component in COMPONENTS:
        errors = _confirmed_errors(detection, component)
        hints = [h for h in (word_hint(e) for e in errors) if h]
        info = infos.setdefault(component, {"score": None, "deviations": [], "groups": []})
        info["word_errors"] = errors
        tips = WORD_TIPS.get(key)
        info["word_hint"] = hints[0] if hints else GENERIC_WORD_HINTS[component]
        info["word_hint_source"] = "deviation" if hints else ("sign_library" if tips else "generic")
    return infos


def word_steps(target, hint=None):
    """Các bước Cấp 3 cho một từ: cách làm mẫu, rồi câu gợi ý sửa."""
    steps = list(WORD_TIPS.get(word_key(target), ()))
    if hint and hint not in steps:
        steps.append(hint)
    return steps or ([hint] if hint else [])


def word_severity(info):
    """Mức độ cho BE (AttemptErrorItem.severity) theo điểm thành phần."""
    score = (info or {}).get("score")
    if score is None or score < 50:
        return "high"
    return "medium" if score < 70 else "low"
