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
        "Duỗi thẳng và áp hai lòng bàn tay vào nhau.",
        "Giữ hai tay trước ngực, cạnh ngón út sát nhau.",
        "Mở hai lòng bàn tay sang hai bên như mở quyển sách.",
    ),
    "BYE": (
        "Mở thẳng bàn tay, lòng bàn tay hướng ra phía trước.",
        "Giơ tay lên ngang vai.",
        "Gập mở bốn ngón tay xuống rồi lên như vẫy chào tạm biệt.",
    ),
    "HAPPY": (
        "Mở thẳng bàn tay, lòng bàn tay hướng vào ngực.",
        "Đặt tay trước ngực.",
        "Vuốt nhẹ bàn tay hướng lên trên về phía vai.",
    ),
    "TALK": (
        "Duỗi thẳng các ngón tay khép sát nhau.",
        "Đưa tay lên gần cằm và miệng.",
        "Đưa bàn tay nhịp nhàng ra vào phía trước miệng.",
    ),
    "PLEASE": (
        "Mở phẳng bàn tay, các ngón khép sát nhau.",
        "Đặt lòng bàn tay áp nhẹ vào giữa ngực.",
        "Xoa nhẹ bàn tay theo vòng tròn trên ngực.",
    ),
    "YES": (
        "Nắm gọn bàn tay thành nắm đấm, mặt tay hướng ra trước.",
        "Giơ tay ngang tầm vai.",
        "Gật cổ tay lên xuống rõ ràng như cái gật đầu.",
    ),
    "NO": (
        "Giơ ngón trỏ, ngón giữa và ngón cái lên ngang vai.",
        "Mở nhẹ hai ngón trên và ngón cái hướng vào nhau.",
        "Chụm đầu ngón trỏ và ngón giữa chạm vào đầu ngón cái.",
    ),
    "SAD": (
        "Xòe cả hai bàn tay, lòng bàn tay hướng vào mặt.",
        "Đặt hai bàn tay trước mặt ngang tầm mắt và má.",
        "Trượt nhẹ cả hai bàn tay thẳng xuống dưới trước mặt.",
    ),
    "AIRPLANE": (
        "Mở ngón cái, ngón trỏ và ngón út, gập ngón giữa và ngón áp út vào lòng bàn tay.",
        "Giơ tay lên ngang vai, lòng bàn tay hướng xuống.",
        "Đưa tay bay chéo lên phía trước như chiếc máy bay cất cánh.",
    ),
    "WATER": (
        "Giơ thẳng ba ngón trỏ, giữa và áp út tách hình chữ W, ngón cái giữ ngón út.",
        "Đưa tay lên trước cằm, lòng bàn tay hướng vào trong.",
        "Chạm nhẹ ngón trỏ vào cằm một đến hai nhịp rõ ràng.",
    ),
    "HUNGRY": (
        "Cong đều bàn tay và các ngón thành hình chữ C.",
        "Đặt cạnh bàn tay chữ C áp vào giữa ngực.",
        "Kéo thẳng bàn tay từ ngực trượt xuống phía bụng.",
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
    if not detection or detection.get("feedback_status") == "insufficient_data":
        return False
    comps = detection.get("components") or {}
    return any(
        WORD_GROUP_TO_COMPONENT.get(g) is not None
        and info
        and info.get("score") is not None
        for g, info in comps.items()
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


SAFE_FALLBACK_HINT = "Xem lại video mẫu rồi thử lần nữa nhé."

_SEVERITY_SCORE = {"minor": 1, "moderate": 2, "major": 3}


def _component_deviations(detection, component):
    devs = []
    for group, info in ((detection or {}).get("components") or {}).items():
        if WORD_GROUP_TO_COMPONENT.get(group) != component or not info:
            continue
        for item in info.get("deviations") or []:
            if item.get("status") == "possible_error":
                devs.append(item)
    return devs


def _component_rank_key(detection, component, score, z_strength):
    errors = _confirmed_errors(detection, component)
    sev = max((_SEVERITY_SCORE.get(e.get("severity"), 0) for e in errors), default=0)
    devs = _component_deviations(detection, component)
    ratios = []
    for d in devs:
        thr = d.get("geometric_threshold")
        delta = d.get("delta")
        if isinstance(thr, (int, float)) and thr > 0 and isinstance(delta, (int, float)):
            ratios.append(min(abs(float(delta)) / float(thr), 6.0))
    ratio = max(ratios, default=0.0)
    # Khi không có ngưỡng hình học (vd fixture test), dựa vào |z| và điểm thấp nhất.
    return (-sev, -round(ratio, 4), -round(z_strength, 4), score)


def primary_word_component(detection):
    """(results, suppressed) khi classifier đã thấy lượt này SAI từ.

    Giống chữ cái: chỉ tính SAI một thành phần chính để không dồn 3-4 lỗi lên trẻ.
    - Có thành phần detection xác nhận lỗi: ưu tiên mức độ nặng (severity), tỷ lệ
      vượt ngưỡng hình học (|delta|/threshold), rồi đến |z| và điểm thấp hơn.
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
        ranked = sorted(
            confirmed,
            key=lambda c: _component_rank_key(detection, c, scores[c], confirmed[c]),
        )
    else:
        ranked = sorted(scores, key=lambda c: scores[c])
    primary = ranked[0]
    results = {c: c != primary for c in scores if c == primary or c not in confirmed}
    return results, [c for c in ranked[1:] if c in confirmed]


def safe_word_diagnosis(detection, target):
    """Chẩn đoán an toàn cho từ khi classifier đã xác nhận làm SAI từ.

    Chỉ nêu thành phần lỗi cụ thể khi detector xác nhận `possible_error` rõ ràng
    (moderate/major hoặc vượt >= 1.25x ngưỡng hình học hoặc có lỗi xác nhận từ
    chẩn đoán). Nếu detector thiếu dữ liệu hoặc tín hiệu yếu, fallback an toàn
    với gợi ý xem lại mẫu (`specific=False`).
    """
    if not word_detection_usable(detection):
        return {
            "results": {"M": False},
            "suppressed": [],
            "specific": False,
            "diagnosis_source": "safe_fallback",
            "safe_hint": SAFE_FALLBACK_HINT,
            "safe_hint_source": "sign_library" if word_key(target) in WORD_TIPS else "generic",
        }

    confirmed_groups = [
        WORD_GROUP_TO_COMPONENT[g]
        for g, info in (detection.get("components") or {}).items()
        if WORD_GROUP_TO_COMPONENT.get(g) and (info or {}).get("status") == "possible_error"
    ]
    results, suppressed = primary_word_component(detection)
    primary = next((c for c, ok in results.items() if not ok), None)

    strong = False
    if primary and primary in confirmed_groups:
        errors = _confirmed_errors(detection, primary)
        devs = _component_deviations(detection, primary)
        has_strong_sev = any(e.get("severity") in ("moderate", "major") for e in errors)
        has_strong_ratio = any(
            isinstance(d.get("geometric_threshold"), (int, float))
            and d["geometric_threshold"] > 0
            and abs(float(d.get("delta") or 0.0)) >= 1.25 * float(d["geometric_threshold"])
            for d in devs
        )
        # Khi fixture/error không gắn severity hay geometric_threshold (chỉ có |z| >= 3),
        # vẫn coi là rõ ràng nếu có lỗi xác nhận.
        has_unscored_error = bool(errors) and all(
            e.get("severity") is None for e in errors
        )
        strong = has_strong_sev or has_strong_ratio or has_unscored_error

    if strong and results:
        return {
            "results": results,
            "suppressed": suppressed,
            "specific": True,
            "diagnosis_source": "dynamic_templates",
            "safe_hint": None,
            "safe_hint_source": None,
        }

    fallback_comp = primary or "M"
    return {
        "results": {c: c != fallback_comp for c in results} if results else {fallback_comp: False},
        "suppressed": [],
        "specific": False,
        "diagnosis_source": "safe_fallback",
        "safe_hint": SAFE_FALLBACK_HINT,
        "safe_hint_source": "sign_library" if word_key(target) in WORD_TIPS else "generic",
    }


def _confirmed_errors(detection, component):
    return [
        e for e in (detection or {}).get("errors") or []
        if e.get("status") == "possible_error"
        and MEASUREMENT_TO_COMPONENT.get(e.get("measurement_type")) == component
    ]


WORD_ANCHORS = {
    "HELLO": {
        "H": "duỗi thẳng và khép sát các ngón tay",
        "L": "cạnh trán",
        "O": "xoay lòng bàn tay hướng sang bên hoặc ra trước",
        "M": "đưa tay từ cạnh trán ra ngoài",
    },
    "THANKYOU": {
        "H": "duỗi thẳng và khép sát các ngón tay",
        "L": "vùng cằm",
        "O": "hướng lòng bàn tay vào trong phía cằm",
        "M": "chạm nhẹ cằm rồi đưa tay ra phía trước",
    },
    "FINISH": {
        "H": "xòe rộng cả hai bàn tay",
        "L": "trước ngực",
        "O": "lật cổ tay để lòng bàn tay xoay từ trong ra ngoài",
        "M": "lắc xoay hai bàn tay ra ngoài",
    },
    "BOOK": {
        "H": "duỗi thẳng hai bàn tay áp sát",
        "L": "trước ngực",
        "O": "úp hai lòng bàn tay vào nhau rồi mở ngửa lên",
        "M": "mở hai tay sang hai bên như mở quyển sách",
    },
    "BYE": {
        "H": "duỗi thẳng các ngón tay mở tự nhiên",
        "L": "ngang vai",
        "O": "hướng lòng bàn tay ra phía trước",
        "M": "gập mở các ngón tay vẫy chào rõ ràng",
    },
    "HAPPY": {
        "H": "duỗi thẳng bàn tay mở tự nhiên",
        "L": "trước ngực",
        "O": "hướng lòng bàn tay vào phía ngực",
        "M": "vuốt nhẹ bàn tay hướng lên trên trước ngực",
    },
    "TALK": {
        "H": "duỗi thẳng các ngón tay khép sát",
        "L": "gần miệng và cằm",
        "O": "hướng cạnh bàn tay vào phía miệng",
        "M": "đưa tay nhịp nhàng ra vào trước miệng",
    },
    "PLEASE": {
        "H": "mở phẳng bàn tay, các ngón khép sát",
        "L": "giữa ngực",
        "O": "áp phẳng lòng bàn tay vào ngực",
        "M": "xoa tròn nhẹ nhàng trên ngực",
    },
    "YES": {
        "H": "nắm gọn bàn tay thành nắm đấm",
        "L": "ngang tầm vai",
        "O": "hướng mặt nắm đấm ra phía trước",
        "M": "gật cổ tay lên xuống rõ ràng",
    },
    "NO": {
        "H": "mở ngón trỏ, ngón giữa và ngón cái, gập hai ngón còn lại",
        "L": "ngang tầm vai",
        "O": "hướng đầu các ngón tay về phía trước",
        "M": "chụm mở đầu ngón trỏ, ngón giữa với ngón cái",
    },
    "SAD": {
        "H": "xòe thẳng cả hai bàn tay",
        "L": "trước mặt",
        "O": "hướng hai lòng bàn tay vào phía mặt",
        "M": "trượt nhẹ hai bàn tay thẳng xuống dưới trước mặt",
    },
    "AIRPLANE": {
        "H": "mở ngón cái, ngón trỏ và ngón út, gập gọn hai ngón giữa",
        "L": "ngang tầm vai",
        "O": "hướng lòng bàn tay chúc nhẹ xuống dưới",
        "M": "đưa tay bay chéo lên phía trước",
    },
    "WATER": {
        "H": "giơ thẳng ba ngón trỏ, giữa, áp út hình chữ W và gập ngón út",
        "L": "vùng cằm",
        "O": "hướng lòng bàn tay vào phía cằm",
        "M": "chạm nhẹ đầu ngón trỏ vào cằm rõ ràng",
    },
    "HUNGRY": {
        "H": "cong đều các ngón tay thành hình chữ C",
        "L": "giữa ngực",
        "O": "hướng lòng bàn tay cong vào phía ngực",
        "M": "kéo thẳng bàn tay từ ngực xuống phía bụng",
    },
}

WORD_PAIR_HINTS = {
    ("THANKYOU", "HELLO"): "Tay bạn đang đặt cao gần trán giống từ Xin chào — hãy hạ tay xuống chạm nhẹ cằm rồi đưa ra trước nhé.",
    ("HELLO", "THANKYOU"): "Tay bạn đang đặt thấp gần cằm giống từ Cảm ơn — hãy nâng tay lên cạnh trán rồi đưa ra ngoài nhé.",
    ("HELLO", "HAT"): "Tay bạn đang dừng trên đầu giống từ Mũ — hãy đặt tay cạnh thái dương rồi đưa ra ngoài nhé.",
    ("HELLO", "TREE"): "Tay bạn đang đưa lên cao và lắc cổ tay tại chỗ — hãy đặt tay cạnh trán rồi đưa ra phía trước nhé.",
    ("FINISH", "BOOK"): "Hai tay bạn đang khép mở giống từ Quyển sách — hãy xòe hai tay trước ngực rồi lật xoay cổ tay ra ngoài nhé.",
    ("BOOK", "FINISH"): "Hai tay bạn đang lật xoay rời nhau giống từ Xong rồi — hãy áp hai lòng bàn tay vào nhau rồi mở ra như trang sách nhé.",
    ("THANKYOU", "CLOUD"): "Tay bạn đang đưa lên cao trước mặt — hãy chạm nhẹ đầu ngón tay vào cằm rồi hạ nhẹ ra phía trước nhé.",
    ("HELLO", "DOLL"): "Tay bạn đang đặt thấp trước mặt với ngón tay gập — hãy duỗi thẳng các ngón khép sát và đặt cạnh trán rồi đưa ra ngoài nhé.",
    ("PLEASE", "HAPPY"): "Bạn đang vuốt tay lên giống từ Vui vẻ — hãy áp lòng bàn tay vào giữa ngực và xoa nhẹ theo vòng tròn nhé.",
    ("HAPPY", "PLEASE"): "Bạn đang xoa tròn như từ Làm ơn — hãy vuốt nhẹ bàn tay hướng lên trên trước ngực nhé.",
    ("BYE", "HELLO"): "Tay bạn đang đưa từ trán giống từ Xin chào — hãy giơ tay ngang vai, lòng bàn tay hướng ra trước rồi vẫy gập các ngón nhé.",
    ("HELLO", "BYE"): "Bạn đang vẫy tay như từ Tạm biệt — hãy đưa đầu ngón tay lên cạnh trán rồi đưa ra ngoài nhé.",
    ("YES", "NO"): "Bạn đang mở các ngón như từ Không — hãy nắm gọn bàn tay lại và gật cổ tay lên xuống nhé.",
    ("NO", "YES"): "Bạn đang nắm tay như từ Có — hãy mở ngón trỏ, ngón giữa và ngón cái rồi chụm đầu ngón lại nhé.",
    ("TALK", "THANKYOU"): "Bạn đang đưa tay thẳng từ cằm ra xa giống từ Cảm ơn — hãy giữ tay gần miệng và cử động nhịp nhàng tại chỗ nhé.",
    ("THANKYOU", "TALK"): "Bạn đang giữ tay rung gần miệng giống từ Trò chuyện — hãy chạm nhẹ đầu ngón tay vào cằm rồi đưa thẳng ra phía trước nhé.",
    ("SAD", "HAPPY"): "Bạn đang vuốt tay lên giống từ Vui vẻ — hãy xòe hai tay trước mặt rồi trượt nhẹ xuống dưới nhé.",
    ("HAPPY", "SAD"): "Bạn đang trượt tay xuống giống từ Buồn — hãy đặt tay mở trước ngực rồi vuốt nhẹ lên trên nhé.",
    ("WATER", "THANKYOU"): "Bạn đang mở cả bàn tay như từ Cảm ơn — hãy giơ ba ngón hình chữ W rồi chạm nhẹ vào cằm nhé.",
    ("THANKYOU", "WATER"): "Bạn đang giơ ba ngón chữ W giống từ Nước — hãy duỗi thẳng bốn ngón khép sát chạm cằm rồi đưa ra trước nhé.",
    ("HUNGRY", "PLEASE"): "Bạn đang áp phẳng tay xoa tròn giống từ Làm ơn — hãy cong tay chữ C rồi kéo thẳng từ ngực xuống bụng nhé.",
    ("PLEASE", "HUNGRY"): "Bạn đang kéo tay xuống như từ Đói bụng — hãy mở phẳng lòng bàn tay đặt giữa ngực và xoa tròn nhẹ nhé.",
    ("HUNGRY", "HAPPY"): "Bạn đang vuốt tay lên giống từ Vui vẻ — hãy cong tay chữ C rồi kéo thẳng xuống phía bụng nhé.",
    ("HAPPY", "HUNGRY"): "Bạn đang kéo tay xuống giống từ Đói bụng — hãy mở phẳng bàn tay và vuốt nhẹ hướng lên trên trước ngực nhé.",
}

_FINGER_VI = {
    "thumb": ("ngón cái", [1, 2, 3, 4]),
    "index": ("ngón trỏ", [5, 6, 7, 8]),
    "middle": ("ngón giữa", [9, 10, 11, 12]),
    "ring": ("ngón áp út", [13, 14, 15, 16]),
    "pinky": ("ngón út", [17, 18, 19, 20]),
}


def _extract_fingers(error):
    features = " ".join(str(f).lower() for f in (error.get("evidence_features") or ()))
    found = []
    landmarks = []
    for key, (label, idxs) in _FINGER_VI.items():
        if key in features:
            found.append(label)
            landmarks.extend(idxs)
    return found, landmarks


def _join_vi(names):
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " và " + names[-1]


def _phase_prefix(phase):
    if phase in (1, "1", "start", "begin"):
        return "Lúc bắt đầu, "
    if phase in (2, "2", "mid", "middle"):
        return "Giữa động tác, "
    if phase in (3, "3", "end", "finish"):
        return "Ở đoạn cuối, "
    return ""


def word_hint(error, target=None):
    """Câu chẩn đoán 2 vế (bạn đang sai gì -> sửa thế nào) gắn mốc cơ thể của từ."""
    measurement, dimension = error.get("measurement_type"), error.get("dimension")
    direction = error.get("direction")
    anchors = WORD_ANCHORS.get(word_key(target)) or {}
    prefix = _phase_prefix(error.get("phase"))

    if dimension == "thumb_configuration":
        if direction == "closer":
            return f"{prefix}ngón cái của bạn đang khép quá sát vào lòng bàn tay — hãy mở ngón cái ra thêm nhé."
        return f"{prefix}ngón cái của bạn đang xòe hơi rộng — hãy khép ngón cái sát lại với các ngón khác nhé."

    if measurement == "handshape":
        fingers, _ = _extract_fingers(error)
        who = _join_vi(fingers) if fingers else "các ngón tay"
        if direction == "increased":
            if anchors.get("H"):
                return f"{prefix}{who} của bạn đang hơi gập cong — hãy {anchors['H']} nhé."
            return f"{prefix}{who} của bạn đang bị gập cong — hãy duỗi thẳng ra thêm nhé."
        if direction == "decreased":
            return f"{prefix}{who} của bạn đang duỗi quá căng — hãy gập nhẹ lại theo mẫu nhé."
        return f"{prefix}hình dáng {who} chưa khớp mẫu — hãy {anchors['H']} nhé." if anchors.get("H") else None

    if measurement == "shoulder_relative_position":
        loc = anchors.get("L") or "vị trí mẫu"
        if direction == "lower":
            return f"{prefix}tay bạn đang đặt thấp hơn {loc} — hãy nâng tay lên ngang {loc} nhé."
        if direction == "higher":
            return f"{prefix}tay bạn đang đặt cao hơn {loc} — hãy hạ tay xuống ngang {loc} nhé."
        if direction in ("left", "right"):
            return f"{prefix}tay bạn đang đặt lệch sang bên so với {loc} — hãy đưa tay về đúng {loc} nhé."
        return None

    if measurement == "hand_face_relation" and dimension == "distance":
        loc = anchors.get("L") or "mặt"
        if direction == "farther":
            return f"{prefix}tay bạn đang để hơi xa mặt — hãy đưa tay lại gần {loc} hơn nhé."
        if direction == "closer":
            return f"{prefix}tay bạn đang áp quá sát mặt — hãy đưa tay ra xa một chút nhé."
        return None

    if measurement == "hand_to_hand_relation":
        return f"{prefix}hai tay bạn đang đặt lệch khoảng cách — hãy đưa hai tay lại gần nhau hơn trước ngực nhé."

    if measurement in ("orientation", "arm_posture"):
        if anchors.get("O"):
            return f"{prefix}hướng lòng bàn tay bạn đang bị lệch — hãy {anchors['O']} nhé."
        return f"{prefix}lòng bàn tay của bạn đang xoay lệch hướng — hãy xoay bàn tay giống tay mẫu nhé."

    if measurement in ("trajectory", "movement_velocity", "movement_timing"):
        mov = anchors.get("M") or "di chuyển tay theo đúng tay mẫu"
        if direction == "collapsed":
            return f"{prefix}tay bạn di chuyển còn quá ngắn — hãy {mov} rõ ràng hơn nhé."
        if direction == "reversed":
            return f"{prefix}tay bạn đang đi ngược chiều mẫu — hãy {mov} nhé."
        if direction == "more_upward":
            return f"{prefix}tay bạn đang đưa lên hơi cao — hãy {mov} nhé."
        if direction == "more_downward":
            return f"{prefix}tay bạn đang hạ xuống hơi nhanh — hãy {mov} nhé."
        if direction in ("more_leftward", "more_rightward"):
            return f"{prefix}tay bạn đang đi lệch sang ngang — hãy {mov} nhé."
        return f"{prefix}chuyển động tay chưa khớp mẫu — hãy {mov} nhé."

    return None


def word_fallback_hint(component, target, predicted_label=None):
    """Gợi ý chẩn đoán mềm gắn mốc cơ thể khi tín hiệu chưa đạt ngưỡng lỗi nặng."""
    key = word_key(target)
    if predicted_label:
        pair_hint = WORD_PAIR_HINTS.get((key, word_key(predicted_label)))
        if pair_hint:
            return pair_hint
    anchors = WORD_ANCHORS.get(key) or {}
    if component == "H" and anchors.get("H"):
        return f"Hình bàn tay chưa khớp hẳn — bạn thử {anchors['H']} rồi làm lại nhé."
    if component == "L" and anchors.get("L"):
        return f"Vị trí tay hơi lệch — bạn nhớ đặt tay ở {anchors['L']} khi bắt đầu nhé."
    if component == "O" and anchors.get("O"):
        return f"Hướng tay hơi lệch — bạn thử {anchors['O']} nhé."
    if component == "M" and anchors.get("M"):
        return f"Động tác chưa thật rõ — bạn thử {anchors['M']} dứt khoát hơn nhé."
    return SAFE_FALLBACK_HINT


def word_component_statuses(detection, primary_component=None):
    """Trạng thái trực quan cho 4 trục H/L/O/M ('ok' | 'warn' | 'error'), không kèm số điểm."""
    statuses = {c: "ok" for c in COMPONENTS}
    if detection:
        comps = detection.get("components") or {}
        for group, info in comps.items():
            comp = WORD_GROUP_TO_COMPONENT.get(group)
            if comp is None or not info:
                continue
            g_status = info.get("status")
            score = info.get("score")
            if g_status in ("possible_error", "needs_review") or (
                isinstance(score, (int, float)) and score < 72
            ):
                statuses[comp] = "warn"
    if primary_component in statuses:
        statuses[primary_component] = "error"
    return statuses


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
        hints = [h for h in (word_hint(e, target=target) for e in errors) if h]
        highlight_lms = []
        if component == "H":
            for e in errors:
                _, lms = _extract_fingers(e)
                for idx in lms:
                    if idx not in highlight_lms:
                        highlight_lms.append(idx)
        info = infos.setdefault(component, {"score": None, "deviations": [], "groups": []})
        info["word_errors"] = errors
        info["word_highlight_landmarks"] = highlight_lms
        tips = WORD_TIPS.get(key)
        info["word_hint"] = hints[0] if hints else GENERIC_WORD_HINTS[component]
        info["word_hint_source"] = "deviation" if hints else ("sign_library" if tips else "generic")
    return infos


def word_steps(target, hint=None):
    """Các bước Cấp 3 cho một từ: giữ gọn 3 bước mẫu, không lặp lại câu gợi ý sửa."""
    tips = WORD_TIPS.get(word_key(target))
    if tips:
        return list(tips)
    return [hint] if hint else []


from copy import deepcopy
from feedback.feedback_adaptation import default_component_history


WORD_WRONG_THRESHOLD = 2


def word_initial_levels(detection, diag):
    """Cấp ban đầu theo từng lỗi đang mắc: lỗi nặng (major) vào thẳng Cấp 2, còn lại Cấp 1."""
    if not diag or not diag.get("specific"):
        return {}
    levels = {}
    for comp, ok in (diag.get("results") or {}).items():
        if ok is not False:
            continue
        errors = _confirmed_errors(detection, comp)
        levels[comp] = 2 if any(e.get("severity") == "major" for e in errors) else 1
    return levels


def prepare_word_escalation(history, diag_results):
    """Giữ nhịp leo thang Cấp 1 -> 2 -> 3 cho từ động dù thành phần lỗi chính đổi giữa các lượt."""
    primary = next((c for c, ok in (diag_results or {}).items() if not ok), "M")
    adapted = deepcopy(history or {})
    prev_level = max((int(st.get("level") or 0) for st in adapted.values()), default=0)
    prev_streak = sum(int(st.get("wrong_streak") or 0) for st in adapted.values())

    for comp, st in adapted.items():
        if comp != primary:
            st["wrong_streak"] = 0

    state = adapted.setdefault(primary, default_component_history())
    if prev_level >= 1:
        state["level"] = max(int(state.get("level") or 0), prev_level)
        state["wrong_streak"] = prev_streak
        if prev_streak > 0:
            state["last_result"] = "wrong"

    return adapted, {primary: False}


def word_severity(info):
    """Mức độ cho BE (AttemptErrorItem.severity) theo điểm thành phần."""
    score = (info or {}).get("score")
    if score is None or score < 50:
        return "high"
    return "medium" if score < 70 else "low"
