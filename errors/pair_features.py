"""Đặc trưng hình dạng phân biệt từng cặp chữ dễ nhầm.

Lấy từ nhánh `Tuyen` (dataset/ASL_Hg_templates_pair_features.py, Tuyền tạo từ ASL-HG): mỗi cặp
giữ các đặc trưng có khoảng cách giữa hai mẫu >= 1.5 lần ngưỡng. Ở đây chỉ giữ đặc trưng hình dạng
(không đổi khi lật tay), bỏ đặc trưng hướng vì mẫu bên đó bị lật ngược tay phải.

Dùng để nhắc đúng chỗ khác nhau khi classifier thấy người học đang làm chữ kia của cặp,
ví dụ A và S chỉ khác ở ngón cái.
"""

PAIR_FEATURES = {
    ('A', 'E'): ('thumb_base_angle', 'thumb_ip_angle', 'thumb_pinky_angle', 'wrist_thumb_distance', 'thumb_middle_distance', 'thumb_ring_distance', 'thumb_pinky_distance'),
    ('A', 'M'): ('thumb_base_angle', 'thumb_index_spread_angle', 'thumb_middle_distance', 'thumb_ring_distance', 'thumb_pinky_distance'),
    ('A', 'N'): ('thumb_index_spread_angle', 'thumb_pinky_angle', 'thumb_middle_distance', 'thumb_ring_distance', 'thumb_pinky_distance'),
    ('A', 'S'): ('thumb_ip_angle', 'thumb_pinky_angle', 'thumb_pinky_distance'),
    ('A', 'T'): ('thumb_pinky_angle', 'thumb_pinky_distance'),
    ('C', 'O'): ('wrist_index_distance', 'wrist_middle_distance'),
    ('D', 'F'): ('index_pip_angle', 'middle_pip_angle', 'middle_mcp_angle', 'ring_pip_angle', 'pinky_pip_angle', 'pinky_mcp_angle', 'index_pip_inner_angle', 'middle_pip_inner_angle', 'ring_pip_inner_angle', 'pinky_pip_inner_angle', 'wrist_index_distance', 'wrist_middle_distance', 'wrist_ring_distance', 'wrist_pinky_distance', 'thumb_index_distance', 'thumb_middle_distance', 'thumb_ring_distance'),
    ('E', 'M'): ('thumb_ip_angle', 'thumb_ring_distance', 'thumb_pinky_distance'),
    ('E', 'N'): ('wrist_pinky_distance', 'thumb_pinky_distance'),
    ('E', 'S'): ('thumb_pinky_distance',),
    ('E', 'T'): ('thumb_ip_angle', 'thumb_pinky_angle', 'thumb_middle_distance', 'thumb_ring_distance', 'thumb_pinky_distance'),
    ('G', 'H'): ('middle_pip_angle', 'middle_mcp_angle', 'middle_pip_inner_angle', 'index_middle_angle', 'wrist_middle_distance', 'index_middle_distance', 'middle_ring_distance', 'middle_pinky_distance'),
    ('K', 'P'): ('middle_pip_angle', 'middle_mcp_angle', 'ring_pip_angle', 'ring_mcp_angle', 'pinky_pip_angle', 'pinky_mcp_angle', 'ring_pip_inner_angle', 'pinky_pip_inner_angle', 'ring_pinky_angle', 'index_middle_angle', 'thumb_pinky_angle', 'index_pinky_angle', 'wrist_middle_distance', 'wrist_ring_distance', 'wrist_pinky_distance', 'thumb_middle_distance', 'thumb_pinky_distance', 'index_middle_distance', 'middle_ring_distance', 'middle_pinky_distance'),
    ('L', 'Y'): ('index_pip_angle', 'index_mcp_angle', 'pinky_pip_angle', 'pinky_mcp_angle', 'index_pip_inner_angle', 'pinky_pip_inner_angle', 'thumb_index_spread_angle', 'ring_pinky_angle', 'index_middle_angle', 'wrist_index_distance', 'wrist_pinky_distance', 'index_middle_distance', 'index_ring_distance', 'middle_pinky_distance', 'ring_pinky_distance'),
    ('M', 'S'): ('thumb_ip_angle',),
    ('M', 'T'): ('thumb_ring_distance', 'thumb_pinky_distance'),
    ('N', 'S'): ('thumb_ip_angle',),
    ('N', 'T'): ('thumb_pinky_distance',),
    ('R', 'V'): ('thumb_index_spread_angle', 'index_middle_angle', 'index_middle_distance'),
    ('S', 'T'): ('thumb_ip_angle',),
    ('U', 'V'): ('index_middle_angle', 'index_middle_distance'),
}


# Cặp chỉ có 1 đặc trưng phân biệt (E/S, S/T, M/S...) cho câu nhắc kém hơn khi gom toàn bộ
# (thử trên ASL-HG), nên không dùng.
MIN_PAIR_FEATURES = 2


def pair_features(target, other):
    """Tập đặc trưng phân biệt (target, other); rỗng nếu cặp không có hoặc quá ít đặc trưng."""
    if not target or not other:
        return frozenset()
    a, b = target.upper(), other.upper()
    features = PAIR_FEATURES.get((a, b)) or PAIR_FEATURES.get((b, a)) or ()
    return frozenset(features) if len(features) >= MIN_PAIR_FEATURES else frozenset()
