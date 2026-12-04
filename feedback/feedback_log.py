"""Ghi log JSONL tùy chọn cho /feedback: số liệu người thật cho báo cáo HCI.

Đặt biến môi trường `AI_FEEDBACK_LOG=<đường dẫn file>` để bật; không đặt thì không
ghi gì. Mỗi lượt chấm một dòng JSON (nội dung do api.main dựng); mọi lỗi ghi đều
bị bỏ qua — log không được phép làm hỏng lượt chấm."""
import json
import os


def log_path():
    """Đường dẫn file log đang bật, hoặc None nếu chưa bật."""
    return os.environ.get("AI_FEEDBACK_LOG") or None


def log_feedback(record):
    """Append một dòng JSON; False nếu chưa bật hoặc ghi lỗi."""
    path = log_path()
    if not path:
        return False
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False
