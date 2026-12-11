# Bàn giao màn luyện từ (FE ↔ AI ↔ BE)

Cập nhật 2026-12-11, theo `main` sau PR #5. Tài liệu này dành cho người làm FE
([`chauanh-ui/hmi-asl-app`](https://github.com/chauanh-ui/hmi-asl-app)) và BE
([`HoaiiThuongg/hci_backend`](https://github.com/HoaiiThuongg/hci_backend)).

## Tóm tắt

| Việc | Ai | Bắt buộc? |
| --- | --- | --- |
| Không cần đổi gì để chạy tiếp. Mọi trường cũ của `/words/feedback` giữ nguyên | FE, BE | — |
| Hiện `practice_suggestion` (gợi ý tập từ khác sau 4 lần sai) | FE | Nên làm |
| Thêm `template_confirmed`, `practice_suggestion` vào type `FeedbackResponse` | FE | Nên làm |
| **Không** hiện `similar_sign.message` thêm lần nữa (đã nằm trong `hint`) | FE | Bắt buộc nếu FE muốn dùng `similar_sign` |
| Nếu dùng hướng dẫn J/Z: gửi `landmark_confidence`, xử lý `status: "retry"`, **không** hiện `score` | FE | Chỉ khi làm J/Z |
| Lưu `practice_suggestion` vào log lượt (nếu muốn thống kê) | BE | Tùy chọn |

## Luồng hiện tại

```text
FE (MediaPipe Holistic) ── POST /api/v1/ai/words/feedback ──► AI
FE ◄── feedbacks[], history, errors[] ────────────────────────┘
FE ── POST /api/v1/attempts (errors, is_correct, level...) ──► BE ── DB
```

- FE gọi AI **trực tiếp** (`src/api/ai.ts` → `getWordFeedback`), giữ `history` trong `sessionStorage` và gửi lại ở lượt sau.
- AI không lưu gì. `errors[]` trong response đúng schema `AttemptErrorItem` của BE, chuyển thẳng sang BE.
- Danh sách từ có mẫu chuẩn: `GET /api/v1/ai/words/capabilities` → `calibrated_templates`.
  Từ không có mẫu vẫn chạy được, nhưng chỉ dựa vào classifier (`diagnosis_source: "classifier_only"`).

## Request `POST /api/v1/ai/words/feedback`

```json
{
  "client_attempt_id": "uuid",
  "target_label": "hello",
  "fps": 15,
  "image_width": 640,
  "image_height": 480,
  "coordinate_space": "mediapipe_holistic_image_normalized_v1",
  "mirrored": false,
  "frames": [{ "left_hand": null, "right_hand": [[0.5, 0.4, 0.0], "... 21 điểm"], "pose": ["33 điểm"], "face": ["468 điểm"] }],
  "mode": "adaptive",
  "history": {},
  "max_feedbacks": 1
}
```

| Trường | Ghi chú |
| --- | --- |
| `frames` | 1–600 khung, tối đa 5 giây (`(số khung - 1) / fps ≤ 5.1`). Phần hoặc điểm mất dấu gửi `null`, giữ nguyên thứ tự |
| `left_hand`, `right_hand` | 21 điểm `[x, y, z]`, đúng bên cơ thể theo Holistic, **chưa lật gương** |
| `pose`, `face` | 33 và 468 điểm. Thiếu mặt/vai thì chấm vị trí kém chính xác |
| `fps` | FPS thực: `(số khung - 1) * 1000 / (timestamp cuối - timestamp đầu)` |
| `mode` | `adaptive` (cấp tăng/giảm theo lịch sử) hoặc `fixed` (luôn Cấp 1) |
| `history` | Lấy nguyên `history` của response trước cho **cùng từ**. Từ mới thì gửi `{}` |

## Response

| Trường | Ý nghĩa | FE dùng thế nào |
| --- | --- | --- |
| `status` | `correct` / `has_errors` / `not_evaluated` | `not_evaluated`: không tính đúng/sai, `history` giữ nguyên |
| `reason` | Khi `not_evaluated`: `uncertain`, `no_hand`, `invalid_landmarks`, `unsupported_target` | Chọn câu nhắc chung |
| `is_correct` | `true` / `false` / `null` | Gửi BE |
| `recognition` | `predicted_label`, `matches_target`, `model_confidence`… | **Không** hiện `model_confidence` cho người học |
| `feedbacks[]` | Thường 1 mục: `component` (H/L/O/M), `level`, `message`, `hint`, `visual`, `steps`, `highlight_landmarks` | Hiện `message` + `hint`; Cấp 2/3 vẽ `visual`; Cấp 3 hiện `steps` |
| `feedback_level` | Cấp của mục đầu tiên | Gửi BE (`client_feedback_level`) |
| `component_statuses` | `{H, L, O, M}` → `ok` / `warn` / `error` | Bốn chấm trạng thái, không kèm số |
| `errors[]` | `{type, severity, details}` đúng schema BE | Gửi BE nguyên văn |
| `history` | Lịch sử đã cập nhật | Lưu lại, gửi ở lượt sau |
| `history_summary` | Bảng tóm tắt theo thành phần | Màn tiến bộ (tùy chọn) |
| `diagnosis_source` | `dynamic_templates` / `safe_fallback` / `classifier_only` / `none` | Gỡ lỗi, không hiện |
| `detection` | Số liệu chấm thô | Chỉ để gỡ lỗi, **không hiện** |
| `similar_sign` | Xem bên dưới | |
| `practice_suggestion` | **Mới**, xem bên dưới | |

Minh họa mẫu riêng: `GET /api/v1/ai/words/reference/{word}` trả `{target_label, visual}` với 12 khung xương
(404 nếu từ chưa có mẫu).

### `similar_sign`: làm nhầm sang từ khác

```json
{ "label": "thank you", "confidence": 0.91, "template_confirmed": true,
  "message": "Hình như bạn đang làm từ thank you, chưa phải từ hello." }
```

- Chỉ có khi classifier chắc chắn (≥ 0.6) **và** mẫu chuẩn không phản đối.
- `template_confirmed`: `true` khi mẫu xác nhận, `null` khi mẫu không đo được hoặc từ đó chưa có mẫu
  (lúc đó chỉ dựa vào classifier). Khi mẫu phản đối, cả `similar_sign` là `null`.
- `message` **đã được ghép vào đầu `feedbacks[0].hint`**. FE không cần hiện lại; nếu muốn tách thành
  khung riêng thì phải bỏ phần đó khỏi `hint` để tránh lặp câu.
- **Không** hiện `confidence`.

### `practice_suggestion`: gợi ý tập từ khác (mới)

`null` cho tới lần sai liên tiếp thứ 4 của cùng một từ. Làm đúng một lần thì về lại `null`.

```json
{
  "target": "HELLO",
  "reason": "similar_sign",
  "suggested_signs": ["BYE", "THANKYOU"],
  "suggestions": [{ "sign": "BYE", "similarity": "bàn tay mở, vẫy" }, { "sign": "THANKYOU", "similarity": "tay phẳng đưa ra từ mặt" }],
  "message": "Thử tập từ BYE một chút nhé, hai từ giống nhau: bàn tay mở, vẫy.",
  "return_hint": null,
  "practice_features": [],
  "shared_feature": { "phase": "start", "finger": "thumb" },
  "return_cue": null
}
```

| Trường | FE dùng thế nào |
| --- | --- |
| `message` | Câu hiện cho người học, đã viết sẵn cho trẻ |
| `suggested_signs[0]` | Từ gợi ý chính. Nếu bài học có từ này thì cho nút "Tập từ BYE"; không có thì chỉ hiện câu |
| `reason` | `similar_sign` (từ giống) hoặc `easier_warmup` (từ dễ hơn để khởi động) |
| `return_hint` | Câu nhắc khi quay lại từ cũ; thường `null` |
| `shared_feature`, `return_cue`, `practice_features` | Dữ liệu nội bộ, không hiện |

Gợi ý vẽ giao diện: một thẻ nhỏ dưới phản hồi chính, giọng khích lệ, không bắt buộc bấm.

Type đề xuất cho `src/api/ai.ts`:

```ts
similar_sign?: { label: string; confidence: number; template_confirmed?: boolean | null; message: string } | null;
practice_suggestion?: {
  target: string;
  reason: "similar_sign" | "easier_warmup";
  suggested_signs: string[];
  message: string;
  return_hint: string | null;
} | null;
```

## J/Z (màn chữ cái)

Hướng dẫn J/Z nằm trong trường `feedback` của `POST /api/v1/ai/predict/attempt`. Hiện FE chưa đọc trường này.
Nếu muốn dùng:

- Gửi thêm `landmark_confidence` (0–1, độ tin cậy của bàn tay trong khung đó, ví dụ điểm handedness của
  MediaPipe Hands) cho mỗi frame. Khung dưới 0.6 bị coi là bắt tay kém. Không gửi thì coi như tin cậy.
- `feedback.status`:
  - `ok`: hiện `learner_feedback` (danh sách câu ngắn).
  - `retry`: camera bắt tay chưa rõ (dưới 85% khung tin cậy); hiện `message` để bé làm lại, **không tính là sai**.
  - `unavailable`: thiếu mẫu hoặc đổi tay giữa chừng; bỏ qua phần hướng dẫn.
- **Không hiện `score`.** Đây là điểm 0–100 dùng nội bộ; theo nguyên tắc của app, người học không thấy điểm số.
- Hướng dẫn quay clip J/Z cho người thu dữ liệu: `GET /api/v1/ai/jz/capture-guide`.

## BE

- Không có thay đổi bắt buộc. `errors[]`, `is_correct`, `feedback_level` giữ nguyên dạng.
- Nếu muốn thống kê hiệu quả của gợi ý tập từ khác, lưu thêm `practice_suggestion.suggested_signs[0]` và
  việc người học có bấm sang từ đó không.
- Log mỗi lượt phía AI (nếu bật `AI_FEEDBACK_LOG`) đã có `history`, `feedbacks`, `results`; dùng được cho báo cáo.

## Nhận diện từ đơn thuần (`/predict/word`)

Dùng khi chỉ cần biết người học làm từ gì, không cần phản hồi sửa lỗi. Request giống `/words/feedback` nhưng
không có `image_width`, `image_height`, `mode`, `history`. Request mẫu: [integration/word_example_request.json](integration/word_example_request.json).

| `status` | Hiện cho người học |
| --- | --- |
| `recognized`, `matches_target: true` | Đúng ký hiệu |
| `recognized`, `matches_target: false` | Cho xem lại mẫu và thử lại |
| `uncertain` | Chưa nhận rõ. Đưa mặt, vai và tay vào khung rồi thử lại |
| `no_hand` | Chưa thấy tay. Đưa tay vào khung |
| `unsupported_target` | Bài này chưa hỗ trợ nhận diện |
| HTTP 422 / lỗi kết nối | Không gửi được lượt, cho thử lại |

## Lưu ý chung cho phần hiển thị

- Câu phản hồi đã viết sẵn bằng tiếng Việt cho trẻ. FE hiện nguyên văn, không thêm số liệu.
- **Không hiện** phần trăm, điểm dạng số, hay từ kỹ thuật (`confidence`, `score`, `detection`, `diagnosis_source`).
- Landmark gửi lên phải là tọa độ gốc (`mirrored: false`); màn hình có thể lật gương riêng.

## Kiểm tra nhanh

```powershell
python -m pytest api/testing/test_word_feedback_api.py -q
```

Test này gửi một clip THANKYOU với đề HELLO và kiểm tra: phản hồi có câu nhầm từ, cấp tăng dần L1 → L3,
`practice_suggestion` xuất hiện sau nhiều lần sai liên tiếp và biến mất khi làm đúng.
