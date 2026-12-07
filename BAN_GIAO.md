# Bàn giao phần HCI Feedback chữ cái, 29/11/2026

 Việc cần làm tiếp của **phát hiện lỗi và feedback cho màn luyện chữ cái (V1: 24 chữ tĩnh + J, Z)**:
phía AI (phát hiện lỗi, sinh feedback, thích ứng cấp) và phía FE (hiển thị). Từ vựng V2 chưa làm.

Đọc theo thứ tự: file này → [HANDOFF_FEEDBACK.md](HANDOFF_FEEDBACK.md) (API, quy tắc, số liệu) →
[README.md](README.md) (cài đặt, cấu trúc thư mục).

## 1. Hệ thống hiện tại (một lượt luyện chữ cái)

```
FE (MediaPipe, landmark chưa lật gương + nhãn tay)
  → POST AI /api/v1/ai/feedback  {frames, target_label, mode, history}
      1. Classifier ONNX quyết định đúng/sai (J/Z: + luật quỹ đạo)
      2. Sai → so 46 đặc trưng với mẫu chuẩn 12 người (z-score) + hướng 3D theo góc
      3. Chỉ tính MỘT thành phần sai chính (H hình dạng / O hướng / L vị trí / M chuyển động J, Z)
      4. Sinh câu cấp 1 theo quy tắc (không LLM): "giống chữ X" + gợi ý gom theo ngón + điểm cần tô
      5. Cập nhật lịch sử, chọn cấp 1→2→3 (adaptive) hoặc luôn cấp 1 (fixed)
  ← feedbacks[], errors[], history, similar_sign, descriptors
FE lưu history theo (người học, chữ), gửi errors + feedback_level sang BE /attempts
```

AI không lưu trạng thái; lịch sử do FE giữ và gửi lại mỗi lượt.

## 2. Code ở đâu

| Repo / nhánh | Nội dung |
| --- | --- |
| `tree115/hmi-asl-model-api` nhánh **`chi/feedback-primary`** | Bản mới nhất `feedback-l1-v6` (v6: lật bàn tay ≥ 90° tính sai hướng dù classifier đúng chữ), **chưa merge vào `main`** (main còn bản cũ `feedback-l1-v2`) |
| `chauanh-ui/hmi-asl-app` nhánh `thuong` | FE: màn luyện tập `src/pages/S3Practice.tsx`, overlay `src/lib/vision.ts` |
| `HoaiiThuongg/hci_backend` `master` | BE (không cần sửa để dùng feedback) |

File chính phía AI:

| File | Vai trò |
| --- | --- |
| `api/main.py` → `feedback()` | Endpoint, ghép mọi bước |
| `feedback/feedback_generation.py` | Câu feedback, gom gợi ý theo ngón, chọn thành phần chính, gợi ý hướng/chuyển động, `similar_sign` |
| `feedback/feedback_adaptation.py`, `feedback_manager.py`, `history_summary.py` | Lịch sử lỗi, tăng/giảm cấp |
| `errors/error_detection_static.py` | So đặc trưng với mẫu (z-score), điểm từng ngón |
| `errors/orientation3d.py` | Hướng 3D, lật tay trái |
| `errors/pair_features.py` | Đặc trưng phân biệt cặp chữ dễ nhầm (A/S, U/V…) |
| `features/descriptors.py` | Mô tả dễ đọc 4 thành phần (ngón 0/1, hysteresis, chuyển động) |
| `scripts/multisigner_templates.py` | Tạo lại + đánh giá mẫu chuẩn (`build`, `evaluate`, `orient3d-*`, `render`, `skeleton-build`) |
| `data/error_templates.npz`, `data/orientation3d_templates.npz` | Mẫu chuẩn đang dùng |
| `data/reference_skeletons.npz` | Khung xương mẫu 11 người cho `visual` Cấp 2/3 (tạo lại: `multisigner_templates skeleton-build`) |
| `data/features/*.features.npz` | Đặc trưng đã trích của ASL-HG (10 người), danrasband, grassknoted: tạo lại/đánh giá mẫu không cần tải ảnh |

## 3. Chạy và kiểm tra

```powershell
git clone https://github.com/tree115/hmi-asl-model-api.git
cd hmi-asl-model-api
git checkout chi/feedback-primary
./setup.ps1          # lần đầu (cần uv)
./start-ai.ps1       # cổng 8001
python -m unittest api.testing.test_feedback_api feedback.testing.test_feedback_level1 feedback.testing.test_history_summary errors.testing.test_detection errors.testing.test_orientation3d features.testing.test_descriptors features.testing.test_feature_extraction
python -m scripts.check_handoff
```

Kỳ vọng: 101 test OK, check_handoff 8/8. Đánh giá lại mẫu chuẩn (không cần mediapipe):

```powershell
python -m scripts.multisigner_templates evaluate --inputs data/features/aslhg.features.npz data/features/danras.features.npz data/features/grassknoted.features.npz --baseline data/error_templates_grassknoted.npz
python -m scripts.multisigner_templates orient3d-evaluate --inputs data/features/aslhg.features.npz data/features/danras.features.npz data/features/grassknoted.features.npz
```

## 4. Quyết định đã chốt và lý do (để viết báo cáo)

| Quyết định | Lý do / bằng chứng |
| --- | --- |
| Classifier quyết định đúng/sai; so đặc trưng chỉ dùng khi đã sai | So đặc trưng còn báo lệch 61% lượt làm đúng (người lạ, LOSO) |
| Chỉ tính **một** thành phần sai/lượt, còn lại vào `suppressed_components` | Trước đây sai hình dạng kéo theo cả hướng, vị trí bị tăng cấp oan |
| Mẫu chuẩn 12 người, mỗi người trọng số như nhau (trung bình + độ lệch chuẩn) | Mẫu 1 người báo lệch 99% lượt làm đúng → còn 61%. Thử MAD (ý nhánh Tuyen): tệ hơn, 87,5% |
| Hướng chấm theo góc 3D, ngưỡng max(20°, p95 của chữ) | Paper dùng 20°; chỉ đúng lỗi hướng 71% → 99,9% (LOSO) |
| Gợi ý gom theo ngón, tối đa 2 việc | Nhắc 1 đặc trưng thì sửa 1 ngón vẫn sai; ví dụ A→B: 40/40 "duỗi thẳng 4 ngón" |
| Cặp chữ dễ nhầm: chỉ nhắc chỗ hai chữ khác nhau | Câu ổn định hơn: S→A 6/40 → 40/40, U↔V → 40/40 |
| Không dùng LLM | Câu tái hiện được, so Fixed/Adaptive công bằng |
| Lật tay trái về tay phải; FE gửi `Right` cho tay phải thật | Thử trên app 29/11: dùng `Left` thì tay phải bị báo "hướng vào người" |
| J/Z: hình tay đúng, quỹ đạo sai → lỗi chuyển động | Trước đây lượt bị bỏ qua, người học không được nhắc |
| Thành phần vị trí (L) gần như không bao giờ là lỗi chính | Thử 3.000 lượt sai trên ASL-HG: H 66%, O 34%, L 0,1% (chữ cái không phụ thuộc vị trí) |

Số liệu đều đo trên ảnh chụp sẵn (ASL-HG...), **chưa đo trên người dùng thật qua webcam**.

## 5. Lỗi đang có (Chi kiểm tra 29/11, FE `thuong` @ dbbef7b + AI `chi/feedback-primary`)

### FE — màn luyện chữ cái (`src/pages/S3Practice.tsx`, số dòng ở commit dbbef7b)

Đã sửa trên nhánh **`chi/fe-feedback-fixes`** (repo `chauanh-ui/hmi-asl-app`, từ `thuong` @ dbbef7b) — PR vào `thuong`:

| # | Lỗi | Ở đâu | Hậu quả | Cách sửa |
| --- | --- | --- | --- | --- |
| F1 | Lượt không chấm được hiện **mã lỗi tiếng Anh**: `setHint(fb.reason ?? …)` | ~dòng 368 | Người học thấy "uncertain", "no_hand", "invalid_landmarks" | **Đã sửa**: map câu tiếng Việt (`REASON_HINTS`) |
| F2 | Dòng "**Ưu tiên sửa: orientation — Chỉnh theo gợi ý rồi bấm Chấm**" lấy từ feedback của BE | ~dòng 1081 (`feedback?.priority_errors`) | Tên thành phần tiếng Anh, nhắc bấm nút "Chấm" không còn tồn tại, có lúc lệch với feedback AI | **Đã sửa**: bỏ dòng này (feedback AI đã hiện trên camera + panel) |
| F3 | Trên camera chỉ hiện `message` chung, **không hiện `hint`** | ~dòng 893–902 | Phần cụ thể nhất (ngón nào, làm gì) chỉ nằm ở panel bên phải | **Đã sửa**: `aiFeedback.hint` hiện ngay trên camera |
| F4 | **Cấp 2 (ComparePanel) và cấp 3 (Level3Guide) dùng luật riêng của FE**, không dùng chẩn đoán của AI | ~dòng 915–925, 1124–1136 | Cấp 2/3 có thể nói khác với câu cấp 1 của AI | **Đã sửa**: 2 panel nhận `aiFeedback` (hint, highlight_landmarks, details, steps); đường mock giữ luật cũ |
| F5 | Chưa tô ngón sai (`highlight_landmarks`) và chưa hiện `descriptors` | `src/lib/vision.ts` | Người học không thấy sai ở đâu trên tay mình | **Đã sửa**: tô điểm + đoạn nối cùng ngón màu cảnh báo trên camera và khung "BẠN" của ComparePanel; vẽ khung xương mẫu Cấp 2 (`visual`) màu riêng kèm nhãn "Mẫu tham khảo". `descriptors` chưa hiển thị (tùy chọn) |
| F6 | Cấp 2 trên camera **giống hệt** cấp 1 (cùng `message`) | ~dòng 899 | Người học không thấy feedback "tăng cấp" | **Đã sửa**: cấp 2 có chip "Cấp 2" + hint + khung xương mẫu + tô ngón |
| F7 | Khóa lịch sử không có `feedbackMode` | ~dòng 88 | Đổi Fixed ↔ Adaptive giữa chừng thì dùng chung lịch sử, cấp bị mang sang | **Đã sửa**: khóa thêm mode |
| F8 | Điểm lượt sai = `30 + confidence × 40` (confidence của **chữ sai**) | ~dòng 421 | Làm sai mà classifier càng chắc thì điểm càng cao | **Đã sửa**: lượt sai điểm cố định 30 |
| F9 | J/Z bị ghi là "từ"; gợi ý "dễ nhầm 4/1/9"; chữ Q dùng video P | nhiều chỗ | Nhầm lẫn nhỏ | **Đã sửa phần digits**: bỏ chữ số khỏi `confusable_with` (B→D, D→B). Còn lại **không tái hiện được**: FE mock và BE seed đều không có item J/Z hay media chữ (BE chỉ seed A–E + 6 từ, không có `MEDIA_BY_LABEL` ở bất kỳ nhánh nào của `hci_backend`) — khi nhóm thêm bài J/Z nhớ đặt là chữ cái, không phải "từ" |

Kèm theo: `computeAdaptiveLevel` của mock (đường không hỗ trợ) về đúng quy tắc đã chốt — sai 3 lần liên tiếp → cấp 2, 6 lần → cấp 3; type `FeedbackItem`/`FeedbackResponse` cập nhật đủ theo schema AI.

### AI (`chi/feedback-primary`)

| # | Lỗi / thiếu | Hậu quả | Hướng làm |
| --- | --- | --- | --- |
| A1 | **Cấp 2/3 chưa có nội dung** (`visual`, `steps` = null) | FE phải tự chế nội dung (gây F4) | **Đã làm**: Cấp 2 và Cấp 3 trả khung xương mẫu trung vị 11 người (`data/reference_skeletons.npz`, env `AI_SKELETON_DATA`; J/Z không có); Cấp 3 trả `steps` từ `SIGN_HANDSHAPE_TIPS` + hint tách theo câu. FE còn phải bỏ chẩn đoán riêng (F4) |
| A2 | Quy ước tay phải/trái mới thử 1 lần (tay phải); **chưa thử tay trái** | Người thuận tay trái có thể bị báo sai hướng | Thử B, L, Y bằng tay trái; nếu sai: `AI_TEMPLATE_HANDEDNESS` |
| A3 | Câu nhắc chưa ổn định với vài cặp: R→U, T→S, S→T, E→S (cặp chỉ có 1 đặc trưng phân biệt) | Câu thay đổi giữa các lượt | **Đã làm**: câu cố định trong `PAIR_HINTS` (`feedback/feedback_generation.py`), `hint_source = pair_library`, vẫn tô ngón liên quan |
| A4 | Ngưỡng J/Z (`ai/motion.py`) chưa kiểm tra trên người thật | J/Z có thể bị chấm sai | Thử J, Z nhiều lần; xem `recognition.motion_details` |
| A5 | Ngưỡng tăng cấp: module sai **3** lần liên tiếp, báo cáo ghi 2 | Lệch với báo cáo | **Đã chốt (29/11): giữ 3 lần sai liên tiếp** (`feedback/feedback_adaptation.py` `WRONG_THRESHOLD`), sửa lại báo cáo; FE mock 1→2→3 cần chỉnh |
| A6 | Chưa có số liệu trên người thật | Báo cáo thiếu bằng chứng HCI | **Đã làm chế độ log**: đặt `AI_FEEDBACK_LOG=<file>` ghi mỗi lượt một dòng JSONL (landmark trung vị + kết quả); chưa chạy thử theo bảng mục 6 |

## 6. Bảng thử feedback (làm sai có chủ ý, ghi lại)

| Luyện | Làm | Câu đúng phải nói |
| --- | --- | --- |
| B | tay phải, lòng bàn tay hướng camera, làm đúng | không bị báo "hướng vào người" (kiểm tra A2) |
| B | tay A | duỗi thẳng 4 ngón |
| S | tay A | giống chữ A… đưa đầu ngón cái lại gần ngón út |
| U | tay V | khép ngón trỏ với ngón giữa |
| V | tay W | gập ngón áp út |
| H | tay U | xoay bàn tay để các ngón chỉ sang ngang |
| J | giữ yên hình I | tay gần như đứng yên, hãy vẽ |
| A, B, L, Y | làm đúng | không bị báo sai |

Đo: tỷ lệ chỉ đúng thành phần, nói đúng ngón, báo sai oan. Lặp lại bằng tay trái.

## 7. Thứ tự đề xuất

1. ~~F1, F2, F3~~ **đã sửa** (nhánh FE `chi/fe-feedback-fixes`, xem bảng mục 5).
2. Thử bảng mục 6 (kiểm tra A2, A4) trước buổi user test — **việc còn lại, cần người + webcam**.
3. ~~F5 + F6~~ **đã sửa** (tô ngón sai, khung xương mẫu Cấp 2, chip cấp).
4. ~~A1 + F4~~ **đã sửa**: AI trả `visual`/`steps`, ComparePanel/Level3Guide lấy từ AI.
5. ~~A6 (chế độ log)~~ đã làm; còn thu số liệu người thật: bật `AI_FEEDBACK_LOG` khi thử bảng mục 6.
6. Merge `chi/feedback-primary` vào `main` bằng PR; FE: PR `chi/fe-feedback-fixes` vào `thuong`, sau đó merge `thuong` vào nhánh production của nhóm.

Chưa làm được và lý do (ghi vào báo cáo phần giới hạn): vị trí so với đầu/ngực (màn chữ cái không có
landmark thân người); ngưỡng "10 cm" (landmark không có đơn vị thật).

## 8. Nếu dùng Claude Code để làm tiếp

Mở thư mục repo, bảo Claude đọc `BAN_GIAO.md` và `HANDOFF_FEEDBACK.md` trước. Quy ước nhóm đã dùng:
không sửa thẳng code FE/BE của người khác trên `main`; làm trên nhánh riêng rồi PR (FE vào `thuong`,
BE vào `master`).
