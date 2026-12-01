# Bàn giao API Feedback (FE ↔ AI ↔ BE)

`POST /api/v1/ai/feedback` chấm **một lượt thử chữ cái** và trả luôn: kết quả nhận diện,
thành phần sai (H hình dạng, O hướng, L vị trí, M chuyển động cho J/Z), câu phản hồi
theo cấp, và danh sách lỗi **đúng schema BE** để lưu.

Endpoint này thay cho cặp `predict/attempt` + phân tích lỗi giả (`pickMockErrors`) ở FE.

## Luồng nối (theo phương án B hiện tại của FE/BE)

```
FE ──(frames + mode + history)──► AI  POST /api/v1/ai/feedback
FE ◄──(recognition, feedbacks, errors, feedback_level, history)──┘
FE lưu history theo (user, lesson_item, phiên), hiển thị feedbacks
FE ──► BE  POST /api/v1/attempts  { ..., errors, client_feedback_level }
```

- AI Server **không lưu trạng thái**. Bên gọi giữ `history` của lượt trước rồi gửi lại.
- BE **không cần sửa**: `errors[]` và `feedback_level` đã khớp `AttemptCreate` của BE.

## Request

Giống hệt body `/api/v1/ai/predict/attempt` (FE đang gửi), thêm:

| Trường | Ý nghĩa |
| --- | --- |
| `mode` | `"adaptive"` (cấp tăng/giảm theo lịch sử) hoặc `"fixed"` (luôn Cấp 1, điều kiện baseline) |
| `history` | `history` của lượt trước, **cùng người học + cùng ký hiệu + cùng phiên**. Lượt đầu/phiên mới gửi `{}` |
| `max_feedbacks` | Tùy chọn, 1–4: số thành phần sai tối đa trả về (sai nặng nhất trước) |

Ví dụ: [integration/feedback_example_request.json](integration/feedback_example_request.json).

## Response

| Trường | Dùng để |
| --- | --- |
| `status` | `correct` / `has_errors` / `not_evaluated` |
| `reason` | Khi `not_evaluated`: `uncertain`, `no_hand`, `invalid_landmarks`, `unsupported_target` |
| `is_correct` | Gửi BE `is_correct` (`null` khi `not_evaluated`) |
| `recognition` | `status`, `predicted_label`, `model_confidence`, `stability`… như `/predict/attempt`. Gửi BE `status`, `predicted_sign`, `model_confidence` |
| `feedbacks[]` | Hiển thị: `message` (dòng chính), `hint` (cách sửa), `level`, `error_type`, `details`, `highlight_landmarks` (điểm cần tô trên tay người học, xem dưới). **Cấp 2 và 3** có thêm `visual` = khung xương mẫu (xem "Khung xương mẫu (Cấp 2/3)"); **Cấp 3** có thêm `steps` = các bước theo thứ tự (xem "Các bước (Cấp 3)") |
| `feedback_level` | Cấp của feedback đầu tiên → BE `client_feedback_level` |
| `errors[]` | `{type, severity, details}` → gửi nguyên vào BE `errors` |
| `history` | **Lưu lại**, gửi ở lượt sau |
| `diagnosis_source` | `feature_templates` (so đặc trưng với mẫu chuẩn) hoặc `classifier_only` (J/Z, thiếu mẫu chuẩn: chỉ biết classifier nhận ra chữ khác) |
| `suppressed_components` | Thành phần mẫu chuẩn cũng thấy lệch nhưng **không** tính là sai (xem quy tắc 3). Chỉ để log, FE không cần hiển thị |
| `detection` | JSON gốc của error detection, để log/phân tích. `components.orientation.angle_3d`: góc lệch hướng 3D (xem dưới) |
| `similar_sign` | Classifier nhận ra chữ khác đủ chắc (≥ 0.6): `{label, confidence, message}`. `message` ("Hình như bạn đang làm chữ S, chưa phải chữ A.") đã được đặt trước `hint` của feedback đầu tiên |
| `descriptors` | Mô tả dễ đọc 4 thành phần, **không dùng để chấm** (xem "Mô tả 4 thành phần") |
| `feedback_version` | Ghi kèm khi lưu để phân tích thí nghiệm |

Ví dụ: [integration/feedback_example_response.json](integration/feedback_example_response.json)
(lượt đầu nên Cấp 1: `visual`/`steps` = `null`; ở `adaptive`, lượt sai thứ 3 mới có `visual`,
lượt sai thứ 6 có `steps` — xem hai mục dưới).

### Quy tắc chấm

1. Classifier (giống `/predict/attempt`) quyết định đúng/sai. Không chấm được → `not_evaluated`,
   `history` trả lại nguyên vẹn, **không** tính là lượt sai.
2. Đúng chữ mục tiêu → mọi thành phần `correct` (bỏ qua sai lệch đặc trưng vì phần phát hiện
   lỗi còn báo nhầm). **Ngoại lệ (từ `feedback-l1-v6`): lật bàn tay.** Classifier gần như không
   phân biệt lòng/mu bàn tay (chữ B làm bằng mu tay hướng camera vẫn ra B ~99%), nên nếu góc 3D
   giữa pháp tuyến lòng bàn tay và mẫu ≥ `PALM_FLIP_DEG` = 90° thì hướng tính `wrong`,
   `is_correct` = `false` và có feedback hướng ("Hãy xoay cổ tay để …"). Lệch dưới 90° (dù quá
   ngưỡng chấm 20°) vẫn giữ quy tắc tin classifier. `is_correct` = classifier đúng chữ **và**
   không thành phần nào `wrong`.
3. Sai chữ → so đặc trưng (trung vị trên các frame có tay) với mẫu chuẩn, nhưng **chỉ tính sai một
   thành phần**: thành phần có đặc trưng lệch nặng nhất (|z| lớn nhất). Thành phần lệch khác vào
   `suppressed_components`: không cập nhật lịch sử, không tăng cấp, không sinh feedback. Thành phần
   không lệch tính là `correct`. Nếu không chỉ ra được thành phần nào → mặc định `handshape`
   (J/Z: `movement` nếu hình tay đã qua).
   Từ `feedback-l1-v5`: hướng chấm bằng góc 3D khi có mẫu hướng 3D; J/Z có hình tay đúng mà
   quỹ đạo không khớp tính là sai `movement` thay vì `not_evaluated` (xem mục dưới).

   Lý do (từ `feedback-l1-v3`): mẫu chuẩn hiện tạo gần như từ một người nên báo nhầm nhiều. Khi
   chạy thử app (làm chữ B bằng tay chữ A), bản cũ đánh dấu sai cả hình dạng, vị trí và hướng,
   làm cấp feedback của vị trí và hướng tăng theo dù người học chỉ sai hình dạng. Không dùng điểm
   thành phần để chọn, vì điểm là trung bình trên số đặc trưng của nhóm (hình dạng 40, hướng 4, vị
   trí 2): một đặc trưng lệch nhẹ ở nhóm nhỏ làm điểm tụt mạnh hơn một ngón gập sai hẳn.

   Cách chọn thành phần chính: hướng lệch rõ (`strength` ≥ 4) thì báo **hướng trước**, vì hướng
   sai làm các ngón trông khác đi trên ảnh 2D nên đặc trưng hình dạng cũng lệch theo. Không thì
   chọn thành phần có `strength` lớn nhất (`strength` = trung bình |z| của 2 đặc trưng lệch nhất,
   trường mới trong `detection.components`).

### Hướng 3D, chữ giống, chuyển động J/Z, mô tả 4 thành phần (từ `feedback-l1-v5`)

**Hướng chấm bằng góc 3D.** 4 đặc trưng hướng cũ chỉ dùng x, y nên không phân biệt được lòng
bàn tay hướng ra trước hay úp xuống. `errors/orientation3d.py` dùng cả z của MediaPipe:

- pháp tuyến lòng bàn tay = tích có hướng (gốc ngón út − gốc ngón trỏ) × (gốc ngón giữa − cổ tay),
  hướng ra khỏi lòng bàn tay; hướng ngón = cổ tay → gốc ngón giữa; kèm góc roll/pitch/yaw;
- mẫu từng chữ = hướng trung bình của 10 người ASL-HG (`data/orientation3d_templates.npz`);
- **đạt** khi cả hai góc lệch ≤ ngưỡng của chữ = max(20°, phân vị 95 của người làm đúng). 20° theo
  paper; C, O, M, P, Q, X dao động nhiều hơn nên ngưỡng 23–46°;
- lệch ≥ 2 lần ngưỡng → báo **hướng trước**; lệch 1–2 lần ngưỡng → so độ lệch với các thành phần khác;
  trong ngưỡng → hướng **đúng** dù đặc trưng 2D lệch.

Leave-one-signer-out trên 10 người ASL-HG (`orient3d-evaluate`):

| | Luật 2D (z-score) | Luật 3D (góc) |
| --- | --- | --- |
| Chỉ đúng lỗi hướng (H/U, K/P, G/Q) | 71% | **99,9%** |
| Chỉ đúng lỗi hình dạng | 97,6% | 97,7% |
| Làm đúng mà hướng bị báo lệch | 12% | 8% |

Gợi ý hướng nói rõ đích và hiện trạng: "Hãy xoay cổ tay để lòng bàn tay úp xuống (bạn đang để
lòng bàn tay hướng ra trước)." Không nói trái/phải (chưa kiểm tra chiều camera trên người thật).

**Tay trái.** Khung có `handedness` khác tay của mẫu được lật trục x trước khi tính mọi đặc trưng
(trước đây người thuận tay trái bị so ngược chiều hướng/vị trí). Mẫu ASL-HG là tay phải (ảnh chữ B:
gốc ngón trỏ bên phải gốc ngón út, 100%). FE (MediaPipe Tasks trên video chưa lật) gắn nhãn `Right`
cho tay phải thật: đã thử trên app ngày 29/11/2026. Lần đầu dùng nhãn `Left` (theo MediaPipe bản
cũ dùng để trích ASL-HG) thì tay phải làm B, lòng bàn tay hướng camera, bị báo "hướng vào người";
đổi sang `Right` (cần thử lại để xác nhận). Đặt `AI_TEMPLATE_HANDEDNESS=Left` nếu cần đảo lại. Chưa thử với người
thuận tay trái.

**"Hình như bạn đang làm chữ X".** Khi classifier nhận ra chữ khác (độ tin cậy ≥ 0.6; J/Z: luật quỹ
đạo đã khớp), câu này được đặt trước gợi ý sửa, ví dụ "Hình như bạn đang làm chữ A, chưa phải chữ S. Hãy
đưa đầu ngón cái lại gần ngón giữa, ngón áp út và ngón út."

**Lỗi chuyển động J/Z.** Hình tay đã đúng (classifier thấy I/J hoặc D/Z) mà quỹ đạo không khớp:
trước đây lượt bị bỏ qua (`not_evaluated`); giờ tính **sai chuyển động** (`recognition.status`
vẫn là `uncertain`) với gợi ý theo số đo: đứng yên → "hãy giữ hình tay và vẽ"; J ngắn / chưa kéo
xuống / chưa móc → câu tương ứng; Z chưa đủ 3 nét → "vẽ đủ 3 nét: ngang, chéo xuống, ngang".
`highlight_landmarks`: ngón út (J) hoặc ngón trỏ (Z).

**Mô tả 4 thành phần (`descriptors`).** `learner` (tay người học) và `reference` (mẫu của chữ):

| Thành phần | Output | Cách tính |
| --- | --- | --- |
| Hình dạng | `vector` `[cái, trỏ, giữa, áp út, út]` (1 = duỗi), `label` ("chỉ ngón trỏ"), góc từng ngón | Góc khớp so với ngưỡng từng ngón; **hysteresis ±10°** + đa số phiếu trên các frame để ngón sát ngưỡng không nhấp nháy (`flips_raw` vs `flips_filtered`) |
| Hướng | `palm_normal`, `finger_direction`, `angles_deg` (roll/pitch/yaw), `palm`, `fingers` | Như trên |
| Vị trí | `wrist`, `palm_center` (0..1 trong khung hình), `label` ("trên, chính giữa") | Trung vị qua các frame |
| Chuyển động (J/Z) | `displacement`, `path_length`, `mean_speed`, `peak_speed`, `mean_acceleration`, `motion_energy`, `total_turn_deg`, `curvature_deg_per_unit`, `label` ("vuốt sang phải", "đứng yên") | Đơn vị = chiều dài lòng bàn tay, giây. Bỏ điểm nhảy (1 frame lệch > 4 lần trung vị), lọc trung vị 3 + trung bình trượt 3; quãng đường < 0.15 = đứng yên |

`reference.finger_mismatch`: các ngón khác mẫu. Ngưỡng duỗi/gập chọn trên ảnh ASL-HG theo trạng
thái chuẩn của chữ cái ASL; độ chính xác cân bằng: cái 96,5%, trỏ 99,9%, giữa 98,1%, áp út 99,9%,
út 99,3% (chọn và đo trên cùng dữ liệu nên có thể lạc quan).

Chưa làm: vị trí so với đầu/ngực (cần FE gửi landmark thân người), ngưỡng "10 cm" (landmark không có
đơn vị thật), DTW cho ký hiệu động (cần chuỗi mẫu của từng từ).

### Lấy ý tưởng từ nhánh `Tuyen` (29/11, vẫn `feedback-l1-v5`)

| Ý tưởng | Kết quả | Dùng? |
| --- | --- | --- |
| Đặc trưng phân biệt từng cặp chữ (`errors/pair_features.py`, chỉ phần hình dạng, cặp có ≥ 2 đặc trưng) | Khi classifier thấy người học làm chữ kia của cặp, hint chỉ gom các đặc trưng này (`components.handshape.focus_features`). Câu ổn định hơn trên ASL-HG (40 tay/cặp): S→A 6/40 → 40/40 "đưa ngón cái ra xa ngón út"; U→V 24 → 40/40; V→U 29 → 40/40; E→A 20 → 30/40; C→O 12 → 37/40. Cặp 1 đặc trưng (E/S, S/T) kém hơn nên không dùng | Có |
| Điểm từng ngón (`components.handshape.fingers`: `score`, `max_abs_z`) | Thêm vào detection, chỉ để hiển thị/log | Có |
| Ngưỡng theo MAD thay độ lệch chuẩn (`multisigner_templates --spread mad`) | LOSO 10 người: làm đúng bị báo lệch 61% → **87,5%**; chỉ đúng lỗi hình dạng 97,6% → 92,2%; hướng 71% như cũ. MAD hẹp hơn với đặc trưng đuôi dài nên báo lệch nhiều hơn | **Không** (giữ `std`) |

### Gợi ý theo ngón và điểm cần tô (từ `feedback-l1-v4`)

Tay sai thường lệch nhiều đặc trưng cùng lúc (tay chữ A khi mẫu là B: 32 đặc trưng ở cả 4 ngón).
Trước đây `hint` chỉ dựa vào đặc trưng lệch nhất ("Hãy duỗi ngón trỏ thẳng hơn") nên người học
sửa một ngón rồi vẫn sai. Giờ AI lấy **mọi** đặc trưng hình dạng lệch (|z| > 2), quy mỗi đặc
trưng về một việc trên một ngón (duỗi/gập; đưa ngón cái lại gần/ra xa ngón X; khép/tách hai
ngón), cộng |z| theo việc rồi nói gọn tối đa 2 việc:

- Mỗi ngón một việc (duỗi hay gập: lấy bên có tổng |z| lớn hơn).
- Không nhắc khép/tách hai ngón khi việc duỗi/gập chính ngón đó lệch mạnh hơn (là hệ quả).
- Có "đưa đầu ngón cái lại gần ngón X" thì bỏ câu gập/duỗi ngón cái và "ra xa ngón Y".
- Việc thứ hai chỉ nói khi đủ mạnh (≥ 50% việc chính); với khép/tách chỉ nói cặp lệch nhất.

Thử trên tay thật của ASL-HG (40 tay mỗi cặp, mẫu chuẩn 12 người; câu gặp nhiều nhất):

| Người học làm | Mẫu | Gợi ý |
| --- | --- | --- |
| A | B | 40/40 "Hãy duỗi thẳng ngón trỏ, ngón giữa, ngón áp út và ngón út." |
| B | A | 40/40 "Hãy gập ngón trỏ, ngón giữa, ngón áp út và ngón út lại." |
| A | S | 34/40 "Hãy đưa đầu ngón cái lại gần ngón giữa, ngón áp út và ngón út." |
| V | U | 31/40 "Hãy khép ngón trỏ với ngón giữa sát nhau hơn." |
| U | V | 24/40 "Hãy tách ngón trỏ với ngón giữa ra xa nhau hơn." |
| W | V | 40/40 "Hãy gập ngón áp út lại." |
| L | D | 32/40 "Hãy đưa đầu ngón cái lại gần ngón trỏ, ngón giữa, ngón áp út và ngón út." |
| K | V | 33/40 "Hãy đưa đầu ngón cái lại gần ngón áp út và ngón út." |

Cặp còn yếu (câu không ổn định giữa các tay): S→A, R→U, T→S. Với 1 đặc trưng lệch, câu giữ như
bản cũ. Hướng và vị trí vẫn dùng đặc trưng lệch nhất. `details` vẫn là đặc trưng lệch nhất.

**Câu cố định cho cặp 1 đặc trưng (`PAIR_HINTS`).** R→U, T→S, S→T, E→S chỉ khác nhau 1 đặc trưng
nên gom theo ngón cho câu thay đổi giữa các tay. Khi classifier nhận ra đúng chữ kia của cặp
(≥ 0.6, tức `similar_sign` có giá trị), hint là câu viết sẵn trong `PAIR_HINTS`
(`feedback/feedback_generation.py`) nói thẳng chỗ hai chữ khác nhau, ví dụ người học làm chữ T mà
mục tiêu là S: "Hãy vắt ngón cái ra trước, đè lên mặt các ngón đã nắm lại, thay vì kẹp ngón cái
giữa ngón trỏ và ngón giữa." `hint_source` của câu này là `pair_library`; `highlight_landmarks`
vẫn có (ngón liên quan trong bảng). Cặp khác bảng giữ hành vi cũ.

`highlight_landmarks`: chỉ số landmark MediaPipe Hands (0 = cổ tay, ngón cái 1–4, trỏ 5–8, giữa
9–12, áp út 13–16, út 17–20) để FE **tô trên khung xương tay người học** ngay trong camera:

- hình dạng: các ngón được nhắc trong `hint` (ví dụ A→B: 5–20; A→S: ngón cái + giữa, áp út, út);
- hướng: lòng bàn tay `[0, 1, 5, 9, 13, 17]`; vị trí: cổ tay `[0]`;
- rỗng khi `hint_source` không phải `deviation` hoặc `pair_library` (gợi ý chung, không biết ngón nào).

Cách vẽ ở FE: lấy landmarks của frame đang hiển thị (cùng tay đã gửi AI), vẽ các điểm trong
`highlight_landmarks` và các đoạn nối giữa hai điểm liền nhau cùng ngón (ví dụ 5–6, 6–7, 7–8)
bằng màu cảnh báo, các điểm khác giữ màu thường. Chỉ số là của landmark gốc, nên dùng được cả khi
khung hình hiển thị lật gương (chỉ cần lật tọa độ x lúc vẽ như FE đang làm).

### Khung xương mẫu (Cấp 2/3)

Feedback Cấp 2 và Cấp 3 có `visual` (Cấp 3 gửi lại cùng khung xương để FE làm điểm cuối
animation tay mẫu, không phải nhớ từ lượt Cấp 2 trước):

```json
{"type": "reference_skeleton", "unit": "palm_length", "landmarks": [[x, y, z] × 21]}
```

- Nguồn: trung vị landmark của **11 người** (ASL-HG 10 + danrasband; grassknoted không còn ảnh
  landmark nên thiếu) trong `data/reference_skeletons.npz`, tạo bằng
  `python -m scripts.multisigner_templates skeleton-build --inputs data/features/aslhg.features.npz data/features/danras.features.npz --out data/reference_skeletons.npz`.
  Đặt `AI_SKELETON_DATA` để dùng file khác; thiếu file → `visual` giữ `null` (FE hiển thị text
  như Cấp 1, API không lỗi).
- Cấp 2 trở lên ở chế độ `adaptive` mới có; chế độ `fixed` luôn Cấp 1 nên không bao giờ có `visual`.
- **J/Z (V2) không có khung xương** (dữ liệu chỉ có chữ tĩnh) → `visual` = `null` ở cả Cấp 2/3, vẫn có `steps` ở Cấp 3.

Cách vẽ ở FE (khung xương mẫu là tay phải, cùng topology MediaPipe 0–20):

```
scale = ‖learner[9] − learner[0]‖      # chiều dài lòng bàn tay của người học (2D, x+y)
draw[k] = learner[0] + skeleton[k] × scale
```

Rồi áp dụng lật gương lúc vẽ như FE vẫn làm với landmark. Vẽ bằng màu khác màu tay người học và
ghi chú "mẫu tham khảo"; lệch tối đa ~4% kích thước do lấy trung vị giữa các người, chấp nhận được
khi overlay.

### Các bước (Cấp 3)

Feedback Cấp 3 có `steps`: danh sách câu tiếng Việt theo thứ tự (list of string), FE hiển thị như
checklist. Sinh theo quy tắc (`attach_level2_3`/`level3_steps` trong `feedback/feedback_generation.py`):

- Hình dạng: câu mẫu chữ (`SIGN_HANDSHAPE_TIPS`) trước, rồi từng việc trong `hint` tách theo câu
  ("Duỗi thẳng bốn ngón và khép sát nhau, ngón cái gập ngang lòng bàn tay." → "Hãy duỗi ngón trỏ,
  ngón giữa, ngón áp út và ngón út.");
- Hướng/vị trí: gợi ý cụ thể trong `hint` tách theo câu;
- Chuyển động J/Z: cách tạo hình tay trước, rồi gợi ý quỹ đạo ("hãy giữ hình tay và vẽ", "vẽ đủ
  3 nét");
- Không bao giờ rỗng: thiếu dữ liệu thì dùng câu chung của thành phần.

Chế độ `fixed` không bao giờ thấy Cấp 2/3.

### Mẫu chuẩn (từ `feedback-l1-v3`)

`data/error_templates.npz` tạo từ **12 người**: ASL-HG (10 người, Mendeley, CC BY 4.0), grassknoted
(1 người) và danrasband (1 người), bằng `scripts/multisigner_templates.py`. Mỗi người trọng số như
nhau; lọc mẫu sai bằng classifier ONNX và đồng thuận giữa các người. Bản cũ (chỉ grassknoted):
`data/error_templates_grassknoted.npz`.

Đánh giá leave-one-signer-out trên 10 người ASL-HG (tạo mẫu từ 11 người, thử trên người còn lại):

| | Mẫu cũ (1 người) | Mẫu mới (12 người) |
| --- | --- | --- |
| Làm đúng mà vẫn bị báo lệch | 99% | 61% |
| Chỉ đúng lỗi hình dạng (cặp A/S, M/N, U/V…) | 97% | 98% |
| Chỉ đúng lỗi hướng (cặp H/U, K/P, G/Q) | 80% | 71% |

Hai dòng dưới dùng cùng quy tắc chọn thành phần ở trên. Giới hạn: người tham gia ASL-HG không
được ghi là người thành thạo ASL; đặc trưng tính trên ảnh 2D.

## Ví dụ gọi từ FE

```ts
const res = await fetch(`${AI_URL}/api/v1/ai/feedback`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...attemptBody, mode: feedbackMode, history: historyFor(itemId) }),
})
const fb = await res.json()
saveHistory(itemId, fb.history)
await api.createAttempt({
  user_id, lesson_id, lesson_item_id: itemId,
  status: fb.recognition.status,
  predicted_sign: fb.recognition.predicted_label,
  model_confidence: fb.recognition.model_confidence,
  is_correct: fb.is_correct,
  feedback_mode: feedbackMode,
  errors: fb.errors,
  client_feedback_level: fb.feedback_level,
  duration_ms,
})
```

## Lịch sử lỗi và đánh giá tiến bộ

Mỗi response `/feedback` có `history_summary`: bảng 4 dòng H, L, O, M, dùng để hiển thị
màn lịch sử lỗi. Ví dụ:

| Thành phần | Cấp hiện tại | Sai liên tiếp | Đúng liên tiếp | Đánh giá tiến bộ |
| --- | --- | --- | --- | --- |
| H – Hình dạng bàn tay | 3 | 2 | 0 | Chưa cải thiện |
| L – Vị trí bàn tay | 1 | 1 | 0 | Lỗi mới |
| O – Hướng bàn tay | 2 | 0 | 2 | Đang tiến bộ |
| M – Chuyển động | – | 0 | 0 | Chưa có dữ liệu |

Mỗi dòng gồm: `name`, `level`, `wrong_streak`, `correct_streak`, `total_wrong`, `total_correct`,
`attempts`, `recent` (tối đa 10 kết quả gần nhất, cũ → mới), `feedbacks_shown`, `corrections`,
`needs_review`, `progress`, `progress_label`.

Quy tắc đánh giá tiến bộ (`progress`):

| Mã | Nhãn | Khi nào |
| --- | --- | --- |
| `no_data` | Chưa có dữ liệu | Thành phần chưa được đánh giá lượt nào (M ở chữ tĩnh) |
| `new_error` | Lỗi mới | Lượt gần nhất sai, và đây là lần sai đầu tiên |
| `not_improving` | Chưa cải thiện | Lượt gần nhất sai, đã sai từ 2 lần trở lên |
| `improving` | Đang tiến bộ | Lượt gần nhất đúng, trước đó từng sai |
| `stable` | Ổn định | Đúng từ đầu, chưa sai lần nào |

Tiêu chí đánh giá **sau khi cung cấp feedback** (lưu trong `history`, dùng cho thí nghiệm):
- `feedbacks_shown`: số lần đã hiển thị feedback cho thành phần đó.
- `corrections`: số lần sửa được lỗi (lượt sai có feedback, lượt kế tiếp đúng).
- `fixed_after_level`: `corrections` tách theo cấp feedback ngay trước khi sửa được,
  ví dụ `{"1": 2, "2": 1}`. Dùng để so sánh hiệu quả từng cấp giữa `fixed` và `adaptive`.

Màn lịch sử không cần chấm lượt mới: gọi `POST /api/v1/ai/feedback/history-summary` với
`{"history": <history đã lưu>}` để lấy lại bảng.

**Lưu trữ:** `history` mới có thêm các trường trên. History cũ (không có các trường này)
vẫn được nhận. Bên giữ history (FE `sessionStorage` hoặc cột JSON ở BE) lưu nguyên object.

## Việc cần sửa khi nối (gửi BE/FE)

AI đã sẵn sàng. Không sửa gì thì FE/BE vẫn chạy như cũ (`/predict/attempt` không đổi), nhưng
người học **vẫn thấy lỗi giả**. Để dùng feedback thật cần sửa như sau (đối chiếu code ngày 23/11/2026).

### FE — repo `chauanh-ui/hmi-asl-app`

1. `src/api/ai.ts`: thêm hàm `getFeedback(...)` gọi `POST ${AI_URL}/api/v1/ai/feedback`, body =
   body hiện tại của `predictAttempt` + `mode` + `history`. Thêm kiểu cho response (xem bảng trên
   hoặc `integration/openapi.json` → `FeedbackResponse`).
2. `src/pages/S3Practice.tsx`, hàm chấm điểm:
   - Thay `predictAttempt(...)` bằng `getFeedback(...)`; lấy `predicted`, `confidence`, `stability`,
     `aiStatus` từ `fb.recognition`.
   - Bỏ lỗi giả: thay `compareErrors = pickMockErrors(...)` bằng `fb.errors` (giữ `computeDeviations`
     nếu vẫn cần cho ComparePanel).
   - `isCorrect` = `fb.is_correct`.
   - Gọi `api.createAttempt` với `errors: fb.errors` và `client_feedback_level: fb.feedback_level`
     (hiện đang gửi `null`).
   - Hiển thị `fb.feedbacks[0].message` + `fb.feedbacks[0].hint` cho Cấp 1.
3. Lưu `history`: giữ `fb.history` theo key `(user_id, lesson_item_id)` trong state hoặc
   `sessionStorage`, gửi lại ở lượt sau của cùng ký hiệu; xóa khi bắt đầu phiên mới.
4. `src/api/real.ts` → `createAttempt`: đang tự tính cấp bằng `computeAdaptiveLevel` và tự tạo
   câu bằng `buildFeedback` (`src/lib/feedback.ts`). Khi dùng AI thì lấy cấp/câu từ response AI
   thay cho hai hàm này, để FE và dữ liệu thí nghiệm dùng chung một quy tắc.
5. Lỗi HTTP: `detail` của AI có thể là object `{code, message}` → hiển thị `detail.message`
   (hiện FE `String(detail)` sẽ ra `[object Object]`).
6. Chữ không hỗ trợ (từ V2): AI trả `status = not_evaluated`, `reason = unsupported_target`;
   FE giữ nhánh mô phỏng hiện có cho trường hợp này.

### BE — repo `HoaiiThuongg/hci_backend`

- **Không bắt buộc sửa.** `fb.errors` khớp `AttemptErrorItem` (`type`, `severity`, `details`),
  `fb.feedback_level` khớp `client_feedback_level` của `POST /api/v1/attempts`.
- Tùy chọn (để phân tích thí nghiệm đầy đủ hơn):
  - Thêm vào `AttemptCreate` các trường `feedback_message`, `feedback_version` và lưu một dòng
    bảng `feedbacks` (đã có cột `mode`, `level`, `target_error_type`, `message`, `suggested_action`)
    — hiện `create_attempt` chưa ghi bảng này.
  - Nếu muốn BE giữ lịch sử thay FE: thêm cột JSON `feedback_history` theo
    (user, lesson_item, phiên), trả về cho FE để gửi kèm request AI.
- `README.md` của FE đang bảo clone BE từ fork `chauanh-ui/hci_backend` nhánh
  `fix/week3-integration`; nhánh này đã merge vào `HoaiiThuongg/hci_backend` (commit `e2b46af`).

### Cần nhóm chốt trước khi nối

- Quy tắc tăng cấp: module Tuyền = sai 3 lần liên tiếp, báo cáo = 2 lần, FE mock = 1→2→3.
- Ai giữ `history`: FE (không sửa BE) hay BE (thêm cột JSON).

## Chạy

`./start-ai.ps1` hoặc `python -m uvicorn api.main:app --port 8001`. Mẫu chuẩn mặc định là
`data/error_templates.npz` trong repo; đặt `AI_ERROR_TEMPLATE_DATA` để dùng file khác. Thiếu
mẫu chuẩn thì endpoint vẫn chạy với `diagnosis_source = classifier_only`. Khung xương mẫu Cấp 2
mặc định là `data/reference_skeletons.npz`; đặt `AI_SKELETON_DATA` để dùng file khác, thiếu file
thì `visual` = `null`.

Kiểm tra: `python -m unittest api.testing.test_feedback_api`.

### Log lượt chấm (tùy chọn, cho số liệu người thật)

Đặt `AI_FEEDBACK_LOG=<đường dẫn file>` thì mỗi lượt `/feedback` ghi một dòng JSONL
(`feedback/feedback_log.py`); không đặt thì không ghi gì, lỗi ghi không bao giờ làm API lỗi.
Một dòng gồm: `ts`, `request_id`, `client_attempt_id`, `target`, `mode`, `feedback_version`,
`n_frames`, `n_frames_with_hand`, `handedness`, `median_landmarks` (21×3, đã về cùng chiều tay
với mẫu chuẩn; null khi không frame nào có tay), `recognition` {status, predicted_label,
model_confidence, stability}, `status`, `reason`, `is_correct`, `diagnosis_source`, `results`,
`suppressed_components`, `feedback_level`, `feedbacks` [{component, level, hint_source, hint}],
`errors`, `history`, `detection_trimmed` (score/strength/số lệch từng thành phần + angle_3d).
`detection`/`descriptors` đầy đủ không ghi (tính lại được từ landmark).

## Giới hạn hiện tại

- Cấp tăng sau **3** lần sai liên tiếp cùng thành phần, giảm sau 2 lần đúng (theo
  `feedback/feedback_adaptation.py`). Đã chốt giữ 3 lần (FE mock đang dùng 1→2→3 cần chỉnh lại).
- Khung xương mẫu Cấp 2 chỉ từ **11/12 người** mẫu chuẩn (grassknoted không còn ảnh landmark) và
  chỉ có 24 chữ tĩnh; kích thước lệch tối đa ~4% do trung vị giữa người.
- Gợi ý theo ngón, hướng 3D và mô tả 4 thành phần mới kiểm tra trên ảnh ASL-HG (ảnh chụp sẵn),
  chưa thử với người học thật qua camera. z của MediaPipe chỉ là độ sâu tương đối, trên webcam có thể nhiễu hơn.
- So sánh đặc trưng còn báo nhầm nhiều với tay người khác người làm mẫu chuẩn; vì vậy chỉ dùng
  khi classifier đã xác định là sai.
- Hướng dẫn trái/phải giả định landmark **chưa lật gương** (`mirrored: false`), đúng như FE đang gửi.
- Đặc trưng vị trí (L) tính sau khi chuẩn hóa theo khung bao bàn tay, chưa phản ánh vị trí trong khung hình.
