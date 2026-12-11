# hmi-asl-model-api

AI service của **Signora**: ứng dụng giúp trẻ em và người mới bắt đầu luyện ngôn ngữ ký hiệu Mỹ (ASL),
với phản hồi sửa lỗi thích ứng theo lịch sử luyện tập. Đây là bài tập lớn môn Tương tác người máy (INT2041), UET – VNU.

Service nhận **landmark MediaPipe** do frontend trích ngay trên trình duyệt, không nhận ảnh hay video.
Từ landmark, service trả về kết quả nhận diện, thành phần ký hiệu làm sai và câu phản hồi tiếng Việt theo cấp.

> **Trạng thái:** bản thử nghiệm dùng cho demo và nghiên cứu. Đọc mục [Giới hạn](#giới-hạn) trước khi dùng
> kết quả cho thí nghiệm với người thật.

## Mục lục

- [Tính năng](#tính-năng)
- [Kiến trúc](#kiến-trúc)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [Cấu hình](#cấu-hình)
- [API](#api)
- [Cách hoạt động](#cách-hoạt-động)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Kiểm thử](#kiểm-thử)
- [Dựng lại mẫu chuẩn](#dựng-lại-mẫu-chuẩn)
- [Tài liệu bàn giao](#tài-liệu-bàn-giao)
- [Giới hạn](#giới-hạn)
- [Nguồn model và dữ liệu](#nguồn-model-và-dữ-liệu)

## Tính năng

| Khả năng | Phạm vi | Endpoint chính |
| --- | --- | --- |
| Nhận diện chữ cái tĩnh | 24 chữ (A–Y, trừ J, Z) | `/predict/landmarks`, `/predict/attempt` |
| Nhận diện và hướng dẫn chữ cái động | J, Z: hình tay + quỹ đạo; nhắc làm lại khi camera bắt tay kém | `/predict/attempt` |
| Phản hồi thích ứng cho chữ cái | Chỉ ra hình dạng / hướng / vị trí sai, Cấp 1 → 3 | `/feedback` |
| Nhận diện từ | 250 từ ASL (GestureSign) | `/predict/word` |
| Phản hồi thích ứng cho từ | 14 từ có mẫu chuẩn; chấm 4 thành phần H/L/O/M, Cấp 1 → 3 | `/words/feedback` |
| Nhận biết làm nhầm sang từ khác | Chỉ báo khi classifier và mẫu chuẩn cùng đồng ý | `/words/feedback` → `similar_sign` |
| Gợi ý tập từ khác | Sau 4 lần sai liên tiếp: gợi ý một từ giống hoặc dễ hơn | `/words/feedback` → `practice_suggestion` |

14 từ có mẫu chuẩn: AIRPLANE, BOOK, BYE, FINISH, HAPPY, HELLO, HUNGRY, NO, PLEASE, SAD, TALK, THANKYOU, WATER, YES.

Mọi câu phản hồi cho người học đều viết bằng tiếng Việt, dễ hiểu với trẻ em: **không hiện phần trăm, không
chấm điểm dạng số, không dùng thuật ngữ kỹ thuật**.

## Kiến trúc

```text
Webcam ─► FE (MediaPipe, trình duyệt, :5173) ── landmark ──► AI service (repo này, :8001)
              │                                                 │ nhận diện + lỗi + feedback
              │◄────────────────────────────────────────────────┘
              └── kết quả lượt luyện ──► BE Signora (:8002) ── DB
```

| Thành phần | Repo | Cổng |
| --- | --- | --- |
| Frontend | [`chauanh-ui/hmi-asl-app`](https://github.com/chauanh-ui/hmi-asl-app) | 5173 |
| Backend | [`HoaiiThuongg/hci_backend`](https://github.com/HoaiiThuongg/hci_backend) | 8002 |
| AI service | repo này | 8001 |

AI service **không lưu trạng thái**. Lịch sử lỗi của người học (`history`) do bên gọi giữ và gửi lại ở mỗi lượt.

## Cài đặt và chạy

Yêu cầu: Windows PowerShell và **Python 3.11** (3.10 cũng chạy được). Nên đặt repo ở đường dẫn không dấu.

### Cách 1: dùng script (cần [uv](https://docs.astral.sh/uv/))

```powershell
./setup.ps1      # tạo venv ở %USERPROFILE%\.cache\asl-practice-ai\venv-api, cài thư viện, kiểm tra model
./start-ai.ps1   # chạy ở http://127.0.0.1:8001
```

### Cách 2: thủ công

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt
python scripts/prepare_onnx_alphabet.py
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
```

Kiểm tra nhanh: <http://127.0.0.1:8001/health> · Swagger: <http://127.0.0.1:8001/docs>

### Chạy cả hệ thống ở máy

```powershell
# AI service (8001), ghi log từng lượt để lấy số liệu
$env:AI_FEEDBACK_LOG = 'C:\docu\hci\logs\ai_feedback.jsonl'
$env:AI_CORS_ORIGINS = 'http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000'
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001

# Backend (8002), trong repo hci_backend
$env:AI_SERVICE_URL = 'http://127.0.0.1:8001'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8002

# Frontend (5173), trong repo hmi-asl-app
npm run dev -- --host localhost --port 5173 --strictPort
```

## Cấu hình

Tất cả đều tùy chọn. Xem thêm [.env.example](.env.example).

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `AI_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173` | Origin của FE được gọi trực tiếp |
| `AI_CONFIDENCE_THRESHOLD` | `0.5` | Ngưỡng tin cậy của classifier chữ cái |
| `AI_ERROR_TEMPLATE_DATA` | `data/error_templates.npz` | Mẫu chuẩn phát hiện lỗi chữ cái tĩnh |
| `AI_ORIENTATION3D_DATA` | `data/orientation3d_templates.npz` | Mẫu hướng 3D (pháp tuyến lòng bàn tay, hướng ngón) |
| `AI_SKELETON_DATA` | `data/reference_skeletons.npz` | Khung xương mẫu cho hình minh họa Cấp 2/3 của chữ cái |
| `AI_TEMPLATE_HANDEDNESS` | `Right` | Nhãn tay cùng chiều với mẫu; tay kia được lật trước khi so |
| `AI_WORD_ERROR_TEMPLATE_DATA` | `models/word_templates/` | Thư mục mẫu chuẩn của từ (mỗi từ một file `<WORD>.npz` + `.scoring.json`) |
| `AI_JZ_TEMPLATE_DATA` | `dataset/jz_templates/jz_planar_{j,z}.npz` | Mẫu chuẩn cho hướng dẫn J/Z |
| `AI_FEEDBACK_LOG` | (tắt) | Đường dẫn file JSONL; mỗi lượt `/feedback` và `/words/feedback` ghi một dòng |

## API

Mọi endpoint nghiệp vụ có tiền tố `/api/v1/ai`. Schema đầy đủ xem ở Swagger (`/docs`) hoặc
[integration/openapi.json](integration/openapi.json); request mẫu ở [integration/](integration/).

### Chung

| Method | Endpoint | Mô tả |
| --- | --- | --- |
| GET | `/health` | Trạng thái service và phiên bản model |
| GET | `/api/v1/ai/capabilities` | Ký hiệu, ngưỡng và tính năng đang hỗ trợ cho chữ cái |

### Chữ cái

| Method | Endpoint | Mô tả |
| --- | --- | --- |
| POST | `/api/v1/ai/predict/landmarks` | Nhận diện chữ tĩnh từ **một** khung hình (21 điểm) |
| POST | `/api/v1/ai/predict/attempt` | Nhận diện một lượt 4–180 khung hình, gồm cả J/Z. Với J/Z, trường `feedback` chứa hướng dẫn |
| POST | `/api/v1/ai/errors/detect` | So đặc trưng một khung hình với mẫu chuẩn, trả sai lệch theo thành phần |
| POST | `/api/v1/ai/feedback` | Nhận diện + thành phần sai + phản hồi theo cấp, trả `errors` đúng schema BE |
| POST | `/api/v1/ai/feedback/history-summary` | Tóm tắt lịch sử lỗi và tiến bộ theo thành phần |
| GET | `/api/v1/ai/jz/capture-guide` | Trang HTML hướng dẫn quay clip J/Z |

### Từ

| Method | Endpoint | Mô tả |
| --- | --- | --- |
| GET | `/api/v1/ai/words/capabilities` | 250 từ nhận diện được, các từ có mẫu chuẩn (`calibrated_templates`), giới hạn input |
| POST | `/api/v1/ai/predict/word` | Nhận diện từ từ chuỗi landmark MediaPipe Holistic (tối đa 5 giây) |
| POST | `/api/v1/ai/words/errors` | Kết quả chấm 4 thành phần so với mẫu chuẩn (dữ liệu thô, dùng cho kiểm thử) |
| POST | `/api/v1/ai/words/feedback` | Luồng đầy đủ cho màn luyện từ: nhận diện, chấm lỗi, phản hồi theo cấp, cập nhật `history` |
| GET | `/api/v1/ai/words/reference/{word}` | Chuỗi 12 khung xương mẫu để FE vẽ minh họa |

Trạng thái nhận diện: `recognized`, `uncertain`, `no_hand`, `invalid_landmarks`, `unsupported_target`.
Chỉ `recognized` mới được tính là một lượt đúng hoặc sai của người học.

### Ví dụ

```powershell
Invoke-RestMethod http://127.0.0.1:8001/api/v1/ai/feedback -Method Post `
  -ContentType 'application/json' -InFile integration/feedback_example_request.json
```

Response gồm `status` (`correct` / `has_errors` / `not_evaluated`), `feedbacks[]` (`message`, `hint`, `level`,
`visual`, `steps`), `errors[]` để lưu vào BE, và `history` để gửi lại ở lượt sau.
Chi tiết cho màn luyện từ: [HANDOFF_WORD.md](HANDOFF_WORD.md).

## Cách hoạt động

### Chữ cái

1. **Nhận diện.** Landmark được chuẩn hóa, vẽ lại thành ảnh khung xương bàn tay rồi đưa vào CNN (ONNX).
   Một lượt nhiều khung hình được chấm theo đa số phiếu. Với J/Z, hình tay từ CNN (I/J, D/Z) phải khớp
   **và** quỹ đạo ngón út / ngón trỏ phải đạt luật chuyển động.
2. **Phát hiện thành phần sai.** Mỗi khung hình thành vector 46 đặc trưng (góc khớp ngón, khoảng cách,
   hướng lòng bàn tay, cổ tay), so với trung bình và độ lệch chuẩn của chữ mục tiêu. Hướng còn được chấm
   bằng góc 3D. Tay trái được lật về cùng chiều với mẫu trước khi so.
3. **Hướng dẫn J/Z.** Quỹ đạo được so với mẫu phẳng của J/Z để nhắc ngón tay nào cần sửa. Nếu dưới 85% khung
   hình bắt được tay rõ (dùng `landmark_confidence` FE gửi kèm), service trả `status: "retry"` và một câu nhắc
   làm lại thay vì chấm sai.

### Từ (`/words/feedback`)

1. **Classifier trước.** Model GestureSign nhận diện từ. Nếu đúng từ mục tiêu thì trả `correct`, không bắt lỗi vặt.
2. **Chấm 4 thành phần.** Nếu sai, clip được căn theo thời gian (DTW) với mẫu chuẩn của từ, rồi chấm
   **H**andshape (hình tay), **L**ocation (vị trí), **O**rientation (hướng), **M**ovement (chuyển động).
   Ngưỡng của từng từ được hiệu chỉnh theo kiểu bỏ-một-người (leave-one-signer-out) để giảm báo nhầm.
3. **Lọc an toàn.** Thành phần nào đo không chắc (tay khuất, thiếu khung hình) thì không báo lỗi.
4. **Phản hồi theo cấp.** Cấp 1: một câu sửa ngắn. Cấp 2: thêm chuỗi khung xương mẫu. Cấp 3: thêm các
   bước làm. Ở chế độ `adaptive`, cấp tăng khi cùng một thành phần sai lặp lại và giảm khi làm đúng;
   chế độ `fixed` luôn ở Cấp 1 (dùng cho thí nghiệm so sánh).
5. **Nhầm sang từ khác.** Câu "Hình như bạn đang làm từ X" chỉ xuất hiện khi classifier chắc chắn và
   clip khớp mẫu của X rõ hơn mẫu của từ đang tập. Nếu mẫu phản đối thì không nói.
6. **Gợi ý tập từ khác.** Từ lần sai liên tiếp thứ 4, gợi ý một từ có điểm giống (cùng hình tay, cùng vùng
   cơ thể) hoặc một từ dễ hơn để khởi động.

## Cấu trúc thư mục

```text
api/            FastAPI: schema, endpoint, test API
ai/             Adapter ONNX chữ cái, luật quỹ đạo J/Z, model từ GestureSign
features/       Trích đặc trưng từ landmark (chữ cái, từ, J/Z); suggestion.py: gợi ý tập từ khác
errors/         Phát hiện lỗi: chữ cái (z-score, hướng 3D), từ (DTW + H/L/O/M), J/Z, nhầm từ (confusion.py)
feedback/       Sinh câu phản hồi, cập nhật lịch sử và chọn cấp
models/         ONNX chữ cái, GestureSign, word_templates/ (mẫu chuẩn 14 từ). Có checksum, không sửa tay
data/           Mẫu chuẩn chữ cái tĩnh, mẫu hướng 3D, khung xương mẫu
dataset/        Script tải PopSign, dựng mẫu từ; jz_templates/; landmark đã xử lý
integration/    Proxy cho BE, openapi.json, request/response mẫu
scripts/        Chuẩn bị model, dựng lại mẫu, đánh giá detector, script kiểm tra
testing/        Test thành phần, landmark mẫu của các từ (<word>_test/)
```

## Kiểm thử

Cần `pytest` (không có trong `requirements.txt`). Chạy hai nhóm **riêng nhau**, vì có hai file test trùng tên
`test_feature_extraction.py`:

```powershell
pip install pytest
python -m pytest testing/component_test -q
python -m pytest feedback/testing errors/testing features/testing api/testing -q
```

Đánh giá detector lỗi của từ trên bộ benchmark:

```powershell
python -u scripts/eval_word_detector.py --mode benchmark
```

Kiểm tra end-to-end qua API thật: `python -m scripts.check_handoff`, `python -m scripts.check_z_index`,
`python -m scripts.check_word`.

## Dựng lại mẫu chuẩn

**Chữ cái tĩnh** (12 người, mỗi người trọng số như nhau):
[scripts/multisigner_templates.py](scripts/multisigner_templates.py), lệnh `extract` → `build` → `evaluate`.
Kết quả và cách lọc mẫu: [HANDOFF_FEEDBACK.md](HANDOFF_FEEDBACK.md#mẫu-chuẩn-từ-feedback-l1-v3).

**Từ** (từ landmark đã lưu, không cần video gốc):

```powershell
python scripts/rebuild_word_templates.py              # mọi từ có thư mục testing/<word>_test
python scripts/rebuild_word_templates.py hello book   # một vài từ
```

Mẫu mới được ghi vào `models/word_templates/<WORD>.npz` kèm `.scoring.json` (ngưỡng đã hiệu chỉnh).
Muốn thêm từ mới: tải clip bằng [dataset/download_dataset.py](dataset/download_dataset.py), trích landmark
và dựng mẫu bằng [dataset/build_template_metadata.py](dataset/build_template_metadata.py).
Trong repo chỉ có sẵn landmark của HELLO, THANKYOU, BOOK, FINISH; landmark của 10 từ còn lại cần tải lại.

## Tài liệu bàn giao

| Tài liệu | Nội dung |
| --- | --- |
| [HANDOFF_WORD.md](HANDOFF_WORD.md) | **Màn luyện từ**: `/predict/word`, `/words/feedback`, các trường mới, việc FE/BE cần làm |
| [HANDOFF_FEEDBACK.md](HANDOFF_FEEDBACK.md) | Luồng FE → AI → BE cho feedback chữ cái |
| [HANDOFF_BE.md](HANDOFF_BE.md) | Nối BE, input và output của nhận diện chữ cái |
| [BAN_GIAO.md](BAN_GIAO.md) | Ghi chú bàn giao phần feedback chữ cái (29/11) |

## Giới hạn

- **Mẫu chuẩn của từ còn ít người.** Mỗi từ dựng từ clip PopSign của một số ít người ký; chưa đánh giá trên
  video thật của trẻ em qua webcam.
- **Nhận biết nhầm từ thiên về im lặng.** Đo trên chính các clip dựng mẫu (nên kết quả lạc quan): không lần nào
  báo nhầm khi người học làm đúng, nhưng chỉ xác nhận được khoảng 1/3 trường hợp nhầm thật, và khoảng 42%
  lượt không đo được (khi đó dùng lại kết quả của classifier).
- **Bảng gợi ý tập từ khác** (cặp từ giống, độ khó) và các ngưỡng mới là **số tạm**, cần người dạy ký hiệu duyệt.
- **Mẫu J/Z chưa hiệu chỉnh** (`template.uncalibrated`, `template.insufficient_signers`). Phản hồi J/Z có trường
  `score` dùng nội bộ, **không hiển thị cho người học**.
- **Phát hiện lỗi chữ cái vẫn báo nhầm nhiều** với tay người mới, nên `/feedback` chỉ dùng khi classifier đã xác
  định lượt là sai.
- **Landmark gửi lên phải chưa lật gương** (`mirrored: false`). Hướng dẫn trái/phải dựa trên giả định này; chưa thử
  với người thuận tay trái.

## Nguồn model và dữ liệu

| Thành phần | Nguồn | Giấy phép |
| --- | --- | --- |
| CNN chữ cái (ONNX) | [punpuniacitizen/MediaPipe-ASL-sign-language-recognition](https://github.com/punpuniacitizen/MediaPipe-ASL-sign-language-recognition), commit `45ff2c0` | MIT |
| Model từ GestureSign | Shashank Yadav, huấn luyện trên dataset `asl-signs` (top-1 ≈ 72% trên tập test theo `model-meta.json`) | MIT |
| Mẫu chuẩn chữ cái | Landmark trích từ [ASL-HG](https://data.mendeley.com/datasets/j4y5w2c8w9/1) (DOI 10.17632/j4y5w2c8w9.1), ASL Alphabet (Kaggle, grassknoted), ASL Alphabet Test (danrasband). Chỉ lưu thống kê đặc trưng | ASL-HG: CC BY 4.0; còn lại theo điều khoản dataset |
| Mẫu chuẩn 14 từ | Landmark trích từ clip [PopSign ASL v1.0](https://signdata.cc.gatech.edu/) (Georgia Tech). Chỉ lưu landmark và thống kê, không lưu video | Theo điều khoản dataset |

Các file model được kiểm tra sha256 theo `manifest.json` khi khởi động. **Không sửa hay format lại** file trong
`models/`, nếu không service sẽ không khởi động.

## Đóng góp

Phần phát hiện lỗi ký hiệu động, hướng dẫn J/Z, nhận biết nhầm từ và gợi ý tập từ khác dựa trên công việc của
Tuyền (nhánh `Tuyen-dynamic`), được nhóm tích hợp vào luồng phản hồi chung.
