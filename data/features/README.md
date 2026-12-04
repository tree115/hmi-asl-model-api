# Đặc trưng đã trích (để tạo lại / đánh giá mẫu chuẩn)

Mỗi file `.features.npz` (tạo bằng `scripts/multisigner_templates.py extract`): `X` (46 đặc trưng),
`y` (chữ), `signer` (mã người); hai file đầu có thêm `L` (21 landmark x, y, z của MediaPipe) và `WH`
(kích thước ảnh). Không chứa ảnh.

| File | Nguồn | Người |
| --- | --- | --- |
| `aslhg.features.npz` | ASL-HG, Mendeley Data, CC BY 4.0, DOI 10.17632/j4y5w2c8w9.1 | 10 (P1–P10) |
| `danras.features.npz` | danrasband ASL alphabet test set | 1 |
| `grassknoted.features.npz` | grassknoted ASL Alphabet (Kaggle) | 1, chỉ có `X`, `y` |

Ghi nguồn như trong [README.md](../../README.md) khi dùng lại.
