# Trang thu dữ liệu tay (Signora Collector)

Trang web một file để **người không chuyên** tự thu landmark bàn tay bằng webcam hoặc điện thoại.
Người tham gia chỉ nhìn hình và làm theo. Trang tự chụp và tự gửi dữ liệu về Google Drive của nhóm.

- **Link đang chạy:** https://tree115.github.io/signora-collector/
- **Repo chạy trang:** [tree115/signora-collector](https://github.com/tree115/signora-collector) (GitHub Pages,
  nhánh `main`). Thư mục này là bản gốc. Sửa ở đây xong thì chép `index.html`, `img/`, `apps-script/`
  sang repo đó rồi push.

## Người tham gia làm gì

1. Mở link, tick đồng ý, bấm **Bắt đầu**, cho phép camera. Không phải điền gì.
2. 26 chữ hiện theo **thứ tự ngẫu nhiên riêng cho mỗi người** (bản 2.x đi A→Z nên người bỏ dở làm các
   chữ R–Z thiếu mẫu). Chữ tĩnh: nhìn hình, làm theo, giữ yên khoảng 2 giây. Trang tự chụp (có tiếng
   "tách"), rồi nhắc đổi góc tay. 5 lần mỗi chữ.
3. J, Z có chuyển động: trang hiện video bài học của BE (Cloudinary, cùng link trong
   `hci_backend/app/seed.py`). Thấy tay trong khung thì đếm 3-2-1, rồi **quay theo chuyển động**: bắt đầu
   khi đầu ngón (út cho J, trỏ cho Z) dịch quá 0,25 cỡ bàn tay, giữ thêm 6 khung (~480 ms) trước đó;
   dừng khi đầu ngón gần như đứng yên ~400 ms (sau ít nhất 1,2 giây), tối đa 4 giây. Xong thì nét vừa
   vẽ hiện lại trên khung camera. Cả buổi khoảng 10–12 phút.
4. Chữ nào khó thì bấm **bỏ qua**. Xong thì dữ liệu tự gửi. Nếu gửi lỗi, trang hiện nút tải file để
   gửi tay qua Messenger/Zalo.

Bỏ dở giữa chừng: mở lại link trên cùng trình duyệt là làm tiếp được. Sau mỗi 4 chữ trang gửi dần
một lần, nên dữ liệu đã thu không bị mất.

## Trang tự kiểm soát chất lượng

| Kiểm tra | Hành vi |
| --- | --- |
| Không thấy tay / tay sát mép khung / quá nhỏ / quá to | Nhắc bằng lời, không chụp |
| Tay chưa yên | Chờ, chỉ chụp khi độ dịch trung bình < 0,045 cỡ bàn tay trong 0,6 giây |
| Một lần chụp | 1,5 giây, một khung mỗi 80 ms (khoảng 16–19 khung), như FE gửi `/predict/attempt` |
| Mất tay > 20% thời gian chụp | Bỏ lần chụp đó, chụp lại |
| Sau mỗi lần chụp | Chờ người dùng đổi tư thế (hoặc tối đa 3 giây) để các mẫu không giống hệt nhau |
| J/Z: chưa thấy vẽ sau 6 giây | Nhắc vẽ to, rõ hơn, quay lại |
| J/Z: mất tay ở bất kỳ khung nào, đổi tay, hoặc không nhận ra tay trái/phải | Bỏ, quay lại (model J/Z cần đủ mọi khung) |
| J/Z: cả nét vẽ ngắn hơn 1 cỡ bàn tay | Bỏ, nhắc vẽ to hơn |

Các ngưỡng J/Z đã chạy thử bằng cách phát lại 60 mẫu J/Z thật của bản 2.x qua đúng hàm quay: nhận 51,
bỏ 9 (đều là mẫu gần như không có nét vẽ). Mọi mẫu nhận đều qua kiểm tra đầu vào của `/predict/attempt`.
Camera thật chưa thử với bản 3.0.

Trang **không kiểm tra người tham gia làm đúng chữ hay chưa** (đó là việc của model khi đánh giá).
Khi phân tích, mẫu bị model nhận sai có thể do model sai hoặc do người làm sai. Nên xem lại các
chữ có tỷ lệ sai cao.

## Nơi nhận dữ liệu

Google Apps Script ([apps-script/Code.gs](apps-script/Code.gs)) lưu mỗi người thành một file
`signora_<mã>_part0.json` trong thư mục Drive **Signora Collector data** của chủ script. Cách cài:
[apps-script/HUONG_DAN.md](apps-script/HUONG_DAN.md). Đã cài và gắn vào hằng
`SUBMIT_URL` trong `index.html`. Nếu gửi lỗi, cuối buổi trang hiện nút tải file.

## Định dạng file

Giống bản 1 (`schema: "signora-collector-v1"`), thêm `finished`, `skipped` (các chữ bị bỏ qua) và
`part`. `participant` là **mã phiên** do trang tự sinh ngẫu nhiên (ví dụ `SNKAHHX`), dùng làm tên
file nên hai phiên không bao giờ ghi đè nhau. Không có tên hay thông tin cá nhân. Mỗi mẫu đủ trường để
gửi thẳng tới `/api/v1/ai/predict/attempt`.

Từ bản 3.0 (`tool_version: "3.0"`) thêm:

| Trường | Ý nghĩa |
| --- | --- |
| `participant_code` | Mã người tham gia trang **tự sinh một lần cho mỗi trình duyệt** (ví dụ `PK3M9XA`) và giữ trong localStorage, kể cả khi làm lại từ đầu. `scripts/collector_data.py` gộp các phiên cùng mã thành một người |
| `info` | `device` (`touch`/`desktop`, đoán từ loại con trỏ, không lưu User-Agent) |
| `letter_order` | Thứ tự 26 chữ người này được giao |
| Mẫu J/Z: `capture`, `preroll_ms`, `tip_path` | `"motion_triggered_v1"`, số ms giữ lại trước lúc bắt đầu vẽ, tổng quãng đường đầu ngón (theo cỡ bàn tay) |

Giới hạn của mã tự sinh: một người làm trên hai trình duyệt/thiết bị sẽ ra hai mã, và hai người dùng
chung một trình duyệt sẽ ra cùng một mã. Khi tổ chức buổi thu, nên cho mỗi người dùng máy hoặc điện
thoại của chính họ.

## Xử lý dữ liệu

Tải thư mục Drive về, giải nén vào `data/collected/` (đã có trong `.gitignore`), rồi:

```powershell
python -m scripts.collector_data data/collected/            # bảng số mẫu theo người × chữ
python -m scripts.collector_data data/collected/ --predict  # chạy model, in độ chính xác theo người và theo chữ
```

## Thử trên máy

```powershell
python -m http.server 8765 --directory collector
```

rồi mở http://localhost:8765 (webcam chỉ chạy trên `localhost` hoặc HTTPS).

## Nguồn hình minh hoạ

24 hình trong `img/` là "Sign language X.svg" của wpclipart.com trên Wikimedia Commons, giấy phép
**public domain**.
