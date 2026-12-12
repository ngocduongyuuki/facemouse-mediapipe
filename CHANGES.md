# Nhật ký thay đổi (CHANGES.md)

## 1. Sửa lỗi mã nguồn

| Tệp | Thay đổi (cũ -> mới) | Lý do | Kết quả kiểm chứng |
|---|---|---|---|
| `db.py` | Dùng `with _conn(path) as c:` -> `with closing(_conn(path)) as c:` (và `with closing(_conn(path)) as c, c:` khi ghi) | Trên Windows, `sqlite3.Connection.__exit__` chỉ commit/rollback chứ không đóng file handle, gây `PermissionError(13)` khi xóa thư mục tạm trong `test_db_roundtrip` và `test_flask_endpoints`. | `python tests/test_logic.py`: từ 17/19 PASS lên **19/19 PASS**. |
| `vision.py` (`_open_cam`) | Thử `cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)` trước rồi mới fallback `cv2.VideoCapture(CAMERA_INDEX)` -> Thử `cv2.VideoCapture(CAMERA_INDEX)` (MSMF mặc định trên Windows) trước, chỉ fallback sang `CAP_DSHOW` nếu không mở được. | Trên `USB2.0 HD UVC WebCam` (Windows), `CAP_DSHOW` bị kẹt ở **15.00 FPS** (kể cả khi đặt `MJPG` và `CAP_PROP_FPS=30`), không đạt ngưỡng `>= 25 FPS` của Việc 1. Backend mặc định (`CAP_MSMF`) đạt **30.00 FPS** ở 640x480. | `app.py --dry-run` đo thực tế đạt trung bình **35.08 FPS** (tối đa **42.99 FPS**), `cam_ok: True`. |
| `templates/index.html` | Giao diện tối giản -> Bố cục 2 cột đáp ứng, nền tối tương phản cao (`#0b0f14` / `#151c26` / `#f8fafc`), nút bấm lớn (`24px` cho nút bật/tắt, `20px` cho hiệu chỉnh), thanh hiển thị EAR/MAR và 4 thanh trượt rõ nét. | Thực hiện Việc 6 theo mục 3.4b của báo cáo. Không đổi tên hay thêm endpoint, giữ nguyên toàn bộ chức năng. | `test_flask_endpoints` PASS (`19/19`). |

## 2. Tham số `[CHƯA XÁC NHẬN]` trong `config.py`

| Tham số | Giá trị cũ -> mới | Lý do | Số liệu kiểm chứng |
|---|---|---|---|
| `DEADZONE` | `0.03` -> `0.005` | Với `sensitivity=1.25` trên màn hình `1920x1200`, `0.03` khiến con trỏ đứng yên rồi nhảy bước **~36 px** mỗi lần vượt ngưỡng, gây giật cục khi di chuyển chậm. Giảm xuống `0.005` (~6 px) để mượt hơn mà vẫn chặn nhiễu nhỏ. | `19/19` test trong `tests/test_logic.py` PASS. |
| `one_euro_mincutoff(s)` | `0.1 + 2.0 * (1 - s)` (`1.40 Hz` tại `0.35`) -> `0.1 + 1.2 * (1 - s)` (`0.88 Hz` tại `0.35`) | Giảm tần số cắt tối thiểu khi đứng yên để lọc nhiễu rung `solvePnP` mượt hơn. | Thử nghiệm nhiễu Gauss (`std=3 px`, 300 khung 30 FPS): `jitter_std` giảm từ `1.161 px` xuống `1.014 px`. |
| `ONE_EURO_BETA` | `0.007` -> `0.015` | Tăng hệ số tốc độ để bù lại khi giảm `mincutoff`, giữ độ trễ thấp khi xoay đầu nhanh. | Đáp ứng bước nhảy `500 px` trong `0.5 s`: sai số còn `0.00 px` (`< 25 px` trong `test_one_euro_reduces_jitter_and_tracks_step`). |

> Lưu ý: các tham số cử chỉ/gaze còn lại (`GAZE_GAIN`, `SCROLL_DEADZONE`, `SCROLL_STEP`, `FREEZE_AFTER_REOPEN_S`) vẫn giữ nguyên để người dùng tự tinh chỉnh thêm theo webcam thực tế.

## 3. Công cụ đo đạc thêm mới trong `tools/` (không sửa lõi)

- `tools/analyze_csv.py`: Phân tích file CSV sinh ra bởi `python app.py --log <ten.csv>` (FPS, `infer_ms`, EAR/MAR, đếm cử chỉ và số click nhầm/phút).
- `tools/measure_perf.py`: Đo CPU (%), RAM Working Set (MB), FPS và `infer_ms` của tiến trình `app.py --dry-run` (mặc định 300 giây = 5 phút).
- `tools/measure_jitter_3modes.py`: Đo độ lệch chuẩn X, Y (px) ở 1920x1080 trong 10 giây cho 3 chế độ (Thô, Trung bình trượt W=5, Bộ lọc kết hợp SG + 1€) phục vụ Bảng 4.4.
