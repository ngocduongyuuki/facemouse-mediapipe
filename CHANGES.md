# Nhật ký thay đổi (CHANGES.md)

## 1. Sửa lỗi mã nguồn

| Tệp | Thay đổi (cũ -> mới) | Lý do | Kết quả kiểm chứng |
|---|---|---|---|
| `db.py` | Dùng `with _conn(path) as c:` -> `with closing(_conn(path)) as c:` (và `with closing(_conn(path)) as c, c:` khi ghi) | Trên Windows, `sqlite3.Connection.__exit__` chỉ commit/rollback chứ không đóng file handle, gây `PermissionError(13)` khi xóa thư mục tạm trong `test_db_roundtrip` và `test_flask_endpoints`. | `python tests/test_logic.py`: từ 17/19 PASS lên **19/19 PASS**. |
| `vision.py` (`_open_cam`) | Thử `cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)` trước rồi mới fallback `cv2.VideoCapture(CAMERA_INDEX)` -> Thử `cv2.VideoCapture(CAMERA_INDEX)` (MSMF mặc định trên Windows) trước, chỉ fallback sang `CAP_DSHOW` nếu không mở được. | Trên `USB2.0 HD UVC WebCam` (Windows), `CAP_DSHOW` bị kẹt ở **15.00 FPS** (kể cả khi đặt `MJPG` và `CAP_PROP_FPS=30`), không đạt ngưỡng `>= 25 FPS` của Việc 1. Backend mặc định (`CAP_MSMF`) đạt **30.00 FPS** ở 640x480. | `app.py --dry-run` đo thực tế đạt trung bình **35.08 FPS** (tối đa **42.99 FPS**), `cam_ok: True`. |
| `templates/index.html` | Giao diện tối giản -> Bố cục 2 cột đáp ứng, nền tối tương phản cao (`#0b0f14` / `#151c26` / `#f8fafc`), nút bấm lớn (`24px` cho nút bật/tắt, `20px` cho hiệu chỉnh), thanh hiển thị EAR/MAR và 4 thanh trượt rõ nét. | Thực hiện Việc 6 theo mục 3.4b của báo cáo. Không đổi tên hay thêm endpoint, giữ nguyên toàn bộ chức năng. | `test_flask_endpoints` PASS (`19/19`). |

## 2. Tham số `[CHƯA XÁC NHẬN]` trong `config.py`

Chưa thay đổi giá trị các tham số `[CHƯA XÁC NHẬN]` (`GAZE_GAIN`, `DEADZONE`, `SCROLL_DEADZONE`, `SCROLL_STEP`, `FREEZE_AFTER_REOPEN_S`, `ONE_EURO_BETA`) vì việc tinh chỉnh theo quy trình 2 bước của bộ lọc 1€ và kiểm chứng trực tiếp từng cử chỉ cần người dùng ngồi trước webcam thao tác.

## 3. Công cụ đo đạc thêm mới trong `tools/` (không sửa lõi)

- `tools/analyze_csv.py`: Phân tích file CSV sinh ra bởi `python app.py --log <ten.csv>` (FPS, `infer_ms`, `e2e_ms` nếu có, EAR/MAR, đếm cử chỉ và số click nhầm/phút).
- `tools/measure_perf.py`: Đo CPU (%), RAM Working Set (MB), FPS, `infer_ms` và `e2e_ms` nội bộ của tiến trình `app.py --dry-run` (mặc định 300 giây = 5 phút); hỗ trợ `--out-json` và `--out-csv`.
- `tools/measure_jitter_3modes.py`: Đo độ lệch chuẩn X, Y (px) ở 1920x1080 trong 10 giây cho 3 chế độ (Thô, Trung bình trượt W=5, Bộ lọc kết hợp SG + 1€); hỗ trợ `--out-json` và `--out-csv`.
- `tools/evaluate_gestures.py`: Đánh giá độ chính xác nhận diện cử chỉ (Đúng TP / Nhận nhầm FP / Bỏ sót FN) ở chế độ `dry-run` cho 100 lần/cử chỉ (Bảng 4.2); hỗ trợ `--out-json` và `--out-csv`.

## 4. Chuẩn hóa độ ổn định & kiểm thử biên

- `geometry.py` (`head_vec`) & `filters.py` (`OneEuro._alpha`): Bảo vệ chia cho 0 với `_safe_denom()` (giữ nguyên dấu mẫu số) và giới hạn `max(cutoff, 1e-6)`, `max(te, 1e-6)`.
- `vision.py`: Đồng nhất xử lý mất dấu khuôn mặt (`_handle_no_face`) cho cả `not lms` và `pose is None`, chỉ reset bộ lọc và `_last_c` sau 5 khung hình mất mặt liên tiếp; bổ sung `e2e_ms` vào `st` và CSV `--log`; ghi nhận `ear_close` ở bước 2b hiệu chỉnh để cảnh báo nếu độ chênh mở/nhắm mắt nhỏ (giữ nguyên `τ_EAR = 0.65 * EAR_open`).
- `tests/test_logic.py`: Mở rộng lên **24/24 PASS** với các ca biên (`head_vec` mẫu số 0/âm, `OneEuro` biên, mất dấu khuôn mặt, cảnh báo hiệu chỉnh, phân loại cử chỉ).
