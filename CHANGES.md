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

## 5. Sửa con trỏ rung/giật khi giữ yên (25/12/2026)

**Triệu chứng:** mắt và đầu giữ yên nhưng con trỏ vẫn giật liên tục, cảm giác quá nhạy.

### 5.1. Nguyên nhân (đo trên webcam thật, ghi lại landmark rồi mô phỏng pipeline)

| # | Nguyên nhân | Số đo |
|---|---|---|
| 1 | Bộ lọc 1€ áp trên **pixel** với `beta=0.03`. Nhiễu làm tốc độ ước lượng lên vài nghìn px/s, kéo tần số cắt lên khoảng 20 Hz, nên **bộ lọc gần như không lọc**. | Tần số cắt hiệu dụng khoảng 20 Hz, trong khi `mincutoff` chỉ 0.6 Hz |
| 2 | **Vùng chết cứng** `DEADZONE=0.015`: chờ lệch đủ ngưỡng rồi **nhảy nguyên một bước** khoảng 20 px, tạo chuyển động bậc thang. | 100% số khung con trỏ đổi chỗ khi "giữ yên" |
| 3 | **PnP 6 điểm** dùng khóe mắt (33, 263) và khóe miệng (61, 291). Các điểm này xê dịch khi nháy hoặc há miệng, nên góc đầu **nhảy 10–16°** (khoảng 700–900 px) và có khung bị lật nghiệm (biên độ 53°). | Nhiễu yaw 1.31°, pitch 3.17° |
| 4 | Savitzky-Golay (5, bậc 2) lấy điểm cuối cho yaw/pitch: hệ số khuếch đại nhiễu là 0.89, **gần như không giảm nhiễu**. | Lý thuyết |
| 5 | Độ khuếch đại: 1° quay đầu bằng khoảng 72 px (sensitivity 1.35, yaw_max 18°). Đầu người "ngồi yên" vẫn tự lắc 0.5–1°. | Trên đoạn yên nhất của bản ghi: góc trôi std khoảng 0.7° |

### 5.2. Thay đổi

| Tệp | Thay đổi (cũ -> mới) |
|---|---|
| `geometry.py` | **Thêm** `RIGID_IDX` (50 điểm xương cứng: trán, sống mũi, cánh mũi, gò má, thái dương; **không** lấy mí mắt, môi, cằm), `build_head_model()` (chiếu ngược landmark ra 3D theo tia camera, lấy trung vị nhiều khung, gốc tại đầu mũi) và `head_pose_rigid()` (`solvePnP` với `SOLVEPNP_SQPNP` trên 50 điểm). Giữ nguyên `head_pose()` 6 điểm. |
| `filters.py` | **Thêm** `SoftDeadzone2D`: vùng chết **mềm** hình elip kiểu "dây xích". Dao động bên trong elip thì con trỏ đứng yên tuyệt đối. Ra ngoài elip thì con trỏ chỉ đi đúng phần vượt ra, liên tục, không nhảy bậc. Có **khóa dừng**: đứng yên ≥ 0.35 s thì bán kính nới ×1.8 để ghim vào mục tiêu (giúp nháy click chính xác), khi đi lại thì bán kính thu về dần trong 0.2 s. |
| `vision.py` | Pipeline con trỏ: ~~PnP6 → SG(yaw,pitch) → vùng chết cứng → map → 1€(px)~~ → **PnP 50 điểm → 1€ trên góc (độ) → vùng chết mềm + khóa dừng → map → nội suy 120 Hz**. Thêm `_estimate_pose()`, `_reset_pose_filters()`, `_load_head_model()`, `_save_head_model()`. Hiệu chỉnh bước 1 ("nhìn thẳng") giờ dựng lại mô hình 3D, lưu `head_model.npy` và đo lại góc trung tính bằng chính mô hình mới. Chưa có file mô hình thì tự dựng tạm từ 15 khung đầu (trong lúc đó dùng PnP 6 điểm). Tham số mới `head_model_path` của `VisionWorker`. |
| `config.py` | **Bỏ** `DEADZONE`. **Thêm** `LEASH_RX=0.030`, `LEASH_RY=0.050`, `LEASH_LOCK_AFTER_S=0.35`, `LEASH_LOCK_GAIN=1.8`, `LEASH_UNLOCK_S=0.20`, `HEAD_POSE_METHOD="rigid"` (đặt `"pnp6"` để quay về cách cũ), `HEAD_MODEL_FILE`, `HEAD_MODEL_BOOT_FRAMES=15`, `RIGID_POSE_SCALE=1.7`, `POSE_ONE_EURO_BETA=0.08`, `POSE_ONE_EURO_DCUTOFF=1.0`. Thêm nhãn nguồn `[ĐO 25/12]`. `ONE_EURO_BETA/DCUTOFF` chỉ còn dùng để tái hiện hệ cũ trong công cụ đo. **Không đổi** `DEFAULTS` của Bảng 3.2. |
| `tools/measure_jitter_3modes.py` | Thêm chế độ **"Hệ mới"** chạy song song với "Thô", "TB trượt", "Hệ cũ" trên **cùng** các khung hình. In thêm % khung con trỏ đổi chỗ và bước nhảy lớn nhất. |
| `tests/test_logic.py` | `_R` giữ tọa độ z của landmark (trước đây ép z = 0). Test không đọc/ghi `head_model.npy` thật. **Thêm 7 test:** dấu và độ lớn góc PnP 50 điểm, loại mô hình suy biến, vùng chết mềm, khóa dừng không gây nhảy, đầu yên + nhiễu 0.5 px thì con trỏ ≤ 2 lần đổi chỗ trong 5 s, quay đầu 8° thì con trỏ đi được > 60% quãng đường sau 0.5 s, hiệu chỉnh dựng/lưu/nạp lại mô hình. **40/40 PASS.** |
| `.gitignore` | Thêm `head_model.npy` (mô hình khuôn mặt riêng của từng máy, không đưa lên GitHub). |

### 5.3. Kết quả đo

Nhiễu góc đầu (cùng bản ghi webcam thật, cùng cách tách nhiễu):

| Phương pháp | SNR yaw | SNR pitch | Cú nhảy khi nháy/há miệng |
|---|---:|---:|---|
| PnP 6 điểm (cũ) | 8.4 | 3.4 | có, 10–16° |
| PnP 50 điểm cứng (mới) | 18.5 | 8.1 | không |

Con trỏ trên đoạn 3 s yên nhất của 2 bản ghi thật (1920x1080). Biên độ "std" còn chứa cả độ trôi đầu thật vì người ghi chưa ngồi yên hẳn:

| Pipeline | Khung con trỏ đổi chỗ | Bước nhảy lớn nhất |
|---|---:|---:|
| Cũ | 100% / 100% | 91 px / 210 px |
| Mới | 45% / 33% | 55 px / 31 px |

Phản hồi khi quay đầu 8° trong 0.4 s (mô phỏng có nhiễu thật): cũ và mới đều đạt 90% quãng đường sau khoảng 350–380 ms, tức **không chậm hơn**.

### 5.4. Việc nhóm cần làm sau khi kéo bản này về
1. **Bắt buộc hiệu chỉnh lại 10 giây rồi lưu hồ sơ `default`.** Góc trung tính trong hồ sơ cũ được đo bằng PnP 6 điểm nên không dùng được cho mô hình mới. Bước 1 "nhìn thẳng" cần ngồi đúng tư thế dùng máy, vì mô hình 3D được dựng từ bước này.
2. Đo lại Bảng 4.4 bằng `tools/measure_jitter_3modes.py --seconds 10`, **ngồi yên thật sự**.
3. Vẫn thấy nhạy thì **kéo thanh "Độ nhạy" xuống** (1.35 -> 1.0 thì 1° ≈ 53 px). Vẫn rung khi giữ yên thì tăng `LEASH_RX/LEASH_RY`. Thấy "dính", khó chỉnh tinh thì giảm `LEASH_LOCK_GAIN` về 1.3.
4. Đổi người dùng thì nên hiệu chỉnh lại, vì mô hình 3D là của người hiệu chỉnh gần nhất.
