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

## 6. Cử chỉ tạm dừng mới, chống click giả, sửa lỗi mắt nhỏ / đeo kính, hết tự dừng ở góc màn hình (26/12/2026)

**Triệu chứng:** con trỏ ra sát mép/góc màn hình thì app tự dừng. Há miệng để cuộn trang và há miệng để tạm dừng dễ bị nhầm với nhau. Ngáp hoặc nói chuyện cũng làm app tạm dừng.

### 6.1. Các lỗi tìm được (mô phỏng 15 tình huống ở 30 FPS và 15 FPS, cộng phân tích bản ghi webcam thật)

| # | Lỗi | Nguyên nhân |
|---|---|---|
| 1 | Tự dừng khi con trỏ ra góc màn hình | `map_to_screen` kẹp con trỏ vào mép. Quay đầu chéo quá mức thì con trỏ bị đặt **đúng điểm góc** (ví dụ (0,0)), lần kiểm tra FAILSAFE kế tiếp tưởng người dùng đẩy chuột vào góc nên tắt điều khiển. |
| 2 | Ngáp / nói chuyện há miệng ≥ 1.5 s thì bị tạm dừng | Tạm dừng chỉ cần há miệng + đầu thẳng. |
| 3 | Há miệng, chần chừ 1.6 s rồi mới cúi để cuộn thì bị tạm dừng trước | Như trên. |
| 4 | Muốn tạm dừng nhưng há miệng làm đầu ngửa nhẹ 3° thì thành cuộn lên | Ranh giới "thẳng đầu" / "cuộn" chỉ khoảng 2°. |
| 5 | Cười / nheo mắt lệch (EAR 0.17 với ngưỡng 0.20) trong 0.5 s ra click trái | Chỉ cần EAR dưới ngưỡng là tính nháy, kể cả khi mắt chưa nhắm hẳn. |
| 6 | Ở 15 FPS, chớp 2 mắt mà một mắt mở lại chậm 2 khung thì ra click | Đuôi của cái chớp trông giống nháy một mắt. |
| 7 | Đang há miệng cuộn trang mà nháy thì vẫn click | Không chặn click khi miệng đang mở. |
| 8 | **Người mắt nhỏ / hai mắt to nhỏ khác nhau / đeo kính bị click phải liên tục** dù đang mở mắt; nháy trái thì không ăn | Ngưỡng riêng từng mắt tính lúc hiệu chỉnh **không được lưu vào hồ sơ** (CSDL chỉ có cột của Bảng 3.2). Mở lại app hoặc nạp hồ sơ thì 2 mắt dùng chung 1 ngưỡng. Mắt nhỏ vốn mở sát ngưỡng nên chỉ cần nhìn xuống bàn phím, chớp mắt hoặc kính lóa là tụt dưới ngưỡng, trong khi mắt to vẫn trên ngưỡng -> bị hiểu là nháy mắt phải. |

### 6.2. Thay đổi

**Cử chỉ tạm dừng / bật lại mới:** **nhắm 2 mắt trước (≥ 0.2 s), rồi há miệng, giữ cả hai 1 giây.** Có thanh tiến độ và âm báo như cũ. Giữ lâu hơn cũng chỉ bật/tắt 1 lần; phải mở mắt hoặc khép miệng thì mới làm lần tiếp được. Vẫn chỉ dùng EAR và MAR như báo cáo, không thêm đặc trưng nào. Bắt buộc **nhắm mắt trước** vì khi ngáp người ta thường há miệng trước rồi mắt mới nhắm; sai thứ tự thì không tính.

| Tệp | Thay đổi (cũ -> mới) |
|---|---|
| `config.py` | **Thêm** `MOUTH_PAUSE_ENABLED=False` (tắt kiểu "chỉ há miệng 1.5 s", code vẫn giữ, đổi `True` là dùng lại), `PAUSE_COMBO_ENABLED=True`, `COMBO_EYES_FIRST_S=0.20`, `COMBO_HOLD_S=1.0`, `WINK_DEEP_FACTOR=0.80`, `BLINK_TAIL_S=0.20`, `CORNER_MARGIN_PX=3`, `EAR_RATIO_WIN_S=10.0`, `EAR_RATIO_MIN_S=3.0`. Giữ nguyên `PAUSE_BY_EYES_ENABLED=False`, `dwell_time`, ngưỡng cuộn, độ nhạy và `DEFAULTS` Bảng 3.2. |
| `gestures.py` | **Thêm** `_combo_step()` / `_combo_progress()` cho cử chỉ ghép, dùng ở cả `update()` (đang chạy -> tạm dừng) và `update_paused()` (đang dừng -> bật lại). Trạng thái mới `pause_hold` khi đang giữ cử chỉ. Kiểu há miệng cũ chuyển sang `_mouth_resume()` và chỉ chạy khi `MOUTH_PAUSE_ENABLED=True`. **Nháy một mắt** chỉ hợp lệ khi EAR có lúc xuống dưới `0.80 × ngưỡng` (nhắm hẳn) -> sửa lỗi 5. Bỏ qua nháy bắt đầu trong 0.2 s sau khi 2 mắt cùng nhắm -> sửa lỗi 6. Không click khi miệng đang mở -> sửa lỗi 7. Click trái/phải, nháy đúp, cuộn, chớp tự nhiên giữ nguyên cách làm. |
| `vision.py` | **Thêm** `Mouse.off_corner()`: điểm nào nằm sát 1 trong 4 góc (trong 3 px) thì bị đẩy ra cách góc 3 px theo trục x. Áp dụng ở `move()` và trong luồng nội suy 120 Hz -> sửa lỗi 1. **Các mép màn hình vẫn tới được** (taskbar, nút Start), FAILSAFE vẫn hoạt động khi người dùng tự đẩy chuột thật vào góc. Nhánh tạm dừng truyền ngưỡng EAR riêng từng mắt (`ear_threshold_l/_r`) cho `update_paused()`. **Thêm** `_update_ear_ratio()`: trong lúc chạy, ghi lại EAR từng mắt trong 10 s gần nhất, lấy độ mở thường gặp (phân vị 75%) của **mỗi mắt**, rồi chia ngưỡng chung `ear_threshold` thành ngưỡng trái/phải theo tỉ lệ độ mở (kẹp 0.6–1.4 như lúc hiệu chỉnh). Có đủ 3 s dữ liệu là dùng, nên **mỗi lần mở app tự đúng lại sau khoảng 3 s** -> sửa lỗi 8. Ngưỡng chung trong hồ sơ và thanh chỉnh ngưỡng EAR vẫn giữ tác dụng; **không đổi CSDL / Bảng 3.2**. |
| `templates/index.html` | Chỉ đổi chữ: thẻ hướng dẫn "Há miệng giữ 1,5 giây" -> **"Nhắm 2 mắt rồi há miệng, giữ 1 giây"**; thêm trạng thái `pause_hold` hiện "Giữ nhắm mắt + há miệng...". Không đổi bố cục, màu, âm báo. |
| `tools/evaluate_gestures.py` | Chỉ đổi chữ hướng dẫn bài đo tạm dừng (Bảng 4.2): "Nhắm 2 mắt >= 2s" -> **"Nhắm 2 mắt rồi há miệng, giữ 1s"**. |
| `tests/test_logic.py` | Sửa `test_pause_on_two_seconds_closed` và `test_hands_free_resume_from_paused_state` theo cử chỉ mới. `test_scroll_blocks_pause_...` vẫn kiểm tra kiểu há miệng cũ (bật tạm `MOUTH_PAUSE_ENABLED`). **Thêm 5 test:** thanh tiến độ và khóa sau khi bật/tắt, ngáp / nói + chớp / cười lớn không tạm dừng, kiểu há miệng cũ còn chạy khi bật cờ, không click giả khi nheo / đuôi cái chớp / đang cuộn (ở 30 và 15 FPS), con trỏ không bao giờ vào góc. **Thêm** `test_small_or_uneven_eyes_get_own_thresholds`: mắt trái 0.27, mắt phải 0.19, hồ sơ chỉ có ngưỡng chung; nhìn xuống / chớp lệch / kính lóa không ra click, nháy thật 5 trái + 5 phải đúng hết (30 và 15 FPS). **50/50 PASS.** |

### 6.3. Kết quả kiểm thử tình huống (cùng một bộ, chạy trên code thật)

| Tình huống | Trước | Sau |
|---|---|---|
| Nhắm mắt 0.4 s rồi há miệng 1.5 s (cố ý) | không dừng | **tạm dừng 1 lần** |
| Giữ cử chỉ 4 s liền | – | **chỉ 1 lần** |
| Ngáp đầu thẳng (há trước, nhắm sau 1.8–2.5 s) | tạm dừng | **không** |
| Há miệng đầu thẳng 2.5 s (nói / ngáp mắt mở) | tạm dừng | **không** |
| Nhắm mắt nghỉ 2.5 s, miệng ngậm | không | không |
| Cười lớn, nói chuyện + chớp mắt | – | **không** dừng, không click |
| Cười / nheo lệch 0.5 s | click trái giả | **không** |
| Chớp lệch ở 15 FPS | click trái giả | **không** |
| Đang cuộn mà nháy | cuộn + click | **chỉ cuộn** |
| Nháy trái / phải / nháy đúp chuẩn | đúng | đúng |
| Quay đầu chéo ra góc màn hình | app tự dừng | **không dừng**, con trỏ nằm cách góc 3 px |
| Mắt nhỏ / lệch, mở lại app: nhìn xuống bàn phím 20 lần | 21–44 click phải giả | **0** |
| Mắt nhỏ / lệch: chớp tự nhiên 15 lần | 33–65 click phải giả | **0** |
| Mắt nhỏ / lệch: kính lóa, gọng che 12 lần | 44–70 click phải giả | **0** |
| Mắt nhỏ / lệch: nháy thật 5 trái + 5 phải | nháy trái không ăn, ra toàn click phải | **5 trái + 5 phải** |

Kết quả: 14/15 tình huống của cử chỉ ghép đúng ở cả 30 và 15 FPS. Trường hợp còn lại là **cố ý**: nhắm mắt và há miệng **cùng lúc** thì không tính. Trường hợp **không tránh được**: đang nhắm mắt nghỉ rồi ngáp mà vẫn nhắm mắt, vì nó giống hệt cử chỉ cố ý.

**Lưu ý:** dữ liệu ngáp ở trên là mô phỏng (giả định há miệng trước rồi mắt mới nhắm). Cần thử ngáp thật trước camera.

### 6.4. Việc nhóm cần làm
1. Báo cáo: sửa dòng tạm dừng trong **Bảng 3.1** và **Bảng 4.2** từ "Nhắm 2 mắt 2 s" thành **"Nhắm 2 mắt rồi há miệng, giữ 1 s"**.
2. Thử trước camera: tạm dừng / bật lại, ngáp thật, nói chuyện, cười, đưa con trỏ ra 4 góc.
3. Muốn quay lại kiểu cũ: `PAUSE_COMBO_ENABLED=False` và `MOUTH_PAUSE_ENABLED=True` trong `config.py`.
4. **Mỗi người tự hiệu chỉnh trên máy mình rồi lưu hồ sơ riêng** (tên riêng hoặc `default` trên máy mình), không dùng hồ sơ của người khác. Ngưỡng chung trong hồ sơ là của người hiệu chỉnh; dùng nhầm hồ sơ thì nháy trái có thể chỉ ăn 2/5 lần. App chỉ tự chia ngưỡng trái/phải, không tự sửa ngưỡng chung.
5. Mắt nhỏ / đeo kính: sau khi mở app, nhìn màn hình bình thường khoảng 3 giây rồi mới bắt đầu nháy, để app đo xong độ mở từng mắt.

## 7. Sửa cuộn trang, click trái nhanh hơn, con trỏ bám sát hướng đầu hơn (26/12/2026)

**Triệu chứng (test thật):** cuộn trang không chạy; khi di chuyển con trỏ vẫn giật nhẹ; nháy trái phản ứng chậm; điều khiển đúng hướng mình muốn khoảng 70%.

### 7.1. Nguyên nhân

| # | Lỗi | Nguyên nhân |
|---|---|---|
| 1 | Cuộn trang không chạy | Trên Windows, PyAutoGUI gửi `scroll(3)` thành độ lăn **3**, trong khi 1 nấc lăn chuột thật là **120**. Mỗi lần cuộn chỉ bằng 1/40 nấc nên hầu hết ứng dụng bỏ qua. Lỗi có từ bản gốc. |
| 2 | Nháy trái chậm | Click trái đơn phải **chờ thêm 0.5 s** (`DOUBLE_GAP_S`) xem có nháy lần 2 không rồi mới click. |
| 3 | Khó điều khiển đúng hướng, chỉnh tinh khó | Vùng chết mềm (dây xích) bán kính ~39 px làm con trỏ **luôn trễ ~38 px** so với chỗ đầu chỉ và **hở ~32 px khi đổi chiều**; phải quay đầu quá rồi chỉnh lại. |
| 4 | Giật nhẹ khi đang di chuyển | Nhiễu góc đầu thật khoảng 0.6° ngang, 0.9° dọc (đo từ bản ghi webcam); `beta=0.08` của bộ lọc 1€ mở rộng băng thông nhanh khi đầu chuyển động nên nhiễu lọt qua. |

### 7.2. Thay đổi

| Tệp | Thay đổi (cũ -> mới) |
|---|---|
| `config.py` | `SCROLL_STEP` 3 -> **1** nấc, `SCROLL_INTERVAL_S` 0.05 -> **0.10** s (~10 nấc/giây), **thêm** `SCROLL_WHEEL_DELTA=120`. **Thêm** `LEFT_CLICK_INSTANT=True`. `LEASH_RX` 0.030 -> **0.018**, `LEASH_RY` 0.050 -> **0.030** (~23 px). `POSE_ONE_EURO_BETA` 0.08 -> **0.05**. **Thêm** `pose_mincutoff()`: thanh "làm mượt" mặc định 0.55 -> 0.30 Hz (trước dùng chung `one_euro_mincutoff()` = 0.60 Hz). `one_euro_mincutoff()` giữ nguyên để công cụ đo tái hiện "Hệ cũ". `DOUBLE_GAP_S` và `DEFAULTS` Bảng 3.2 **không đổi**. |
| `gestures.py` | Click trái **gửi ngay khi mở mắt** (`LEFT_CLICK_INSTANT`). Nháy trái lần 2 bắt đầu trong 0.5 s sau lần 1 -> sự kiện `double_click`. Đặt `LEFT_CLICK_INSTANT=False` để quay về kiểu cũ (chờ 0.5 s). |
| `vision.py` | `Mouse.do()`: cuộn gửi `số nấc × 120` trên Windows. `double_click`: click đầu đã gửi rồi, nếu còn trong thời gian nháy đúp của Windows (`GetDoubleClickTime`, máy thử: 500 ms) thì chỉ gửi **thêm 1 click** để Windows tự gộp thành nháy đúp; quá thời gian thì gửi nháy đúp đầy đủ. Bộ lọc góc đầu dùng `pose_mincutoff()`. |
| `tools/measure_jitter_3modes.py` | Chế độ "Hệ mới" dùng `pose_mincutoff()` cho khớp với app. |
| `tests/test_logic.py` | `test_left_click_after_wait`, `test_double_click` kiểm tra cả kiểu mới (click ngay) lẫn kiểu cũ (tắt cờ). **Thêm** `test_mouse_scroll_uses_wheel_notches_and_double_click_adds_one_click`. **51/51 PASS.** |

### 7.3. Kết quả

Con trỏ (mô phỏng: nhiễu góc đầu thật từ 2 bản ghi webcam, đi 8 hướng 4°, chỉnh tinh bước 0.6°, đổi chiều; 1920x1080):

| | Cũ | Mới |
|---|---:|---:|
| Con trỏ còn thiếu so với chỗ đầu chỉ khi dừng | 38 px | **23 px** |
| Sai số khi chỉnh tinh | 41 px | **26 px** |
| Sai số sau khi đổi chiều | 32 px | **24 px** |
| Rung khi đang đi | 31 px | **24 px** |
| Lệch hướng lúc bắt đầu đi | 12.8° | **10.1°** |
| Khung giật khi giữ yên | 8.3% | 10.2% (tăng nhẹ) |

Click trái: **nhanh hơn 0.5 s** (click ngay khi mở mắt). Cuộn trang: mỗi lần là 1 nấc lăn chuột thật.

**Đã thử nhưng không dùng:** cho điểm neo "bắt kịp" đầu khi đang di chuyển (giật khi giữ yên tăng lên 32–52%), và "tự trượt về đúng chỗ" khi đã dừng (vẫn trễ 27–32 px).

### 7.4. Lưu ý khi dùng
1. Giật khi giữ yên nhiều quá thì kéo thanh **"làm mượt" lên** (lọc mạnh hơn); thấy bám chậm thì kéo xuống.
2. Nháy đúp: nháy trái 2 lần, lần 2 bắt đầu trong vòng 0.5 s. Lần 1 đã click ngay nên có thể thấy mục được chọn trước rồi mới mở.
3. Cuộn: há miệng rồi ngẩng (lên) / cúi (xuống); khoảng 10 nấc mỗi giây.

## 8. Con trỏ đứng yên hẳn khi mặt đứng yên, đi đúng hướng hơn (26/12/2026)

**Triệu chứng (test thật):** mặt và mắt đứng yên nhưng con trỏ vẫn rung nhẹ, bản ở mục 7 còn rung hơn bản cũ; di chuyển chưa đúng hướng mong muốn.

### 8.1. Nguyên nhân (đo trên bản ghi webcam thật của người dùng khi ngồi yên)

| | Ngang (yaw) | Dọc (pitch) |
|---|---:|---:|
| Nhiễu nhanh giữa các khung | 0.34° | 0.41° |
| **Đầu tự trôi chậm trong vài giây** (thở, tư thế) | **1.0–1.6°** | **1.2–1.7°** |

Nguyên nhân chính là **đầu tự trôi chậm**, không phải nhiễu nhanh: trôi 1.6° ≈ 115 px. Vùng chết theo **khoảng cách** (dây xích, mục 5/7) không phân biệt được trôi chậm với cử động thật: vùng nhỏ thì trôi kéo con trỏ đi (rung), vùng lớn thì con trỏ trễ và khó chỉnh. Thu vùng chết còn 23 px ở mục 7 nên rung hơn bản cũ (39–70 px). Ngoài ra, phần trôi tích lũy làm con trỏ đi chéo khi bắt đầu đi (lệch hướng khoảng 31°).

### 8.2. Thay đổi

| Tệp | Thay đổi (cũ -> mới) |
|---|---|
| `filters.py` | **Thêm** `MotionGate`: khóa con trỏ theo **vận tốc và quãng đi của góc đầu**. Con trỏ chỉ đi khi đầu vừa lệch > 0.5° so với lúc khóa **vừa** nhanh > 2.6°/s (trôi chậm thì xa nhưng chậm, nhiễu thì nhanh nhưng không xa, nên hiếm khi thỏa cả hai). Khi đi, con trỏ đi theo **phần đầu vừa quay** nên phần trôi lúc khóa không làm lệch hướng; độ lệch đó được trả dần về 0 trong 2 s lúc đang đi. Chậm dưới 1°/s liên tục 0.2 s thì khóa lại. `SoftDeadzone2D` giữ nguyên. |
| `config.py` | **Thêm** `CURSOR_HOLD_MODE="gate"` (đặt `"leash"` để quay về vùng chết mềm), `GATE_MOVE_DEG=0.5`, `GATE_MOVE_SPEED=2.6`, `GATE_STOP_SPEED=1.0`, `GATE_STOP_S=0.20`, `GATE_WIN_S=0.25`, `GATE_OFFSET_TAU_S=2.0`. |
| `vision.py` | Con trỏ: góc đầu (sau 1€) -> `MotionGate` -> chuẩn hóa -> màn hình. Cử chỉ (cuộn) vẫn dùng góc chưa khóa. |
| `tools/measure_jitter_3modes.py` | "Hệ mới" đo đúng pipeline đang dùng (`MotionGate` khi `CURSOR_HOLD_MODE="gate"`). |
| `tests/test_logic.py` | **Thêm 2 test:** ngồi yên có trôi ±0.7° + nhiễu 0.35° thì con trỏ không đổi chỗ; quay đầu 1.5° thì đi được ≥ 85% quãng, và trôi lúc khóa không kéo lệch hướng khi bắt đầu đi. **53/53 PASS.** |

### 8.3. Kết quả (dữ liệu ngồi yên thật của người dùng + quỹ đạo quay đầu mô phỏng)

| | Bản trên GitHub | Mục 7 | **Mục 8** |
|---|---:|---:|---:|
| Khung con trỏ giật khi ngồi yên | 6.2% | 8.6% | **0%** |
| Con trỏ dao động khi ngồi yên | 83 px | 102 px | **0 px** |
| Lệch hướng lúc bắt đầu đi | 31.6° | 30.8° | **17.5°** |
| Sai quãng khi đi 4° | 54 px | 44 px | **42 px** |
| Cú chỉnh 1.0° đi được | 23% | 56% | **92%** |
| Cú chỉnh 1.5° đi được | 52% | 73% | **97%** |

**Đánh đổi:** cú chỉnh nhỏ hơn khoảng 0.8° hoặc rất chậm được coi là trôi, con trỏ không đi (bản cũ cũng chỉ đi được 0–7% với cú 0.6°). Cần chỉnh rất nhỏ thì kéo thanh **"Độ nhạy" xuống** (mỗi độ quay đầu ra ít pixel hơn).

**Đã thử nhưng không dùng:** chỉ dùng ngưỡng vận tốc (khi ngồi yên vận tốc do nhiễu có lúc tới 3.4°/s, chồng với cử động chỉnh tinh 2–4°/s).

**Bổ sung sau khi test thật (người dùng: "ngồi yên hết rung nhưng hơi khó bắt đầu đi"):**
- Đã thử hạ ngưỡng chung (2.6 → 2.4, 2.2°/s; 0.5 → 0.4, 0.3°), thu ngắn cửa sổ đo, làm mượt nhẹ hơn: con trỏ rung lại khi ngồi yên (giật 4–11%, dao động 27–55 px) mà độ trễ lúc bắt đầu đi gần như không đổi (~233 ms). Không dùng.
- Dùng cách **hạ ngưỡng ngay sau khi vừa dừng**: trong 0.8 s sau khi con trỏ vừa dừng, chỉ cần lệch > 0.35° và nhanh > 1.8°/s là đi tiếp. Lúc ngồi yên lâu vẫn giữ ngưỡng chặt 0.5° / 2.6°/s.
- `filters.py`: `MotionGate` thêm tham số `rearm_s`, `rearm_deg`, `rearm_speed` (mặc định tắt). `config.py`: thêm `GATE_REARM_S=0.8`, `GATE_REARM_DEG=0.35`, `GATE_REARM_SPEED=1.8`. `vision.py`, `tools/measure_jitter_3modes.py`, test: truyền thêm 3 tham số này.
- `tests/test_logic.py`: thêm `test_motion_gate_easier_follow_up_after_stop_but_still_locks` (tắt phần sửa thì test fail).

| Mô phỏng (nhiễu ngồi yên thật) | Trước | Sau |
|---|---:|---:|
| Ngồi yên: giật / dao động | 0% / 0 px | 0% / 0 px |
| Quay tới đích rồi ngồi yên: dao động | 3 px | 3 px |
| Vừa dừng, chỉnh tiếp 0.8° trong 0.5 s | 0% quãng | 89% |
| Vừa dừng, chỉnh tiếp 1.0° trong 0.6 s | 0% quãng | 93% |

**Lưu ý:** ngưỡng được chọn từ khoảng 8.5 s ngồi yên của 1 người. Người/ánh sáng khác nếu thấy con trỏ còn tự đi khi ngồi yên thì tăng `GATE_MOVE_SPEED` (ví dụ 3.0); thấy khó bắt đầu đi thì giảm (ví dụ 2.3).
