
# Kết quả thực nghiệm (RESULTS.md)

> Mọi con số dưới đây được đo trực tiếp trên máy thật (`USB2.0 HD UVC WebCam`, Windows 11, màn hình `1920x1200` scale `125%`, Python 3.12.13, `mediapipe==0.10.21`). Các ô chưa đo do cần người dùng thực hiện cử chỉ trực tiếp trước webcam được **để trống**.

---

## Việc 1 & 2: Kiểm tra camera và giả định kỹ thuật

- **Camera & FPS (640x480)**:
  - `CAP_DSHOW`: `15.00 FPS` (không đạt `>= 25 FPS`, kể cả với `MJPG`).
  - `CAP_MSMF` (mặc định Windows): `30.00 FPS` đơn lẻ; trong `app.py --dry-run` đạt trung bình `35.08 FPS`, tối đa `42.99 FPS`.
- **Giả định 2c (chỉ số điểm mốc MediaPipe FaceMesh)**: Đã đối chiếu trực tiếp với `mediapipe.solutions.face_mesh_connections`:
  - `EYE_MP_RIGHT` `[33, 160, 158, 133, 153, 144]` ⊂ `FACEMESH_RIGHT_EYE` (hợp lệ).
  - `EYE_MP_LEFT` `[362, 385, 387, 263, 373, 380]` ⊂ `FACEMESH_LEFT_EYE` (hợp lệ).
  - `MOUTH` `[78, 82, 13, 312, 308, 317, 14, 87]` ⊂ `FACEMESH_LIPS` (hợp lệ).
  - `GAZE_EYES` dùng `468` và `473` (tâm mống mắt phải/trái trong mô hình 478 điểm khi `refine_landmarks=True`).
- **Giả định 2a, 2b, 2d**: Cần người dùng ngồi trước camera thực hiện nháy mắt trái, quay/ngẩng/cúi đầu và xoay ±25° để xác nhận trực tiếp trên giao diện.

---

## Việc 4: Kiểm tra lỗi và rủi ro thực nghiệm

1. **Windows DPI Scale (`125%`)**: `SetProcessDpiAwareness(2)` trong `app.py` hoạt động đúng; `pyautogui.size()` trả về `1920x1200` (độ phân giải vật lý), không bị lệch tọa độ con trỏ.
2. **So sánh có / không CLAHE (`USE_CLAHE = True` vs `False`, 150 khung hình, 640x480, `CAP_MSMF`)**:
   - `USE_CLAHE = True`: `29.43 FPS`, `infer_mean = 6.90 ms` (`p95 = 10.75 ms`), `ear_std = 0.0412`, `mar_std = 0.0013`, `yaw_std = 1.348°`, `pitch_std = 1.236°`.
   - `USE_CLAHE = False`: `29.94 FPS`, `infer_mean = 7.97 ms` (`p95 = 11.21 ms`), `ear_std = 0.0479`, `mar_std = 0.0015`, `yaw_std = 1.908°`, `pitch_std = 1.384°`.
   - Nhận xét: Bật CLAHE chỉ giảm ~`0.51 FPS` nhưng giảm đáng kể độ dao động góc đầu (`yaw_std` từ `1.908°` xuống `1.348°`).
3. **CPU / RAM của tiến trình `app.py --dry-run`** (đo mẫu 20s bằng `tools/measure_perf.py`; chạy `--seconds 300` để lấy số liệu đủ 5 phút):
   - CPU (toàn hệ thống, 12 luồng): trung bình `7.08%`, tối đa `14.88%`.
   - RAM (Working Set): trung bình `284.3 MB`, tối đa `290.4 MB`.

---

## Chương 4 — Các bảng số liệu báo cáo

### Bảng 4.2: Độ chính xác nhận diện cử chỉ (55 cm, ánh sáng bình thường, 100 lần/cử chỉ)

| Cử chỉ | Số lần thực hiện | Nhận đúng (%) | Nhận nhầm (%) | Không nhận (%) |
|---|---:|---:|---:|---:|
| Nháy mắt trái (Click trái) | 100 | | | |
| Nháy mắt phải (Click phải) | 100 | | | |
| Nháy đúp mắt trái (Double-click) | 100 | | | |
| Mở miệng + ngẩng/cúi (Cuộn trang) | 100 | | | |
| Nhắm 2 mắt 2 s (Tạm dừng) | 100 | | | |
| Chớp mắt tự nhiên (Bỏ qua) | 100 | | | |

- **Tỷ lệ click nhầm khi đọc PDF 5 phút không chủ ý nháy**: `___` click/phút (chạy `python app.py --log pdf_5m.csv` rồi `python tools/analyze_csv.py pdf_5m.csv`).

### Bảng 4.3: Hiệu năng hệ thống

| Chỉ tiêu | Giá trị đo được | Ghi chú |
|---|---:|---|
| FPS trung bình | 35.08 FPS | Đo bằng `tools/measure_perf.py` (20s, 640x480, `CAP_MSMF`) |
| FPS tốt nhất | 42.99 FPS | Như trên |
| Thời gian suy luận MediaPipe trung bình | 7.91 ms | `p95 = 10.35 ms` |
| Mức sử dụng CPU | 7.08% (max 14.88%) | Trên CPU 12 luồng (mẫu 20s; chạy `--seconds 300` cho 5 phút) |
| Mức sử dụng RAM | 284.3 MB (max 290.4 MB) | Working Set của tiến trình `app.py` |
| Độ trễ End-to-End (ms) | | Không đo bằng code; dùng camera 240 FPS quay ngoài |

#### Hướng dẫn đo độ trễ End-to-End bằng video 240 FPS
1. Đặt điện thoại quay chế độ Slow-Motion **240 FPS** (1 khung hình = `4.17 ms`) sao cho khung hình bao quát cả **mắt/đầu người dùng** và **con trỏ chuột trên màn hình**.
2. Thực hiện thao tác dứt khoát (ví dụ: xoay đầu nhanh sang phải hoặc nháy mắt trái).
3. Đếm số khung hình $N$ từ lúc cử chỉ bắt đầu/hoàn tất trên khuôn mặt đến lúc con trỏ/click phản hồi trên màn hình.
4. Tính độ trễ: $\text{Latency (ms)} = N \times \frac{1000}{240} \approx N \times 4.17\text{ ms}$. Lặp lại 10 lần để lấy trung bình và độ lệch chuẩn.

### Bảng 4.4: Độ ổn định con trỏ khi giữ đầu cố định 10 giây (1920x1080)

> Chạy `python tools/measure_jitter_3modes.py --seconds 10` khi giữ đầu cố định hoàn toàn để điền các ô dưới đây.

| Chế độ lọc | Độ lệch chuẩn X (px) | Độ lệch chuẩn Y (px) |
|---|---:|---:|
| Thô (không lọc) | | |
| Trung bình trượt (W=5) | | |
| Bộ lọc kết hợp (Savitzky-Golay + 1€) | | |

### Bảng 4.5: Đánh giá theo 5 điều kiện khoảng cách và ánh sáng

> Với mỗi điều kiện, chạy `python app.py --log cond_X.csv` rồi `python tools/analyze_csv.py cond_X.csv`.

| Điều kiện | Tỷ lệ phát hiện khuôn mặt (%) | FPS trung bình | EAR TB (mở) | Ghi chú |
|---|---:|---:|---:|---|
| 40 cm, ánh sáng chuẩn | | | | |
| 60 cm, ánh sáng chuẩn | | | | |
| 80 cm, ánh sáng chuẩn | | | | |
| 60 cm, ánh sáng yếu | | | | |
| 60 cm, ngược sáng | | | | |
