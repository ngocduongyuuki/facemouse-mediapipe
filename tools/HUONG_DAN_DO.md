# Hướng dẫn đo đạc số liệu thực nghiệm (Chương 4)

Chạy toàn bộ các lệnh dưới đây tại thư mục `facemouse-mediapipe-main/` (đã kích hoạt hoặc gọi qua `.\.venv\Scripts\python.exe`).

---

## 1. Đo hiệu năng hệ thống 5 phút (Bảng 4.3)
Ngồi bình thường trước webcam trong 5 phút (chế độ `--dry-run`, không điều khiển chuột thật):

```powershell
.\.venv\Scripts\python.exe tools\measure_perf.py --seconds 300 --out-json tools\perf_5min.json --out-csv tools\perf_5min.csv
```

Kết quả ghi nhận: **FPS trung bình/tốt nhất**, **Infer (ms)**, **E2E nội bộ (ms)**, **% CPU**, **RAM (MB)**.  
*(Độ trễ End-to-End vật lý Camera → Màn hình đo bằng quay slow-motion 240 FPS theo hướng dẫn trong `RESULTS.md`.)*

---

## 2. Đo độ ổn định con trỏ 3 chế độ lọc trong 10 giây (Bảng 4.4)
Giữ đầu cố định hoàn toàn nhìn thẳng vào tâm màn hình trong 10 giây:

```powershell
.\.venv\Scripts\python.exe tools\measure_jitter_3modes.py --seconds 10 --out-json tools\jitter_3modes.json --out-csv tools\jitter_3modes.csv
```

Kết quả ghi nhận: **Độ lệch chuẩn X, Y (px)**, **% khung con trỏ đổi chỗ** và **bước nhảy lớn nhất** cho 4 chế độ chạy song song trên cùng khung hình: Thô, Trung bình trượt (`W=5`), Hệ cũ (`SG + vùng chết cứng + 1€ trên pixel`), Hệ mới (`PnP 50 điểm + 1€ trên góc + vùng chết mềm`). Nên hiệu chỉnh trên web trước để có `head_model.npy`.

---

## 3. Đánh giá độ chính xác cử chỉ 100 lần/cử chỉ (Bảng 4.2)
Ngồi cách webcam ~55 cm, ánh sáng bình thường. Nên hiệu chỉnh 10 giây trên giao diện web (`app.py`) và lưu hồ sơ `default` trước khi đo:

```powershell
.\.venv\Scripts\python.exe tools\evaluate_gestures.py --trials 100 --out-json tools\gestures_100.json --out-csv tools\gestures_100.csv
```

- Có thể test từng cử chỉ riêng bằng `--gesture left_click` (hoặc `right_click`, `double_click`, `scroll`, `pause`, `blink_ignore`).
- Muốn thử nhanh trước, đổi `--trials 10`.

---

## 4. Đánh giá 5 điều kiện khoảng cách & ánh sáng (Bảng 4.5)
Với mỗi điều kiện, chạy `app.py --dry-run --log ...` khoảng 30–60 giây rồi bấm `Ctrl+C` để dừng và phân tích bằng `analyze_csv.py`:

```powershell
# (a) 40 cm, ánh sáng chuẩn
.\.venv\Scripts\python.exe app.py --dry-run --log tools\cond_40cm.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\cond_40cm.csv

# (b) 60 cm, ánh sáng chuẩn
.\.venv\Scripts\python.exe app.py --dry-run --log tools\cond_60cm.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\cond_60cm.csv

# (c) 80 cm, ánh sáng chuẩn
.\.venv\Scripts\python.exe app.py --dry-run --log tools\cond_80cm.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\cond_80cm.csv

# (d) 60 cm, ánh sáng yếu
.\.venv\Scripts\python.exe app.py --dry-run --log tools\cond_lowlight.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\cond_lowlight.csv

# (e) 60 cm, ngược sáng
.\.venv\Scripts\python.exe app.py --dry-run --log tools\cond_backlight.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\cond_backlight.csv
```

## 5. Đo tỷ lệ click nhầm khi đọc PDF 5 phút (Bảng 4.2 mở rộng)
```powershell
.\.venv\Scripts\python.exe app.py --dry-run --log tools\pdf_5m.csv
.\.venv\Scripts\python.exe tools\analyze_csv.py tools\pdf_5m.csv
```
