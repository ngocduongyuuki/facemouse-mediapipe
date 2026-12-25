# Điều khiển chuột bằng cử chỉ khuôn mặt (bản chạy thử local)

Chỉ triển khai nội dung đã có trong báo cáo và các sửa đã rà soát. Mỗi tham số trong `config.py` có nhãn nguồn:
`[BC]` báo cáo, `[RS]` rà soát đã kiểm chứng, `[CHƯA XÁC NHẬN]` giá trị khởi đầu nhóm phải đo và chỉnh.

## Chạy
Cần Python 3.12 (bản `mediapipe==0.10.21` có wheel cho 3.12; Python 3.13 không có bản này).

    python -m venv .venv && .venv\Scripts\activate      (Windows)
    pip install -r requirements.txt
    python app.py                    # mở http://127.0.0.1:5000
    python app.py --dry-run          # không điều khiển chuột thật (an toàn khi thử giao diện)
    python app.py --log run1.csv     # ghi CSV từng khung: fps, infer_ms, EAR, MAR, cử chỉ (dùng cho Chương 4)

Kiểm thử logic (không cần camera): `python tests/test_logic.py`

## Cấu trúc
- `config.py` hằng số, mặc định, nhãn nguồn
- `geometry.py` EAR, MAR, solvePnP + Rodrigues, hướng nhìn, ánh xạ màn hình
- `filters.py` bộ lọc 1€ và Savitzky-Golay (điểm cuối cửa sổ)
- `gestures.py` máy trạng thái cử chỉ (Bảng 3.1)
- `vision.py` luồng camera, MediaPipe, hiệu chỉnh, điều khiển chuột
- `db.py` SQLite `user_profiles` (Bảng 3.2); `app.py` Flask (Bảng 2.2); `templates/index.html` giao diện tối giản

## Các điểm đã sửa theo rà soát
PyAutoGUI `PAUSE=0` và giữ `FAILSAFE=True` (chạm góc màn hình sẽ tắt điều khiển); bộ lọc 1€ thay "Adaptive EMA"; Savitzky-Golay lấy điểm cuối cửa sổ; đóng băng con trỏ khi đang nháy, đang mở miệng và `FREEZE_AFTER_REOPEN_S` sau đó; `use_reloader=False`; DPI-aware; `CAP_DSHOW` và buffer camera = 1; góc Euler bằng `RQDecomp3x3`; `DOUBLE_CLICK_ENABLED` để tắt chờ nháy đúp.

## Việc nhóm cần xác nhận khi chạy thật (suy luận, chưa đo)
1. Nháy mắt trái có hiện ở `EAR trái` không; nếu ngược, đổi `USER_LEFT_IS_MP_RIGHT`.
2. Quay đầu sang phải thì con trỏ đi sang phải không; ngẩng/cúi đúng chiều không (dấu `YAW_SIGN`, `PITCH_SIGN` trong `geometry.py`; mới kiểm bằng ảnh tổng hợp).
3. Chỉ số điểm mốc mắt/miệng, tọa độ mô hình 3D PnP, `GAZE_GAIN`, `LEASH_RX/LEASH_RY` (vùng chết mềm), `SCROLL_*`, công thức tau_MAR: nhìn lớp phủ xanh trên video và chỉnh.
4. Thời gian nháy đúp được đo từ lúc lần nháy 1 kết thúc đến lúc lần nháy 2 bắt đầu (báo cáo chưa nêu rõ); click đơn vì vậy trễ thêm tối đa 0,5 s.
5. Từ 25/12/2026 tư thế đầu dùng PnP 50 điểm cứng + mô hình 3D cá nhân (`head_model.npy`, dựng khi hiệu chỉnh). **Lần đầu chạy, hoặc khi đổi người dùng: hiệu chỉnh 10 giây rồi lưu hồ sơ.** Chi tiết xem `CHANGES.md` mục 5.

Giao diện chỉ gồm chức năng báo cáo mô tả (mục 3.4b); phần trình bày để chỉnh sau.
