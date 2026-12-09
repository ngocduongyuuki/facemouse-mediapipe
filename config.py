"""Hằng số và giá trị mặc định của hệ thống.

Nhãn nguồn của từng tham số:
  [BC]  = có trong báo cáo.
  [RS]  = đến từ phần rà soát đã kiểm chứng (tài liệu chính thức / sửa lỗi đã thống nhất).
  [CHƯA XÁC NHẬN] = tham số bắt buộc phải có để chạy nhưng báo cáo chưa quy định;
                    chỉ là giá trị khởi đầu, nhóm phải đo, chỉnh rồi ghi vào báo cáo.
"""

# ---- Camera và tiền xử lý ----
CAMERA_INDEX = 0             # [BC] cv2.VideoCapture(0)
FRAME_W, FRAME_H = 640, 480  # [BC]
CAMERA_BUFFER = 1            # [RS] giảm bộ đệm camera để giảm trễ
USE_CLAHE = True             # [BC] CLAHE trên kênh L; đặt False để so sánh có/không CLAHE
CLAHE_CLIP = 2.0             # [BC]
CLAHE_TILE = (8, 8)          # [BC]

# ---- MediaPipe (API Legacy, xem README) ----
FACE_MESH = dict(            # [BC]
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

# ---- Giá trị mặc định hồ sơ người dùng (Bảng 3.2) ----
DEFAULTS = {                 # [BC]
    "neutral_yaw": 0.0,
    "neutral_pitch": 0.0,
    "ear_threshold": 0.20,
    "mar_threshold": 0.55,
    "sensitivity": 1.25,
    "smoothing_factor": 0.35,
    "yaw_max": 18.0,
    "pitch_max": 14.0,
    "dwell_time": 0.25,
    "gaze_alpha": 0.30,
}

# ---- Hiệu chỉnh (mục 4.2 và 3.5) ----
CALIB_NEUTRAL_S = 3.0        # [BC]
CALIB_EAR_OPEN_S = 2.0       # [BC]
CALIB_EAR_CLOSE_S = 2.0      # [BC]
CALIB_MAR_S = 3.0            # [BC]
TAU_EAR_FACTOR = 0.65        # [BC] tau_EAR = 0.65 * EAR_open
TAU_MAR_FRACTION = 0.5       # [CHƯA XÁC NHẬN] báo cáo chưa nêu công thức tau_MAR: baseline + 0.5*(đỉnh - baseline)
TAU_MAR_MIN_RISE = 0.05      # [CHƯA XÁC NHẬN] nếu mở miệng tăng MAR ít hơn mức này thì giữ ngưỡng cũ

# ---- Cử chỉ (Bảng 3.1) ----
WINK_OTHER_MARGIN = 0.05     # [BC] mắt kia phải > tau + 0.05
WINK_MAX_S = 0.60            # [BC] nháy hợp lệ 0.25 s - 0.60 s (0.25 s = dwell_time)
DOUBLE_GAP_S = 0.50          # [BC] hai lần nháy trái cách nhau <= 0.50 s (xem README về cách đo)
SCROLL_HOLD_S = 0.30         # [BC] mở miệng > 0.30 s mới cuộn
BOTH_CLOSED_IGNORE_S = 0.8   # [BC] nhắm 2 mắt < 0.8 s: bỏ qua
PAUSE_HOLD_S = 2.0           # [BC] mục 3.5: nhắm 2 mắt 2 s để tạm dừng
DOUBLE_CLICK_ENABLED = True  # [RS] False = click trái thực hiện ngay, không chờ nháy đúp
FREEZE_AFTER_REOPEN_S = 0.15  # [CHƯA XÁC NHẬN] giữ con trỏ sau khi mở mắt/khép miệng (rà soát nêu cơ chế, chưa nêu số ms)
SCROLL_DEADZONE = 0.15       # [CHƯA XÁC NHẬN] mức ngẩng/cúi (chuẩn hóa) để bắt đầu cuộn
SCROLL_STEP = 3              # [CHƯA XÁC NHẬN] số nấc cuộn mỗi lần
SCROLL_INTERVAL_S = 0.05     # [CHƯA XÁC NHẬN] khoảng cách giữa hai lần cuộn
DEADZONE = 0.03              # [CHƯA XÁC NHẬN] "vùng chết" khi di chuyển (Bảng 3.1), theo vector chuẩn hóa

# ---- Ánh xạ con trỏ ----
GAZE_GAIN = 3.0              # [CHƯA XÁC NHẬN] độ lệch mống mắt thô nhỏ, cần khuếch đại về [-1, 1]
# Ảnh được lật gương trước khi suy luận. Giả định: mắt trái của NGƯỜI DÙNG là bộ điểm "mắt phải" (33...) của MediaPipe.
USER_LEFT_IS_MP_RIGHT = True  # [CHƯA XÁC NHẬN] nếu nháy trái lại hiện ở ear_r, đổi thành False

# ---- Bộ lọc ----
SAVGOL_WINDOW = 5            # [BC]
SAVGOL_POLY = 2              # [BC]
ONE_EURO_BETA = 0.007        # [CHƯA XÁC NHẬN] hệ số tốc độ của bộ lọc 1€ (tinh chỉnh theo quy trình 2 bước của tác giả)


def one_euro_mincutoff(smoothing_factor):
    """[CHƯA XÁC NHẬN] Quy đổi thanh trượt 'làm mượt' (0..1, Bảng 3.2) sang mincutoff (Hz)."""
    return 0.1 + 2.0 * (1.0 - float(smoothing_factor))


# ---- An toàn thao tác chuột ----
FAILSAFE = True              # [RS] chạm góc màn hình sẽ dừng điều khiển (không tắt FAILSAFE)

# ---- Luồng video ----
JPEG_QUALITY = 70            # [CHƯA XÁC NHẬN]

# ---- Máy chủ ----
HOST, PORT = "127.0.0.1", 5000    # [BC]
DB_FILE = "face_mouse_config.db"  # [BC]
