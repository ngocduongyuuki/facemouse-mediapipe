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
    "ear_threshold": 0.18,
    "mar_threshold": 0.55,
    "sensitivity": 1.35,
    "smoothing_factor": 0.55,
    "yaw_max": 18.0,
    "pitch_max": 14.0,
    "dwell_time": 0.18,
    "gaze_alpha": 0.0,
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
WINK_OTHER_MARGIN = 0.02     # [BC] mắt kia phải > tau + margin (nới nhẹ để tránh nheo mắt kia làm trượt wink)
WINK_MAX_S = 0.75            # [BC] nháy hợp lệ dwell_time - 0.75 s (nới rộng khi nháy thật)
WINK_DIFF_MIN = 0.04         # [CHƯA XÁC NHẬN] chênh lệch tối thiểu (other_ear - ear_wink) phân biệt nháy 1 mắt với chớp 2 mắt
WINK_HOLD_OTHER_TOL = 0.02   # [CHƯA XÁC NHẬN] khi đang nháy, cho phép mắt kia nheo nhẹ xuống tới tau - 0.02 nếu vẫn rõ chênh lệch
WINK_RELEASE_HYST = 0.01     # [CHƯA XÁC NHẬN] độ trễ nhả mí tránh cắt đứt nhịp nháy khi EAR dao động sát tau
DOUBLE_GAP_S = 0.50          # [BC] hai lần nháy trái cách nhau <= 0.50 s (xem README về cách đo)
SCROLL_HOLD_S = 0.30         # [BC] mở miệng > 0.30 s mới cuộn
BOTH_CLOSED_IGNORE_S = 0.8   # [BC] nhắm 2 mắt < 0.8 s: bỏ qua
PAUSE_BY_EYES_ENABLED = True # [CHƯA XÁC NHẬN] đặt False để chỉ bật/tắt bằng nút web
PAUSE_HOLD_S = 3.5           # [CHƯA XÁC NHẬN] tăng từ 2.0 s -> 3.5 s tránh tự tắt oan khi dùng
PAUSE_DEEP_FACTOR = 0.70     # [CHƯA XÁC NHẬN] cả 2 mắt phải tụt sâu < 0.70 * tau_EAR mới tính nhắm chặt pause
DOUBLE_CLICK_ENABLED = True  # [RS] False = click trái thực hiện ngay, không chờ nháy đúp
FREEZE_AFTER_REOPEN_S = 0.05  # [CHƯA XÁC NHẬN] giữ con trỏ ngắn sau khi mở mắt/khép miệng (trước: 0.15 s gây khựng)
SCROLL_DEADZONE = 0.15       # [CHƯA XÁC NHẬN] mức ngẩng/cúi (chuẩn hóa) để bắt đầu cuộn
SCROLL_STEP = 3              # [CHƯA XÁC NHẬN] số nấc cuộn mỗi lần
SCROLL_INTERVAL_S = 0.05     # [CHƯA XÁC NHẬN] khoảng cách giữa hai lần cuộn
DEADZONE = 0.015             # [CHƯA XÁC NHẬN] "vùng chết" khi di chuyển (Bảng 3.1), theo vector chuẩn hóa (~15-19 px)

# ---- Ánh xạ con trỏ ----
GAZE_GAIN = 1.0              # [CHƯA XÁC NHẬN] đặt 1.0 khi chạy thuần Head Pose (gaze_alpha=0.0)
GAZE_Y_SCALE = 1.0           # [CHƯA XÁC NHẬN] tỷ lệ trục dọc khi chạy thuần Head Pose
CURSOR_GAMMA = 1.0           # [CHƯA XÁC NHẬN] tuyến tính để tránh cảm giác giựt/tăng tốc bất thường
PRE_WINK_FREEZE_MARGIN = 0.0    # [CHƯA XÁC NHẬN] 0 = tắt khóa sớm tránh mắt mở nhỏ gây khựng con trỏ
# Ảnh được lật gương trước khi suy luận. Giả định: mắt trái của NGƯỜI DÙNG là bộ điểm "mắt phải" (33...) của MediaPipe.
USER_LEFT_IS_MP_RIGHT = True  # [CHƯA XÁC NHẬN] nếu nháy trái lại hiện ở ear_r, đổi thành False

# ---- Bộ lọc ----
SAVGOL_WINDOW = 5            # [BC]
SAVGOL_POLY = 2              # [BC]
SAVGOL_GAZE_WINDOW = 3       # [CHƯA XÁC NHẬN] cửa sổ ngắn riêng cho gx, gy để giảm trễ khi đảo mắt nhanh
SAVGOL_GAZE_POLY = 1         # [CHƯA XÁC NHẬN] bậc 1 cho cửa sổ 3 khung của gaze
ONE_EURO_BETA = 0.03         # [CHƯA XÁC NHẬN] hệ số tốc độ êm cho thuần Head Pose
ONE_EURO_DCUTOFF = 0.5       # [CHƯA XÁC NHẬN] tần số cắt đạo hàm cân bằng cho Head Pose (std_ratio ~0.34 < 0.50)


def one_euro_mincutoff(smoothing_factor):
    """[CHƯA XÁC NHẬN] Quy đổi thanh trượt 'làm mượt' (0..1, Bảng 3.2) sang mincutoff (Hz)."""
    return 0.15 + 1.0 * (1.0 - float(smoothing_factor))


# ---- An toàn thao tác chuột ----
FAILSAFE = True              # [RS] chạm góc màn hình sẽ dừng điều khiển (không tắt FAILSAFE)
MOUSE_SMOOTH_HZ = 120        # [CHƯA XÁC NHẬN] tần số luồng nội suy con trỏ nền EMA/Lerp (SetCursorPos)
MOUSE_LERP_ALPHA = 0.35      # [CHƯA XÁC NHẬN] hệ số EMA/Lerp mỗi bước nội suy 120 Hz

# ---- Luồng video ----
JPEG_QUALITY = 55            # [CHƯA XÁC NHẬN] hạ từ 70 -> 55 để luồng MJPEG nhẹ hơn, ít nghẽn trình duyệt

# ---- Máy chủ ----
HOST, PORT = "127.0.0.1", 5000    # [BC]
DB_FILE = "face_mouse_config.db"  # [BC]
