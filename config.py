"""Trung tâm cấu hình của hệ thống FaceMouse (điều khiển chuột bằng cử chỉ khuôn mặt).
Chứa toàn bộ tham số camera, MediaPipe, bộ lọc khử rung, ngưỡng cử chỉ, tăng tốc thích nghi
và cấu hình máy chủ Flask để dễ giải thích và tinh chỉnh khi thực nghiệm/vấn đáp.

Nhãn nguồn của từng tham số:
  [BC]  = có trong báo cáo.
  [RS]  = đến từ phần rà soát đã kiểm chứng (tài liệu chính thức / sửa lỗi đã thống nhất).
  [CHƯA XÁC NHẬN] = tham số bắt buộc phải có để chạy nhưng báo cáo chưa quy định;
                    chỉ là giá trị khởi đầu, nhóm phải đo, chỉnh rồi ghi vào báo cáo.
  [ĐO 25/12] = đã đo/mô phỏng trên webcam thật ngày 25/12/2026 (xem CHANGES.md mục 5).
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
    "dwell_time": 0.10,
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
WINK_OTHER_MARGIN = 0.005    # [BC] mắt kia phải > tau + margin (nới nhẹ để tránh nheo mắt kia làm trượt wink)
WINK_MAX_S = 0.75            # [BC] nháy hợp lệ dwell_time - 0.75 s (nới rộng khi nháy thật)
WINK_DIFF_MIN = 0.025        # [CHƯA XÁC NHẬN] chênh lệch tối thiểu (other_ear - ear_wink) phân biệt nháy 1 mắt với chớp 2 mắt
WINK_HOLD_OTHER_TOL = 0.04   # [CHƯA XÁC NHẬN] khi đang nháy, cho phép mắt kia nheo nhẹ xuống tới tau - 0.04 nếu vẫn rõ chênh lệch
WINK_RELEASE_HYST = 0.01     # [CHƯA XÁC NHẬN] độ trễ nhả mí tránh cắt đứt nhịp nháy khi EAR dao động sát tau
DOUBLE_GAP_S = 0.50          # [BC] hai lần nháy trái cách nhau <= 0.50 s (xem README về cách đo)
SCROLL_HOLD_S = 0.30         # [BC] mở miệng > 0.30 s mới cuộn
BOTH_CLOSED_IGNORE_S = 0.8   # [BC] nhắm 2 mắt < 0.8 s: bỏ qua
PAUSE_BY_EYES_ENABLED = False # [CHƯA XÁC NHẬN] tắt pause chỉ bằng nhắm mắt
MOUTH_PAUSE_ENABLED = False  # [CHƯA XÁC NHẬN] tắt pause chỉ bằng há miệng
MOUTH_PAUSE_HOLD_S = 1.5     # [CHƯA XÁC NHẬN] dùng khi bật lại MOUTH_PAUSE_ENABLED
PAUSE_COMBO_ENABLED = True   # [CHƯA XÁC NHẬN] pause = nhắm 2 mắt trước rồi há miệng
COMBO_EYES_FIRST_S = 0.20    # [CHƯA XÁC NHẬN] mắt nhắm trước miệng ít nhất 0.20 s
COMBO_HOLD_S = 1.0           # [CHƯA XÁC NHẬN] giữ cử chỉ 1.0 s thì bật/tắt
WINK_DEEP_FACTOR = 0.80      # [CHƯA XÁC NHẬN] nháy hợp lệ khi EAR có lúc < 0.80 * tau
EAR_RATIO_WIN_S = 10.0       # [CHƯA XÁC NHẬN] cửa sổ đo độ mở từng mắt để chia ngưỡng trái/phải
EAR_RATIO_MIN_S = 3.0        # [CHƯA XÁC NHẬN] cần đủ 3 s dữ liệu mới dùng tỉ lệ đo được
BLINK_TAIL_S = 0.20          # [CHƯA XÁC NHẬN] bỏ qua nháy ngay sau cái chớp 2 mắt
PAUSE_HOLD_S = 3.5           # [CHƯA XÁC NHẬN] dự phòng khi bật lại PAUSE_BY_EYES_ENABLED
PAUSE_DEEP_FACTOR = 0.70     # [CHƯA XÁC NHẬN] cả 2 mắt phải tụt sâu < 0.70 * tau_EAR mới tính nhắm chặt pause
DOUBLE_CLICK_ENABLED = True  # [RS] False = click trái thực hiện ngay, không chờ nháy đúp
LEFT_CLICK_INSTANT = True    # [CHƯA XÁC NHẬN] click trái ngay khi mở mắt; nháy lần 2 kịp thì gửi thêm 1 click thành nháy đúp
FREEZE_AFTER_REOPEN_S = 0.04  # [CHƯA XÁC NHẬN] nhả con trỏ mượt gần như tức thì sau khi mở mắt/khép miệng
SCROLL_DEADZONE = 0.15       # [CHƯA XÁC NHẬN] mức ngẩng/cúi (chuẩn hóa) để bắt đầu cuộn
SCROLL_STEP = 1              # [CHƯA XÁC NHẬN] số nấc lăn chuột mỗi lần cuộn
SCROLL_INTERVAL_S = 0.10     # [CHƯA XÁC NHẬN] khoảng cách giữa hai lần cuộn (~10 nấc/giây)
SCROLL_WHEEL_DELTA = 120     # [RS] 1 nấc lăn chuột trên Windows = 120 đơn vị (WHEEL_DELTA)
# "Vùng chết" khi di chuyển (Bảng 3.1). [ĐO 25/12] Đổi từ vùng chết CỨNG (DEADZONE=0.015: chờ lệch đủ rồi nhảy cả bước
# ~20 px -> giật bậc thang) sang vùng chết MỀM hình elip (filters.SoftDeadzone2D), đơn vị = vector con trỏ chuẩn hóa C.
# Trục dọc rộng hơn vì pitch nhiễu gấp ~2 lần yaw (đo trên webcam thật).
LEASH_RX = 0.018             # [ĐO 26/12] ~23 px ngang ở 1920 px, sensitivity 1.35
LEASH_RY = 0.030             # [ĐO 26/12] ~22 px dọc ở 1080 px, sensitivity 1.35
LEASH_LOCK_AFTER_S = 0.35    # [ĐO 25/12] con trỏ đứng yên >= 0.35 s -> khóa dừng (nới vùng chết) để ghim vào mục tiêu
LEASH_LOCK_GAIN = 1.8        # [ĐO 25/12] hệ số nới bán kính khi khóa dừng; 1.0 = tắt khóa dừng
LEASH_UNLOCK_S = 0.20        # [ĐO 25/12] thời gian thu bán kính về 1x khi bắt đầu di chuyển
CURSOR_HOLD_MODE = "gate"    # [ĐO 26/12] "gate" = khóa theo vận tốc (MotionGate); "leash" = vùng chết mềm cũ
GATE_MOVE_DEG = 0.5          # [ĐO 26/12] đầu phải lệch > 0.5° so với lúc khóa...
GATE_MOVE_SPEED = 2.6        # [ĐO 26/12] ...và nhanh > 2.6°/s thì con trỏ mới đi
GATE_STOP_SPEED = 1.0        # [ĐO 26/12] chậm hơn 1.0°/s...
GATE_STOP_S = 0.20           # [ĐO 26/12] ...liên tục 0.2 s thì khóa lại
GATE_WIN_S = 0.25            # [ĐO 26/12] cửa sổ đo vận tốc
GATE_OFFSET_TAU_S = 2.0      # [ĐO 26/12] trả dần độ lệch do trôi về 0 khi đang đi
GATE_REARM_S = 0.8           # [ĐO 26/12] trong 0.8 s sau khi vừa dừng...
GATE_REARM_DEG = 0.35        # [ĐO 26/12] ...chỉ cần lệch > 0.35°...
GATE_REARM_SPEED = 1.8       # [ĐO 26/12] ...và nhanh > 1.8°/s là đi tiếp (chỉnh tinh dễ hơn)

# ---- Ước lượng tư thế đầu ----
# "rigid": PnP SQPNP trên 50 điểm xương cứng + mô hình 3D cá nhân (geometry.head_pose_rigid). [ĐO 25/12] nhiễu
#          giảm ~2.2 lần so với PnP 6 điểm và không còn cú nhảy 10-16 độ khi nháy mắt/há miệng.
# "pnp6":  PnP 6 điểm như báo cáo mục 3.3.2 (giữ lại để so sánh và cho ảnh tổng hợp trong tests).
HEAD_POSE_METHOD = "rigid"
HEAD_MODEL_FILE = "head_model.npy"  # mô hình 3D cá nhân, ghi lại mỗi lần hiệu chỉnh; xóa file để dựng lại
HEAD_MODEL_BOOT_FRAMES = 15  # chưa có file mô hình: gom 15 khung đầu tiên có mặt để dựng tạm (nên hiệu chỉnh lại)
RIGID_POSE_SCALE = 1.7       # [ĐO 25/12] quy về thang độ của PnP 6 điểm (hồi quy yaw: 1/0.58) để yaw_max/độ nhạy giữ cảm giác cũ
# Bộ lọc 1€ áp lên GÓC ĐẦU (độ), không phải lên pixel. Trước đây 1€ áp trên pixel với beta=0.03 nên nhiễu
# (vài nghìn px/s) đẩy tần số cắt lên ~20 Hz -> bộ lọc gần như không lọc gì.
POSE_ONE_EURO_BETA = 0.05    # [ĐO 26/12] đơn vị 1/(độ/s)
POSE_ONE_EURO_DCUTOFF = 1.0  # [ĐO 25/12] Hz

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
# 2 hằng số dưới là của 1€ trên PIXEL (hệ cũ). vision.py không còn dùng; chỉ tools/measure_jitter_3modes.py dùng
# để tái hiện "Hệ cũ" khi so sánh. Hệ hiện tại dùng POSE_ONE_EURO_BETA / POSE_ONE_EURO_DCUTOFF ở trên.
ONE_EURO_BETA = 0.03         # [CHƯA XÁC NHẬN] (hệ cũ)
ONE_EURO_DCUTOFF = 0.5       # [CHƯA XÁC NHẬN] (hệ cũ)


def one_euro_mincutoff(smoothing_factor):
    """Quy đổi thanh trượt 'làm mượt' (smoothing_factor ∈ [0, 1]) sang tần số cắt mincutoff (Hz).
    Công thức: 0.15 + 1.0 * (1 - smoothing_factor). Đầu ra: mincutoff dùng cho hệ cũ (1€ trên pixel). [CHƯA XÁC NHẬN]"""
    return 0.15 + 1.0 * (1.0 - float(smoothing_factor))


def pose_mincutoff(smoothing_factor):
    """Quy đổi thanh trượt 'làm mượt' (smoothing_factor ∈ [0, 1]) sang tần số cắt mincutoff (Hz) cho góc đầu.
    Công thức: 0.10 + 0.45 * (1 - smoothing_factor) (mặc định 0.55 -> 0.30 Hz). [ĐO 26/12]"""
    return 0.10 + 0.45 * (1.0 - float(smoothing_factor))


# ---- An toàn thao tác chuột ----
FAILSAFE = True              # [RS] chạm góc màn hình sẽ dừng điều khiển (không tắt FAILSAFE)
CORNER_MARGIN_PX = 3         # [CHƯA XÁC NHẬN] con trỏ luôn cách 4 góc màn hình 3 px
MOUSE_SMOOTH_HZ = 120        # [CHƯA XÁC NHẬN] tần số luồng nội suy con trỏ nền EMA/Lerp (SetCursorPos)
MOUSE_LERP_ALPHA = 0.35      # [CHƯA XÁC NHẬN] hệ số EMA/Lerp mỗi bước nội suy 120 Hz

# ---- Tự động giảm tốc khi quay đầu chậm (Adaptive Pointer Acceleration) ----
ADAPTIVE_ACCEL_ENABLED = True  # [CHƯA XÁC NHẬN] bật giảm tốc thích nghi khi quay đầu chậm
ACCEL_SLOW_SPEED = 2.0         # [CHƯA XÁC NHẬN] độ/giây: <= mức này dùng hệ số ACCEL_MIN_FACTOR
ACCEL_FAST_SPEED = 18.0        # [CHƯA XÁC NHẬN] độ/giây: >= mức này trả về tốc độ 1.0x bình thường
ACCEL_MIN_FACTOR = 0.35        # [CHƯA XÁC NHẬN] hệ số làm chậm tối thiểu khi ngắm nút nhỏ (0.35x)

# ---- Luồng video ----
JPEG_QUALITY = 55            # [CHƯA XÁC NHẬN] hạ từ 70 -> 55 để luồng MJPEG nhẹ hơn, ít nghẽn trình duyệt

# ---- Máy chủ ----
HOST, PORT = "127.0.0.1", 5000    # [BC]
DB_FILE = "face_mouse_config.db"  # [BC]
