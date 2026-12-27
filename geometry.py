"""Mô-đun hình học khuôn mặt của hệ thống FaceMouse.
Trích xuất đặc trưng EAR/MAR, ước lượng tư thế đầu 3D (PnP 6 điểm & 50 điểm xương cứng),
tính vector hướng nhìn mống mắt và ánh xạ sang tọa độ pixel trên màn hình.

Quy ước đầu ra (đã kiểm bằng ảnh tổng hợp trong tests/test_logic.py):
  yaw   > 0: mũi dịch sang PHẢI trên ảnh đã lật gương (con trỏ đi sang phải)
  pitch > 0: mũi dịch XUỐNG trên ảnh (cúi xuống)
"""
import math
import numpy as np
import cv2

import config

# 6 điểm PnP theo báo cáo mục 3.3.2: mũi 1, cằm 152, khóe mắt ngoài 33 và 263, khóe miệng 61 và 291.
PNP_IDX = [1, 152, 33, 263, 61, 291]
# Mô hình 3D chuẩn (mm) trong hệ camera: x phải, y xuống, z ra xa camera. [CHƯA XÁC NHẬN] tọa độ phổ biến, không phải của riêng ai.
# Điểm 33 và 61 nằm bên trái ảnh, 263 và 291 nằm bên phải ảnh.
MODEL_3D = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 63.6, 12.5],
    [-43.3, -32.7, 26.0],
    [43.3, -32.7, 26.0],
    [-28.9, 28.9, 24.1],
    [28.9, 28.9, 24.1],
], dtype=np.float64)

# [CHƯA XÁC NHẬN] Chỉ số điểm mốc mắt/miệng thường dùng với Face Mesh; kiểm tra bằng lớp phủ trên giao diện.
# Thứ tự P1..P6: P1, P4 là hai khóe mắt; (P2,P6) và (P3,P5) là các cặp mí trên/dưới.
EYE_MP_RIGHT = [33, 160, 158, 133, 153, 144]
EYE_MP_LEFT = [362, 385, 387, 263, 373, 380]
# Thứ tự M1..M8: M1, M5 là hai khóe; cặp (M2,M8), (M3,M7), (M4,M6).
MOUTH = [78, 82, 13, 312, 308, 317, 14, 87]
# Hướng nhìn: (khóe A, khóe B, mí trên, mí dưới, tâm mống mắt)
GAZE_EYES = [(33, 133, 159, 145, 468), (263, 362, 386, 374, 473)]
IRIS_IDX = list(range(468, 478))


def user_eye_indices():
    """Trả về cặp danh sách chỉ số (mắt trái người dùng, mắt phải người dùng) theo cờ lật gương."""
    if config.USER_LEFT_IS_MP_RIGHT:
        return EYE_MP_RIGHT, EYE_MP_LEFT
    return EYE_MP_LEFT, EYE_MP_RIGHT


def ear(px, idx):
    """Tính tỷ số khung mắt EAR (Eye Aspect Ratio) theo Công thức (2.2) để phát hiện nhắm/nháy mắt.
    Đầu vào: px (mảng tọa độ 478x3 pixel), idx (6 chỉ số viền mắt). Đầu ra: float EAR."""
    a = px[idx, :2]
    return float((np.linalg.norm(a[1] - a[5]) + np.linalg.norm(a[2] - a[4]))
                 / (2.0 * np.linalg.norm(a[0] - a[3]) + 1e-9))


def mar(px):
    """Tính tỷ số khung miệng MAR (Mouth Aspect Ratio) theo Công thức (2.3) để phát hiện há miệng.
    Đầu vào: px (mảng tọa độ 478x3 pixel). Đầu ra: float MAR."""
    m = px[MOUTH, :2]
    return float((np.linalg.norm(m[1] - m[7]) + np.linalg.norm(m[2] - m[6]) + np.linalg.norm(m[3] - m[5]))
                 / (3.0 * np.linalg.norm(m[0] - m[4]) + 1e-9))


def _wrap(a):
    """Chuẩn hóa góc Euler (độ) về dải [-180, 180) để tránh nhảy biên ±360°."""
    return (a + 180.0) % 360.0 - 180.0


def head_pose(px, w, h):
    """Ước lượng tư thế đầu bằng PnP 6 điểm (solvePnP ITERATIVE + Rodrigues + RQDecomp3x3).
    Đầu vào: px (478x3), kích thước khung (w, h). Đầu ra: (yaw, pitch) theo độ hoặc None."""
    img = np.ascontiguousarray(px[PNP_IDX, :2], dtype=np.float64)
    f = float(w)
    cam = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, img, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    ang = cv2.RQDecomp3x3(rot)[0]  # (x, y, z) theo độ
    return float(_wrap(ang[1])) * YAW_SIGN, float(_wrap(ang[0])) * PITCH_SIGN


YAW_SIGN = -1.0   # chỉnh theo kết quả kiểm bằng ảnh tổng hợp (xem tests)
PITCH_SIGN = 1.0


# ---- Tư thế đầu ổn định: PnP trên ~50 điểm XƯƠNG CỨNG với mô hình 3D cá nhân ----
# Chỉ lấy điểm trên trán, sống mũi, cánh mũi, gò má, thái dương. KHÔNG lấy mí mắt, khóe mắt, môi, cằm:
# các điểm đó xê dịch khi nháy/há miệng và làm PnP 6 điểm nhảy 10-16 độ (đo 25/12/2026, xem CHANGES.md).
RIGID_IDX = [10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
             98, 327, 129, 358, 234, 454, 93, 323, 127, 356, 116, 345, 117, 346, 50, 280, 36, 266, 142, 371,
             209, 429, 48, 278, 115, 344]
_NOSE_K = RIGID_IDX.index(1)


def _backproject(px_rigid, w, h):
    """Chiếu ngược điểm mốc ra 3D trong hệ camera (cùng ma trận nội f = w như head_pose_rigid):
    X = (u - cx) * Z / f, Y = (v - cy) * Z / f, Z = f + z. Nhờ vậy PnP trên chính khung dựng mô hình cho R = I,
    không bị lệch góc cố định 10-26 độ khi khuôn mặt nằm lệch tâm ảnh (lỗi khi dựng thẳng từ tọa độ ảnh)."""
    f = float(w)
    z = f + px_rigid[:, 2]
    return np.stack([(px_rigid[:, 0] - w / 2.0) * z / f, (px_rigid[:, 1] - h / 2.0) * z / f, z], axis=1)


def build_head_model(frames, w=None, h=None):
    """Dựng mô hình 3D cá nhân từ các khung khuôn mặt nhìn thẳng (mỗi khung: mảng (478, 3) pixel, z = p.z * w).
    Trả về mảng (len(RIGID_IDX), 3) gốc tại đầu mũi, hoặc None nếu dữ liệu không hợp lệ."""
    w = config.FRAME_W if w is None else w
    h = config.FRAME_H if h is None else h
    # --- [Bước 1] Chiếu ngược 50 điểm xương cứng & lấy trung vị ---
    pts = np.array([_backproject(np.asarray(f, dtype=np.float64)[RIGID_IDX], w, h) for f in frames])
    if pts.ndim != 3 or len(pts) == 0:
        return None
    model = np.median(pts, axis=0)
    # --- [Bước 2] Đặt gốc tại đầu mũi & kiểm tra suy biến ---
    model = model - model[_NOSE_K]
    spread = np.ptp(model[:, :2], axis=0)
    distinct = len(np.unique(np.round(model[:, :2], 1), axis=0))
    if (not np.all(np.isfinite(model)) or spread.min() < 20.0            # khuôn mặt quá nhỏ
            or distinct < 0.8 * len(RIGID_IDX)):                         # nhiều điểm trùng nhau: dữ liệu suy biến
        return None
    return model


def head_pose_rigid(px, w, h, model):
    """Ước lượng tư thế đầu ổn định bằng SOLVEPNP_SQPNP trên 50 điểm xương cứng RIGID_IDX.
    Đầu vào: px (478x3), (w, h), model 3D cá nhân. Đầu ra: (yaw, pitch) theo độ (nhân RIGID_POSE_SCALE) hoặc None."""
    if model is None:
        return None
    img = np.ascontiguousarray(px[RIGID_IDX, :2], dtype=np.float64)
    f = float(w)
    cam = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    try:
        ok, rvec, _ = cv2.solvePnP(model, img, cam, None, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not ok:
        return None
    ang = cv2.RQDecomp3x3(cv2.Rodrigues(rvec)[0])[0]
    s = config.RIGID_POSE_SCALE
    return float(_wrap(ang[1])) * YAW_SIGN * s, float(_wrap(ang[0])) * PITCH_SIGN * s


def gaze(px, ear_weights=None):
    """Độ lệch chuẩn hóa của tâm mống mắt theo cả chiều rộng và chiều cao thực của hốc mắt,
    gộp trung bình có trọng số theo bình phương độ mở mắt (ưu tiên mắt mở rõ hơn).
    ear_weights: tùy chọn (w_mp_right, w_mp_left) tương ứng với GAZE_EYES[0] (468) và GAZE_EYES[1] (473).
    gx > 0: nhìn sang phải trên ảnh đã lật gương; gy > 0: nhìn xuống."""
    # --- [Bước 1] Chuẩn hóa lệch tâm mống mắt từng mắt ---
    xs, ys, ws = [], [], []
    for k, (a, b, top, bot, iris) in enumerate(GAZE_EYES):
        pa, pb = px[a, :2], px[b, :2]
        cx = (pa[0] + pb[0]) / 2.0
        cy = (px[top, 1] + px[bot, 1]) / 2.0
        half_w = float(np.linalg.norm(pa - pb)) / 2.0 + 1e-6
        half_h_raw = abs(px[bot, 1] - px[top, 1]) / 2.0
        half_h = max(half_h_raw, 0.18 * half_w) + 1e-6
        nx = float(np.clip((px[iris, 0] - cx) / half_w, -1.5, 1.5))
        ny = float(np.clip((px[iris, 1] - cy) / half_h, -1.5, 1.5))
        if ear_weights is not None:
            op = max(float(ear_weights[k]), 1e-3)
        else:
            op = max(half_h_raw / half_w, 1e-3)
        xs.append(nx)
        ys.append(ny)
        ws.append(op * op)
    # --- [Bước 2] Gộp trung bình có trọng số theo độ mở mắt ---
    w_sum = sum(ws) + 1e-12
    gx = sum(x * w for x, w in zip(xs, ws)) / w_sum
    gy = sum(y * w for y, w in zip(ys, ws)) / w_sum
    y_scale = getattr(config, "GAZE_Y_SCALE", 1.0)
    return (
        float(np.clip(gx * config.GAZE_GAIN, -1.0, 1.0)),
        float(np.clip(gy * config.GAZE_GAIN * y_scale, -1.0, 1.0)),
    )


def _safe_denom(v):
    """Tránh chia cho 0 nhưng vẫn giữ nguyên dấu của mẫu số."""
    v = float(v)
    return math.copysign(max(abs(v), 1e-6), v) if v != 0.0 else 1e-6


def head_vec(yaw, pitch, p):
    """Chuẩn hóa góc đầu (yaw, pitch) về vector H = (H_x, H_y) quanh góc trung tính (mục 3.3.2).
    Đầu vào: yaw, pitch (độ) và dict tham số p. Đầu ra: (hx, hy)."""
    return (
        (yaw - p["neutral_yaw"]) / _safe_denom(p["yaw_max"]),
        (pitch - p["neutral_pitch"]) / _safe_denom(p["pitch_max"]),
    )


def cursor_vec(hx, hy, gx, gy, alpha):
    """Trộn vector hướng đầu H và hướng mắt G theo công thức C = (1 - alpha)*H + alpha*G (công thức 2.1).
    Mặc định alpha = 0.0 (thuần Head Pose). Đầu ra: (cx, cy)."""
    return ((1 - alpha) * hx + alpha * gx, (1 - alpha) * hy + alpha * gy)


def _shape_axis(v, gamma):
    """Đáp ứng phi tuyến giữ dấu: vùng tâm mịn hơn khi gamma > 1, vẫn đạt 1.0 ở biên."""
    return math.copysign(abs(v) ** gamma, v) if v != 0.0 else 0.0


def map_to_screen(cx, cy, s, w_scr, h_scr):
    """Ánh xạ vector con trỏ chuẩn hóa (cx, cy) sang tọa độ pixel màn hình (mục 3.3.2).
    Đầu vào: (cx, cy), độ nhạy s, kích thước màn hình (w_scr, h_scr). Đầu ra: (x, y) đã kẹp biên."""
    gamma = getattr(config, "CURSOR_GAMMA", 1.0)
    if gamma != 1.0:
        cx = _shape_axis(cx, gamma)
        cy = _shape_axis(cy, gamma)
    x = np.clip((0.5 + 0.5 * s * cx) * w_scr, 0, w_scr - 1)
    y = np.clip((0.5 + 0.5 * s * cy) * h_scr, 0, h_scr - 1)
    return float(x), float(y)
