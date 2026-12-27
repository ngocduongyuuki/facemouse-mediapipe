"""Luồng thị giác máy tính trung tâm của hệ thống FaceMouse.
Thực thi pipeline thời gian thực: webcam -> CLAHE -> MediaPipe FaceMesh (478 điểm) -> ước lượng góc đầu 50 điểm
-> lọc 1€ / MotionGate / Adaptive Pointer Acceleration -> máy trạng thái cử chỉ -> nội suy chuột 120 Hz & MJPEG."""
import csv
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

import config
import geometry
from filters import LastSavgol, MotionGate, OneEuro, SoftDeadzone2D
from gestures import GestureEngine


class Mouse:
    """Bọc PyAutoGUI + luồng nội suy EMA/Lerp 120 Hz (SetCursorPos trên Windows) để con trỏ trượt êm."""

    def __init__(self, dry_run=False):
        """Khởi tạo bộ điều khiển chuột; nếu dry_run=False sẽ mở luồng nội suy nền 120 Hz qua SetCursorPos/PyAutoGUI."""
        self.dry_run = dry_run
        self.log = []
        self.size = (1920, 1080)
        self._last_pos = None
        self._last_target = None
        self._target = None
        self._cur = None
        self._failsafe_hit = False
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._user32 = None
        self._smooth_thread = None
        self._pg = None
        self._last_left_click = -1e9
        self._dbl_time = 0.5
        if not dry_run:
            try:
                import pyautogui
                pyautogui.PAUSE = 0                  # [RS] mặc định 0.1 s sau mỗi lệnh sẽ làm tăng độ trễ
                pyautogui.FAILSAFE = config.FAILSAFE
                self.size = tuple(pyautogui.size())
                self._pg = pyautogui
                if os.name == "nt":
                    import ctypes
                    self._user32 = ctypes.windll.user32
                    self._dbl_time = self._user32.GetDoubleClickTime() / 1000.0
                self._smooth_thread = threading.Thread(target=self._smooth_loop, daemon=True)
                self._smooth_thread.start()
            except Exception as e:  # không có màn hình, thiếu thư viện...
                print("[Mouse] không dùng được PyAutoGUI, chuyển sang dry-run:", e)
                self.dry_run = True

    @staticmethod
    def off_corner(pos, size, margin=None):
        """Không đặt con trỏ vào 4 góc màn hình (tránh tự kích hoạt FAILSAFE)."""
        m = int(config.CORNER_MARGIN_PX if margin is None else margin)
        x, y = int(pos[0]), int(pos[1])
        w, h = int(size[0]), int(size[1])
        if m <= 0 or w <= 2 * m or h <= 2 * m:
            return (x, y)
        if (x < m or x > w - 1 - m) and (y < m or y > h - 1 - m):
            x = min(max(x, m), w - 1 - m)
        return (x, y)

    @staticmethod
    def _lerp_step(cur, target, alpha):
        """Nội suy 1 bước EMA/Lerp hướng về target; khớp thẳng khi cách đích < 0.5 px."""
        if cur is None:
            return (float(target[0]), float(target[1]))
        dx = target[0] - cur[0]
        dy = target[1] - cur[1]
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return (float(target[0]), float(target[1]))
        return (cur[0] + alpha * dx, cur[1] + alpha * dy)

    def _smooth_loop(self):
        """Luồng daemon nội suy vị trí con trỏ ở tần số MOUSE_SMOOTH_HZ (mặc định 120 Hz) để chuột trượt mượt."""
        dt = 1.0 / max(int(getattr(config, "MOUSE_SMOOTH_HZ", 120)), 30)
        alpha = float(getattr(config, "MOUSE_LERP_ALPHA", 0.35))
        while not self._stop_ev.is_set():
            t0 = time.perf_counter()
            pos = None
            # --- [Bước 1] Nội suy EMA/Lerp bước kế tiếp ---
            with self._lock:
                target = self._target
                if target is not None and not self._failsafe_hit:
                    nxt = self._lerp_step(self._cur, target, alpha)
                    self._cur = nxt
                    cand = self.off_corner((int(round(nxt[0])), int(round(nxt[1]))), self.size)
                    if cand != self._last_pos:
                        pos = cand
            # --- [Bước 2] Kiểm tra FAILSAFE & gọi SetCursorPos ---
            if pos is not None and self._pg is not None:
                if config.FAILSAFE and pos not in self._pg.FAILSAFE_POINTS:
                    try:
                        self._pg.failSafeCheck()
                    except Exception:
                        with self._lock:
                            self._failsafe_hit = True
                            self._target = None
                        pos = None
                if pos is not None:
                    try:
                        if self._user32 is not None:
                            self._user32.SetCursorPos(pos[0], pos[1])
                        else:
                            self._pg.moveTo(pos[0], pos[1])
                        with self._lock:
                            self._last_pos = pos
                    except Exception:
                        with self._lock:
                            self._failsafe_hit = True
                            self._target = None
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                self._stop_ev.wait(dt - elapsed)

    def move(self, x, y):
        """Đặt tọa độ đích mới (x, y) cho con trỏ; tự tránh 4 góc màn hình và bỏ qua nếu trùng đích cũ."""
        raw = (int(round(x)), int(round(y)))
        tpos = self.off_corner(raw, self.size)
        if tpos != raw:
            x, y = tpos
        with self._lock:
            if self._failsafe_hit:
                self._failsafe_hit = False
                raise self._pg.FailSafeException("FAILSAFE")
            if tpos == self._last_target:
                return
            self._last_target = tpos
            if self._pg is not None:
                self._target = (float(x), float(y))
                return
            if tpos == self._last_pos:
                return
            self._last_pos = tpos
            self.log.append(("move", tpos[0], tpos[1]))

    def hold(self):
        """Khóa vị trí con trỏ tại điểm hiện tại khi đang đóng băng (nháy mắt / mở miệng)."""
        with self._lock:
            if self._cur is not None:
                self._target = self._cur
                self._last_target = (int(round(self._cur[0])), int(round(self._cur[1])))

    def reset_motion(self):
        """Xóa đích/trạng thái nội suy cũ khi tạm dừng hoặc mất dấu khuôn mặt."""
        with self._lock:
            self._target = None
            self._cur = None
            self._last_pos = None
            self._last_target = None
            self._failsafe_hit = False

    def stop(self):
        """Dừng hẳn luồng nội suy chuột nền và xóa trạng thái chuyển động."""
        self._stop_ev.set()
        self.reset_motion()

    def do(self, ev):
        """Thực thi sự kiện chuột ('left_click', 'right_click', 'double_click', 'scroll:±N') hoặc ghi log khi dry-run."""
        if self._pg:
            if ev == "left_click":
                self._pg.click(button="left")
                self._last_left_click = time.perf_counter()
            elif ev == "right_click":
                self._pg.rightClick()
            elif ev == "double_click":
                # Click trái đầu tiên đã gửi ngay: còn trong thời gian nháy đúp của Windows thì 1 click nữa là đủ
                if config.LEFT_CLICK_INSTANT and time.perf_counter() - self._last_left_click <= self._dbl_time:
                    self._pg.click(button="left")
                else:
                    self._pg.doubleClick()
                self._last_left_click = -1e9
            elif ev.startswith("scroll:"):
                n = int(ev.split(":")[1])
                self._pg.scroll(n * (config.SCROLL_WHEEL_DELTA if os.name == "nt" else 1))
        else:
            self.log.append((ev,))


class VisionWorker(threading.Thread):
    """Luồng nền chạy camera, suy luận MediaPipe, hiệu chỉnh 10 giây, lọc tín hiệu và điều khiển chuột."""

    def __init__(self, params=None, log_path=None, dry_run=False, head_model_path="config"):
        """Khởi tạo luồng thị giác với bộ tham số ban đầu, tùy chọn ghi log CSV, dry_run và tệp mô hình đầu 3D."""
        super().__init__(daemon=True)
        self._head_model_path = config.HEAD_MODEL_FILE if head_model_path == "config" else head_model_path
        self._head_model = self._load_head_model()
        self._boot = []
        self._frame_wh = (config.FRAME_W, config.FRAME_H)
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.params = dict(config.DEFAULTS)
        if params:
            self.params.update({k: v for k, v in params.items() if k in config.DEFAULTS})
        self.active = False
        self.mouse = Mouse(dry_run)
        self.engine = GestureEngine()
        self._stop_ev = threading.Event()
        self._jpeg = None
        self._frame_id = 0
        self._calib = None
        self._calib_msg = ""
        self._reset_filters()
        self._last_c = None
        self._ear_ratio = (1.0, 1.0)
        self._ear_hist = deque()
        self._ear_ratio_live = None
        self._gaze_neutral = (0.0, 0.0)
        self._stream_clients = 0
        self._no_face_frames = 0
        self._on_events = None
        self._last_ev = ""
        self._last_ev_t = 0.0
        self._ev_seq = 0
        self._log_path = log_path
        self.st = {"fps": 0.0, "ear_l": 0.0, "ear_r": 0.0, "mar": 0.0, "yaw": 0.0, "pitch": 0.0, "gesture": "idle",
                   "last_event": "", "event_seq": 0, "pause_progress": 0.0,
                   "infer_ms": 0.0, "e2e_ms": 0.0, "face": False, "cam_ok": False, "error": ""}

    # ---------- API cho Flask ----------
    def set_active(self, on):
        """Bật hoặc tắt điều khiển chuột, đồng thời reset bộ lọc và máy trạng thái cử chỉ."""
        with self.lock:
            self.active = bool(on)
            self.engine.reset()
            self._reset_filters()
            self._last_c = None
            self.mouse.reset_motion()
            self.st["pause_progress"] = 0.0

    def set_params(self, d):
        """Cập nhật an toàn các tham số hợp lệ trong config.DEFAULTS từ giao diện web."""
        with self.lock:
            for k, v in d.items():
                if k in config.DEFAULTS:
                    self.params[k] = float(v)

    def get_params(self):
        """Trả về bản sao dict toàn bộ tham số đang chạy hiện tại."""
        with self.lock:
            return dict(self.params)

    def _eye_thresholds(self, p):
        """Tách ngưỡng chung ear_threshold thành cặp (tau_l, tau_r) theo tỷ lệ độ mở riêng từng mắt."""
        tau = float(p["ear_threshold"])
        rl, rr = self._ear_ratio_live or self._ear_ratio
        return (float(np.clip(tau * rl, 0.08, 0.40)), float(np.clip(tau * rr, 0.08, 0.40)))

    def start_calibration(self):
        """Khởi động quy trình hiệu chỉnh 10 giây (tạm tắt điều khiển chuột trong lúc lấy mẫu)."""
        with self.lock:
            self._calib = {"t0": time.perf_counter(), "neutral": [], "gaze0": [], "mar0": [], "pose_px": [],
                           "ear": [], "ear_l": [], "ear_r": [], "ear_close": [],
                           "ear_close_l": [], "ear_close_r": [], "mar": []}
            self._calib_msg = ""
            self.active = False

    def get_status(self):
        """Trả về snapshot trạng thái hệ thống (cho API /api/status) gồm chỉ số đo, cử chỉ và tiến độ hiệu chỉnh."""
        with self.lock:
            s = dict(self.st)
            s["active"] = self.active
            s["params"] = dict(self.params)
            tau_l, tau_r = self._eye_thresholds(self.params)
            s["ear_threshold_l"] = tau_l
            s["ear_threshold_r"] = tau_r
            s["calib"] = self._calib_info()
        return s

    def stream_enter(self):
        """Tăng bộ đếm client đang xem luồng MJPEG (chỉ vẽ/nén JPEG khi > 0 để tiết kiệm CPU)."""
        with self.lock:
            self._stream_clients += 1

    def stream_exit(self):
        """Giảm bộ đếm client đang xem luồng MJPEG khi trình duyệt ngắt kết nối."""
        with self.lock:
            self._stream_clients = max(0, self._stream_clients - 1)

    def wait_jpeg(self, last_id, timeout=1.0):
        """Chờ khung hình JPEG mới có id khác last_id (tối đa timeout giây). Đầu ra: (frame_id, jpeg_bytes)."""
        with self.cond:
            self.cond.wait_for(lambda: self._frame_id != last_id, timeout)
            return self._frame_id, self._jpeg

    def stop(self):
        """Phát tín hiệu dừng cho luồng thị giác và luồng nội suy chuột."""
        self._stop_ev.set()
        self.mouse.stop()

    # ---------- nội bộ ----------
    def _update_ear_ratio(self, t, ear_l, ear_r):
        """Tỉ lệ ngưỡng trái/phải theo độ mở thường gặp của từng mắt trong EAR_RATIO_WIN_S giây gần nhất."""
        h = self._ear_hist
        h.append((t, ear_l, ear_r))
        while h and t - h[0][0] > config.EAR_RATIO_WIN_S:
            h.popleft()
        if t - h[0][0] < config.EAR_RATIO_MIN_S:
            return
        a = np.array([(l, r) for _, l, r in h])
        ol, orr = np.percentile(a[:, 0], 75), np.percentile(a[:, 1], 75)
        m = (ol + orr) / 2.0
        if m > 1e-6:
            self._ear_ratio_live = (float(np.clip(ol / m, 0.6, 1.4)), float(np.clip(orr / m, 0.6, 1.4)))

    def _reset_filters(self):
        """Khởi tạo lại các bộ lọc Savitzky-Golay (EAR, MAR, gaze) và toàn bộ bộ lọc tư thế đầu."""
        self.sm = {k: LastSavgol() for k in ("ear_l", "ear_r", "mar")}
        self.sm["gx"] = LastSavgol(config.SAVGOL_GAZE_WINDOW, config.SAVGOL_GAZE_POLY)
        self.sm["gy"] = LastSavgol(config.SAVGOL_GAZE_WINDOW, config.SAVGOL_GAZE_POLY)
        self._reset_pose_filters()

    def _reset_pose_filters(self):
        """Khởi tạo lại 1€ (trên góc độ), SoftDeadzone2D, MotionGate và trạng thái Adaptive Pointer Acceleration."""
        # 1€ trên góc đầu (độ). Savitzky-Golay (5, bậc 2) điểm cuối trước đây gần như không giảm nhiễu
        # (hệ số khuếch đại nhiễu 0.89) nên đã bỏ cho yaw/pitch.
        self.oe_yaw = OneEuro(beta=config.POSE_ONE_EURO_BETA, dcutoff=config.POSE_ONE_EURO_DCUTOFF)
        self.oe_pitch = OneEuro(beta=config.POSE_ONE_EURO_BETA, dcutoff=config.POSE_ONE_EURO_DCUTOFF)
        self.leash = SoftDeadzone2D(config.LEASH_RX, config.LEASH_RY, config.LEASH_LOCK_AFTER_S,
                                    config.LEASH_LOCK_GAIN, config.LEASH_UNLOCK_S)
        self.gate = MotionGate(config.GATE_MOVE_DEG, config.GATE_MOVE_SPEED, config.GATE_STOP_SPEED,
                               config.GATE_STOP_S, config.GATE_WIN_S, config.GATE_OFFSET_TAU_S,
                               config.GATE_REARM_S, config.GATE_REARM_DEG, config.GATE_REARM_SPEED)
        self._pose_prev = None
        self._accel_prev_in = None
        self._accel_eff = None
        self._accel_factor = 1.0

    @staticmethod
    def adaptive_accel_factor(speed):
        """Nội suy mượt (smoothstep) hệ số tốc độ thích nghi theo vận tốc góc đầu (°/s)."""
        if not config.ADAPTIVE_ACCEL_ENABLED:
            return 1.0
        slow = float(config.ACCEL_SLOW_SPEED)
        fast = float(config.ACCEL_FAST_SPEED)
        fmin = float(config.ACCEL_MIN_FACTOR)
        if fast <= slow:
            return 1.0 if speed >= fast else fmin
        u = float(np.clip((float(speed) - slow) / (fast - slow), 0.0, 1.0))
        s = u * u * (3.0 - 2.0 * u)
        return fmin + (1.0 - fmin) * s

    def _apply_adaptive_accel(self, in_yaw, in_pitch, speed, dt, p):
        """Giảm tốc mịn khi quay đầu chậm, hòa tan dần độ lệch khi quay nhanh để không kẹt neo."""
        factor = self.adaptive_accel_factor(speed)
        self._accel_factor = factor
        in_y, in_p = float(in_yaw), float(in_pitch)
        if not config.ADAPTIVE_ACCEL_ENABLED or self._accel_eff is None or self._accel_prev_in is None:
            self._accel_prev_in = (in_y, in_p)
            self._accel_eff = (in_y, in_p)
            return self._accel_eff
        eff_y = self._accel_eff[0] + (in_y - self._accel_prev_in[0]) * factor
        eff_p = self._accel_eff[1] + (in_p - self._accel_prev_in[1]) * factor
        slow = float(config.ACCEL_SLOW_SPEED)
        fast = float(config.ACCEL_FAST_SPEED)
        u = float(np.clip((float(speed) - slow) / max(fast - slow, 1e-6), 0.0, 1.0))
        if u > 0.0 and dt > 0.0:
            recenter = 1.0 - math.exp(-dt * u / 0.6)
            eff_y += (in_y - eff_y) * recenter
            eff_p += (in_p - eff_p) * recenter
        sens = max(abs(float(p.get("sensitivity", 1.0))), 1e-3)
        span_y = abs(float(p.get("yaw_max", 18.0))) / sens
        span_p = abs(float(p.get("pitch_max", 14.0))) / sens
        ny, np0 = float(p.get("neutral_yaw", 0.0)), float(p.get("neutral_pitch", 0.0))
        eff_y = float(np.clip(eff_y, ny - span_y, ny + span_y))
        eff_p = float(np.clip(eff_p, np0 - span_p, np0 + span_p))
        self._accel_prev_in = (in_y, in_p)
        self._accel_eff = (eff_y, eff_p)
        return self._accel_eff

    # ---------- mô hình đầu 3D cá nhân ----------
    def _load_head_model(self):
        """Đọc mô hình đầu 3D cá nhân (50x3) từ head_model.npy nếu hợp lệ; trả về None nếu chưa có."""
        if config.HEAD_POSE_METHOD != "rigid" or not self._head_model_path:
            return None
        try:
            m = np.load(self._head_model_path)
            if m.shape == (len(geometry.RIGID_IDX), 3) and np.all(np.isfinite(m)):
                return m
        except (OSError, ValueError):
            pass
        return None

    def _save_head_model(self, m):
        """Lưu mô hình đầu 3D cá nhân (mảng 50x3) xuống tệp .npy để tái sử dụng ở các lần chạy sau."""
        if not self._head_model_path:
            return
        try:
            np.save(self._head_model_path, m)
        except OSError as e:
            print("[Vision] không ghi được mô hình đầu:", e)

    def _estimate_pose(self, px, w, h):
        """Tư thế đầu theo config.HEAD_POSE_METHOD. Khi chưa có mô hình cá nhân: gom khung để dựng tạm,
        trong lúc đó dùng PnP 6 điểm."""
        if config.HEAD_POSE_METHOD == "rigid":
            if self._head_model is None:
                self._boot.append(px.copy())
                if len(self._boot) >= config.HEAD_MODEL_BOOT_FRAMES:
                    m = geometry.build_head_model(self._boot)
                    self._boot = []
                    if m is not None:
                        self._head_model = m
                        self._reset_pose_filters()   # đổi hệ quy chiếu góc: xóa trạng thái lọc cũ
                        self._last_c = None
            if self._head_model is not None:
                return geometry.head_pose_rigid(px, w, h, self._head_model)
        return geometry.head_pose(px, w, h)

    def _open_cam(self):
        """Mở webcam (ưu tiên backend mặc định CAP_MSMF trên Windows, fallback CAP_DSHOW) ở 640x480, buffer=1."""
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, config.CAMERA_BUFFER)
        return cap

    def _calib_info(self):
        """Trả về dict tiến trình hiệu chỉnh 10s hiện tại (running, step, text, left, msg) để hiển thị trên web."""
        c = self._calib
        if c is None:
            return {"running": False, "step": 0, "text": "", "left": 0.0, "msg": self._calib_msg}
        e = time.perf_counter() - c["t0"]
        n, eo, ec = config.CALIB_NEUTRAL_S, config.CALIB_EAR_OPEN_S, config.CALIB_EAR_CLOSE_S
        total = n + eo + ec + config.CALIB_MAR_S
        if e < n:
            step, text = 1, "Nhìn thẳng vào tâm màn hình"
        elif e < n + eo:
            step, text = 2, "Nhìn thẳng bình thường"
        elif e < n + eo + ec:
            step, text = 2, "Nhắm nhẹ từng mắt"
        else:
            step, text = 3, "Mở miệng vừa phải một lần"
        return {"running": True, "step": step, "text": text, "left": max(0.0, total - e), "msg": ""}

    def _calib_feed(self, now, yaw, pitch, ear_l, ear_r, mar, gx=0.0, gy=0.0, px=None):
        """Thu thập mẫu theo từng giai đoạn của hiệu chỉnh 10s và tự gọi _calib_finish() khi hết giờ."""
        c = self._calib
        e = now - c["t0"]
        n, eo, ec = config.CALIB_NEUTRAL_S, config.CALIB_EAR_OPEN_S, config.CALIB_EAR_CLOSE_S
        total = n + eo + ec + config.CALIB_MAR_S
        if e < n:
            c["neutral"].append((yaw, pitch))
            if px is not None:
                c["pose_px"].append(px.copy())
            c["gaze0"].append((gx, gy))
            c["mar0"].append(mar)
        elif e < n + eo:
            c["ear"].append((ear_l + ear_r) / 2.0)
            c["ear_l"].append(ear_l)
            c["ear_r"].append(ear_r)
        elif e < n + eo + ec:
            c["ear_close"].append(min(ear_l, ear_r))
            c["ear_close_l"].append(ear_l)
            c["ear_close_r"].append(ear_r)
        elif e < total:
            c["mar"].append(mar)
        if e >= total:
            self._calib_finish()

    def _calib_finish(self):
        """Tổng hợp dữ liệu hiệu chỉnh 10s: dựng mô hình 3D đầu, tính góc trung tính, tau_EAR riêng từng mắt và tau_MAR."""
        c, self._calib = self._calib, None
        if len(c["neutral"]) < 10 or len(c["ear"]) < 5:
            self._calib_msg = "Hiệu chỉnh thất bại: không thấy khuôn mặt đủ lâu. Hãy thử lại."
            return
        # --- [Bước 1] Dựng mô hình đầu 3D & góc trung tính ---
        yaw0, pitch0 = np.mean(c["neutral"], axis=0)
        model_note = ""
        if config.HEAD_POSE_METHOD == "rigid" and len(c.get("pose_px", [])) >= 10:
            m = geometry.build_head_model(c["pose_px"])
            if m is not None:
                w, h = self._frame_wh
                angs = [a for a in (geometry.head_pose_rigid(q, w, h, m) for q in c["pose_px"]) if a is not None]
                if len(angs) >= 10:
                    self._head_model = m
                    self._save_head_model(m)
                    self._reset_pose_filters()
                    self._last_c = None
                    yaw0, pitch0 = np.median(angs, axis=0)   # góc trung tính đo lại bằng chính mô hình mới
                    model_note = ", đã dựng lại mô hình đầu 3D"
        if len(c.get("gaze0", [])) >= 5:
            self._gaze_neutral = tuple(float(v) for v in np.mean(c["gaze0"], axis=0))
        # --- [Bước 2] Tính ngưỡng EAR cân bằng riêng từng mắt ---
        ear_open = float(np.mean(c["ear"]))
        tau_base = config.TAU_EAR_FACTOR * ear_open
        tau_ear = tau_base
        msg = "Xong: EAR_open=%.3f" % ear_open
        has_per_eye = (
            len(c.get("ear_l", [])) >= 5 and len(c.get("ear_r", [])) >= 5
            and len(c.get("ear_close_l", [])) >= 5 and len(c.get("ear_close_r", [])) >= 5
        )
        ear_closed = float(np.percentile(c["ear_close"], 20)) if len(c.get("ear_close", [])) >= 5 else None
        if has_per_eye:
            el0, er0 = float(np.mean(c["ear_l"])), float(np.mean(c["ear_r"]))
            el_c = float(np.percentile(c["ear_close_l"], 15))
            er_c = float(np.percentile(c["ear_close_r"], 15))

            def _bal_tau(o_val, c_val):
                # Giữ ngưỡng cân bằng ~0.48 giữa EAR_open và EAR_closed, không quá thấp sát EAR_closed
                t_def = config.TAU_EAR_FACTOR * o_val
                if o_val - c_val >= 0.04:
                    return float(np.clip(max(t_def, c_val + 0.48 * (o_val - c_val)), 0.10, 0.36))
                return float(np.clip(t_def, 0.10, 0.36))

            tl_new = _bal_tau(el0, el_c)
            tr_new = _bal_tau(er0, er_c)
            tau_ear = (tl_new + tr_new) / 2.0
            if tau_ear > 1e-6:
                self._ear_ratio = (float(np.clip(tl_new / tau_ear, 0.6, 1.4)),
                                   float(np.clip(tr_new / tau_ear, 0.6, 1.4)))
            if ear_closed is not None:
                msg += ", EAR_closed=%.3f" % ear_closed
            if ear_closed is not None and ear_open - ear_closed < 0.05:
                msg += ", tau_EAR=%.3f (Cảnh báo: chênh lệch mở/nhắm mắt nhỏ: EAR_closed=%.3f)" % (tau_ear, ear_closed)
            elif tau_ear > tau_base + 0.005:
                msg += ", tau_EAR=%.3f (đã tự chỉnh cho mắt nhỏ/kính)" % tau_ear
            else:
                msg += ", tau_EAR=%.3f" % tau_ear
            if abs(tl_new - tr_new) >= 0.015:
                msg += " (riêng L=%.3f, R=%.3f)" % (tl_new, tr_new)
        else:
            if ear_closed is not None:
                msg += ", EAR_closed=%.3f" % ear_closed
                if ear_open - ear_closed < 0.05:
                    msg += ", tau_EAR=%.3f (Cảnh báo: chênh lệch mở/nhắm mắt nhỏ: EAR_closed=%.3f)" % (tau_ear, ear_closed)
                elif tau_ear <= ear_closed + 0.01:
                    tau_ear = float(np.clip(ear_closed + 0.48 * (ear_open - ear_closed), 0.10, 0.36))
                    msg += ", tau_EAR=%.3f (đã tự chỉnh cho mắt nhỏ/kính)" % tau_ear
                else:
                    msg += ", tau_EAR=%.3f" % tau_ear
            else:
                msg += ", tau_EAR=%.3f" % tau_ear
            if ear_open > 1e-6 and len(c.get("ear_l", [])) >= 5 and len(c.get("ear_r", [])) >= 5:
                el0, er0 = float(np.mean(c["ear_l"])), float(np.mean(c["ear_r"]))
                self._ear_ratio = (float(np.clip(el0 / ear_open, 0.6, 1.4)),
                                   float(np.clip(er0 / ear_open, 0.6, 1.4)))
                if abs(el0 - er0) >= 0.02:
                    tl, tr = self._eye_thresholds({"ear_threshold": tau_ear})
                    msg += " (riêng L=%.3f, R=%.3f)" % (tl, tr)
        # --- [Bước 3] Tính ngưỡng MAR & cập nhật tham số ---
        upd = {"neutral_yaw": float(yaw0), "neutral_pitch": float(pitch0),
               "ear_threshold": tau_ear}
        if len(c["mar"]) >= 5 and len(c["mar0"]) >= 5:
            base, peak = float(np.median(c["mar0"])), float(np.max(c["mar"]))
            if peak - base > config.TAU_MAR_MIN_RISE:
                upd["mar_threshold"] = base + config.TAU_MAR_FRACTION * (peak - base)
                msg += ", tau_MAR=%.3f" % upd["mar_threshold"]
            else:
                msg += ". Mở miệng chưa đủ rộng nên giữ nguyên ngưỡng MAR."
        self.params.update(upd)
        self._calib_msg = msg + model_note

    def _draw(self, frame, px, yaw=0.0, pitch=0.0, neutral_yaw=0.0, neutral_pitch=0.0,
              left_closed=False, right_closed=False, mouth_open=False):
        """Vẽ lớp phủ trực quan lên khung video: viền 2 mắt, viền miệng (đổi màu theo ngưỡng) và mũi tên hướng đầu từ mũi."""
        li, ri = geometry.user_eye_indices()
        for eye_idx, is_closed in ((li, left_closed), (ri, right_closed)):
            pts = np.array([[int(px[i, 0]), int(px[i, 1])] for i in eye_idx], dtype=np.int32)
            color = (0, 80, 255) if is_closed else (0, 255, 0)
            thick = 2 if is_closed else 1
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thick)
            for i in eye_idx:
                cv2.circle(frame, (int(px[i, 0]), int(px[i, 1])), 2, color, -1)
        m_pts = np.array([[int(px[i, 0]), int(px[i, 1])] for i in geometry.MOUTH], dtype=np.int32)
        m_color = (0, 215, 255) if mouth_open else (255, 200, 0)
        m_thick = 2 if mouth_open else 1
        cv2.polylines(frame, [m_pts], isClosed=True, color=m_color, thickness=m_thick)
        for i in geometry.MOUTH:
            cv2.circle(frame, (int(px[i, 0]), int(px[i, 1])), 2, m_color, -1)
        # Điểm đầu mũi (landmark 1) và mũi tên thể hiện góc xoay (yaw, pitch) so với góc trung tính
        dyaw = yaw - neutral_yaw
        dpitch = pitch - neutral_pitch
        nose = (int(px[1, 0]), int(px[1, 1]))
        tip = (int(nose[0] + np.clip(dyaw * 3.0, -70, 70)),
               int(nose[1] + np.clip(dpitch * 3.0, -70, 70)))
        cv2.arrowedLine(frame, nose, tip, (255, 220, 0), 2, tipLength=0.28)
        cv2.circle(frame, nose, 4, (0, 255, 255), -1)
        cv2.circle(frame, nose, 5, (0, 0, 0), 1)

    def _publish(self, frame):
        """Nén JPEG (chất lượng JPEG_QUALITY) và thông báo cho các client đang xem MJPEG."""
        if self._stream_clients <= 0:
            return
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        if ok:
            with self.cond:
                self._jpeg = buf.tobytes()
                self._frame_id += 1
                self.cond.notify_all()

    def _handle_no_face(self):
        """Xử lý khung hình mất dấu mặt: hủy cử chỉ ngay, và reset bộ lọc/chuột nếu mất liên tiếp >= 5 khung."""
        self.engine.reset()
        self.st["face"] = False
        self.st["gesture"] = "no_face"
        self.st["pause_progress"] = 0.0
        self._no_face_frames += 1
        if self._no_face_frames >= 5:
            self._reset_filters()
            self._last_c = None
            self.mouse.reset_motion()
            self.st["pause_progress"] = 0.0
        return None

    def _process(self, frame, res, now):
        """Xử lý trọn vẹn 1 khung hình từ kết quả MediaPipe đến di chuyển chuột/sự kiện cử chỉ.
        Đầu vào: frame BGR, kết quả res từ FaceMesh, mốc thời gian now (s). Đầu ra: (ear_l, ear_r, mar, status, events) hoặc None."""
        h, w = frame.shape[:2]
        self._frame_wh = (w, h)
        lms = res.multi_face_landmarks
        if not lms or len(lms[0].landmark) < 478:
            return self._handle_no_face()
        # --- [Bước 1] Trích xuất đặc trưng EAR, MAR, gaze ---
        px = np.array([[p.x * w, p.y * h, p.z * w] for p in lms[0].landmark])
        li, ri = geometry.user_eye_indices()
        ear_l = self.sm["ear_l"].push(geometry.ear(px, li))
        ear_r = self.sm["ear_r"].push(geometry.ear(px, ri))
        mar = self.sm["mar"].push(geometry.mar(px))
        if ear_l > 0.01 and ear_r > 0.01:
            self._update_ear_ratio(now, ear_l, ear_r)
        ew = (ear_l, ear_r) if config.USER_LEFT_IS_MP_RIGHT else (ear_r, ear_l)
        gx_raw, gy_raw = geometry.gaze(px, ear_weights=ew)
        gx_s, gy_s = self.sm["gx"].push(gx_raw), self.sm["gy"].push(gy_raw)
        # --- [Bước 2] Ước lượng tư thế đầu & lọc 1€ + vận tốc góc ---
        pose = self._estimate_pose(px, w, h)
        if pose is None:
            return self._handle_no_face()
        self._no_face_frames = 0
        with self.lock:
            mc = config.pose_mincutoff(self.params["smoothing_factor"])
        self.oe_yaw.mincutoff = self.oe_pitch.mincutoff = mc
        yaw = self.oe_yaw.filter(pose[0], now)
        pitch = self.oe_pitch.filter(pose[1], now)
        if self._pose_prev is None:
            dt_pose, pose_speed = 0.0, 0.0
        else:
            dt_pose = max(now - self._pose_prev[0], 1e-4)
            pose_speed = math.hypot(yaw - self._pose_prev[1], pitch - self._pose_prev[2]) / dt_pose
        self._pose_prev = (now, yaw, pitch)
        self.st.update(face=True, ear_l=ear_l, ear_r=ear_r, mar=mar, yaw=yaw, pitch=pitch)
        events, status = [], "idle"
        # --- [Bước 3] Điều phối trạng thái (hiệu chỉnh / hoạt động / tạm dừng) ---
        with self.lock:
            p = dict(self.params)
            tau_l, tau_r = self._eye_thresholds(p)
            active = self.active
            calibrating = self._calib is not None
            if calibrating:
                self._calib_feed(now, yaw, pitch, ear_l, ear_r, mar, gx_s, gy_s, px=px)
                status = "calibrating"
            elif active:
                hx, hy = geometry.head_vec(yaw, pitch, p)
                pe = dict(p, ear_threshold_l=tau_l, ear_threshold_r=tau_r)
                events, status, freeze = self.engine.update(now, ear_l, ear_r, mar, hy, pe)
                if freeze:
                    self.mouse.hold()
                else:
                    # --- [Bước 4] Chuỗi lọc con trỏ: MotionGate/Leash -> Adaptive Accel -> ánh xạ màn hình ---
                    gx = float(np.clip(gx_s - self._gaze_neutral[0], -1.0, 1.0))
                    gy = float(np.clip(gy_s - self._gaze_neutral[1], -1.0, 1.0))
                    if self._last_c is None:
                        self.leash.reset()
                        self.gate.reset()
                        self._accel_prev_in = None
                        self._accel_eff = None
                    if config.CURSOR_HOLD_MODE == "gate":
                        gyaw, gpitch = self.gate.update(yaw, pitch, now)   # khóa khi đầu không chủ động đi
                        ayaw, apitch = self._apply_adaptive_accel(gyaw, gpitch, pose_speed, dt_pose, p)
                        cx, cy = geometry.head_vec(ayaw, apitch, p)
                        self._last_c = geometry.cursor_vec(cx, cy, gx, gy, p["gaze_alpha"])
                    else:
                        ayaw, apitch = self._apply_adaptive_accel(yaw, pitch, pose_speed, dt_pose, p)
                        ahx, ahy = geometry.head_vec(ayaw, apitch, p)
                        c = geometry.cursor_vec(ahx, ahy, gx, gy, p["gaze_alpha"])
                        self._last_c = self.leash.update(c[0], c[1], now)   # vùng chết mềm + khóa dừng
                    x, y = geometry.map_to_screen(self._last_c[0], self._last_c[1], p["sensitivity"], *self.mouse.size)
                    try:
                        self.mouse.move(x, y)
                    except Exception as e:  # FailSafeException khi con trỏ chạm góc màn hình
                        self.active = False
                        self.mouse.reset_motion()
                        status = "failsafe"
                        print("[Mouse] dừng điều khiển:", type(e).__name__)
                for ev in events:
                    if ev == "pause":
                        self.active = False
                        self.mouse.reset_motion()
                        status = "paused"
                        continue
                    try:
                        self.mouse.do(ev)
                    except Exception as e:
                        self.active = False
                        self.mouse.reset_motion()
                        status = "failsafe"
                        print("[Mouse] dừng điều khiển:", type(e).__name__)
            else:
                _, hy = geometry.head_vec(yaw, pitch, p)
                pe = dict(p, ear_threshold_l=tau_l, ear_threshold_r=tau_r)
                if self.engine.update_paused(now, ear_l, ear_r, mar, hy, pe):
                    self.active = True
                    self._reset_filters()
                    self._last_c = None
                    self.mouse.reset_motion()
                    # Giữ mouth_pause_sent=True tới khi người dùng khép miệng tránh tắt ngược ngay khung kế
                    self.engine.wink = {"L": None, "R": None}
                    self.engine.bad = {"L": False, "R": False}
                    self.engine.pending_t = None
                    self.engine.second_started = False
                    events.append("resume")
                    status = "idle"
                else:
                    status = "paused"
        # --- [Bước 5] Thực thi sự kiện cử chỉ & cập nhật lớp phủ/trạng thái ---
        if self._stream_clients > 0:
            self._draw(
                frame, px, yaw=yaw, pitch=pitch,
                neutral_yaw=p["neutral_yaw"], neutral_pitch=p["neutral_pitch"],
                left_closed=(ear_l < tau_l), right_closed=(ear_r < tau_r),
                mouth_open=(mar > p["mar_threshold"]),
            )
        self.st["gesture"] = status
        self.st["pause_progress"] = round(float(self.engine.pause_progress), 3)
        if events:
            self._last_ev = events[-1]
            self._last_ev_t = now
            self._ev_seq += 1
            self.st["event_seq"] = self._ev_seq
            if self._on_events:
                self._on_events(events)
        self.st["last_event"] = self._last_ev if (now - self._last_ev_t) < 1.2 else ""
        return ear_l, ear_r, mar, status, events

    def run(self):
        """Vòng lặp chính của luồng thị giác: mở camera, tiền xử lý CLAHE, suy luận MediaPipe, ghi log và xuất MJPEG."""
        # --- [Bước 1] Khởi tạo MediaPipe FaceMesh, CLAHE & file log CSV ---
        try:
            import mediapipe as mp
            face_mesh = mp.solutions.face_mesh.FaceMesh(**config.FACE_MESH)
        except Exception as e:
            self.st["error"] = ("Không dùng được mp.solutions.face_mesh (%s). Cài mediapipe==0.10.21 trên Python 3.12, xem README." % e)
            print("[Vision]", self.st["error"])
            return
        clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_TILE)
        logf = writer = None
        if self._log_path:
            logf = open(self._log_path, "w", newline="")
            writer = csv.writer(logf)
            writer.writerow(["t", "fps", "infer_ms", "e2e_ms", "ear_l", "ear_r", "mar", "gesture", "events"])
        cap = None
        last = time.perf_counter()
        t_start = last
        while not self._stop_ev.is_set():
            if cap is None:
                cap = self._open_cam()
                self.st["cam_ok"] = cap is not None
                if cap is None:
                    time.sleep(1.0)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                continue
            # --- [Bước 2] Tiền xử lý ảnh (lật gương + CLAHE kênh L) & suy luận ---
            t_frame = time.perf_counter()
            frame = cv2.flip(frame, 1)  # [BC] lật gương
            proc = frame
            if config.USE_CLAHE:
                l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
                proc = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
            rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            res = face_mesh.process(rgb)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            # --- [Bước 3] Xử lý khung hình, cập nhật FPS/E2E & đẩy MJPEG ---
            now = time.perf_counter()
            out = self._process(frame, res, now)
            done = time.perf_counter()
            e2e_ms = (done - t_frame) * 1000.0
            dt = now - last
            last = now
            if dt > 0:
                self.st["fps"] = 0.9 * self.st["fps"] + 0.1 * (1.0 / dt) if self.st["fps"] else 1.0 / dt
            self.st["infer_ms"] = infer_ms
            self.st["e2e_ms"] = e2e_ms
            if out is None and self.st["face"] is False:
                self.st["gesture"] = "no_face"
            if writer and out:
                writer.writerow(["%.3f" % (now - t_start), "%.1f" % self.st["fps"], "%.1f" % infer_ms,
                                 "%.1f" % e2e_ms, "%.3f" % out[0], "%.3f" % out[1], "%.3f" % out[2],
                                 out[3], "|".join(out[4])])
            self._publish(frame)
        self.mouse.stop()
        if cap:
            cap.release()
        if logf:
            logf.close()
