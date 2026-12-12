"""Luồng thị giác máy tính: camera -> tách 2 luồng (Processing Frame cho MediaPipe / Display Frame cho Beauty UI)."""
import csv
import math
import os
import threading
import time

import cv2
import numpy as np

import config
import geometry
from filters import LastSavgol, OneEuro
from gestures import GestureEngine


class Mouse:
    """Bọc PyAutoGUI. Không có màn hình/PyAutoGUI (hoặc dry_run) thì chỉ ghi lại sự kiện để kiểm thử."""

    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.log = []
        self.size = (1920, 1080)
        self._pg = None
        if not dry_run:
            try:
                import pyautogui
                pyautogui.PAUSE = 0                  # [RS] mặc định 0.1 s sau mỗi lệnh sẽ làm tăng độ trễ
                pyautogui.FAILSAFE = config.FAILSAFE
                self.size = tuple(pyautogui.size())
                self._pg = pyautogui
            except Exception as e:  # không có màn hình, thiếu thư viện...
                print("[Mouse] không dùng được PyAutoGUI, chuyển sang dry-run:", e)
                self.dry_run = True

    def move(self, x, y):
        if self._pg:
            self._pg.moveTo(x, y)
        else:
            self.log.append(("move", int(x), int(y)))

    def do(self, ev):
        if self._pg:
            if ev == "left_click":
                self._pg.click(button="left")
            elif ev == "right_click":
                self._pg.rightClick()
            elif ev == "double_click":
                self._pg.doubleClick()
            elif ev.startswith("scroll:"):
                self._pg.scroll(int(ev.split(":")[1]))
        else:
            self.log.append((ev,))


class VisionWorker(threading.Thread):
    def __init__(self, params=None, log_path=None, dry_run=False):
        super().__init__(daemon=True)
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
        self._last_xy = None
        self.beauty = dict(config.BEAUTY_DEFAULTS)
        self._log_path = log_path
        self.st = {"fps": 0.0, "ear_l": 0.0, "ear_r": 0.0, "mar": 0.0, "gesture": "idle",
                   "infer_ms": 0.0, "face": False, "cam_ok": False, "error": ""}

    # ---------- API cho Flask ----------
    def set_active(self, on):
        with self.lock:
            self.active = bool(on)
            self.engine.reset()
            self._reset_filters()
            self._last_c = None
            self._last_xy = None

    def set_params(self, d):
        with self.lock:
            for k, v in d.items():
                if k in config.DEFAULTS:
                    self.params[k] = float(v)

    def get_params(self):
        with self.lock:
            return dict(self.params)

    def set_beauty(self, d):
        with self.lock:
            for k, v in d.items():
                if k in config.BEAUTY_DEFAULTS:
                    if isinstance(config.BEAUTY_DEFAULTS[k], bool):
                        self.beauty[k] = bool(v)
                    else:
                        self.beauty[k] = float(v)

    def get_beauty(self):
        with self.lock:
            return dict(self.beauty)

    def start_calibration(self):
        with self.lock:
            self._calib = {"t0": time.perf_counter(), "neutral": [], "mar0": [], "ear": [], "mar": []}
            self._calib_msg = ""
            self.active = False

    def get_status(self):
        with self.lock:
            s = dict(self.st)
            s["active"] = self.active
            s["params"] = dict(self.params)
            s["beauty"] = dict(self.beauty)
            s["calib"] = self._calib_info()
        return s

    def wait_jpeg(self, last_id, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self._frame_id != last_id, timeout)
            return self._frame_id, self._jpeg

    def stop(self):
        self._stop_ev.set()

    # ---------- nội bộ ----------
    def _reset_filters(self):
        self.sm = {k: LastSavgol() for k in ("ear_l", "ear_r", "mar", "gx", "gy")}
        self.oe_x = OneEuro(beta=config.ONE_EURO_BETA)
        self.oe_y = OneEuro(beta=config.ONE_EURO_BETA)

    def _open_cam(self):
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

    def _calib_feed(self, now, yaw, pitch, ear_l, ear_r, mar):
        c = self._calib
        e = now - c["t0"]
        n, eo, ec = config.CALIB_NEUTRAL_S, config.CALIB_EAR_OPEN_S, config.CALIB_EAR_CLOSE_S
        total = n + eo + ec + config.CALIB_MAR_S
        if e < n:
            c["neutral"].append((yaw, pitch))
            c["mar0"].append(mar)
        elif e < n + eo:
            c["ear"].append((ear_l + ear_r) / 2.0)
        elif e >= n + eo + ec and e < total:
            c["mar"].append(mar)
        if e >= total:
            self._calib_finish()

    def _calib_finish(self):
        c, self._calib = self._calib, None
        if len(c["neutral"]) < 10 or len(c["ear"]) < 5:
            self._calib_msg = "Hiệu chỉnh thất bại: không thấy khuôn mặt đủ lâu. Hãy thử lại."
            return
        yaw0, pitch0 = np.mean(c["neutral"], axis=0)
        ear_open = float(np.mean(c["ear"]))
        upd = {"neutral_yaw": float(yaw0), "neutral_pitch": float(pitch0),
               "ear_threshold": config.TAU_EAR_FACTOR * ear_open}
        msg = "Xong: EAR_open=%.3f, tau_EAR=%.3f" % (ear_open, upd["ear_threshold"])
        if len(c["mar"]) >= 5 and len(c["mar0"]) >= 5:
            base, peak = float(np.median(c["mar0"])), float(np.max(c["mar"]))
            if peak - base > config.TAU_MAR_MIN_RISE:
                upd["mar_threshold"] = base + config.TAU_MAR_FRACTION * (peak - base)
                msg += ", tau_MAR=%.3f" % upd["mar_threshold"]
            else:
                msg += ". Mở miệng chưa đủ rộng nên giữ nguyên ngưỡng MAR."
        self.params.update(upd)
        self._calib_msg = msg

    def _draw(self, frame, px):
        idx = set(geometry.EYE_MP_RIGHT + geometry.EYE_MP_LEFT + geometry.MOUTH + geometry.IRIS_IDX)
        for i in idx:
            cv2.circle(frame, (int(px[i, 0]), int(px[i, 1])), 1, (0, 255, 0), -1)

    @staticmethod
    def _apply_beauty(img, b):
        """Luồng 2 (Display Frame): làm mịn da + ánh sáng/tương phản + sắc ấm nhanh trên CPU."""
        h, w = img.shape[:2]
        smooth = float(b.get("smooth", 0.0))
        if smooth > 0.0:
            # Giảm kích thước 1/2 trước khi bilateralFilter để giữ >= 25 FPS mà vẫn bảo toàn biên mắt/môi
            small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            filt = cv2.bilateralFilter(small, d=5, sigmaColor=40, sigmaSpace=40)
            up = cv2.resize(filt, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = min(0.75, (smooth / 100.0) * 0.75)
            img = cv2.addWeighted(up, alpha, img, 1.0 - alpha, 0)

        contrast = float(b.get("contrast", 1.0))
        brightness = float(b.get("brightness", 0.0))
        if abs(contrast - 1.0) > 1e-3 or abs(brightness) > 1e-3:
            img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

        warmth = float(b.get("warmth", 0.0))
        if abs(warmth) > 1e-3:
            # LUT 256 mức trên kênh Đỏ (+) và Xanh dương (-) cho tông hồng hào/ấm áp cực nhanh
            lut_r = np.clip(np.arange(256, dtype=np.float32) + warmth, 0, 255).astype(np.uint8)
            lut_b = np.clip(np.arange(256, dtype=np.float32) - 0.6 * warmth, 0, 255).astype(np.uint8)
            img[:, :, 2] = cv2.LUT(img[:, :, 2], lut_r)
            img[:, :, 0] = cv2.LUT(img[:, :, 0], lut_b)
        return img

    def _publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        if ok:
            with self.cond:
                self._jpeg = buf.tobytes()
                self._frame_id += 1
                self.cond.notify_all()

    def _process(self, frame, res, now):
        """Trả về (ear_l, ear_r, mar, gesture, events)."""
        h, w = frame.shape[:2]
        lms = res.multi_face_landmarks
        if not lms or len(lms[0].landmark) < 478:
            self.engine.reset()
            self.st["face"] = False
            return None
        px = np.array([[p.x * w, p.y * h, p.z * w] for p in lms[0].landmark])
        if self.beauty.get("show_landmarks", True):
            self._draw(frame, px)
        li, ri = geometry.user_eye_indices()
        ear_l = self.sm["ear_l"].push(geometry.ear(px, li))
        ear_r = self.sm["ear_r"].push(geometry.ear(px, ri))
        mar = self.sm["mar"].push(geometry.mar(px))
        gx, gy = geometry.gaze(px)
        gx, gy = self.sm["gx"].push(gx), self.sm["gy"].push(gy)
        pose = geometry.head_pose(px, w, h)
        if pose is None:
            return None
        yaw, pitch = pose
        self.st.update(face=True, ear_l=ear_l, ear_r=ear_r, mar=mar)
        events, status = [], "idle"
        with self.lock:
            p = dict(self.params)
            active = self.active
            calibrating = self._calib is not None
            if calibrating:
                self._calib_feed(now, yaw, pitch, ear_l, ear_r, mar)
                status = "calibrating"
            elif active:
                hx, hy = geometry.head_vec(yaw, pitch, p)
                events, status, freeze = self.engine.update(now, ear_l, ear_r, mar, hy, p)
                if not freeze:
                    c = geometry.cursor_vec(hx, hy, gx, gy, p["gaze_alpha"])
                    x, y = geometry.map_to_screen(c[0], c[1], p["sensitivity"], *self.mouse.size)
                    # Cập nhật động tham số 1€ Filter (min_cutoff, beta)
                    self.oe_x.mincutoff = self.oe_y.mincutoff = max(0.05, float(p["min_cutoff"]))
                    self.oe_x.beta = self.oe_y.beta = max(0.0, float(p["beta"]))
                    fx, fy = self.oe_x.filter(x, now), self.oe_y.filter(y, now)
                    # Deadzone Euclidean theo pixel trên màn hình để khử rung khi giữ đầu yên
                    dz = max(0.0, float(p["deadzone_px"]))
                    if self._last_xy is None or math.hypot(fx - self._last_xy[0], fy - self._last_xy[1]) >= dz:
                        self._last_xy = (fx, fy)
                        try:
                            self.mouse.move(fx, fy)
                        except Exception as e:  # FailSafeException khi con trỏ chạm góc màn hình
                            self.active = False
                            status = "failsafe"
                            print("[Mouse] dừng điều khiển:", type(e).__name__)
                for ev in events:
                    if ev == "pause":
                        self.active = False
                        status = "paused"
                        continue
                    try:
                        self.mouse.do(ev)
                    except Exception as e:
                        self.active = False
                        status = "failsafe"
                        print("[Mouse] dừng điều khiển:", type(e).__name__)
            else:
                status = "paused"
        self.st["gesture"] = status
        return ear_l, ear_r, mar, status, events

    def run(self):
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
            writer.writerow(["t", "fps", "infer_ms", "ear_l", "ear_r", "mar", "gesture", "events"])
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
            frame = cv2.flip(frame, 1)  # [BC] lật gương
            # Luồng 1 (Processing Frame): ảnh gốc + CLAHE cho MediaPipe Face Mesh
            proc = frame
            if config.USE_CLAHE:
                l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
                proc = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
            rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            res = face_mesh.process(rgb)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            now = time.perf_counter()
            # Luồng 2 (Display Frame): áp dụng bộ lọc làm đẹp riêng trước khi vẽ landmark & stream MJPEG
            beauty = self.get_beauty()
            disp = self._apply_beauty(frame.copy(), beauty) if beauty.get("enabled") else frame
            out = self._process(disp, res, now)
            dt = now - last
            last = now
            if dt > 0:
                self.st["fps"] = 0.9 * self.st["fps"] + 0.1 * (1.0 / dt) if self.st["fps"] else 1.0 / dt
            self.st["infer_ms"] = infer_ms
            if out is None and self.st["face"] is False:
                self.st["gesture"] = "no_face"
            if writer and out:
                writer.writerow(["%.3f" % (now - t_start), "%.1f" % self.st["fps"], "%.1f" % infer_ms,
                                 "%.3f" % out[0], "%.3f" % out[1], "%.3f" % out[2], out[3], "|".join(out[4])])
            self._publish(disp)
        if cap:
            cap.release()
        if logf:
            logf.close()
