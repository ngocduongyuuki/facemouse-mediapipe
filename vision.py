"""Luồng thị giác máy tính: camera -> tiền xử lý -> MediaPipe -> đặc trưng -> lọc -> cử chỉ -> chuột -> khung hình JPEG."""
import csv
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
        self._last_pos = None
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
        pos = (int(round(x)), int(round(y)))
        if pos == self._last_pos:
            return
        self._last_pos = pos
        if self._pg:
            self._pg.moveTo(pos[0], pos[1])
        else:
            self.log.append(("move", pos[0], pos[1]))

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
        self._ear_ratio = (1.0, 1.0)
        self._gaze_neutral = (0.0, 0.0)
        self._stream_clients = 0
        self._no_face_frames = 0
        self._on_events = None
        self._last_ev = ""
        self._last_ev_t = 0.0
        self._log_path = log_path
        self.st = {"fps": 0.0, "ear_l": 0.0, "ear_r": 0.0, "mar": 0.0, "gesture": "idle",
                   "last_event": "", "infer_ms": 0.0, "e2e_ms": 0.0, "face": False, "cam_ok": False, "error": ""}

    # ---------- API cho Flask ----------
    def set_active(self, on):
        with self.lock:
            self.active = bool(on)
            self.engine.reset()
            self._reset_filters()
            self._last_c = None
            self.mouse._last_pos = None

    def set_params(self, d):
        with self.lock:
            for k, v in d.items():
                if k in config.DEFAULTS:
                    self.params[k] = float(v)

    def get_params(self):
        with self.lock:
            return dict(self.params)

    def _eye_thresholds(self, p):
        tau = float(p["ear_threshold"])
        rl, rr = self._ear_ratio
        return (float(np.clip(tau * rl, 0.08, 0.40)), float(np.clip(tau * rr, 0.08, 0.40)))

    def start_calibration(self):
        with self.lock:
            self._calib = {"t0": time.perf_counter(), "neutral": [], "gaze0": [], "mar0": [],
                           "ear": [], "ear_l": [], "ear_r": [], "ear_close": [], "mar": []}
            self._calib_msg = ""
            self.active = False

    def get_status(self):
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
        with self.lock:
            self._stream_clients += 1

    def stream_exit(self):
        with self.lock:
            self._stream_clients = max(0, self._stream_clients - 1)

    def wait_jpeg(self, last_id, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self._frame_id != last_id, timeout)
            return self._frame_id, self._jpeg

    def stop(self):
        self._stop_ev.set()

    # ---------- nội bộ ----------
    def _reset_filters(self):
        self.sm = {k: LastSavgol() for k in ("ear_l", "ear_r", "mar", "yaw", "pitch")}
        self.sm["gx"] = LastSavgol(config.SAVGOL_GAZE_WINDOW, config.SAVGOL_GAZE_POLY)
        self.sm["gy"] = LastSavgol(config.SAVGOL_GAZE_WINDOW, config.SAVGOL_GAZE_POLY)
        self.oe_x = OneEuro(beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF)
        self.oe_y = OneEuro(beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF)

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

    def _calib_feed(self, now, yaw, pitch, ear_l, ear_r, mar, gx=0.0, gy=0.0):
        c = self._calib
        e = now - c["t0"]
        n, eo, ec = config.CALIB_NEUTRAL_S, config.CALIB_EAR_OPEN_S, config.CALIB_EAR_CLOSE_S
        total = n + eo + ec + config.CALIB_MAR_S
        if e < n:
            c["neutral"].append((yaw, pitch))
            c["gaze0"].append((gx, gy))
            c["mar0"].append(mar)
        elif e < n + eo:
            c["ear"].append((ear_l + ear_r) / 2.0)
            c["ear_l"].append(ear_l)
            c["ear_r"].append(ear_r)
        elif e < n + eo + ec:
            c["ear_close"].append(min(ear_l, ear_r))
        elif e < total:
            c["mar"].append(mar)
        if e >= total:
            self._calib_finish()

    def _calib_finish(self):
        c, self._calib = self._calib, None
        if len(c["neutral"]) < 10 or len(c["ear"]) < 5:
            self._calib_msg = "Hiệu chỉnh thất bại: không thấy khuôn mặt đủ lâu. Hãy thử lại."
            return
        yaw0, pitch0 = np.mean(c["neutral"], axis=0)
        if len(c.get("gaze0", [])) >= 5:
            self._gaze_neutral = tuple(float(v) for v in np.mean(c["gaze0"], axis=0))
        ear_open = float(np.mean(c["ear"]))
        tau_ear = config.TAU_EAR_FACTOR * ear_open
        msg = "Xong: EAR_open=%.3f" % ear_open
        if len(c.get("ear_close", [])) >= 5:
            ear_closed = float(np.percentile(c["ear_close"], 20))
            msg += ", EAR_closed=%.3f" % ear_closed
            if ear_open - ear_closed < 0.05:
                msg += ", tau_EAR=%.3f (Cảnh báo: chênh lệch mở/nhắm mắt nhỏ: EAR_closed=%.3f)" % (tau_ear, ear_closed)
            elif tau_ear <= ear_closed + 0.01:
                tau_ear = float(np.clip(ear_closed + 0.45 * (ear_open - ear_closed), 0.12, 0.35))
                msg += ", tau_EAR=%.3f (đã tự chỉnh cho mắt nhỏ/kính)" % tau_ear
            else:
                msg += ", tau_EAR=%.3f" % tau_ear
        else:
            msg += ", tau_EAR=%.3f" % tau_ear
        upd = {"neutral_yaw": float(yaw0), "neutral_pitch": float(pitch0),
               "ear_threshold": tau_ear}
        if ear_open > 1e-6 and len(c.get("ear_l", [])) >= 5 and len(c.get("ear_r", [])) >= 5:
            el0, er0 = float(np.mean(c["ear_l"])), float(np.mean(c["ear_r"]))
            self._ear_ratio = (float(np.clip(el0 / ear_open, 0.6, 1.4)),
                               float(np.clip(er0 / ear_open, 0.6, 1.4)))
            if abs(el0 - er0) >= 0.02:
                tl, tr = self._eye_thresholds({"ear_threshold": tau_ear})
                msg += " (riêng L=%.3f, R=%.3f)" % (tl, tr)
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
        for eye_idx in (geometry.EYE_MP_RIGHT, geometry.EYE_MP_LEFT):
            pts = np.array([[int(px[i, 0]), int(px[i, 1])] for i in eye_idx], dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=1)
            for k, i in enumerate(eye_idx):
                color = (0, 255, 255) if k in (0, 3) else (0, 255, 0)
                cv2.circle(frame, (int(px[i, 0]), int(px[i, 1])), 2, color, -1)
        for i in geometry.IRIS_IDX:
            pt = (int(px[i, 0]), int(px[i, 1]))
            if i in (468, 473):
                cv2.circle(frame, pt, 3, (0, 0, 255), -1)
                cv2.circle(frame, pt, 4, (255, 255, 255), 1)
            else:
                cv2.circle(frame, pt, 1, (255, 255, 0), -1)
        for i in geometry.MOUTH:
            cv2.circle(frame, (int(px[i, 0]), int(px[i, 1])), 2, (255, 200, 0), -1)

    def _publish(self, frame):
        if self._stream_clients <= 0:
            return
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
        if ok:
            with self.cond:
                self._jpeg = buf.tobytes()
                self._frame_id += 1
                self.cond.notify_all()

    def _handle_no_face(self):
        self.engine.reset()
        self.st["face"] = False
        self.st["gesture"] = "no_face"
        self._no_face_frames += 1
        if self._no_face_frames >= 5:
            self._reset_filters()
            self._last_c = None
            self.mouse._last_pos = None
        return None

    def _process(self, frame, res, now):
        """Trả về (ear_l, ear_r, mar, gesture, events)."""
        h, w = frame.shape[:2]
        lms = res.multi_face_landmarks
        if not lms or len(lms[0].landmark) < 478:
            return self._handle_no_face()
        px = np.array([[p.x * w, p.y * h, p.z * w] for p in lms[0].landmark])
        if self._stream_clients > 0:
            self._draw(frame, px)
        li, ri = geometry.user_eye_indices()
        ear_l = self.sm["ear_l"].push(geometry.ear(px, li))
        ear_r = self.sm["ear_r"].push(geometry.ear(px, ri))
        mar = self.sm["mar"].push(geometry.mar(px))
        ew = (ear_l, ear_r) if config.USER_LEFT_IS_MP_RIGHT else (ear_r, ear_l)
        gx_raw, gy_raw = geometry.gaze(px, ear_weights=ew)
        gx_s, gy_s = self.sm["gx"].push(gx_raw), self.sm["gy"].push(gy_raw)
        pose = geometry.head_pose(px, w, h)
        if pose is None:
            return self._handle_no_face()
        self._no_face_frames = 0
        yaw = self.sm["yaw"].push(pose[0])
        pitch = self.sm["pitch"].push(pose[1])
        self.st.update(face=True, ear_l=ear_l, ear_r=ear_r, mar=mar)
        events, status = [], "idle"
        with self.lock:
            p = dict(self.params)
            active = self.active
            calibrating = self._calib is not None
            if calibrating:
                self._calib_feed(now, yaw, pitch, ear_l, ear_r, mar, gx_s, gy_s)
                status = "calibrating"
            elif active:
                hx, hy = geometry.head_vec(yaw, pitch, p)
                tau_l, tau_r = self._eye_thresholds(p)
                pe = dict(p, ear_threshold_l=tau_l, ear_threshold_r=tau_r)
                events, status, freeze = self.engine.update(now, ear_l, ear_r, mar, hy, pe)
                if not freeze:
                    gx = float(np.clip(gx_s - self._gaze_neutral[0], -1.0, 1.0))
                    gy = float(np.clip(gy_s - self._gaze_neutral[1], -1.0, 1.0))
                    c = geometry.cursor_vec(hx, hy, gx, gy, p["gaze_alpha"])
                    if self._last_c is None or max(abs(c[0] - self._last_c[0]), abs(c[1] - self._last_c[1])) >= config.DEADZONE:
                        self._last_c = c
                    x, y = geometry.map_to_screen(self._last_c[0], self._last_c[1], p["sensitivity"], *self.mouse.size)
                    self.oe_x.mincutoff = self.oe_y.mincutoff = config.one_euro_mincutoff(p["smoothing_factor"])
                    try:
                        self.mouse.move(self.oe_x.filter(x, now), self.oe_y.filter(y, now))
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
        if events:
            self._last_ev = events[-1]
            self._last_ev_t = now
            if self._on_events:
                self._on_events(events)
        self.st["last_event"] = self._last_ev if (now - self._last_ev_t) < 1.2 else ""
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
        if cap:
            cap.release()
        if logf:
            logf.close()
