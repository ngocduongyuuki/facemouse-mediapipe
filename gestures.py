"""Máy trạng thái hữu hạn (FSM) nhận diện cử chỉ khuôn mặt cho FaceMouse (mục 3.3.3, Bảng 3.1).
Xử lý thuần logic từ đặc trưng EAR, MAR và pitch chuẩn hóa để phát hiện click trái/phải/đúp,
cuộn trang bằng miệng + gật/ngẩng đầu và cử chỉ ghép tạm dừng/tiếp tục không cần dùng tay.

Sự kiện trả về: 'left_click', 'right_click', 'double_click', 'pause', 'scroll:+N' (lên) / 'scroll:-N' (xuống).

Cách đo nháy đúp (xem README): lần nháy trái thứ hai phải BẮT ĐẦU trong vòng DOUBLE_GAP_S kể từ lúc lần thứ nhất kết thúc.
Click trái đơn được thực hiện khi hết thời gian chờ này (độ trễ cảm nhận của click trái = thời gian giữ + DOUBLE_GAP_S),
trừ khi tắt nháy đúp (config.DOUBLE_CLICK_ENABLED = False) hoặc bật click tức thì (config.LEFT_CLICK_INSTANT = True).
"""
import config


class GestureEngine:
    """Bộ máy trạng thái nhận diện cử chỉ từ chuỗi (t, ear_l, ear_r, mar, pitch_n)."""

    def __init__(self):
        """Khởi tạo bộ máy trạng thái cử chỉ và đưa toàn bộ bộ đếm về giá trị mặc định."""
        self.reset()

    def reset(self):
        """Đặt lại toàn bộ trạng thái nháy mắt, cuộn trang, tạm dừng và tiến độ đếm ngược."""
        self.wink = {"L": None, "R": None}
        self.bad = {"L": False, "R": False}
        self.both_start = None
        self.pause_sent = False
        self.pending_t = None
        self.second_started = False
        self.mouth_start = None
        self.mouth_pause_start = None
        self.mouth_pause_sent = False
        self.has_scrolled_in_mouth_open = False
        self.pause_progress = 0.0
        self.last_scroll = -1e9
        self.last_left_t = None
        self.last_event_free = -1e9  # thời điểm gần nhất mắt/miệng trở lại trạng thái bình thường
        self.min_ear = {"L": 9.0, "R": 9.0}
        self.last_both_closed_t = -1e9
        self.combo_eyes_t = None
        self.combo_mouth_t = None
        self.combo_start = None
        self.combo_lock = False

    def _abort(self, side, events):
        """Hủy nhịp nháy mắt đang dở của mắt 'side' ('L'/'R'); nếu đang chờ nháy thứ 2 thì vẫn giữ click trái đầu."""
        self.wink[side] = None
        self.bad[side] = False
        if side == "L" and self.pending_t is not None and self.second_started:
            events.append("left_click")
            self.pending_t = None
            self.second_started = False

    def update(self, t, ear_l, ear_r, mar, pitch_n, p):
        """Cập nhật máy trạng thái khi hệ thống đang hoạt động.
        Đầu vào: thời gian t (s), ear_l, ear_r, mar, pitch_n (chuẩn hóa) và dict tham số p.
        Đầu ra: (events, status, freeze)."""
        # --- [Bước 1] Bảo vệ mất dấu landmark & kiểm tra click trái chờ ---
        tau = p["ear_threshold"]
        tau_l = p.get("ear_threshold_l", tau)
        tau_r = p.get("ear_threshold_r", tau)
        tau_m = p["mar_threshold"]
        dwell = p["dwell_time"]
        events = []
        status = "idle"
        # Bảo vệ landmark mờ / mất dấu: tuyệt đối không hiểu nhầm EAR <= 0.01 là nhắm mắt/há miệng pause
        if ear_l <= 0.01 or ear_r <= 0.01:
            self.both_start = None
            self.pause_sent = False
            self.mouth_pause_start = None
            self.mouth_pause_sent = False
            self.has_scrolled_in_mouth_open = False
            self.pause_progress = 0.0
        closed = {"L": ear_l < tau_l, "R": ear_r < tau_r}
        rel = {"L": ear_l - tau_l, "R": ear_r - tau_r}
        other_side = {"L": "R", "R": "L"}

        if self.pending_t is not None and not self.second_started and t - self.pending_t > config.DOUBLE_GAP_S:
            events.append("left_click")
            self.pending_t = None

        # --- [Bước 2] Phát hiện nhắm 2 mắt (chớp tự nhiên / dự phòng pause mắt) ---
        both_closed = closed["L"] and closed["R"]
        if both_closed:
            for s in ("L", "R"):
                o = other_side[s]
                if (self.wink[s] is not None
                        and rel[o] > -config.WINK_HOLD_OTHER_TOL
                        and (rel[o] - rel[s]) >= config.WINK_DIFF_MIN):
                    both_closed = False
                    break

        if both_closed:
            self.last_both_closed_t = t
            for s in ("L", "R"):
                if self.wink[s] is not None:
                    self._abort(s, events)
            deep_both = (
                ear_l < tau_l * config.PAUSE_DEEP_FACTOR
                and ear_r < tau_r * config.PAUSE_DEEP_FACTOR
            )
            if config.PAUSE_BY_EYES_ENABLED and deep_both:
                if self.both_start is None:
                    self.both_start = t
                if t - self.both_start >= config.PAUSE_HOLD_S and not self.pause_sent:
                    events.append("pause")
                    self.pause_sent = True
            else:
                self.both_start = None
                self.pause_sent = False
            status = "both_closed"
        else:
            if self.both_start is not None:
                self.both_start = None
                self.pause_sent = False
                self.last_event_free = t
            # --- [Bước 3] Máy trạng thái nháy từng mắt (trái / phải / nháy đúp) ---
            for s in ("L", "R"):
                o = other_side[s]
                diff = rel[o] - rel[s]
                if self.wink[s] is None:
                    is_wink = closed[s] and (
                        rel[o] > config.WINK_OTHER_MARGIN
                        or (rel[o] >= 0.0 and diff >= config.WINK_DIFF_MIN)
                    )
                else:
                    eye_still_closed = rel[s] < config.WINK_RELEASE_HYST
                    other_ok = (rel[o] >= -config.WINK_HOLD_OTHER_TOL
                                and diff >= (config.WINK_DIFF_MIN * 0.5))
                    is_wink = eye_still_closed and other_ok
                if is_wink:
                    if self.wink[s] is None:
                        self.wink[s] = t
                        self.bad[s] = (t - self.last_both_closed_t) < config.BLINK_TAIL_S
                        self.min_ear[s] = 9.0
                        if s == "L" and self.pending_t is not None and t - self.pending_t <= config.DOUBLE_GAP_S:
                            self.second_started = True
                    self.min_ear[s] = min(self.min_ear[s], ear_l if s == "L" else ear_r)
                    if mar > tau_m:
                        self.bad[s] = True
                    if t - self.wink[s] > config.WINK_MAX_S:
                        self.bad[s] = True
                    status = "wink_left" if s == "L" else "wink_right"
                elif self.wink[s] is not None:
                    if closed[s]:  # mắt còn nhắm nhưng mắt kia cũng khép dần: mơ hồ, hủy
                        self._abort(s, events)
                    else:
                        dur = t - self.wink[s]
                        tau_s = tau_l if s == "L" else tau_r
                        deep = self.min_ear[s] < tau_s * config.WINK_DEEP_FACTOR
                        valid = (not self.bad[s]) and deep and dwell <= dur <= config.WINK_MAX_S
                        self.wink[s] = None
                        self.bad[s] = False
                        self.last_event_free = t
                        if s == "R":
                            if valid:
                                events.append("right_click")
                        else:
                            self._left_release(valid, t, events, t - dur)

        # --- [Bước 4] Xử lý há miệng: cuộn trang hoặc tạm dừng kiểu cũ ---
        if mar > tau_m and not both_closed:
            if self.mouth_start is None:
                self.mouth_start = t
            if abs(pitch_n) > config.SCROLL_DEADZONE:
                # Đang ngẩng/cúi đầu để cuộn: khóa hẳn pause trong suốt lần há miệng này
                self.has_scrolled_in_mouth_open = True
                self.mouth_pause_start = None
                self.mouth_pause_sent = False
                self.pause_progress = 0.0
                if t - self.mouth_start >= config.SCROLL_HOLD_S:
                    status = "scroll"
                    if t - self.last_scroll >= config.SCROLL_INTERVAL_S:
                        if pitch_n < -config.SCROLL_DEADZONE:
                            events.append("scroll:+%d" % config.SCROLL_STEP)
                            self.last_scroll = t
                        elif pitch_n > config.SCROLL_DEADZONE:
                            events.append("scroll:-%d" % config.SCROLL_STEP)
                            self.last_scroll = t
            elif (config.MOUTH_PAUSE_ENABLED and not self.has_scrolled_in_mouth_open
                    and ear_l > 0.01 and ear_r > 0.01):
                # Há miệng rõ giữ thẳng đầu 1.5s -> Tạm dừng (100% không dùng tay)
                if t - self.mouth_start >= config.SCROLL_HOLD_S:
                    status = "mouth_hold"
                if self.mouth_pause_start is None:
                    self.mouth_pause_start = t
                held = t - self.mouth_pause_start
                if not self.mouth_pause_sent:
                    self.pause_progress = min(1.0, max(0.0, held / config.MOUTH_PAUSE_HOLD_S))
                if held >= config.MOUTH_PAUSE_HOLD_S and not self.mouth_pause_sent:
                    events.append("pause")
                    self.mouth_pause_sent = True
                    self.pause_progress = 0.0
                    status = "pause_toggle"
            else:
                self.mouth_pause_start = None
                self.pause_progress = 0.0
        else:
            if self.mouth_start is not None:
                self.last_event_free = t
            self.mouth_start = None
            self.mouth_pause_start = None
            self.mouth_pause_sent = False
            self.has_scrolled_in_mouth_open = False
            self.pause_progress = 0.0

        # --- [Bước 5] Cử chỉ ghép tạm dừng (nhắm 2 mắt trước rồi há miệng) ---
        if config.PAUSE_COMBO_ENABLED:
            if self._combo_step(t, ear_l, ear_r, mar, p):
                events.append("pause")
                status = "pause_toggle"
            elif self.combo_start is not None:
                status = "pause_hold"
            self.pause_progress = max(self.pause_progress, self._combo_progress(t))

        # --- [Bước 6] Tính cờ đóng băng con trỏ (cursor freeze) ---
        pre_wink = (config.PRE_WINK_FREEZE_MARGIN > 0.0
                    and (rel["L"] < config.PRE_WINK_FREEZE_MARGIN or rel["R"] < config.PRE_WINK_FREEZE_MARGIN))
        freeze = (closed["L"] or closed["R"] or pre_wink or mar > tau_m
                  or (t - self.last_event_free) < config.FREEZE_AFTER_REOPEN_S)
        return events, status, freeze

    def _combo_step(self, t, ear_l, ear_r, mar, p):
        """Nhắm 2 mắt trước rồi há miệng, giữ COMBO_HOLD_S: trả về True một lần."""
        tau = p["ear_threshold"]
        tau_l = p.get("ear_threshold_l", tau)
        tau_r = p.get("ear_threshold_r", tau)
        seen = ear_l > 0.01 and ear_r > 0.01
        closed = seen and ear_l < tau_l and ear_r < tau_r
        deep = (closed and ear_l < tau_l * config.PAUSE_DEEP_FACTOR
                and ear_r < tau_r * config.PAUSE_DEEP_FACTOR)
        if not closed:
            self.combo_eyes_t = None
        elif deep and self.combo_eyes_t is None:
            self.combo_eyes_t = t
        if mar > p["mar_threshold"]:
            if self.combo_mouth_t is None:
                self.combo_mouth_t = t
        else:
            self.combo_mouth_t = None
        on = (self.combo_eyes_t is not None and self.combo_mouth_t is not None
              and self.combo_mouth_t - self.combo_eyes_t >= config.COMBO_EYES_FIRST_S)
        if not on:
            self.combo_start = None
            self.combo_lock = False
            return False
        if self.combo_lock:
            return False
        if self.combo_start is None:
            self.combo_start = t
        if t - self.combo_start >= config.COMBO_HOLD_S:
            self.combo_start = None
            self.combo_lock = True
            return True
        return False

    def _combo_progress(self, t):
        """Tính tiến độ [0.0..1.0] của cử chỉ ghép tạm dừng/tiếp tục để hiển thị thanh tiến độ trên web."""
        if self.combo_start is None or self.combo_lock:
            return 0.0
        return min(1.0, max(0.0, (t - self.combo_start) / config.COMBO_HOLD_S))

    def update_paused(self, t, ear_l, ear_r, mar, pitch_n, p):
        """Cập nhật ở chế độ tạm dừng: chỉ lắng nghe cử chỉ bật lại không dùng tay. Đầu ra: True nếu resume."""
        if config.PAUSE_COMBO_ENABLED and self._combo_step(t, ear_l, ear_r, mar, p):
            self.pause_progress = 0.0
            return True
        if config.MOUTH_PAUSE_ENABLED:
            resumed = self._mouth_resume(t, ear_l, ear_r, mar, pitch_n, p)
        else:
            resumed = False
            self.pause_progress = 0.0
        if config.PAUSE_COMBO_ENABLED and not resumed:
            self.pause_progress = max(self.pause_progress, self._combo_progress(t))
        return resumed

    def _mouth_resume(self, t, ear_l, ear_r, mar, pitch_n, p):
        """Há miệng giữ thẳng 1.5s để tiếp tục (100% hands-free)."""
        if ear_l <= 0.01 or ear_r <= 0.01 or mar <= p["mar_threshold"]:
            self.mouth_pause_start = None
            self.mouth_pause_sent = False
            self.has_scrolled_in_mouth_open = False
            self.pause_progress = 0.0
            return False
        if abs(pitch_n) > config.SCROLL_DEADZONE:
            self.mouth_pause_start = None
            self.pause_progress = 0.0
            return False
        if self.mouth_pause_start is None:
            self.mouth_pause_start = t
        held = t - self.mouth_pause_start
        if not self.mouth_pause_sent:
            self.pause_progress = min(1.0, max(0.0, held / config.MOUTH_PAUSE_HOLD_S))
        if held >= config.MOUTH_PAUSE_HOLD_S and not self.mouth_pause_sent:
            self.mouth_pause_sent = True
            self.pause_progress = 0.0
            return True
        return False

    def _left_release(self, valid, t, events, start=None):
        """Xử lý thời điểm mở mắt sau khi nháy trái: phát 'left_click' ngay hoặc gộp thành 'double_click'."""
        if not config.DOUBLE_CLICK_ENABLED:
            if valid:
                events.append("left_click")
            return
        if config.LEFT_CLICK_INSTANT:
            if not valid:
                return
            if self.last_left_t is not None and start is not None and start - self.last_left_t <= config.DOUBLE_GAP_S:
                events.append("double_click")
                self.last_left_t = None
            else:
                events.append("left_click")
                self.last_left_t = t
            return
        if self.pending_t is not None and self.second_started:
            if valid:
                events.append("double_click")
            else:
                events.append("left_click")  # lần thứ hai không hợp lệ: vẫn giữ click của lần thứ nhất
            self.pending_t = None
            self.second_started = False
        elif valid:
            self.pending_t = t
            self.second_started = False
