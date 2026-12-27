"""Các bộ lọc khử rung và làm mượt tín hiệu của hệ thống FaceMouse:
- OneEuro: lọc thông thấp thích nghi theo vận tốc (Casiez et al., CHI 2012) cho góc đầu.
- SoftDeadzone2D: vùng chết mềm hình elip kèm khóa dừng; MotionGate: khóa chống trôi theo độ lệch + vận tốc.
- LastSavgol: Savitzky-Golay lấy điểm cuối cửa sổ cho EAR, MAR và hướng nhìn (gaze)."""
import math
from collections import deque

import numpy as np
from scipy.signal import savgol_filter

import config


class OneEuro:
    """Bộ lọc 1€ thích nghi: cắt mạnh khi đứng yên (mincutoff) và mở băng thông khi quay nhanh (beta)."""

    def __init__(self, mincutoff=1.0, beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF):
        """Khởi tạo bộ lọc 1€ với tần số cắt nền mincutoff (Hz), hệ số nhạy tốc độ beta và dcutoff (Hz)."""
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.reset()

    def reset(self):
        """Xóa trạng thái mẫu trước (_x), đạo hàm đã lọc (_dx) và mốc thời gian (_t)."""
        self._x = None
        self._dx = 0.0
        self._t = None

    @staticmethod
    def _alpha(te, cutoff):
        """Tính hệ số làm mượt mũ alpha ∈ (0, 1] từ chu kỳ mẫu te (s) và tần số cắt cutoff (Hz)."""
        cutoff = max(float(cutoff), 1e-6)
        te = max(float(te), 1e-6)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x, t):
        """Lọc một mẫu x tại thời điểm t (giây). Đầu ra: giá trị đã làm mượt cùng đơn vị với x."""
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._dx, self._t = x, 0.0, t
            return x
        # --- [Bước 1] Ước lượng & làm mượt đạo hàm vận tốc ---
        te = t - self._t
        dx = (x - self._x) / te
        a_d = self._alpha(te, self.dcutoff)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        # --- [Bước 2] Cập nhật tần số cắt động & lọc tín hiệu ---
        cutoff = self.mincutoff + self.beta * abs(self._dx)
        a = self._alpha(te, cutoff)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x


class SoftDeadzone2D:
    """Vùng chết mềm kiểu "dây xích" (leash) hình elip bán kính (rx, ry) quanh điểm neo.

    - Điểm vào dao động BÊN TRONG elip: điểm neo đứng yên tuyệt đối -> con trỏ không rung.
    - Điểm vào ra NGOÀI elip: điểm neo bị kéo theo, chỉ đi đúng phần vượt ra -> chuyển động liên tục,
      không nhảy bậc như vùng chết cứng cũ (cũ: chờ lệch >= DEADZONE rồi nhảy cả bước ~20 px).
    - Khóa dừng (sticky stop, tùy chọn): điểm neo đứng yên liên tục >= lock_after_s thì bán kính nới lên lock_gain lần
    để ghim con trỏ vào mục tiêu (lúc nhìn 1 điểm / chuẩn bị nháy click). Khi bắt đầu đi, bán kính thu về 1x dần trong
    unlock_s giây (không thu ngay, tránh giật bước).
    """

    def __init__(self, rx, ry, lock_after_s=None, lock_gain=1.0, unlock_s=0.2):
        """Khởi tạo vùng chết elip với bán kính (rx, ry) và tùy chọn khóa dừng (lock_after_s, lock_gain, unlock_s)."""
        self.rx, self.ry = float(rx), float(ry)
        self.lock_after_s, self.lock_gain, self.unlock_s = lock_after_s, float(lock_gain), max(float(unlock_s), 1e-3)
        self.reset()

    def reset(self):
        """Đưa điểm neo (a), hệ số nới bán kính (scale) và bộ đếm thời gian về trạng thái ban đầu."""
        self.a = None
        self.scale = 1.0
        self._still_since = None
        self._t = None

    def update(self, x, y, t=None):
        """Cập nhật tọa độ chuẩn hóa (x, y) tại thời điểm t. Đầu ra: vị trí điểm neo (ax, ay) đã khử rung."""
        if self.a is None:
            self.a = (float(x), float(y))
            self._still_since = self._t = t
            return self.a
        dt = 0.0 if (t is None or self._t is None) else max(0.0, t - self._t)
        self._t = t
        # --- [Bước 1] Kiểm tra khóa dừng khi đứng yên đủ lâu ---
        locking = self.lock_after_s is not None and t is not None and self.lock_gain > 1.0
        if locking and self._still_since is not None and t - self._still_since >= self.lock_after_s:
            self.scale = self.lock_gain                       # nới bán kính: không làm điểm neo dịch đi
        # --- [Bước 2] Kéo neo liên tục nếu vượt biên elip & thu dần bán kính ---
        dx, dy = x - self.a[0], y - self.a[1]
        rx, ry = max(self.rx * self.scale, 1e-9), max(self.ry * self.scale, 1e-9)
        d = math.hypot(dx / rx, dy / ry)        # khoảng cách chuẩn hóa theo elip (1.0 = đúng biên)
        if d > 1.0:
            k = (d - 1.0) / d
            self.a = (self.a[0] + k * dx, self.a[1] + k * dy)
            self._still_since = t
            if locking and self.scale > 1.0:                  # đang đi: thu bán kính về 1x dần
                self.scale = max(1.0, self.scale - (self.lock_gain - 1.0) * dt / self.unlock_s)
        return self.a


class MotionGate:
    """Khóa con trỏ khi đầu không chủ động di chuyển (đo bằng góc đầu, đơn vị độ).

    - Đứng yên: đầu vẫn tự trôi chậm (thở, tư thế) và có nhiễu nhanh -> giữ nguyên đầu ra, không rung.
    - Bắt đầu đi khi góc đầu vừa lệch > move_deg so với lúc khóa VỪA có vận tốc > move_speed (°/s, hồi quy
      trên win_s giây). Trôi chậm thì xa nhưng chậm, nhiễu thì nhanh nhưng không xa, nên hiếm khi thỏa cả hai.
    - Khi đi: đầu ra đi theo phần đầu quay kể từ đầu cửa sổ, nên phần trôi tích lũy lúc khóa không làm lệch hướng.
      Độ lệch này được trả dần về 0 (offset_tau_s) trong lúc đang đi.
    - Dừng lại khi vận tốc < stop_speed liên tục stop_s giây.
    - Trong rearm_s giây sau khi vừa dừng, ngưỡng bắt đầu đi hạ xuống (rearm_deg, rearm_speed) để chỉnh tiếp dễ.
    """

    def __init__(self, move_deg, move_speed, stop_speed, stop_s, win_s, offset_tau_s,
                 rearm_s=0.0, rearm_deg=None, rearm_speed=None):
        """Khởi tạo bộ khóa theo độ lệch (move_deg), vận tốc (move_speed/stop_speed), cửa sổ hồi quy (win_s) và ngưỡng re-arm."""
        self.move_deg, self.move_speed = float(move_deg), float(move_speed)
        self.stop_speed, self.stop_s = float(stop_speed), float(stop_s)
        self.win_s, self.offset_tau_s = float(win_s), max(float(offset_tau_s), 1e-3)
        self.rearm_s = float(rearm_s)
        self.rearm_deg = self.move_deg if rearm_deg is None else float(rearm_deg)
        self.rearm_speed = self.move_speed if rearm_speed is None else float(rearm_speed)
        self.reset()

    def reset(self):
        """Xóa lịch sử góc, trạng thái đang đi/khóa và độ lệch trôi tích lũy."""
        self.h = deque()
        self.moving = False
        self.out = None
        self.ref = None
        self.off = (0.0, 0.0)
        self.slow_since = None
        self._t = None
        self.stop_t = None

    def _speed(self):
        """Ước lượng độ lớn vận tốc góc (°/s) bằng hồi quy tuyến tính trên cửa sổ lịch sử self.h."""
        if len(self.h) < 4:
            return 0.0
        tt = np.array([q[0] for q in self.h])
        v = np.array([(q[1], q[2]) for q in self.h])
        tc = tt - tt.mean()
        den = float((tc ** 2).sum())
        if den <= 0.0:
            return 0.0
        sl = (tc[:, None] * (v - v.mean(0))).sum(0) / den
        return math.hypot(sl[0], sl[1])

    def update(self, x, y, t):
        """Cập nhật góc đầu (yaw, pitch) tại thời điểm t. Đầu ra: góc đầu (out_x, out_y) đã khóa chống trôi."""
        # --- [Bước 1] Cập nhật cửa sổ lịch sử & ước lượng vận tốc ---
        x, y = float(x), float(y)
        self.h.append((t, x, y))
        while self.h and t - self.h[0][0] > self.win_s:
            self.h.popleft()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self.out is None:
            self.out, self.ref = (x, y), (x, y)
            return self.out
        v = self._speed()
        # --- [Bước 2] Kiểm tra điều kiện mở khóa / re-arm ---
        if not self.moving:
            rearm = self.stop_t is not None and t - self.stop_t < self.rearm_s
            r_go, v_go = (self.rearm_deg, self.rearm_speed) if rearm else (self.move_deg, self.move_speed)
            if math.hypot(x - self.ref[0], y - self.ref[1]) > r_go and v > v_go:
                x0, y0 = self.h[0][1], self.h[0][2]
                self.off = (self.out[0] - x0, self.out[1] - y0)
                self.moving, self.slow_since = True, None
            else:
                return self.out
        # --- [Bước 3] Trả dần độ lệch trôi & kiểm tra điều kiện khóa lại ---
        k = math.exp(-dt / self.offset_tau_s)
        self.off = (self.off[0] * k, self.off[1] * k)
        self.out = (x + self.off[0], y + self.off[1])
        if v < self.stop_speed:
            if self.slow_since is None:
                self.slow_since = t
            if t - self.slow_since >= self.stop_s:
                self.moving, self.ref, self.stop_t = False, (x, y), t
        else:
            self.slow_since = None
        return self.out


class LastSavgol:
    """Savitzky-Golay (window=5, poly=2) rồi lấy điểm CUỐI cửa sổ: không thêm độ trễ trung tâm cửa sổ."""

    def __init__(self, window=config.SAVGOL_WINDOW, poly=config.SAVGOL_POLY):
        """Khởi tạo bộ đệm vòng với độ dài cửa sổ window và bậc đa thức poly."""
        self.window, self.poly = window, poly
        self.buf = deque(maxlen=window)

    def reset(self):
        """Xóa toàn bộ mẫu cũ trong bộ đệm cửa sổ."""
        self.buf.clear()

    def push(self, x):
        """Đưa thêm 1 mẫu x vào cửa sổ và trả về giá trị Savitzky-Golay tại điểm cuối (hoặc x nếu chưa đầy)."""
        self.buf.append(float(x))
        if len(self.buf) < self.window:
            return float(x)
        return float(savgol_filter(np.array(self.buf), self.window, self.poly, mode="interp")[-1])
