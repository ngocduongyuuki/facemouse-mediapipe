"""Bộ lọc: 1€ (Casiez, Roussel, Vogel, CHI 2012) cho tọa độ con trỏ; Savitzky-Golay điểm cuối cửa sổ cho EAR/MAR/hướng nhìn."""
import math
from collections import deque

import numpy as np
from scipy.signal import savgol_filter

import config


class OneEuro:
    def __init__(self, mincutoff=1.0, beta=config.ONE_EURO_BETA, dcutoff=config.ONE_EURO_DCUTOFF):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = 0.0
        self._t = None

    @staticmethod
    def _alpha(te, cutoff):
        cutoff = max(float(cutoff), 1e-6)
        te = max(float(te), 1e-6)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x, t):
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._dx, self._t = x, 0.0, t
            return x
        te = t - self._t
        dx = (x - self._x) / te
        a_d = self._alpha(te, self.dcutoff)
        self._dx = a_d * dx + (1 - a_d) * self._dx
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
        self.rx, self.ry = float(rx), float(ry)
        self.lock_after_s, self.lock_gain, self.unlock_s = lock_after_s, float(lock_gain), max(float(unlock_s), 1e-3)
        self.reset()

    def reset(self):
        self.a = None
        self.scale = 1.0
        self._still_since = None
        self._t = None

    def update(self, x, y, t=None):
        if self.a is None:
            self.a = (float(x), float(y))
            self._still_since = self._t = t
            return self.a
        dt = 0.0 if (t is None or self._t is None) else max(0.0, t - self._t)
        self._t = t
        locking = self.lock_after_s is not None and t is not None and self.lock_gain > 1.0
        if locking and self._still_since is not None and t - self._still_since >= self.lock_after_s:
            self.scale = self.lock_gain                       # nới bán kính: không làm điểm neo dịch đi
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


class LastSavgol:
    """Savitzky-Golay (window=5, poly=2) rồi lấy điểm CUỐI cửa sổ: không thêm độ trễ trung tâm cửa sổ."""

    def __init__(self, window=config.SAVGOL_WINDOW, poly=config.SAVGOL_POLY):
        self.window, self.poly = window, poly
        self.buf = deque(maxlen=window)

    def reset(self):
        self.buf.clear()

    def push(self, x):
        self.buf.append(float(x))
        if len(self.buf) < self.window:
            return float(x)
        return float(savgol_filter(np.array(self.buf), self.window, self.poly, mode="interp")[-1])
