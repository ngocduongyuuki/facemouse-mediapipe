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
