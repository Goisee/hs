# -*- coding: utf-8 -*-
"""一欧元滤波(One-Euro Filter, Casiez et al. 2012)。

低速时加大平滑抑制抖动, 高速时减小平滑保证跟手。用于控鼠/输出点的高频平滑。
"""
from __future__ import annotations

import math


def _lowpass(alpha: float, prev: float, x: float) -> float:
    return alpha * x + (1.0 - alpha) * prev


class OneEuroFilter:
    """对 2D 点做一欧元滤波。

    min_cutoff: 低速时的截止频率(越小越平滑)
    beta      : 速度增益(越大高速时越跟手)
    d_cutoff  : 对速度求导所用的截止频率
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007,
                 d_cutoff: float = 1.0, fps: float = 60.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.fps = float(fps)
        self.dt = 1.0 / fps if fps > 0 else 1.0 / 60.0
        self._x_prev = None
        self._dx_prev = 0.0
        self._dy_prev = 0.0

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / self.dt)

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        if self._x_prev is None:
            self._x_prev = (float(x), float(y))
            return self._x_prev
        px, py = self._x_prev
        # 速度
        dx = (x - px) / self.dt
        dy = (y - py) / self.dt
        self._dx_prev = _lowpass(self._alpha(self.d_cutoff), self._dx_prev, dx)
        self._dy_prev = _lowpass(self._alpha(self.d_cutoff), self._dy_prev, dy)
        # 速度相关的动态截止频率
        speed = math.hypot(self._dx_prev, self._dy_prev)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff)
        fx = _lowpass(a, px, x)
        fy = _lowpass(a, py, y)
        self._x_prev = (fx, fy)
        return fx, fy

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._dy_prev = 0.0
