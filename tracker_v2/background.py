# -*- coding: utf-8 -*-
"""背景刚体运动估计。

石盘(及刻在其上的所有干扰坑)整体做刚体平移; 目标独立运动。用「所有轨迹速度的中位数」
估计背景速度(干扰坑数量远多于目标, 中位数对目标这个离群点稳健), 并累计成背景位移。
匹配在"相对背景的残差坐标"下进行: 干扰坑静止, 目标成为唯一运动者。
"""
from __future__ import annotations

import cv2
import numpy as np


def phase_shift(prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float]:
    """相位相关测两帧灰度的刚体平移(px)。返回 (dx, dy)。"""
    (dx, dy), _resp = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(cur_gray))
    return float(dx), float(dy)


class RigidBackground:
    def __init__(self, alpha: float = 0.25):
        self.alpha = float(alpha)
        self.shift = np.zeros(2, dtype=np.float64)   # 累计背景平移 (bx, by)
        self.vel = np.zeros(2, dtype=np.float64)     # 平滑后的背景速度
        self._init = False

    def reset(self) -> None:
        self.shift = np.zeros(2, dtype=np.float64)
        self.vel = np.zeros(2, dtype=np.float64)
        self._init = False

    def update(self, vel: tuple[float, float], dt: float) -> None:
        """vel = 本帧背景速度估计(px/s), dt = 帧间隔(秒)。"""
        v = np.array([vel[0], vel[1]], dtype=np.float64)
        if not self._init:
            self.vel = v.copy()
            self._init = True
        else:
            self.vel = (1.0 - self.alpha) * self.vel + self.alpha * v
        self.shift += self.vel * dt

    def update_shift(self, shift: tuple[float, float], dt: float) -> None:
        """用直接测得的帧间平移 shift(px) 更新(相位相关等)。dt 用于估计速度。"""
        s = np.array([shift[0], shift[1]], dtype=np.float64)
        v = s / dt
        if not self._init:
            self.vel = v.copy()
            self._init = True
        else:
            self.vel = (1.0 - self.alpha) * self.vel + self.alpha * v
        self.shift += s

    def to_residual(self, x: float, y: float) -> tuple[float, float]:
        return float(x - self.shift[0]), float(y - self.shift[1])

    def to_screen(self, rx: float, ry: float) -> tuple[float, float]:
        return float(rx + self.shift[0]), float(ry + self.shift[1])

    def velocity(self) -> tuple[float, float]:
        return float(self.vel[0]), float(self.vel[1])
