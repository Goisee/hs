# -*- coding: utf-8 -*-
"""2D 常速度卡尔曼滤波(纯 numpy)。

状态向量 x = [px, py, vx, vy]^T, 观测量 z = [px, py]^T。
模型:
    转移  x_{k+1} = F x_k + w,   w ~ N(0, Q)
    观测  z_k     = H x_k + v,   v ~ N(0, R)

用于逐目标维护位置与速度, predict() 给出下一帧预测位置供匹配, update() 融合检测。
"""
from __future__ import annotations

import numpy as np


class Kalman2D:
    """单目标的 2D 常速度卡尔曼滤波。"""

    def __init__(self, dt: float = 1.0 / 30.0,
                 process_noise: float = 1.0,
                 meas_noise: float = 4.0):
        self.dt = float(dt)
        # 状态: [px, py, vx, vy]
        self.x = np.zeros(4, dtype=np.float64)
        # 状态协方差
        self.P = np.eye(4, dtype=np.float64) * 1e3
        # 转移矩阵
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=np.float64)
        # 观测矩阵
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=np.float64)
        # 过程噪声(加速度不确定性)
        self.Q = np.eye(4, dtype=np.float64) * process_noise
        self.Q[2, 2] = self.Q[3, 3] = process_noise
        # 观测噪声
        self.R = np.eye(2, dtype=np.float64) * meas_noise
        self._initialized = False

    def set_dt(self, dt: float) -> None:
        self.dt = float(dt)
        self.F[0, 2] = self.F[1, 3] = self.dt

    def init(self, px: float, py: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x[0], self.x[1], self.x[2], self.x[3] = px, py, vx, vy
        self.P = np.eye(4, dtype=np.float64) * 1e3
        self._initialized = True

    def predict(self) -> tuple[float, float]:
        """时间推进一步, 返回预测位置 (px, py)。"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, zx: float, zy: float) -> None:
        """融合观测 (zx, zy)。"""
        z = np.array([zx, zy], dtype=np.float64)
        y = z - self.H @ self.x          # 新息
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

    @property
    def pos(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def vel(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    def mahalanobis(self, zx: float, zy: float) -> float:
        """观测 (zx,zy) 到预测分布的马氏距离平方。用于门控: 过大则该匹配不可信。"""
        z = np.array([zx, zy], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        return float(y @ np.linalg.inv(S) @ y)
