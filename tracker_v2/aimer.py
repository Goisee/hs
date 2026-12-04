# -*- coding: utf-8 -*-
"""前瞻补偿 + 独立 60Hz 控鼠线程 + 一欧元滤波。

视觉线程每帧更新最新 aim_pos, 控鼠线程以 60Hz 独立插值/平滑并把光标移到目标点。
在 Windows 用 ctypes SetCursorPos 移动光标; 非 Windows 或未启用时只维护状态、不真正动鼠标。
"""
from __future__ import annotations

import ctypes
import threading
import time
from typing import Callable

from .oneeuro import OneEuroFilter

# 抓帧+推理+控鼠链路总延迟(秒), 用于前瞻补偿
DEFAULT_LAG = 0.06
# 前瞻最大偏移量(px), 防止急转弯过冲
MAX_LEAD_PX = 45.0


class Aimer:
    """控鼠瞄准器(可选, 默认不真正移动光标)。

    enable_mouse=False 时只在内存里维护平滑后的 aim_pos(供标注/评估使用),
    不会真的移动系统光标。
    """

    def __init__(self, fps: float = 60.0, lag: float = DEFAULT_LAG,
                 enable_mouse: bool = False):
        self.fps = float(fps)
        self.lag = float(lag)
        self.enable_mouse = enable_mouse
        self.filt = OneEuroFilter(min_cutoff=1.2, beta=0.006, fps=fps)
        self._lock = threading.Lock()
        self._pos = None            # 视觉线程写入的原始目标点 (x, y)
        self._vel = (0.0, 0.0)
        self._smoothed = None       # 滤波后的点
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.on_move: Callable[[float, float], None] | None = None   # 移动回调(供测试/GUI)

    # ------------------------------------------------------------- 视觉线程接口
    def set_target(self, x: float | None, y: float | None,
                   vx: float = 0.0, vy: float = 0.0) -> None:
        with self._lock:
            if x is None or y is None:
                self._pos = None
            else:
                self._pos = (float(x), float(y))
                self._vel = (float(vx), float(vy))

    # ------------------------------------------------------------- 平滑后的点(任意线程可读)
    def smoothed(self) -> tuple[float, float] | None:
        with self._lock:
            return self._smoothed

    def apply(self, x: float, y: float, vx: float, vy: float) -> tuple[float, float]:
        """一帧一调用: 做前瞻补偿 + 一欧元滤波, 返回平滑后的瞄准点。"""
        # 前瞻补偿
        lead_x = x + vx * self.lag
        lead_y = y + vy * self.lag
        # 限制最大前瞻偏移
        off = ((lead_x - x) ** 2 + (lead_y - y) ** 2) ** 0.5
        if off > MAX_LEAD_PX:
            s = MAX_LEAD_PX / max(1e-6, off)
            lead_x = x + (lead_x - x) * s
            lead_y = y + (lead_y - y) * s
        sx, sy = self.filt(lead_x, lead_y)
        with self._lock:
            self._smoothed = (sx, sy)
        return sx, sy

    # ------------------------------------------------------------- 60Hz 线程
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _loop(self) -> None:
        interval = 1.0 / self.fps
        while not self._stop.is_set():
            with self._lock:
                p = self._pos
                v = self._vel
            if p is not None:
                sx, sy = self.apply(p[0], p[1], v[0], v[1])
                if self.on_move is not None:
                    self.on_move(sx, sy)
                if self.enable_mouse:
                    self._move_mouse(sx, sy)
            self._stop.wait(interval)

    @staticmethod
    def _move_mouse(x: float, y: float) -> None:
        try:
            ctypes.windll.user32.SetCursorPos(int(round(x)), int(round(y)))
        except Exception:
            pass
