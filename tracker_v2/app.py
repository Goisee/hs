# -*- coding: utf-8 -*-
"""tkinter 视频播放器 + 追踪标注。

真目标红色框 + 速度箭头, 干扰(假目标)绿色框; 左上角显示状态机状态。
"""
from __future__ import annotations

import math
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .tracker import MultiTargetTracker, TRACKING, LOST
from .vision import YoloDetector

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "runs" / "single_v2" / "weights" / "best.pt"

TARGET_COLOR = (0, 0, 255)      # 红
DISTRACTOR_COLOR = (0, 200, 0)  # 绿


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("tracker_v2 · 目标追踪标注")

        self.detector: YoloDetector | None = None
        self.tracker = MultiTargetTracker()
        self.cap = None
        self.video_path: Path | None = None
        self.fps = 30.0
        self.total = 0
        self.frame_idx = 0
        self.playing = False
        self._frame_bgr = None
        self._lock = threading.Lock()

        self._build_ui()
        self._detector_ready = False

    # ------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=6)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="打开视频", command=self.open_video).pack(side=tk.LEFT)
        ttk.Button(top, text="播放/暂停", command=self.toggle_play).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="上一帧", command=lambda: self.seek(-1)).pack(side=tk.LEFT)
        ttk.Button(top, text="下一帧", command=lambda: self.seek(1)).pack(side=tk.LEFT, padx=4)

        ttk.Label(top, text="conf").pack(side=tk.LEFT, padx=(12, 2))
        self.conf_var = tk.DoubleVar(value=0.25)
        ttk.Scale(top, from_=0.05, to=0.9, variable=self.conf_var, length=120,
                  command=lambda _v: self._set_conf()).pack(side=tk.LEFT)

        ttk.Label(top, text="iou").pack(side=tk.LEFT, padx=(12, 2))
        self.iou_var = tk.DoubleVar(value=0.55)
        ttk.Scale(top, from_=0.2, to=0.9, variable=self.iou_var, length=120,
                  command=lambda _v: self._set_iou()).pack(side=tk.LEFT)

        self.status = ttk.Label(top, text="未加载", anchor=tk.W)
        self.status.pack(side=tk.LEFT, padx=12)

        self.canvas = tk.Canvas(self.root, width=1000, height=620, bg="black")
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())

    def _set_conf(self) -> None:
        if self.detector is not None:
            self.detector.conf = float(self.conf_var.get())

    def _set_iou(self) -> None:
        if self.detector is not None:
            self.detector.iou = float(self.iou_var.get())

    # ------------------------------------------------------------- 视频
    def open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[("视频", "*.mp4 *.avi *.mov"), ("所有文件", "*.*")])
        if not path:
            return
        self.video_path = Path(path)
        self.cap = cv2.VideoCapture(str(self.video_path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.detector = YoloDetector(str(MODEL), conf=self.conf_var.get(),
                                     iou=self.iou_var.get())
        self._detector_ready = True
        self.tracker.reset(self.fps, W, H)
        self.frame_idx = 0
        self._read_frame(0)
        self.status.config(text=f"{self.video_path.name}  {W}x{H}@{self.fps:.0f}fps  {self.total}帧")

    def toggle_play(self) -> None:
        if self.cap is None:
            return
        self.playing = not self.playing
        if self.playing:
            self._play_loop()

    def _play_loop(self) -> None:
        if not self.playing or self.cap is None:
            return
        self.seek(1)
        delay = max(1, int(1000 / max(1.0, self.fps)))
        self.root.after(delay, self._play_loop)

    def seek(self, delta: int) -> None:
        if self.cap is None:
            return
        target = max(0, min(self.total - 1, self.frame_idx + delta))
        if target == self.frame_idx and delta != 0:
            self.playing = False
            return
        self._read_frame(target)

    def _read_frame(self, idx: int) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok:
            return
        self.frame_idx = idx
        with self._lock:
            self._frame_bgr = frame
        self._process(frame, idx / self.fps)

    # ------------------------------------------------------------- 处理
    def _process(self, frame: np.ndarray, t: float) -> None:
        if not self._detector_ready or self.detector is None:
            return
        dets = self.detector.detect(frame)
        res = self.tracker.update(dets, t, frame)

        disp = frame.copy()
        # 干扰框(绿)
        for tr in self.tracker.tracks:
            if tr.is_target or tr.age < 3:
                continue
            x1, y1, x2, y2 = tr.box
            cv2.rectangle(disp, (x1, y1), (x2, y2), DISTRACTOR_COLOR, 1)
        # 真目标框(红) + 速度箭头
        if res["target_id"] is not None:
            tt = self.tracker._target_track()
            if tt is not None:
                x1, y1, x2, y2 = tt.box
                cv2.rectangle(disp, (x1, y1), (x2, y2), TARGET_COLOR, 2)
                px, py = res["target_pos"]
                vx, vy = res["target_vel"]
                arrow = (int(px + vx * 3), int(py + vy * 3))
                cv2.arrowedLine(disp, (int(px), int(py)), arrow, TARGET_COLOR, 2, tipLength=0.35)
        # 状态
        state = res["state"]
        color = (0, 255, 255)
        if state == LOST:
            color = (0, 0, 255)
        cv2.putText(disp, f"{state}  coast={res['is_coast']}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        self.status.config(text=f"{self.frame_idx}/{self.total}  t={t:.2f}s  {state}")
        with self._lock:
            self._frame_bgr = disp
        self._redraw()

    def _redraw(self) -> None:
        with self._lock:
            bgr = self._frame_bgr
        if bgr is None:
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cw = max(10, self.canvas.winfo_width())
        ch = max(10, self.canvas.winfo_height())
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo)


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
