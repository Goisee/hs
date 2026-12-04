# -*- coding: utf-8 -*-
"""YOLO 推理封装: ROI 裁剪 + 置信度/NMS 配置 + 白度计算。

白度 = 框内"纯白像素(每通道>=230)"的数量, 用于开局锁定白色真身。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WHITE_TH = 230      # 纯白判定阈值(每通道)


def whiteness(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """框内纯白像素数量。"""
    c = frame[y1:y2, x1:x2]
    if c.size == 0:
        return 0.0
    return float(int((c.min(axis=2) >= WHITE_TH).sum()))


class YoloDetector:
    """YOLO 目标检测器。"""

    def __init__(self, model_path: str, conf: float = 0.25, iou: float = 0.55,
                 imgsz: int = 640, device: int = 0,
                 roi: tuple[int, int, int, int] | None = None):
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        # ROI = (x1, y1, x2, y2), None 表示整帧
        self.roi = roi
        # 预热
        self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=imgsz,
                           conf=conf, iou=iou, device=device, verbose=False)

    def detect(self, frame: np.ndarray) -> list[dict]:
        """返回 [{"cx","cy","box"(x1,y1,x2,y2),"white","conf"}]。

        坐标均为原图坐标(若设了 ROI, 自动偏移回原图)。
        """
        H, W = frame.shape[:2]
        if self.roi is not None:
            rx1, ry1, rx2, ry2 = self.roi
            rx1 = max(0, rx1); ry1 = max(0, ry1)
            rx2 = min(W, rx2); ry2 = min(H, ry2)
            if rx2 <= rx1 or ry2 <= ry1:
                return []
            crop = frame[ry1:ry2, rx1:rx2]
            ox, oy = rx1, ry1
        else:
            crop = frame
            ox, oy = 0, 0

        res = self.model.predict(crop, imgsz=self.imgsz, conf=self.conf,
                                 iou=self.iou, device=self.device, verbose=False)
        out = []
        r = res[0]
        if r.boxes is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else None
            for k, b in enumerate(boxes):
                x1 = int(b[0]) + ox; y1 = int(b[1]) + oy
                x2 = int(b[2]) + ox; y2 = int(b[3]) + oy
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(W, x2); y2 = min(H, y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                cf = float(confs[k]) if confs is not None else 0.0
                out.append({
                    "cx": (x1 + x2) / 2.0,
                    "cy": (y1 + y2) / 2.0,
                    "box": (x1, y1, x2, y2),
                    "white": whiteness(frame, x1, y1, x2, y2),
                    "conf": cf,
                })
        return out
