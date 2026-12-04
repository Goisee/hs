# -*- coding: utf-8 -*-
"""实测跟踪期每帧检测框的最大白度, 以确定 WHITE_TRACK_MIN 的合理阈值。"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ, CONF, IOU = 640, 0.25, 0.45

from ultralytics import YOLO
model = YOLO(MODEL)
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)


def white_at(frame, x1, y1, x2, y2, th):
    c = frame[y1:y2, x1:x2]
    return int((c.min(axis=2) >= th).sum()) if c.size else 0


for tag in ("c07", "c02"):
    vp = next((ROOT / "synthetic").glob(f"{tag}_*_16s.mp4"))
    gp = Path(str(vp).replace(".mp4", ".gt.csv"))
    rows = list(csv.DictReader(open(gp, encoding="utf-8")))
    cap = cv2.VideoCapture(str(vp))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n=== {tag} ===")
    print("  f   t    opacity  目标框最白(>=230)  >=200  >=180  干扰框最大白")
    i = 0
    while i < len(rows):
        ok, frame = cap.read()
        if not ok:
            break
        g = rows[i]
        if i % 20 == 0 and 170 <= i <= 330:
            gcx, gcy = float(g["cx"]), float(g["cy"])
            res = model.predict(frame, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)
            best = {230: 0, 200: 0, 180: 0}
            other = 0
            if res[0].boxes is not None:
                for b in res[0].boxes.xyxy.cpu().numpy():
                    x1 = max(0, int(b[0])); y1 = max(0, int(b[1]))
                    x2 = min(W, int(b[2])); y2 = min(H, int(b[3]))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    if ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5 < 40:
                        for th in best:
                            best[th] = max(best[th], white_at(frame, x1, y1, x2, y2, th))
                    else:
                        other = max(other, white_at(frame, x1, y1, x2, y2, 180))
            print(f"  {i:>3} {i/30:>5.2f}  {float(g['opacity']):.2f}   "
                  f"{best[230]:>6}  {best[200]:>6}  {best[180]:>6}   {other:>6}")
        i += 1
    cap.release()
