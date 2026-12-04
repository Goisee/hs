# -*- coding: utf-8 -*-
"""追踪 c07 的目标身份: 每帧打印 target_id / 位置 / GT / miss, 找首次偏离的帧。"""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
from pipeline import FourStageTracker

MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ, CONF, IOU = 640, 0.25, 0.45

from ultralytics import YOLO
model = YOLO(MODEL)
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)


def white_of(frame, x1, y1, x2, y2):
    c = frame[y1:y2, x1:x2]
    return float(int((c.min(axis=2) >= 230).sum())) if c.size else 0.0


tag = sys.argv[1] if len(sys.argv) > 1 else "c07"
vp = next((ROOT / "synthetic").glob(f"{tag}_*_16s.mp4"))
gp = Path(str(vp).replace(".mp4", ".gt.csv"))
rows = list(csv.DictReader(open(gp, encoding="utf-8")))
cap = cv2.VideoCapture(str(vp))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
trk = FourStageTracker(); trk.reset(fps)

first_bad = None
i = 0
while i < len(rows):
    ok, frame = cap.read()
    if not ok:
        break
    g = rows[i]
    gcx, gcy = float(g["cx"]), float(g["cy"])
    res = model.predict(frame, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)
    dets = []
    if res[0].boxes is not None:
        for b in res[0].boxes.xyxy.cpu().numpy():
            x1 = max(0, int(b[0])); y1 = max(0, int(b[1]))
            x2 = min(W, int(b[2])); y2 = min(H, int(b[3]))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            dets.append({"cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "box": (x1, y1, x2, y2),
                         "white": white_of(frame, x1, y1, x2, y2), "track_id": None})
    result = trk.update(frame, dets, i / fps)
    tid = result["target_id"]
    tr = trk.decoder.hyps.get(tid) if tid is not None else None
    d = math.hypot(tr["cx"] - gcx, tr["cy"] - gcy) if (tr and tr["miss"] == 0) else None
    if d is not None and d > 40 and first_bad is None:
        first_bad = i
    if (i % 10 == 0 and 175 <= i <= 420) or (first_bad is not None and i == first_bad):
        print(f"f{i:>3} t={i/fps:>5.2f} op={float(g['opacity']):.2f} phase={trk.phase} "
              f"tid={str(tid):>4} miss={tr['miss'] if tr else '-':>3} "
              f"pos=({tr['cx']:.0f},{tr['cy']:.0f})" if tr else
              f"f{i:>3} tid={tid} 无轨迹", end="")
        if tr:
            print(f"  GT=({gcx:.0f},{gcy:.0f}) 距GT={d if d is not None else -1:.0f}")
        else:
            print()
    i += 1
cap.release()
print(f"\n首次超过40px 的帧: {first_bad}")
