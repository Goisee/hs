# -*- coding: utf-8 -*-
"""查 track 分数为何饱和到 1.0: 打印 raw_score / smooth_score / GRN 原始输出。"""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
from pipeline import FourStageTracker, kinematic_features

MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ, CONF, IOU = 640, 0.25, 0.45

from ultralytics import YOLO
model = YOLO(MODEL)
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)


def white_of(frame, x1, y1, x2, y2):
    c = frame[y1:y2, x1:x2]
    return float(int((c.min(axis=2) >= 230).sum())) if c.size else 0.0


vp = next((ROOT / "synthetic").glob("r01_*_16s.mp4"))
gp = Path(str(vp).replace(".mp4", ".gt.csv"))
rows = list(csv.DictReader(open(gp, encoding="utf-8")))
cap = cv2.VideoCapture(str(vp))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
trk = FourStageTracker(); trk.reset(fps)

i = 0
while i < len(rows) and i <= 200:
    ok, frame = cap.read()
    if not ok:
        break
    if i >= 190:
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
        print(f"\nf{i} phase={trk.phase} target={result['target_id']}")
        for tid, tr in sorted(trk.decoder.hyps.items()):
            if tr["age"] < 5:
                continue
            f52 = kinematic_features(tr["hist"], trk.bg, i / fps, fps)
            raw = float(trk.grn(f52[None, :])[0])
            print(f"  id{tid:>3} age={tr['age']:>3} miss={tr['miss']:>2} "
                  f"raw={tr.get('raw_score', 0):+.3f} sm={trk.decoder.scores.get(tid, -9):+.3f} "
                  f"GRN={raw:+.2f} score_fn={trk._score(tr['hist'], i/fps, trk.bg, fps):+.3f} "
                  f"pos=({tr['cx']:.0f},{tr['cy']:.0f})")
    i += 1
cap.release()
