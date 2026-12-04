# -*- coding: utf-8 -*-
"""看失败帧: 真目标轨迹 vs 被选中轨迹 的 support / GRN分 / 有效分 / 位置。"""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
from pipeline import FourStageTracker

MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ, CONF, IOU = 640, 0.25, 0.45
HIT = 30.0

from ultralytics import YOLO
model = YOLO(MODEL)
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)


def white_of(frame, x1, y1, x2, y2):
    c = frame[y1:y2, x1:x2]
    return float(int((c.min(axis=2) >= 230).sum())) if c.size else 0.0


tag = sys.argv[1] if len(sys.argv) > 1 else "r01"
vp = next((ROOT / "synthetic").glob(f"{tag}_*_16s.mp4"))
gp = Path(str(vp).replace(".mp4", ".gt.csv"))
rows = list(csv.DictReader(open(gp, encoding="utf-8")))
cap = cv2.VideoCapture(str(vp))
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
trk = FourStageTracker(); trk.reset(fps)

shown = 0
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
    if float(g["opacity"]) <= 0.99:
        sel = trk.decoder.hyps.get(tid) if tid is not None else None
        sd = math.hypot(sel["cx"] - gcx, sel["cy"] - gcy) if sel else 999
        if sd > HIT and shown < 10 and i % 3 == 0:
            true_tid = min(dets, key=lambda d: math.hypot(d["cx"] - gcx, d["cy"] - gcy))["track_id"] if dets else None
            tt = trk.decoder.hyps.get(true_tid) if true_tid is not None else None
            print(f"\nf{i} t={i/fps:.2f} GT=({gcx:.0f},{gcy:.0f}) 选中={tid} 真={true_tid}")
            for label, t_, tr_ in (("选中", tid, sel), ("真  ", true_tid, tt)):
                if tr_ is None:
                    print(f"  {label}: 轨迹不存在"); continue
                sup = tr_.get("support", 0)
                s = trk.decoder.scores.get(t_, -9)
                eff = s - pipeline.CONST_PENALTY * math.log(1 + sup)
                print(f"  {label} id={t_} age={tr_['age']} miss={tr_['miss']} sup={sup:>4} "
                      f"GRN={s:+.2f} eff={eff:+.2f} pos=({tr_['cx']:.0f},{tr_['cy']:.0f}) "
                      f"距GT={math.hypot(tr_['cx']-gcx, tr_['cy']-gcy):.0f}")
            shown += 1
    i += 1
cap.release()
print(f"\n星座点总数 {len(trk._clusters)}")
