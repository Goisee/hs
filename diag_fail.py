# -*- coding: utf-8 -*-
"""诊断: 失败帧里, 真目标轨迹的分数 vs 被选中轨迹的分数, 判断是"选错人"还是"框被邻坑拉偏"。"""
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

stats = {"hit": 0, "miss_wrong": 0, "miss_sel_missing": 0, "miss_no_true": 0, "tot": 0}
samples = []
i = 0
while i < len(rows):
    ok, frame = cap.read()
    if not ok:
        break
    g = rows[i]
    gcx, gcy = float(g["cx"]), float(g["cy"])
    if float(g["opacity"]) <= 0.99:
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
        # 真目标 = 距 GT 最近的检测框(及其轨迹)
        true_tid = None
        true_d = 1e9
        for d in dets:
            dd = math.hypot(d["cx"] - gcx, d["cy"] - gcy)
            if dd < true_d:
                true_d = dd
                true_tid = d["track_id"]
        stats["tot"] += 1
        sel = trk.decoder.hyps.get(tid) if tid is not None else None
        sel_d = math.hypot(sel["cx"] - gcx, sel["cy"] - gcy) if sel else 999
        if tid is not None and sel_d <= HIT:
            stats["hit"] += 1
        else:
            if tid is None:
                stats["miss_sel_missing"] += 1
            elif true_tid is None:
                stats["miss_no_true"] += 1
            else:
                stats["miss_wrong"] += 1
                if len(samples) < 12:
                    tt = trk.decoder.hyps.get(true_tid)
                    samples.append((i, tid, true_tid, round(sel_d, 0),
                                    round(trk.decoder.scores.get(tid, -9), 2),
                                    round(trk.decoder.scores.get(true_tid, -9), 2) if true_tid else None,
                                    round(true_d, 0)))
    i += 1
cap.release()

print(f"{tag}: 跟踪期 {stats['tot']} 帧")
print(f"  命中(选中框距GT<=30): {stats['hit']}  ({stats['hit']/max(1,stats['tot'])*100:.1f}%)")
print(f"  失败-选中框存在但错人: {stats['miss_wrong']}")
print(f"  失败-目标轨迹丢失(None): {stats['miss_sel_missing']}")
print(f"  失败-GT附近无检测: {stats['miss_no_true']}")
print("\n失败样本 (f, 选中id, 真id, 选中距GT, 选中分, 真分, 真框距GT):")
for s in samples:
    print(f"  {s}")
