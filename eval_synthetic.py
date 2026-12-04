# -*- coding: utf-8 -*-
"""批量评估 synthetic/ 下带 GT 的视频。

指标:
  - 白模锁定率: 倒计时期间选中的框中心距 GT <= HIT
  - 跟踪 Top-1 : 跟踪期选中的框中心距 GT <= HIT
  - 落框率     : GT 目标点落在选中框内(重叠/框心偏移时更公平)
  - 切换次数 / 强行标注次数 / 背景拟合残差
用法: python eval_synthetic.py [glob模式, 默认 *_16s.mp4]
"""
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


def eval_one(vp: Path, gp: Path, quiet: bool = False) -> dict:
    rows = list(csv.DictReader(open(gp, encoding="utf-8")))
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    trk = FourStageTracker(); trk.reset(fps)
    lock_hit = lock_tot = track_hit = track_tot = in_hit = 0
    sw = 0; prev = None; forced = 0; errs = []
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
        hit = False
        if tid is not None and tid in trk.decoder.hyps:
            tr = trk.decoder.hyps[tid]
            if tr["miss"] == 0:
                d = math.hypot(tr["cx"] - gcx, tr["cy"] - gcy)
                errs.append(d)
                hit = d <= HIT
                if float(g["opacity"]) <= 0.99:
                    x1, y1, x2, y2 = tr["box"]
                    if x1 <= gcx <= x2 and y1 <= gcy <= y2:
                        in_hit += 1
        if float(g["opacity"]) > 0.99:
            lock_tot += 1; lock_hit += hit
        else:
            track_tot += 1; track_hit += hit
        if tid != prev:
            if prev is not None:
                sw += 1
            prev = tid
        for (_a, _b, _c, _d, is_t) in result["boxes"]:
            if is_t:
                tr = trk.decoder.hyps.get(tid)
                if tr is not None and tr["miss"] > 0:
                    forced += 1
                    break
        i += 1
    cap.release()
    err = np.array(errs) if errs else np.array([999.0])
    return dict(lock=f"{lock_hit}/{lock_tot}", track=track_hit, track_tot=track_tot,
                in_hit=in_hit, sw=sw, forced=forced, med=float(np.median(err)),
                bg=trk.bg.residual_rms())


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "*_16s.mp4"
    files = sorted((ROOT / "synthetic").glob(pat))
    if not files:
        print("没有匹配的视频"); return
    print(f"{'视频':>6} {'白模':>10} {'跟踪Top-1':>17} {'落框率':>15} {'切换':>4} {'强标':>4} {'误差中位':>8} {'背景RMS':>8}")
    th = tt = ti = 0
    for vp in files:
        gp = Path(str(vp).replace(".mp4", ".gt.csv"))
        if not gp.exists():
            continue
        m = eval_one(vp, gp)
        th += m["track"]; tt += m["track_tot"]; ti += m["in_hit"]
        print(f"{vp.name.split('_')[0]:>6} {m['lock']:>10} "
              f"{m['track']:>6}/{m['track_tot']:<5} {m['track']/max(1,m['track_tot'])*100:>5.1f}% "
              f"{m['in_hit']:>6}/{m['track_tot']:<5} {m['in_hit']/max(1,m['track_tot'])*100:>5.1f}% "
              f"{m['sw']:>4} {m['forced']:>4} {m['med']:>6.1f}px {m['bg']:>6.1f}px", flush=True)
    print(f"\n合计: 跟踪Top-1 {th}/{tt} = {th/max(1,tt)*100:.1f}%   落框率 {ti}/{tt} = {ti/max(1,tt)*100:.1f}%")


if __name__ == "__main__":
    main()
