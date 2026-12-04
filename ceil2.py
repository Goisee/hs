# -*- coding: utf-8 -*-
"""量化两种上限: 1) 存在中心<=30px 的检测;  2) 存在包住 GT 点的检测框。
并统计"离散度最高的轨迹"与"离 GT 最近的轨迹"是否为同一条(选人准确率)。"""
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline

data = pickle.load(open(ROOT / "_det_cache3.pkl", "rb"))
HIT = 30.0


def disp_of(tr, t, bg, win=0.8):
    pts = [(t0, sx - bg.position(t0)[0], sy - bg.position(t0)[1])
           for t0, sx, sy in tr["hist"] if t - t0 <= win]
    if len(pts) < 5:
        return 0.0
    rx = np.array([p[1] for p in pts])
    ry = np.array([p[2] for p in pts])
    return float(np.hypot(rx - rx.mean(), ry - ry.mean()).mean())


tot = ceil_c = ceil_box = sel_ok = 0
for name in sorted(data):
    rec = data[name]
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    shifts = list(rec["shifts"]); idx = [0]

    def replay(prev, cur):
        if idx[0] < len(shifts):
            d = shifts[idx[0]]; idx[0] += 1
            return d
        return (0.0, 0.0)

    orig = pipeline.phase_shift
    pipeline.phase_shift = replay
    try:
        trk = pipeline.FourStageTracker(); trk.reset(fps)
        blank = np.zeros((H, W, 3), np.uint8)
        for i in range(len(frames)):
            g = rows[i]
            gcx, gcy = float(g["cx"]), float(g["cy"])
            dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                    for (bx, cx, cy, w) in frames[i]]
            trk.update(blank, dets, i / fps)
            if float(g["opacity"]) > 0.99:
                continue
            tot += 1
            # 上限1: 存在中心<=30 的检测
            if any(math.hypot(cx - gcx, cy - gcy) <= HIT for (bx, cx, cy, w) in frames[i]):
                ceil_c += 1
            # 上限2: 存在包住 GT 的检测框
            if any(bx[0] <= gcx <= bx[2] and bx[1] <= gcy <= bx[3] for (bx, cx, cy, w) in frames[i]):
                ceil_box += 1
            # 选人准确率: 离散度最高轨迹 == 距GT最近轨迹
            cands = []
            for tid, tr in trk.decoder.hyps.items():
                if tr["miss"] != 0 or tr["age"] < 8:
                    continue
                cands.append((disp_of(tr, i / fps, trk.bg), tid, tr))
            if len(cands) >= 2:
                cands.sort(key=lambda c: -c[0])
                top_tid = cands[0][1]
                near = min(cands, key=lambda c: math.hypot(c[2]["cx"] - gcx, c[2]["cy"] - gcy))
                if top_tid == near[1]:
                    sel_ok += 1
    finally:
        pipeline.phase_shift = orig

print(f"跟踪帧总数 {tot}")
print(f"上限1 存在中心<=30px 的检测框: {ceil_c}/{tot} = {ceil_c/max(1,tot)*100:.1f}%")
print(f"上限2 存在包住 GT 点的检测框:   {ceil_box}/{tot} = {ceil_box/max(1,tot)*100:.1f}%")
print(f"纯离散度argmax 选人准确率:      {sel_ok}/{tot} = {sel_ok/max(1,tot)*100:.1f}%")
