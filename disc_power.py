# -*- coding: utf-8 -*-
"""检验判别力: 每帧看「残差离散度最高的轨迹」是否就是真目标(距GT<=30px)。

若这个比例很高, 说明分数本身够用, 问题在身份维护; 若很低, 说明特征不够。
"""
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
        n = maxok = 0
        ratios = []
        for i in range(len(frames)):
            g = rows[i]
            gcx, gcy = float(g["cx"]), float(g["cy"])
            dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                    for (bx, cx, cy, w) in frames[i]]
            trk.update(blank, dets, i / fps)
            if float(g["opacity"]) > 0.99:
                continue
            t = i / fps
            cands = []
            for tid, tr in trk.decoder.hyps.items():
                if tr["miss"] != 0 or tr["age"] < 8:
                    continue
                D = disp_of(tr, t, trk.bg)
                cands.append((D, tid, tr))
            if not cands:
                continue
            n += 1
            cands.sort(key=lambda c: -c[0])
            Dbest, tbest, trbest = cands[0]
            d2gt = math.hypot(trbest["cx"] - gcx, trbest["cy"] - gcy)
            if d2gt <= HIT:
                maxok += 1
            # 真目标(距GT最近轨迹)的离散度排名
            near = min(cands, key=lambda c: math.hypot(c[2]["cx"] - gcx, c[2]["cy"] - gcy))
            rank = [c[1] for c in cands].index(near[1]) + 1
            ratios.append(rank / len(cands))
    finally:
        pipeline.phase_shift = orig
    print(f"{name.split('_')[0]}: 离散度最高者命中 {maxok}/{n} = {maxok/max(1,n)*100:5.1f}%   "
          f"真目标离散度排名(归一)中位 {np.median(ratios):.2f}")
