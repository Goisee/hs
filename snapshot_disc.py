# -*- coding: utf-8 -*-
"""验证「锁定结束时的星座快照」判别力:
在锁定->跟踪的转折帧, 把当时所有检测的残差位置拍成快照(排除目标);
之后每帧对每个检测算「到最近快照点的距离」, 取最大者当作目标。
这是逐帧无历史判别, 不受轨迹串号污染。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
import cache_util
from tune import feret_of

data = cache_util.load_cache()
tot = hit = 0
per = {}
for name in sorted(data):
    rec = data[name]
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    radius = 0.9 * feret_of(rec) / 2.0
    trk = cache_util.make_tracker(rec)
    blank = np.zeros((H, W, 3), np.uint8)
    seeds = None
    n = a = 0
    for i in range(len(frames)):
        g = rows[i]
        gx, gy = float(g["cx"]), float(g["cy"])
        dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                for (bx, cx, cy, w) in frames[i]]
        trk.update(blank, dets, i / fps)
        if trk.phase != "track" or not trk.bg.fitted:
            continue
        # 转折帧: 拍快照(排除离 GT 最近的框, 即目标本身)
        if seeds is None:
            pos = trk.bg.position(i / fps)
            tgt_tid = trk.decoder.target_id
            seeds = []
            for d in dets:
                if d.get("track_id") == tgt_tid:
                    continue
                seeds.append((d["cx"] - pos[0], d["cy"] - pos[1]))
            if len(seeds) < 3:
                seeds = None
            continue
        if float(g["opacity"]) > 0.99:
            continue
        pos = trk.bg.position(i / fps)
        best, best_d = None, -1.0
        for d in dets:
            rx, ry = d["cx"] - pos[0], d["cy"] - pos[1]
            dmin = min(math.hypot(rx - s[0], ry - s[1]) for s in seeds)
            if dmin > best_d:
                best_d, best = dmin, d
        n += 1
        if best is not None and math.hypot(best["cx"] - gx, best["cy"] - gy) <= radius:
            a += 1
    per[name[:3]] = (a, n, radius)
    tot += n; hit += a
    print(f"  {name[:3]}: {a}/{n} = {a/max(1,n)*100:5.1f}%  半径{radius:.1f}px", flush=True)

print(f"\n快照判别(逐帧无历史) 命中率: {hit}/{tot} = {hit/max(1,tot)*100:.1f}%")
