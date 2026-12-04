# -*- coding: utf-8 -*-
"""快照判别 v2: 加全局漂移补偿。

背景用椭圆拟合, 残差位置会随时间整体漂移, 固定快照会失效。
每帧先用「所有检测到最近快照点的位移」的中位数估计全局漂移并扣除, 再算「离最近快照点的距离」,
取最大者为目标。逐帧无历史, 不受轨迹串号污染。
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
        pos = trk.bg.position(i / fps)
        if seeds is None:
            tgt = trk.decoder.target_id
            seeds = [(d["cx"] - pos[0], d["cy"] - pos[1]) for d in dets
                     if d.get("track_id") != tgt]
            if len(seeds) < 3:
                seeds = None
            continue
        if float(g["opacity"]) > 0.99:
            continue
        res = [(d["cx"] - pos[0], d["cy"] - pos[1], d) for d in dets]
        # 全局漂移 = 各检测到其最近快照点的位移的中位数
        offs = []
        for rx, ry, _d in res:
            j = min(range(len(seeds)), key=lambda k: (rx - seeds[k][0]) ** 2 + (ry - seeds[k][1]) ** 2)
            offs.append((rx - seeds[j][0], ry - seeds[j][1]))
        gx_off = float(np.median([o[0] for o in offs]))
        gy_off = float(np.median([o[1] for o in offs]))
        best, best_d = None, -1.0
        for rx, ry, d in res:
            crx, cry = rx - gx_off, ry - gy_off
            dmin = min(math.hypot(crx - s[0], cry - s[1]) for s in seeds)
            if dmin > best_d:
                best_d, best = dmin, d
        n += 1
        if best is not None and math.hypot(best["cx"] - gx, best["cy"] - gy) <= radius:
            a += 1
    tot += n; hit += a
    print(f"  {name[:3]}: {a}/{n} = {a/max(1,n)*100:5.1f}%", flush=True)

print(f"\n快照+漂移补偿 命中率: {hit}/{tot} = {hit/max(1,tot)*100:.1f}%")
