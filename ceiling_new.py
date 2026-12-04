# -*- coding: utf-8 -*-
"""量新判据下的上限: 每帧「存在某个检测框其中心落在圆内」的比例。
若这个上限都不到 98%, 那 98% 在物理上不可达(不是跟踪器的问题)。"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import cache_util
from tune import feret_of

data = cache_util.load_cache()
tot = c_center = c_boxcover = 0
per = {}
for name in sorted(data):
    rec = data[name]
    rows, frames = rec["rows"], rec["frames"]
    radius = 0.9 * feret_of(rec) / 2.0
    n = a = b = 0
    for i in range(len(frames)):
        g = rows[i]
        if float(g["opacity"]) > 0.99:
            continue
        gx, gy = float(g["cx"]), float(g["cy"])
        n += 1
        if any(math.hypot(cx - gx, cy - gy) <= radius for (_bx, cx, cy, _w) in frames[i]):
            a += 1
        if any(bx[0] <= gx <= bx[2] and bx[1] <= gy <= bx[3] for (bx, _cx, _cy, _w) in frames[i]):
            b += 1
    per[name[:3]] = (a, b, n, radius)
    tot += n; c_center += a; c_boxcover += b

print(f"{'视频':>5} {'半径':>6} {'框心在圆内':>10} {'有框盖住GT':>10}")
for k, (a, b, n, r) in per.items():
    print(f"{k:>5} {r:6.1f} {a:>5}/{n:<4} {a/n*100:5.1f}% {b:>5}/{n:<4} {b/n*100:5.1f}%")
print(f"\n合计 {tot} 帧")
print(f"上限A 存在框心落在圆内的检测 : {c_center}/{tot} = {c_center/tot*100:.1f}%")
print(f"上限B 存在框盖住 GT 的检测   : {c_boxcover}/{tot} = {c_boxcover/tot*100:.1f}%")
