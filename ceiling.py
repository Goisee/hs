# -*- coding: utf-8 -*-
"""测量可检测性上限: 每帧是否存在距 GT<=30px 的检测框(跟踪不可能超过这个上限)。"""
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = pickle.load(open(ROOT / "_det_cache3.pkl", "rb"))

print(f"{'视频':>5} {'跟踪帧':>6} {'有近框帧':>8} {'上限':>7} {'GT附近有框但>30':>15} {'完全无框<60':>12}")
tot = ok = 0
for name, rec in data.items():
    rows, frames = rec["rows"], rec["frames"]
    n = hit = far = none = 0
    for i in range(len(frames)):
        g = rows[i]
        if float(g["opacity"]) > 0.99:
            continue
        gcx, gcy = float(g["cx"]), float(g["cy"])
        n += 1
        ds = [math.hypot(cx - gcx, cy - gcy) for (_bx, cx, cy, _w) in frames[i]]
        dm = min(ds) if ds else 1e9
        if dm <= 30:
            hit += 1
        elif dm <= 60:
            far += 1
        else:
            none += 1
    tot += n; ok += hit
    print(f"{name.split('_')[0]:>5} {n:>6} {hit:>8} {hit/max(1,n)*100:>6.1f}% {far:>15} {none:>12}")
print(f"\n合计可检测性上限: {ok}/{tot} = {ok/max(1,tot)*100:.1f}%")
