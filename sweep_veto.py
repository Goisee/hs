# -*- coding: utf-8 -*-
"""扫 CONST_VETO_DIST: 星座否决的「跳变」距离阈值。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
import cache_util
import tune

data = cache_util.load_cache()
print(f"标准集 {len(data)} 条\n", flush=True)
print(f"{'阈值':>6} {'观测帧':>8} {'含预测':>8} {'混合':>8} {'切换':>5}")
best = (-1, None)
for d in (8.0, 12.0, 16.0, 22.0, 30.0, 45.0):
    pipeline.CONST_VETO_DIST = d
    top, inb, sws, h30, errs, belief, hybrid = tune.evaluate(data)
    print(f"{d:>6.0f} {top:>7.1f}% {belief:>7.1f}% {hybrid:>7.1f}% {sws:>5}", flush=True)
    if belief > best[0]:
        best = (belief, d)
print(f"\n最优 CONST_VETO_DIST = {best[1]:.0f} -> 含预测 {best[0]:.1f}%")
