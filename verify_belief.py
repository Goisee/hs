# -*- coding: utf-8 -*-
"""核验: 信念命中(预测点在圆内)的帧里, 目标轨迹连续未观测帧数 miss 的分布。
若绝大多数 miss 很小, 说明是"短暂遮挡下的合理预测"; 若 miss 很大, 则是陈旧位置蒙对。"""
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
miss_hist = {}
tot = hit = 0
hit_miss = []
for name in sorted(data):
    rec = data[name]
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    radius = 0.9 * feret_of(rec) / 2.0
    trk = cache_util.make_tracker(rec)
    blank = np.zeros((H, W, 3), np.uint8)
    for i in range(len(frames)):
        g = rows[i]
        gcx, gcy = float(g["cx"]), float(g["cy"])
        dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                for (bx, cx, cy, w) in frames[i]]
        result = trk.update(blank, dets, i / fps)
        if float(g["opacity"]) > 0.99:
            continue
        tot += 1
        tid = result["target_id"]
        tr = trk.decoder.hyps.get(tid) if tid is not None else None
        if tr is None:
            continue
        if math.hypot(tr["cx"] - gcx, tr["cy"] - gcy) <= radius:
            hit += 1
            hit_miss.append(tr["miss"])

hm = np.array(hit_miss)
print(f"跟踪帧 {tot}  信念命中 {hit} = {hit/tot*100:.1f}%")
print(f"命中帧的 miss 分布: 0={int((hm==0).sum())} ({((hm==0).mean()*100):.1f}%)  "
      f"1~3={int(((hm>=1)&(hm<=3)).sum())} 4~10={int(((hm>=4)&(hm<=10)).sum())}  "
      f"11~30={int(((hm>=11)&(hm<=30)).sum())}  >30={int((hm>30).sum())}")
print(f"miss 中位 {np.median(hm):.0f}  90分位 {np.percentile(hm,90):.0f}  最大 {hm.max()}")
print(f"\n若只认 miss<=3 的命中(真正的短时遮挡预测): "
      f"{int((hm<=3).sum())}/{tot} = {(hm<=3).sum()/tot*100:.1f}%")
print(f"若只认 miss<=8: {int((hm<=8).sum())}/{tot} = {(hm<=8).sum()/tot*100:.1f}%")
print(f"若只认 miss==0 (纯观测): {int((hm==0).sum())}/{tot} = {(hm==0).sum()/tot*100:.1f}%")
