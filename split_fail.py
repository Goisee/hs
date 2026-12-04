# -*- coding: utf-8 -*-
"""拆分剩余差距: 失败帧里, 是"存在可用的正确轨迹但我们没选它", 还是"正确轨迹根本不存在/不满足条件"。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
import cache_util

HIT = 30.0
data = cache_util.load_cache()

tot = 0
fail_no_track = fail_pick_wrong = 0
for name in sorted(data):
    rec = data[name]
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    trk = cache_util.make_tracker(rec)
    blank = np.zeros((H, W, 3), np.uint8)
    for i in range(len(frames)):
        g = rows[i]
        if float(g["opacity"]) > 0.99:
            trk.update(blank, [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                               for (bx, cx, cy, w) in frames[i]], i / fps)
            continue
        gcx, gcy = float(g["cx"]), float(g["cy"])
        dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                for (bx, cx, cy, w) in frames[i]]
        result = trk.update(blank, dets, i / fps)
        tot += 1
        tid = result["target_id"]
        sel = trk.decoder.hyps.get(tid) if tid is not None else None
        if sel is not None and sel["miss"] == 0 and \
                math.hypot(sel["cx"] - gcx, sel["cy"] - gcy) <= HIT:
            continue   # 命中
        # 未命中: 看是否存在"可用的正确轨迹"
        good = False
        for t2, tr in trk.decoder.hyps.items():
            if tr["miss"] != 0 or tr["age"] < pipeline.MIN_AGE:
                continue
            if math.hypot(tr["cx"] - gcx, tr["cy"] - gcy) <= HIT:
                good = True
                break
        if good:
            fail_pick_wrong += 1
        else:
            fail_no_track += 1

print(f"跟踪帧 {tot}")
print(f"失败 - 选错人(存在可用的正确轨迹) : {fail_pick_wrong} ({fail_pick_wrong/max(1,tot)*100:.1f}%)")
print(f"失败 - 无可用正确轨迹(不存在/太年轻/漏检): {fail_no_track} ({fail_no_track/max(1,tot)*100:.1f}%)")
