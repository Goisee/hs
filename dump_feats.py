# -*- coding: utf-8 -*-
"""导出候选轨迹特征(含像素残差提示维) + GT 标签, 供拟合打分器。"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline
import cache_util

data = cache_util.load_cache()
OUT = ROOT / "_train.pkl"

Xs, ys = [], []
for name in sorted(data):
    rec = data[name]
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    trk = cache_util.make_tracker(rec)
    blank = np.zeros((H, W, 3), np.uint8)
    for i in range(len(frames)):
        g = rows[i]
        gcx, gcy = float(g["cx"]), float(g["cy"])
        dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                for (bx, cx, cy, w) in frames[i]]
        trk.update(blank, dets, i / fps)
        if float(g["opacity"]) > 0.99:
            continue
        for tid, tr in trk.decoder.hyps.items():
            if tr["miss"] != 0 or tr["age"] < 6:
                continue
            bx = tr["box"]
            label = 1.0 if (bx[0] <= gcx <= bx[2] and bx[1] <= gcy <= bx[3]) else 0.0
            Xs.append(pipeline.score_features(tr["hist"], i / fps, trk.bg,
                                              tr.get("support", 0), tr["age"],
                                              trk._hint, (tr["cx"], tr["cy"])))
            ys.append(label)
    print(f"  {name[:3]} 累计样本 {len(ys)}", flush=True)

X = np.vstack(Xs); y = np.array(ys)
print(f"样本 {X.shape}, 正例 {int(y.sum())} ({y.mean()*100:.1f}%)")
pickle.dump((X, y), open(OUT, "wb"))
