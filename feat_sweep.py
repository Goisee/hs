# -*- coding: utf-8 -*-
"""导出每帧候选轨迹特征, 离线扫打分组合, 找出"选人准确率"最高的判别式。

选人准确率 = 打分最高的轨迹 与 距 GT 最近的轨迹 是否同一条。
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


def resid_pts(tr, t, bg, win):
    return [(t0, sx - bg.position(t0)[0], sy - bg.position(t0)[1])
            for t0, sx, sy in tr["hist"] if t - t0 <= win]


def feats(tr, t, bg, fps):
    pts = resid_pts(tr, t, bg, 0.8)
    if len(pts) >= 5:
        rx = np.array([p[1] for p in pts]); ry = np.array([p[2] for p in pts])
        disp = float(np.hypot(rx - rx.mean(), ry - ry.mean()).mean())
    else:
        disp = 0.0
    pts2 = resid_pts(tr, t, bg, 0.4)
    if len(pts2) >= 3:
        rx = np.array([p[1] for p in pts2]); ry = np.array([p[2] for p in pts2])
        ts = np.array([p[0] for p in pts2])
        dt = float(np.median(np.diff(ts))) or 1e-6
        # 残差速率(逐帧位移模的中位数)
        step = np.hypot(np.diff(rx), np.diff(ry))
        speed = float(np.median(step)) / dt
    else:
        speed = 0.0
    return disp, speed, tr.get("support", 0)


frames_feat = []   # [(gt, [(tid, cx, cy, disp, speed, support, grn)])]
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
            dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                    for (bx, cx, cy, w) in frames[i]]
            trk.update(blank, dets, i / fps)
            if float(g["opacity"]) > 0.99:
                continue
            gcx, gcy = float(g["cx"]), float(g["cy"])
            cands = []
            for tid, tr in trk.decoder.hyps.items():
                if tr["miss"] != 0 or tr["age"] < 8:
                    continue
                d, s, sup = feats(tr, i / fps, trk.bg, fps)
                cands.append((tid, tr["cx"], tr["cy"], d, s, sup,
                              trk.decoder.scores.get(tid, -9)))
            if len(cands) >= 2:
                frames_feat.append(((gcx, gcy), cands))
    finally:
        pipeline.phase_shift = orig

print(f"收集 {len(frames_feat)} 帧候选", flush=True)
pickle.dump(frames_feat, open(ROOT / "_feat.pkl", "wb"))


def acc(score_fn):
    ok = 0
    for (gcx, gcy), cands in frames_feat:
        best = max(cands, key=score_fn)
        near = min(cands, key=lambda c: math.hypot(c[1] - gcx, c[2] - gcy))
        if best[0] == near[0]:
            ok += 1
    return ok / max(1, len(frames_feat))


# 单特征
print(f"  纯 disp            : {acc(lambda c: c[3])*100:5.1f}%")
print(f"  纯 speed           : {acc(lambda c: c[4])*100:5.1f}%")
print(f"  纯 -support        : {acc(lambda c: -c[5])*100:5.1f}%")
print(f"  纯 grn             : {acc(lambda c: c[6])*100:5.1f}%")
print("\n组合扫描 (选人准确率):")
best = (0, None)
for wd in (0.0, 1.0, 2.0, 3.0):
    for ws in (0.0, 0.02, 0.05):
        for wc in (0.0, 1.0, 2.0, 3.0, 5.0):
            for wg in (0.0, 1.0):
                a = acc(lambda c, wd=wd, ws=ws, wc=wc, wg=wg:
                        wd * math.log1p(c[3]) + ws * c[4] - wc * math.log1p(c[5]) + wg * c[6])
                if a > best[0]:
                    best = (a, (wd, ws, wc, wg))
print(f"  最优: disp*{best[1][0]} + speed*{best[1][1]} - log(1+sup)*{best[1][2]} + grn*{best[1][3]}"
      f"  -> {best[0]*100:.1f}%")
