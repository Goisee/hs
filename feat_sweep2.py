# -*- coding: utf-8 -*-
"""导出候选框+特征, 直接以「命中率」为目标扫打分组合。

命中定义: 选中框中心距 GT<=30px  (HIT_C)  或  选中框包住 GT 点 (HIT_B)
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
OUT = ROOT / "_feat2.pkl"


def resid_pts(tr, t, bg, win):
    return [(t0, sx - bg.position(t0)[0], sy - bg.position(t0)[1])
            for t0, sx, sy in tr["hist"] if t - t0 <= win]


def feats(tr, t, bg):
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
        speed = float(np.median(np.hypot(np.diff(rx), np.diff(ry)))) / dt
        # 长窗速率(2.0s) 与短窗速率之比 -> 判"持续运动"
        pts3 = resid_pts(tr, t, bg, 2.0)
        if len(pts3) >= 5:
            rx3 = np.array([p[1] for p in pts3]); ry3 = np.array([p[2] for p in pts3])
            net = float(np.hypot(rx3[-1] - rx3[0], ry3[-1] - ry3[0]))
        else:
            net = 0.0
    else:
        speed = 0.0
        net = 0.0
    return disp, speed, net, tr.get("support", 0)


frames_feat = []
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
                d, s, net, sup = feats(tr, i / fps, trk.bg)
                bx = tr["box"]
                cands.append((tid, bx, tr["cx"], tr["cy"], d, s, net, sup,
                              trk.decoder.scores.get(tid, -9)))
            if len(cands) >= 2:
                frames_feat.append(((gcx, gcy), cands))
    finally:
        pipeline.phase_shift = orig

print(f"收集 {len(frames_feat)} 帧", flush=True)
pickle.dump(frames_feat, open(OUT, "wb"))


def score_hits(score_fn):
    hc = hb = 0
    for (gcx, gcy), cands in frames_feat:
        best = max(cands, key=score_fn)
        _tid, bx, cx, cy = best[0], best[1], best[2], best[3]
        if math.hypot(cx - gcx, cy - gcy) <= HIT:
            hc += 1
        if bx[0] <= gcx <= bx[2] and bx[1] <= gcy <= bx[3]:
            hb += 1
    n = len(frames_feat)
    return hc / n * 100, hb / n * 100


print("单特征命中率 (HIT_C 中心<=30 / HIT_B 包住GT):")
for label, fn in (
    ("disp ", lambda c: c[4]),
    ("speed", lambda c: c[5]),
    ("net  ", lambda c: c[6]),
    ("-sup ", lambda c: -c[7]),
    ("grn  ", lambda c: c[8]),
):
    a, b = score_hits(fn)
    print(f"  {label}: {a:5.1f}% / {b:5.1f}%")

print("\n组合扫描:")
best = (0, 0, None)
grid = [
    (wd, ws, wn, wc, wg, wp)
    for wd in (0.0, 1.0)
    for ws in (0.0, 0.03, 0.06)
    for wn in (0.0, 0.05, 0.12)
    for wc in (0.0, 1.0, 2.0, 4.0)
    for wg in (0.0, 1.0)
    for wp in (0.0,)
]
for wd, ws, wn, wc, wg, wp in grid:
    a, b = score_hits(lambda c, wd=wd, ws=ws, wn=wn, wc=wc, wg=wg:
                      wd * math.log1p(c[4]) + ws * c[5] + wn * math.log1p(c[6])
                      - wc * math.log1p(c[7]) + wg * c[8])
    if a > best[0]:
        best = (a, b, (wd, ws, wn, wc, wg))
print(f"  最优 HIT_C {best[0]:.1f}%  HIT_B {best[1]:.1f}%  权重 disp/α*speed/log(net)/-log(sup)/grn = {best[2]}")
