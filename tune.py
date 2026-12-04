# -*- coding: utf-8 -*-
"""调参器: 从共享缓存(cache_util)跑标准集, 快速试参数。

用法: python tune.py baseline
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


def feret_of(rec: dict) -> float:
    """估计图形内最长直线(最大弦长)。

    图形在旋转, 某一帧其长轴会与画面坐标轴对齐, 此时掩膜外接框的长边 = 最大弦长。
    故取「所有帧里 max(bw,bh) 的最大值」即可, 不需要知道具体用了哪张白图。
    """
    best = 0.0
    for g in rec["rows"]:
        if g["x0"] == "":
            continue
        bw = int(g["x1"]) - int(g["x0"])
        bh = int(g["y1"]) - int(g["y0"])
        best = max(best, float(max(bw, bh)))
    return best


def run_one(rec: dict) -> dict:
    rows, frames, fps, H, W = rec["rows"], rec["frames"], rec["fps"], rec["H"], rec["W"]
    radius = 0.9 * feret_of(rec) / 2.0     # 直径 = 最长弦*0.9 -> 半径 = 0.45*弦长
    trk = cache_util.make_tracker(rec)
    blank = np.zeros((H, W, 3), np.uint8)
    lock_hit = lock_tot = track_hit = track_tot = in_hit = hit30 = belief_hit = hybrid_hit = 0
    sw = 0; prev = None; forced = 0
    errs = []
    for i in range(len(frames)):
        g = rows[i]
        gcx, gcy = float(g["cx"]), float(g["cy"])
        dets = [{"cx": cx, "cy": cy, "box": bx, "white": w, "track_id": None}
                for (bx, cx, cy, w) in frames[i]]
        result = trk.update(blank, dets, i / fps)
        tid = result["target_id"]
        hit = False
        in_track = float(g["opacity"]) <= 0.99
        if tid is not None and tid in trk.decoder.hyps:
            tr = trk.decoder.hyps[tid]
            # 信念位置: 即使本帧未观测(miss>0), 轨迹仍按惯性维护位置;
            # 用来区分"跟踪对了但这一帧恰好被遮挡"与"真的跟丢了"。
            db = math.hypot(tr["cx"] - gcx, tr["cy"] - gcy)
            if in_track:
                belief_hit += 1 if db <= radius else 0
            # 混合口径: 未被观测时, 输出吸附到离预测点最近的检测框心
            if in_track:
                if tr["miss"] == 0:
                    hx, hy = tr["cx"], tr["cy"]
                else:
                    px, py = tr["pred"]
                    if dets:
                        nd = min(dets, key=lambda d: (d["cx"] - px) ** 2 + (d["cy"] - py) ** 2)
                        hx, hy = nd["cx"], nd["cy"]
                    else:
                        hx, hy = px, py
                if math.hypot(hx - gcx, hy - gcy) <= radius:
                    hybrid_hit += 1
            if tr["miss"] == 0:
                d = db
                hit = d <= radius
                if in_track:
                    errs.append(d)
                    if d <= HIT:
                        hit30 += 1
                    x1, y1, x2, y2 = tr["box"]
                    if x1 <= gcx <= x2 and y1 <= gcy <= y2:
                        in_hit += 1
        elif in_track:
            errs.append(999.0)
        if in_track:
            track_tot += 1
            track_hit += hit
        else:
            lock_tot += 1; lock_hit += hit
        if tid != prev:
            if prev is not None:
                sw += 1
            prev = tid
        for (_a, _b, _c, _d, is_t) in result["boxes"]:
            if is_t:
                tr = trk.decoder.hyps.get(tid)
                if tr is not None and tr["miss"] > 0:
                    forced += 1
                    break
    return dict(track_hit=track_hit, track_tot=track_tot, in_hit=in_hit, sw=sw,
                forced=forced, radius=radius, hit30=hit30, errs=errs, belief_hit=belief_hit,
                hybrid_hit=hybrid_hit)


def evaluate(data: dict, verbose: bool = False):
    th = tt = ti = sws = h30 = bh = hh = 0
    all_err = []
    for name, rec in data.items():
        m = run_one(rec)
        th += m["track_hit"]; tt += m["track_tot"]; ti += m["in_hit"]; sws += m["sw"]
        h30 += m["hit30"]; all_err.extend(m["errs"]); bh += m["belief_hit"]
        hh += m["hybrid_hit"]
        if verbose:
            e = np.array(m["errs"])
            print(f"    {name[:3]}: 半径{m['radius']:5.1f}px  {m['track_hit']}/{m['track_tot']} "
                  f"= {m['track_hit']/max(1,m['track_tot'])*100:5.1f}%  "
                  f"(30px {m['hit30']/max(1,m['track_tot'])*100:5.1f}%)  切换{m['sw']:>2}  "
                  f"误差中位{np.median(e):5.1f} 90分位{np.percentile(e,90):5.1f}", flush=True)
    return th / max(1, tt) * 100, ti / max(1, tt) * 100, sws, h30 / max(1, tt) * 100, all_err, \
        bh / max(1, tt) * 100, hh / max(1, tt) * 100


def main():
    data = cache_util.load_cache()
    print(f"标准集 {len(data)} 条", flush=True)
    top, inb, sws, h30, errs, belief, hybrid = evaluate(data, verbose=True)
    e = np.array(errs)
    print(f"\n按新判据(直径=最长弦*0.9) 仅观测帧: {top:.1f}%  切换 {sws}")
    print(f"按新判据 含信念位置(短暂遮挡仍按惯性预测): {belief:.1f}%")
    print(f"按新判据 含混合吸附(未观测时吸附到最近检测框心): {hybrid:.1f}%")
    print(f"对照: 旧判据(中心<=30px) {h30:.1f}%   落框率 {inb:.1f}%")
    print(f"误差分布: 中位 {np.median(e):.1f}px  75分位 {np.percentile(e,75):.1f}  "
          f"90分位 {np.percentile(e,90):.1f}  95分位 {np.percentile(e,95):.1f}")
    print(f"误差>90px(明显跟错人) 的帧: {(e > 90).mean()*100:.1f}%   "
          f"误差<70px 的帧: {(e < 70).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
