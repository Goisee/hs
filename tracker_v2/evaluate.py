# -*- coding: utf-8 -*-
"""基于 GT 的追踪准确率评估。

成功判据(与约定一致): 预测点落在「以 GT 为圆心、直径 = 图形内最长直线 × 0.9」的圆内。
最长弦由 GT 掩膜框推得(图形旋转时某帧其长轴与画面轴对齐, 故取所有帧 max(bw,bh) 的最大值)。

用法:
  python evaluate.py synthetic/c00_750x500@30fps_16s.mp4
  python evaluate.py synthetic/c0*_16s.mp4   # 批量
"""
from __future__ import annotations

import csv
import math
import sys
from glob import glob
from pathlib import Path

import cv2
import numpy as np

from .tracker import MultiTargetTracker, TRACKING, LOST
from .vision import YoloDetector

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "runs" / "single_v2" / "weights" / "best.pt"


def feret_of(gt_rows: list[dict]) -> float:
    """图形内最长直线(最大弦长)的估计。"""
    best = 0.0
    for g in gt_rows:
        if g.get("x0", "") == "":
            continue
        bw = int(g["x1"]) - int(g["x0"])
        bh = int(g["y1"]) - int(g["y0"])
        best = max(best, float(max(bw, bh)))
    return best


def evaluate_video(video: str | Path, detector: YoloDetector | None = None,
                   conf: float = 0.25, iou: float = 0.55,
                   verified_only: bool = False) -> dict:
    video = Path(video)
    gt_path = Path(str(video).replace(".mp4", ".gt.csv"))
    if not gt_path.exists():
        raise FileNotFoundError(f"缺 GT: {gt_path}")
    rows = list(csv.DictReader(open(gt_path, encoding="utf-8")))
    # 标注器导出的 GT 会多一列 src(user/interp/track); verified_only 时只用用户验证过的帧
    has_src = "src" in (rows[0].keys() if rows else [])
    if detector is None:
        detector = YoloDetector(str(MODEL), conf=conf, iou=iou)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    radius = 0.9 * feret_of(rows) / 2.0

    trk = MultiTargetTracker()
    trk.reset(fps, W, H)

    track_tot = track_hit = track_hit30 = coast_frames = forced = 0
    lock_tot = lock_hit = 0
    i = 0
    while i < len(rows):
        ok, frame = cap.read()
        if not ok:
            break
        g = rows[i]
        if verified_only and has_src and g.get("src") == "track":
            i += 1
            continue
        gcx, gcy = float(g["cx"]), float(g["cy"])
        dets = detector.detect(frame)
        res = trk.update(dets, i / fps, frame)

        pos = res["target_pos"]
        hit = False
        if pos is not None:
            d = math.hypot(pos[0] - gcx, pos[1] - gcy)
            hit = d <= radius
        opacity = float(g["opacity"])
        if opacity > 0.99:
            lock_tot += 1
            lock_hit += 1 if hit else 0
        else:
            track_tot += 1
            track_hit += 1 if hit else 0
            if pos is not None:
                d = math.hypot(pos[0] - gcx, pos[1] - gcy)
                track_hit30 += 1 if d <= 30.0 else 0
            if res["is_coast"]:
                coast_frames += 1
            if pos is None and res["state"] in (TRACKING, LOST):
                forced += 1
        i += 1
    cap.release()

    return {
        "video": video.name,
        "radius": radius,
        "lock": f"{lock_hit}/{lock_tot}",
        "track_hit": track_hit,
        "track_tot": track_tot,
        "track_hit30": track_hit30,
        "coast_frames": coast_frames,
        "switches": trk.switch_count,
        "forced": forced,
    }


def _fmt(m: dict) -> str:
    acc = m["track_hit"] / max(1, m["track_tot"]) * 100
    acc30 = m["track_hit30"] / max(1, m["track_tot"]) * 100
    return (f"{m['video']:<30} 半径{m['radius']:5.1f}px  圆内判据 {m['track_hit']:>3}/"
            f"{m['track_tot']:<3} {acc:5.1f}%  (中心<=30px {acc30:5.1f}%)  "
            f"coast{m['coast_frames']:>3}  切换{m['switches']:>2}  强标{m['forced']:>2}")


def main(argv: list[str]) -> None:
    args = argv[1:]
    if not args:
        print("用法: python evaluate.py <video|glob> [--conf 0.25] [--iou 0.55]")
        return
    conf, iou = 0.25, 0.55
    verified_only = "--verified-only" in args
    if "--conf" in args:
        conf = float(args[args.index("--conf") + 1])
    if "--iou" in args:
        iou = float(args[args.index("--iou") + 1])
    detector = YoloDetector(str(MODEL), conf=conf, iou=iou)

    files: list[str] = []
    for pat in args:
        if pat.startswith("--"):
            continue
        for p in glob(pat):
            if p.endswith(".mp4") and Path(p).exists():
                files.append(p)
    files = sorted(set(files))
    if not files:
        print("没有匹配的视频")
        return

    th = tt = 0
    for f in files:
        try:
            m = evaluate_video(f, detector)
        except Exception as e:
            print(f"{f}: 评估失败 {e}")
            continue
        print(_fmt(m), flush=True)
        th += m["track_hit"]
        tt += m["track_tot"]
    print(f"\n合计: {th}/{tt} = {th / max(1, tt) * 100:.1f}%")


if __name__ == "__main__":
    main(sys.argv)
