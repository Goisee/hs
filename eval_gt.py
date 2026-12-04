# -*- coding: utf-8 -*-
"""用合成视频的精确 GT 评估四重流水线跟踪器。

GT 来自 make_gt_video.py：每帧目标真实中心 (cx,cy) 与掩膜框。
对每一帧：
  - 白模期(opacity==1, t<countdown_s)：tracker 应锁定到最靠近 GT 中心的框。
  - 跟踪期：tracker 目标的中心距 GT 中心 <= HIT_RADIUS 视为命中。
指标：分阶段 Top-1、切换次数(不闪现)、丢失时强行标注次数。
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
from pipeline import FourStageTracker
MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ = 640
CONF = 0.25
IOU = 0.45
HIT_RADIUS = 30.0  # 目标中心距 GT 中心的命中阈值(px), 目标边长约 110px


def whiteness_of(frame, x1, y1, x2, y2):
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(int((crop.min(axis=2) >= 230).sum()))


def load_gt(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--hit-radius", type=float, default=HIT_RADIUS)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    gt = load_gt(Path(args.gt))
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = len(gt)
    if args.max_frames > 0:
        n = min(n, args.max_frames)

    from ultralytics import YOLO
    model = YOLO(MODEL)
    model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)

    trk = FourStageTracker()
    trk.reset(fps)

    lock_hit = lock_tot = 0
    track_hit = track_tot = 0
    track_frames_annotated = 0  # 目标丢失时应为 0 标注
    switches = 0
    prev_tid = None
    forced = 0
    # 每阶段目标中心误差累计
    errs = []

    i = 0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        row = gt[i]
        gcx, gcy = float(row["cx"]), float(row["cy"])
        opacity = float(row["opacity"])

        res = model.predict(frame, imgsz=IMGSZ, conf=args.conf, iou=IOU, device=0, verbose=False)
        r = res[0]
        dets = []
        if r.boxes is not None:
            for b in r.boxes.xyxy.cpu().numpy():
                x1 = max(0, int(b[0])); y1 = max(0, int(b[1]))
                x2 = min(w, int(b[2])); y2 = min(h, int(b[3]))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                dets.append({"cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0,
                             "box": (x1, y1, x2, y2),
                             "white": whiteness_of(frame, x1, y1, x2, y2),
                             "track_id": None})
        result = trk.update(frame, dets, t)
        tid = result["target_id"]

        # 目标中心 = 选中的候选中心
        hit = False
        if tid is not None and tid in trk.decoder.hyps:
            tr = trk.decoder.hyps[tid]
            if tr["miss"] == 0:
                dist = math.hypot(tr["cx"] - gcx, tr["cy"] - gcy)
                errs.append(dist)
                hit = dist <= args.hit_radius
                track_frames_annotated += 1

        if opacity > 0.99:
            lock_tot += 1
            if hit:
                lock_hit += 1
        else:
            track_tot += 1
            if hit:
                track_hit += 1

        if tid != prev_tid:
            if prev_tid is not None:
                switches += 1
            prev_tid = tid

        # 丢失强标: 目标选中的轨迹 miss>0 却出现在 boxes 里
        for (_a, _b, _c, _d, is_t) in result["boxes"]:
            if is_t:
                tr = trk.decoder.hyps.get(tid)
                if tr is not None and tr["miss"] > 0:
                    forced += 1
                    break

        i += 1
    cap.release()

    err = np.array(errs)
    print(f"=== {Path(args.video).name} ===")
    print(f"白模锁定期: {lock_hit}/{lock_tot} = {lock_hit/max(1,lock_tot)*100:.1f}%")
    print(f"跟踪期 Top-1: {track_hit}/{track_tot} = {track_hit/max(1,track_tot)*100:.1f}%")
    print(f"目标中心误差: 中位 {np.median(err):.1f}px  90分位 {np.percentile(err,90):.1f}px  最大 {err.max():.1f}px" if len(err) else "无误差样本")
    print(f"目标切换次数(不闪现): {switches}")
    print(f"丢失时强行标注(应=0): {forced}")
    print(f"背景拟合残差 RMS: {trk.bg.residual_rms():.2f}px (样本 {trk.bg.n})")


if __name__ == "__main__":
    main()
