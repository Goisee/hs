# -*- coding: utf-8 -*-
"""把 tracker_v2 的追踪结果渲染成可播放视频。

两种模式:
  pos   (默认) 只画目标位置: 实心点=本帧检测到, 空心圈=预判(coast), 并画出全程轨迹;
                不画任何 YOLO 框。
  gt           GT 对照: 绿=真值位置+全程轨迹, 红=追踪位置+全程轨迹, 黄圈=命中容差圆
                (直径=图形最长弦×0.9); 需要同名 .gt.csv。不画任何 YOLO 框。
  boxes       画 YOLO 框: 真目标红框+箭头, 干扰绿框(便于核对是否串号)。

用法:
  python -m tracker_v2.render ../1.mp4 out/1_pos.mp4
  python -m tracker_v2.render ../synthetic/c03_x.mp4 out/c03_gt.mp4 --mode gt
  python -m tracker_v2.render ../1.mp4 out/1_boxes.mp4 --mode boxes
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2

from .tracker import MultiTargetTracker, LOST, TRACKING
from .vision import YoloDetector

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "runs" / "single_v2" / "weights" / "best.pt"

TARGET_COLOR = (0, 0, 255)        # 红: 真目标框
DISTRACTOR_COLOR = (0, 200, 0)    # 绿: 干扰框
OBS_COLOR = (0, 255, 0)           # 绿: 本帧检测到的位置
PRED_COLOR = (0, 165, 255)        # 橙: 预判位置(coast)
GT_COLOR = (0, 255, 0)            # 绿: GT 真值
TRK_COLOR = (0, 0, 255)           # 红: 追踪位置
TOL_COLOR = (0, 220, 220)         # 黄: 命中容差圆


def _feret_from_gt(rows: list[dict]) -> float:
    b = 0.0
    for g in rows:
        if g.get("x0", "") == "":
            continue
        b = max(b, float(max(int(g["x1"]) - int(g["x0"]), int(g["y1"]) - int(g["y0"]))))
    return b


def render(video: str | Path, out: str | Path, conf: float = 0.25, iou: float = 0.55,
           imgsz: int = 640, device: int = 0, mode: str = "pos",
           arrow_scale: float = 6.0, max_frames: int | None = None) -> dict:
    video = Path(video)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # gt 模式: 读同名 .gt.csv
    gt_rows: list[dict] = []
    radius = 0.0
    if mode == "gt":
        gp = Path(str(video).replace(".mp4", ".gt.csv"))
        if not gp.exists():
            raise FileNotFoundError(f"gt 模式需要 GT 文件: {gp}")
        gt_rows = list(csv.DictReader(open(gp, encoding="utf-8")))
        radius = 0.9 * _feret_from_gt(gt_rows) / 2.0

    detector = YoloDetector(str(MODEL), conf=conf, iou=iou, imgsz=imgsz, device=device)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建输出视频: {out}")

    trk = MultiTargetTracker()
    trk.reset(fps, W, H)
    trail: list[tuple[float, float, bool]] = []   # (x, y, 是否本帧观测到)
    gt_trail: list[tuple[float, float]] = []
    trk_trail: list[tuple[float, float]] = []
    present = observed = predicted = n = 0
    hit_count = n_track = 0
    ok_now = None
    t0 = time.time()

    while True:
        if max_frames is not None and n >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        dets = detector.detect(frame)
        res = trk.update(dets, t, frame)
        disp = frame.copy()
        pos = res["target_pos"]

        if mode == "boxes":
            for tr in trk.tracks:
                if tr.is_target or tr.age < 3 or tr.miss > 0:
                    continue
                x1, y1, x2, y2 = tr.box
                cv2.rectangle(disp, (x1, y1), (x2, y2), DISTRACTOR_COLOR, 1)
            if pos is not None:
                present += 1
                tt = trk._target_track()
                if tt is not None and tt.miss == 0:
                    x1, y1, x2, y2 = tt.box
                    cv2.rectangle(disp, (x1, y1), (x2, y2), TARGET_COLOR, 2)
                vx, vy = res["target_vel"]
                cv2.arrowedLine(disp, (int(pos[0]), int(pos[1])),
                                (int(pos[0] + vx * 0.03), int(pos[1] + vy * 0.03)),
                                TARGET_COLOR, 2, tipLength=0.35)
        elif mode == "gt":
            # gt 模式: GT 真值(绿) vs 追踪位置(红) + 全程轨迹 + 容差圆
            g = gt_rows[n] if n < len(gt_rows) else None
            gx = gy = 0.0
            if g is not None:
                gx, gy = float(g["cx"]), float(g["cy"])
                gt_trail.append((gx, gy))
                cv2.circle(disp, (int(gx), int(gy)), int(radius), TOL_COLOR, 1)
                for k in range(1, len(gt_trail)):
                    cv2.line(disp, (int(gt_trail[k - 1][0]), int(gt_trail[k - 1][1])),
                             (int(gt_trail[k][0]), int(gt_trail[k][1])), GT_COLOR, 1)
                cv2.drawMarker(disp, (int(gx), int(gy)), GT_COLOR, cv2.MARKER_CROSS, 16, 2)
            if pos is not None:
                present += 1
                trk_trail.append((pos[0], pos[1]))
            for k in range(1, len(trk_trail)):
                cv2.line(disp, (int(trk_trail[k - 1][0]), int(trk_trail[k - 1][1])),
                         (int(trk_trail[k][0]), int(trk_trail[k][1])), TRK_COLOR, 2)
            if pos is not None:
                px, py = int(pos[0]), int(pos[1])
                is_obs = not res["is_coast"]
                if is_obs:
                    cv2.circle(disp, (px, py), 5, TRK_COLOR, -1)
                else:
                    cv2.circle(disp, (px, py), 9, TRK_COLOR, 2)
            # 命中判定(只看跟踪期)
            if g is not None and pos is not None and float(g["opacity"]) <= 0.99:
                n_track += 1
                d = math.hypot(pos[0] - gx, pos[1] - gy)
                ok_now = d <= radius
                if ok_now:
                    hit_count += 1
        else:
            # pos 模式: 只画目标位置 + 全程轨迹, 不画任何框
            if pos is not None:
                present += 1
                is_obs = not res["is_coast"]
                if is_obs:
                    observed += 1
                else:
                    predicted += 1
                trail.append((pos[0], pos[1], is_obs))
            # 全程轨迹: 按"观测/预判"分段着色
            for k in range(1, len(trail)):
                p0 = trail[k - 1]
                p1 = trail[k]
                col = OBS_COLOR if p1[2] else PRED_COLOR
                cv2.line(disp, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, 2)
            if pos is not None:
                px, py = int(pos[0]), int(pos[1])
                is_obs = not res["is_coast"]
                if is_obs:
                    cv2.circle(disp, (px, py), 6, OBS_COLOR, -1)      # 实心=检测到
                    cv2.circle(disp, (px, py), 12, OBS_COLOR, 1)
                else:
                    cv2.circle(disp, (px, py), 10, PRED_COLOR, 2)     # 空心=预判
                vx, vy = res["target_vel"]
                cv2.arrowedLine(disp, (px, py),
                                (int(px + vx * arrow_scale / 10.0),
                                 int(py + vy * arrow_scale / 10.0)),
                                PRED_COLOR if not is_obs else OBS_COLOR, 2, tipLength=0.4)

        # 状态文本
        state = res["state"]
        color = (0, 255, 255)
        if state == LOST:
            color = (0, 0, 255)
        elif state == TRACKING:
            color = (0, 255, 0)
        cv2.putText(disp, f"{state}  t={t:5.2f}s", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if mode == "pos":
            tag = "OBSERVED" if not res["is_coast"] else "PREDICTED"
            if pos is not None:
                cv2.putText(disp, f"{tag}  ({pos[0]:.0f}, {pos[1]:.0f})", (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(disp, f"observed={observed} predicted={predicted} sw={trk.switch_count}",
                        (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        elif mode == "gt":
            if ok_now is None:
                cv2.putText(disp, "WAIT (lock phase)", (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            else:
                label = "HIT" if ok_now else "MISS"
                col = (0, 255, 0) if ok_now else (0, 0, 255)
                cv2.putText(disp, f"{label}   d={d:5.1f}px / tol={radius:4.1f}px", (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            acc = hit_count / max(1, n_track) * 100
            cv2.putText(disp, f"green=GT  red=track   acc={acc:5.1f}%  ({hit_count}/{n_track})"
                              f"  sw={trk.switch_count}",
                        (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(disp, f"targets={len(trk.tracks)}  switches={trk.switch_count}",
                        (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        writer.write(disp)
        n += 1
        if n % 100 == 0:
            print(f"  {n}/{total}  {n / max(1e-6, time.time() - t0):.1f} fps", flush=True)

    cap.release()
    writer.release()
    return {"frames": n, "present": present, "observed": observed, "predicted": predicted,
            "present_rate": present / max(1, n) * 100, "switches": trk.switch_count,
            "hit": hit_count, "track_n": n_track, "radius": radius, "out": str(out),
            "size": (W, H), "fps": fps, "mode": mode}


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description="渲染 tracker_v2 追踪视频")
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("pos", "boxes", "gt"), default="pos",
                    help="pos=只画目标位置与全程轨迹; gt=GT真值vs追踪位置; boxes=画 YOLO 框")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv[1:])

    print(f"渲染 {a.video} -> {a.out}  (mode={a.mode})", flush=True)
    m = render(a.video, a.out, conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=a.device,
               mode=a.mode, max_frames=a.max_frames)
    print(f"\n完成: {m['out']}")
    print(f"  {m['size'][0]}x{m['size'][1]} @{m['fps']:.1f}fps  {m['frames']} 帧")
    print(f"  目标在场率 {m['present_rate']:.1f}% ({m['present']}/{m['frames']})")
    if m["mode"] == "pos":
        print(f"  其中 检测到 {m['observed']} 帧 / 预判 {m['predicted']} 帧")
    elif m["mode"] == "gt":
        print(f"  容差半径 {m['radius']:.1f}px   准确率 {m['hit']}/{m['track_n']} = "
              f"{m['hit'] / max(1, m['track_n']) * 100:.1f}%")
    print(f"  目标切换 {m['switches']} 次")


if __name__ == "__main__":
    main(sys.argv)
