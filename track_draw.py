"""ByteTrack + 轨迹确认 + 坐标平滑，输出真正稳定的标注视频。"""

from __future__ import annotations

import os

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = r"E:\demo\hs2\runs\scratch_200_r2\weights\best.pt"
TRACKER = r"E:\demo\hs2\bytetrack_low.yaml"
VIDEOS = [r"E:\demo\hs2\fangxing.mp4", r"E:\demo\hs2\yuanxing.mp4"]
OUT = r"E:\demo\hs2\runs\track_smooth"

CONF = 0.10
MIN_HITS = 3      # 轨迹至少出现 3 帧才画
ALPHA = 0.6       # EMA 平滑系数


def color_of(c: int) -> tuple[int, int, int]:
    rng = (c * 1103515245 + 12345) & 0x7FFFFFFF
    return int(rng & 255), int((rng >> 8) & 255), int((rng >> 16) & 255)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    model = YOLO(MODEL)
    names = model.names

    for video in VIDEOS:
        stem = os.path.splitext(os.path.basename(video))[0]
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        out_path = os.path.join(OUT, f"{stem}_track.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        ema: dict[int, np.ndarray] = {}
        hits: dict[int, int] = {}
        counts: list[int] = []
        frames = 0

        res = model.track(
            source=video, tracker=TRACKER, conf=CONF, iou=0.45, imgsz=640,
            device=0, stream=True, verbose=False, persist=True,
        )
        for r in res:
            frames += 1
            frame = r.orig_img
            drawn = 0
            if r.boxes is not None and r.boxes.id is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.cpu().numpy().astype(int)
                cls = r.boxes.cls.cpu().numpy().astype(int)
                for box, tid, c in zip(boxes, ids, cls):
                    tid = int(tid)
                    if tid in ema:
                        ema[tid] = ALPHA * box + (1 - ALPHA) * ema[tid]
                    else:
                        ema[tid] = box.astype(np.float64)
                    hits[tid] = hits.get(tid, 0) + 1
                    if hits[tid] < MIN_HITS:
                        continue
                    x1, y1, x2, y2 = ema[tid].astype(int)
                    col = color_of(int(c))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(
                        frame, f"#{tid}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA,
                    )
                    drawn += 1
            counts.append(drawn)
            writer.write(frame)

        writer.release()
        a = np.array(counts, float)
        zero = int((a == 0).sum())
        lens = np.array(list(hits.values()), float)
        print(
            f"{stem}: {frames} 帧, 平均绘制 {a.mean():.1f} 框(σ={a.std():.1f}), "
            f"零框帧 {zero}/{frames} ({100.0*zero/max(1,frames):.1f}%), "
            f"轨迹 {len(hits)} 条, 中位长度 {np.median(lens):.0f} 帧, "
            f"≥10帧的轨迹 {int((lens>=10).sum())} 条 -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
