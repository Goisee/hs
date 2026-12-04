"""用 ByteTrack 对两个视频做跟踪并输出带 ID 的标注视频。"""

from __future__ import annotations

import os

import numpy as np
from ultralytics import YOLO

MODEL = r"E:\demo\hs2\runs\scratch_200_r2\weights\best.pt"
TRACKER = r"E:\demo\hs2\bytetrack_low.yaml"
VIDEOS = [r"E:\demo\hs2\fangxing.mp4", r"E:\demo\hs2\yuanxing.mp4"]
OUT = r"E:\demo\hs2\runs\track"


def main() -> None:
    model = YOLO(MODEL)
    for video in VIDEOS:
        stem = os.path.splitext(os.path.basename(video))[0]
        counts: list[int] = []
        all_ids: set[int] = set()
        frames = 0
        res = model.track(
            source=video,
            tracker=TRACKER,
            conf=0.10,
            iou=0.45,
            imgsz=640,
            device=0,
            stream=True,
            verbose=False,
            persist=True,
            save=True,
            project=OUT,
            name=stem,
            exist_ok=True,
        )
        for r in res:
            frames += 1
            n = 0 if r.boxes is None else len(r.boxes)
            counts.append(n)
            if r.boxes is not None and r.boxes.id is not None:
                all_ids.update(int(x) for x in r.boxes.id.tolist())
        a = np.array(counts, float)
        zero = int((a == 0).sum())
        print(
            f"{stem}: {frames} 帧, 平均 {a.mean():.1f} 框(σ={a.std():.1f}), "
            f"零框帧 {zero}/{len(a)} ({100.0*zero/max(1,len(a)):.1f}%), 轨迹 ID 数 {len(all_ids)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
