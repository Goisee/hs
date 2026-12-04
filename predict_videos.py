"""对视频跑 ONNX 推理，输出带检测框的视频。

默认用单类模型（runs/single）+ 单类数据集（dataset_py_single），要跑多类那套就显式传参数：

    python predict_videos.py
    python predict_videos.py --model runs/scratch_200_r2/weights/best.onnx --data dataset_py/data.yaml
    python predict_videos.py --videos fangxing.mp4 --conf 0.35 --out runs/predict_single
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.onnx")
DATA = str(ROOT / "dataset_py_single" / "data.yaml")
OUTDIR = str(ROOT / "runs" / "predict_single_v2")
VIDEOS = [str(ROOT / "1.mp4"), str(ROOT / "2.mp4")]

IMGSZ = 640
CONF = 0.25
IOU = 0.45
MAX_DET = 300


def load_names(path: str) -> list[str]:
    names: list[str] = []
    in_names = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.rstrip("\n")
            if s.startswith("names:"):
                in_names = True
                continue
            if in_names and ":" in s:
                k, v = s.split(":", 1)
                if k.strip().isdigit():
                    names.append(v.strip())
    return names


def letterbox(img, size: int = IMGSZ):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy : dy + nh, dx : dx + nw] = resized
    return canvas, r, dx, dy


def color_of(c: int) -> tuple[int, int, int]:
    rng = (c * 1103515245 + 12345) & 0x7FFFFFFF
    return int(rng & 255), int((rng >> 8) & 255), int((rng >> 16) & 255)


def drop_giant(boxes: np.ndarray, width: int, height: int, mult: float) -> np.ndarray:
    """丢掉远大于正常坑的框，以及中心落在画面外的框。

    真实视频里坑挤得比训练数据密，模型最粗那层（stride 32）的 DFL 会打满，
    吐出边长 15*32 的巨型框（yuanxing 每帧 2 个左右）。训练数据里从没有这么大的框，
    所以按「边长不超过中位数的 mult 倍」筛掉最稳。
    """
    if len(boxes) == 0:
        return np.zeros(0, bool)
    sides = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    ok = sides <= mult * float(np.median(sides))
    # 画面边缘被切掉大半的坑丢掉，留一半以上可见的。
    x1, y1, x2, y2 = boxes.T
    visible_w = np.clip(np.minimum(x2, float(width)) - np.maximum(x1, 0.0), 0.0, None)
    visible_h = np.clip(np.minimum(y2, float(height)) - np.maximum(y1, 0.0), 0.0, None)
    box_area = np.maximum(1e-6, (x2 - x1) * (y2 - y1))
    ok &= (visible_w * visible_h) / box_area >= 0.25
    return ok


def per_class_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, conf: float, iou: float) -> list[int]:
    keep: list[int] = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        b = boxes[idx]
        s = scores[idx]
        sel = cv2.dnn.NMSBoxes(b.tolist(), s.tolist(), conf, iou)
        if len(sel):
            keep.extend(idx[np.array(sel).ravel()].tolist())
    return keep


def run_video(sess, inp, names: list[str], video: str, args) -> dict:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频 {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = os.path.splitext(os.path.basename(video))[0]
    out_path = os.path.join(args.out, f"{stem}_pred.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"\n{stem}.mp4: {w}x{h}, {fps:.2f}fps, {total} 帧 -> {out_path}", flush=True)

    det_counts: list[int] = []
    dropped = 0
    class_hits = np.zeros(max(1, len(names)), np.int64)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        canvas, r, dx, dy = letterbox(frame, args.imgsz)
        x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x[None])
        pred = sess.run(None, {inp.name: x})[0][0].T  # (8400, 4+nc)
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        cls = cls_scores.argmax(axis=1)
        score = cls_scores[np.arange(len(cls)), cls]

        sel = score > args.conf
        boxes_xywh, cls, score = boxes_xywh[sel], cls[sel], score[sel]
        keep: list[int] = []
        if len(boxes_xywh):
            # xywh(center) -> xywh(topleft) 供 cv2.dnn.NMSBoxes
            cx, cy, bw, bh = (
                boxes_xywh[:, 0],
                boxes_xywh[:, 1],
                boxes_xywh[:, 2],
                boxes_xywh[:, 3],
            )
            xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
            keep = per_class_nms(xywh, score, cls, args.conf, args.iou)
            if len(keep) > args.max_det:
                order = np.argsort(score[keep])[::-1][: args.max_det]
                keep = [keep[o] for o in order]
            if args.max_size_mult > 0 and keep:
                sel_k = np.array(keep)
                chosen = xywh[sel_k]
                xyxy = np.stack(
                    [
                        (chosen[:, 0] - dx) / r,
                        (chosen[:, 1] - dy) / r,
                        (chosen[:, 0] + chosen[:, 2] - dx) / r,
                        (chosen[:, 1] + chosen[:, 3] - dy) / r,
                    ],
                    axis=1,
                )
                ok = drop_giant(xyxy, w, h, args.max_size_mult)
                dropped += int((~ok).sum())
                keep = [int(k) for k, good in zip(keep, ok) if good]
            for k in keep:
                bx, by, bw2, bh2 = xywh[k]
                x1 = int(round((bx - dx) / r))
                y1 = int(round((by - dy) / r))
                x2 = int(round((bx + bw2 - dx) / r))
                y2 = int(round((by + bh2 - dy) / r))
                c = int(cls[k])
                col = color_of(c)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
                if c < len(class_hits):
                    class_hits[c] += 1
        det_counts.append(len(keep))
        if i % 30 == 0:
            cv2.putText(
                frame,
                f"{stem} frame {i}/{total} dets {det_counts[-1]}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        writer.write(frame)
        i += 1

    cap.release()
    writer.release()

    counts = np.array(det_counts) if det_counts else np.array([0])
    top = np.argsort(class_hits)[::-1][:5]
    top_str = ", ".join(
        f"{names[c]}({int(class_hits[c])})" if c < len(names) else f"{c}" for c in top if class_hits[c] > 0
    )
    print(f"  处理 {i} 帧, 平均 {counts.mean():.1f} 框/帧, 中位 {np.median(counts):.0f}, "
          f"最少 {counts.min()} / 最多 {counts.max()}", flush=True)
    if dropped:
        print(f"  按边长过滤掉 {dropped} 个巨型框（{dropped/max(1,i):.2f}/帧）", flush=True)
    print(f"  命中最多的类: {top_str or '无'}", flush=True)
    return {"video": stem, "frames": i, "avg": float(counts.mean()), "median": float(np.median(counts)),
            "min": int(counts.min()), "max": int(counts.max()), "out": out_path, "dropped": dropped}


def main() -> None:
    parser = argparse.ArgumentParser(description="对视频跑 ONNX 推理，输出带框视频")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--data", type=str, default=DATA, help="只用来读 names")
    parser.add_argument("--videos", nargs="+", default=VIDEOS)
    parser.add_argument("--out", type=str, default=OUTDIR)
    parser.add_argument("--imgsz", type=int, default=IMGSZ)
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--iou", type=float, default=IOU)
    parser.add_argument("--max-det", type=int, default=MAX_DET)
    parser.add_argument("--max-size-mult", type=float, default=2.5,
                        help="边长超过中位数的这个倍数就当巨型框丢掉；0 关闭")
    args = parser.parse_args()

    names = load_names(args.data)
    print(f"模型: {args.model}", flush=True)
    print(f"类名({len(names)}): {names[:3]}{'...' if len(names) > 3 else ''}", flush=True)
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    os.makedirs(args.out, exist_ok=True)
    rows = [run_video(sess, inp, names, video, args) for video in args.videos]
    print("\n=== 汇总 ===", flush=True)
    for row in rows:
        print(f"{row['video']}: {row['frames']} 帧, 平均 {row['avg']:.1f}, 中位 {row['median']:.0f}, "
              f"范围 {row['min']}–{row['max']}, 丢大框 {row['dropped']}, {row['out']}", flush=True)


if __name__ == "__main__":
    main()
