# -*- coding: utf-8 -*-
"""共享缓存: 标准集的 YOLO 检测 + 锁定期相位位移 + 每帧像素残差提示。

build_cache() 需要解码两遍视频:
  第1遍 取检测框 + 锁定期相位相关位移;
  第2遍 用第1遍拟合出的背景模型算每帧像素级运动残差提示(与 YOLO 框无关的位置证据)。
之后 tune.py / dump_feats.py 都从这个缓存跑, 不必再解码视频。
"""
import csv
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline

MODEL = str(ROOT / "runs" / "single_v2" / "weights" / "best.pt")
IMGSZ, CONF, IOU = 640, 0.25, 0.45
CACHE = ROOT / "_cache4.pkl"


def white_of(frame, x1, y1, x2, y2):
    c = frame[y1:y2, x1:x2]
    return float(int((c.min(axis=2) >= 230).sum())) if c.size else 0.0


def _hint_from_frames(prev, cur, bg, t, prev_t):
    """与 pipeline.FourStageTracker._compute_hint 等价。"""
    dt = t - prev_t
    if dt <= 0:
        return None
    vx, vy = bg.velocity(t) if bg.fitted else (0.0, 0.0)
    g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    M = np.float32([[1, 0, vx * dt], [0, 1, vy * dt]])
    h, w = g1.shape[:2]
    aligned = cv2.warpAffine(g1, M, (w, h))
    signed = g2 - aligned
    diff = cv2.GaussianBlur(np.maximum(signed, 0.0), (5, 5), 0)
    mask = (diff > pipeline.HINT_THRESH).astype(np.uint8)
    if int(mask.sum()) < pipeline.HINT_MIN_AREA:
        return None
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for k in range(1, n):
        a = int(stats[k, cv2.CC_STAT_AREA])
        if a < pipeline.HINT_MIN_AREA:
            continue
        if best is None or a > best[0]:
            best = (a, float(cents[k][0]), float(cents[k][1]))
    if best is None:
        return None
    return (best[1], best[2], min(1.0, best[0] / 6000.0))


def build_cache():
    from ultralytics import YOLO
    model = YOLO(MODEL)
    model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, conf=0.25, device=0, verbose=False)

    data = {}
    for vp in sorted((ROOT / "synthetic").glob("c0*_16s.mp4")):
        gp = Path(str(vp).replace(".mp4", ".gt.csv"))
        if not gp.exists():
            continue
        rows = list(csv.DictReader(open(gp, encoding="utf-8")))
        cap = cv2.VideoCapture(str(vp))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # ---- 第1遍: 检测 + 锁定期相位位移 ----
        frames, shifts, shift_t = [], [], []
        prev_gray = None
        i = 0
        while i < len(rows):
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, imgsz=IMGSZ, conf=CONF, iou=IOU, device=0, verbose=False)
            dets = []
            if res[0].boxes is not None:
                for b in res[0].boxes.xyxy.cpu().numpy():
                    x1 = max(0, int(b[0])); y1 = max(0, int(b[1]))
                    x2 = min(W, int(b[2])); y2 = min(H, int(b[3]))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    dets.append(((x1, y1, x2, y2), (x1 + x2) / 2, (y1 + y2) / 2,
                                 white_of(frame, x1, y1, x2, y2)))
            frames.append(dets)
            t = i / 30.0
            large_white = any(w >= pipeline.WHITE_LOCK_AREA for (_bx, _cx, _cy, w) in dets)
            if prev_gray is not None and large_white and t < pipeline.LOCK_MAX_SEC:
                shifts.append(pipeline.phase_shift(prev_gray, frame))
                shift_t.append(t)
            prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            i += 1
        cap.release()

        # 用位移样本拟合背景模型(与 tracker 内部一致: 累计求和后最小二乘)
        bg = pipeline.BackgroundModel()
        cumx = cumy = 0.0
        for (dx, dy), tt in zip(shifts, shift_t):
            cumx += dx; cumy += dy
            bg.add(tt, cumx, cumy)
        bg.fit()

        # ---- 第2遍: 像素残差提示 ----
        cap = cv2.VideoCapture(str(vp))
        hints, prev = [], None
        i = 0
        while i < len(rows):
            ok, frame = cap.read()
            if not ok:
                break
            if prev is not None and i >= 1:
                hints.append(_hint_from_frames(prev, frame, bg, i / 30.0, (i - 1) / 30.0))
            else:
                hints.append(None)
            prev = frame.copy()
            i += 1
        cap.release()

        data[vp.name] = dict(rows=rows, frames=frames, fps=30.0, H=H, W=W,
                             shifts=shifts, hints=hints,
                             bgx=bg._coef_x, bgy=bg._coef_y)
        nh = sum(1 for h in hints if h is not None)
        print(f"  缓存 {vp.name}: {len(frames)}帧 位移{len(shifts)} 残差提示{nh} "
              f"背景RMS{bg.residual_rms():.1f}px", flush=True)
    pickle.dump(data, open(CACHE, "wb"))
    return data


def load_cache():
    return pickle.load(open(CACHE, "rb")) if CACHE.exists() else build_cache()


def make_tracker(rec: dict):
    """建一个可复现的 tracker: 回放相位位移 + 回放残差提示。"""
    shifts = list(rec["shifts"]); idx = [0]

    def replay(prev, cur):
        if idx[0] < len(shifts):
            d = shifts[idx[0]]; idx[0] += 1
            return d
        return (0.0, 0.0)

    pipeline.phase_shift = replay
    trk = pipeline.FourStageTracker(); trk.reset(rec["fps"])
    # 用缓存拟合好的系数覆盖背景模型(免去相位相关重算)
    if rec.get("bgx") is not None:
        trk.bg._coef_x = rec["bgx"]; trk.bg._coef_y = rec["bgy"]; trk.bg._fitted = True
    hints = rec["hints"]
    trk._hint_frame = 0

    def fake_hint(frame, t, prev_t):
        k = trk._hint_frame
        trk._hint_frame = k + 1
        return hints[k] if k < len(hints) else None
    trk._compute_hint = fake_hint
    return trk
