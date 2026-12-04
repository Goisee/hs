"""训练 YOLO11n（从零，用 yaml 构建结构，不加载预训练权重）。

用法：
    python train_yolo.py --epochs 10  --name sanity
    python train_yolo.py --epochs 150 --name train
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ultralytics import YOLO

# 默认训练单类集（dataset_py_single）。要训多类那套用 --data 指回 dataset_py\data.yaml。
DATA = r"E:\demo\hs2\dataset_py_single\data.yaml"
RUNS = r"E:\demo\hs2\runs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11n from scratch on dataset_py")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--data", type=str, default=DATA)
    parser.add_argument("--model", type=str, default="yolo11n.yaml", help="yaml = 从零")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    print(f"[train] model={args.model} data={args.data}", flush=True)
    print(f"[train] epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} "
          f"patience={args.patience} amp=True device={args.device} workers={args.workers}", flush=True)

    model = YOLO(args.model)
    t0 = time.time()
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.patience,
        amp=True,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=RUNS,
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
        resume=args.resume,
    )
    elapsed = time.time() - t0
    save_dir = Path(getattr(model.trainer, "save_dir", RUNS))
    best = Path(getattr(model.trainer, "best", save_dir / "weights" / "best.pt"))
    print(f"[train] 用完 {elapsed/60:.1f} 分钟", flush=True)
    print(f"[train] run 目录: {save_dir}", flush=True)
    print(f"[train] best 权重: {best} (存在={best.exists()})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
