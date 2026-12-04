"""把训练好的 best.pt 导出成 ONNX（GTX 1060 + ONNX Runtime FP32 用）。

用法：
    python export_onnx.py --weights E:\demo\hs2\runs\detect\train\weights\best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX")
    parser.add_argument(
        "--weights",
        type=str,
        default=r"E:\demo\hs2\runs\detect\train\weights\best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"权重不存在: {weights}")

    model = YOLO(str(weights))
    onnx_path = model.export(
        format="onnx",
        opset=args.opset,
        simplify=True,
        dynamic=False,
        imgsz=args.imgsz,
    )
    print(f"[export] ONNX 已写出: {onnx_path}", flush=True)


if __name__ == "__main__":
    main()
