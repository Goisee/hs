"""用 shader_algo.py 的画面生成 YOLO 检测集。

每张白图一类。正在跟踪的那一份和周围的干扰坑都标成这一类。
倒计时和「开始」只画在画面上。

    python gen_algo_dataset.py
    python gen_algo_dataset.py --train-per-class 20 --val-per-class 4
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

import shader_algo as algo
from gen_dataset import (
    CountdownFrame,
    active_center,
    blit_countdown,
    load_classes,
    load_config,
    mask_box,
    opacity_at,
    reset_output,
    resolve,
    yolo_line,
)

ROOT = Path(__file__).resolve().parent


def load_countdown(directory: Path) -> list[CountdownFrame]:
    table = directory / "frames.csv"
    if not table.is_file():
        raise RuntimeError(f"找不到倒计时清单 {table}")
    frames = []
    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["index"]))
    for row in rows:
        encoded = np.fromfile(directory / row["file"], dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise RuntimeError(f"倒计时帧读不出来 {row['file']}")
        frames.append(CountdownFrame(image, int(row["x"]), int(row["y"])))
    if len(frames) < 2:
        raise RuntimeError("倒计时帧不够")
    return frames


def boxes_from_masks(active, field, ids, pad, width, height, min_pixels):
    boxes = []
    active_box = mask_box(active, pad, width, height, min_pixels)
    if active_box is not None:
        boxes.append(active_box)
    if not np.any(field):
        return boxes
    ii = ids[:, :, 0]
    jj = ids[:, :, 1]
    pairs = np.unique(np.stack([ii[field], jj[field]], axis=1), axis=0)
    for cell_i, cell_j in pairs:
        box = mask_box(field & (ii == cell_i) & (jj == cell_j), pad, width, height, min_pixels)
        if box is not None:
            boxes.append(box)
    return boxes


def build_image(stone, sdf, tex_world, rng, config, countdown, class_id):
    width, height = int(config["width"]), int(config["height"])
    progress = float(rng.random())
    mode = ("bounce", "perimeter", "radial")[int(rng.integers(0, 3))]
    opacity = opacity_at(progress, config["countdown_fraction"], config["fade_fraction"])
    turns = float(rng.uniform(config["spin_turns"][0], config["spin_turns"][1]))
    angle = float(rng.uniform(0.0, math.tau)) + progress * turns * math.tau
    center = active_center(mode, progress, rng, width, height, config["countdown_fraction"])
    span = float(config["span"])
    cell = span * float(rng.uniform(config["cell_mul"][0], config["cell_mul"][1]))
    clock = float(rng.uniform(0.0, 30.0))
    canvas, active, field, ids = algo.render(
        stone,
        sdf,
        tex_world,
        clock=clock,
        center=center,
        opacity=opacity,
        angle=angle,
        cell=cell,
        width=width,
        height=height,
    )
    labels = [
        yolo_line(class_id, box, width, height)
        for box in boxes_from_masks(active, field, ids, int(config["box_pad"]), width, height, int(config["min_pixels"]))
    ]
    countdown_index = ""
    if progress < config["countdown_fraction"] and countdown:
        index = min(len(countdown) - 1, int(progress / config["countdown_fraction"] * len(countdown)))
        blit_countdown(canvas, countdown[index])
        countdown_index = str(index)
    meta = {
        "progress": f"{progress:.4f}",
        "opacity": f"{opacity:.4f}",
        "motion": mode if progress >= config["countdown_fraction"] else "center",
        "countdown": countdown_index,
        "instances": str(len(labels)),
    }
    return canvas, labels, meta


def write_dataset(config: dict) -> None:
    if int(config["level"]) != 1:
        raise RuntimeError("shader_algo.py 只实现了一档，level 必须是 1")
    white_dir = resolve(config["white_dir"])
    index_path = resolve(config["index"])
    output = resolve(config["output"])
    countdown_dir = resolve(config["countdown_dir"])
    if output.resolve() == (ROOT / "dataset").resolve():
        raise RuntimeError("不要写进 GPU 那套 dataset，换一个 output")

    print("读取倒计时和白图", flush=True)
    countdown = load_countdown(countdown_dir)
    stone = algo.load_stone()
    classes = load_classes(index_path, white_dir, int(config["max_classes"]))
    if not classes:
        raise RuntimeError("没有类别")

    rng = np.random.default_rng(int(config["seed"]))
    reset_output(output)
    usable = [shape for shape in classes if shape["mask"] is not None]
    total = len(usable) * (int(config["train_per_class"]) + int(config["val_per_class"]))
    done = 0
    manifest_path = output / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=["split", "image", "class_id", "class_name", "file", "progress", "opacity", "motion", "countdown", "instances"],
        )
        writer.writeheader()
        for shape in classes:
            if shape["mask"] is None:
                continue
            sdf, tex_world = algo.make_sdf(shape["mask"], float(config["span"]))
            for split, count in (("train", int(config["train_per_class"])), ("val", int(config["val_per_class"]))):
                for index in range(count):
                    canvas, labels, meta = build_image(stone, sdf, tex_world, rng, config, countdown, shape["id"])
                    stem = f"c{shape['id']:03d}_{split[0]}{index:02d}"
                    image_rel = f"images/{split}/{stem}.jpg"
                    label_rel = f"labels/{split}/{stem}.txt"
                    cv2.imwrite(
                        str(output / image_rel),
                        canvas,
                        [int(cv2.IMWRITE_JPEG_QUALITY), int(config["jpeg_quality"])],
                    )
                    (output / label_rel).write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
                    writer.writerow({
                        "split": split,
                        "image": image_rel,
                        "class_id": shape["id"],
                        "class_name": shape["name"],
                        "file": shape["name"],
                        "progress": meta["progress"],
                        "opacity": meta["opacity"],
                        "motion": meta["motion"],
                        "countdown": meta["countdown"],
                        "instances": meta["instances"],
                    })
                    done += 1
                    if done % 20 == 0 or done == total:
                        print(f"图片 {done}/{total}", flush=True)

    names = ["?"] * (max(shape["id"] for shape in classes) + 1)
    for shape in classes:
        names[shape["id"]] = shape["name"]
    name_lines = "\n".join(f"  {index}: {name}" for index, name in enumerate(names))
    yaml_text = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(names)}\n"
        "names:\n"
        f"{name_lines}\n"
    )
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"写好 {output} ，{len(usable)} 类有图，标签类别共 {len(names)}，{total} 张", flush=True)


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    mapping = {
        "max_classes": args.max_classes,
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "seed": args.seed,
        "output": args.output,
    }
    for key, value in mapping.items():
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="用 shader_algo.py 生成 YOLO 检测集")
    parser.add_argument("--config", type=Path, default=ROOT / "algo_config.yaml")
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args)
    required = [
        "countdown_dir", "white_dir", "index", "output", "width", "height", "seed",
        "max_classes", "train_per_class", "val_per_class", "level", "span", "cell_mul",
        "countdown_fraction", "fade_fraction", "spin_turns", "box_pad", "min_pixels", "jpeg_quality",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise SystemExit("配置缺少 " + ", ".join(missing))
    write_dataset(config)


if __name__ == "__main__":
    main()
