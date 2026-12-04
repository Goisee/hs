"""多线程跑 shader_algo.py 的 YOLO 检测集。

每个线程分到不同的白图。随机数仍在主线程按 gen_algo_dataset.py 的顺序抽完，
再把画图参数交给线程，所以同一份种子和单线程生成的图一致。

    python gen_algo_dataset_mt.py
    python gen_algo_dataset_mt.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

import shader_algo as algo
from gen_algo_dataset import apply_overrides, boxes_from_masks, load_countdown
from gen_dataset import (
    active_center,
    blit_countdown,
    load_classes,
    load_config,
    opacity_at,
    reset_output,
    resolve,
    yolo_line,
)

ROOT = Path(__file__).resolve().parent
PRINT_LOCK = Lock()


def sample_job(rng: np.random.Generator, config: dict) -> dict:
    """和 gen_algo_dataset.build_image 消耗随机数的顺序一致。"""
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
    return {
        "progress": progress,
        "mode": mode,
        "opacity": opacity,
        "angle": angle,
        "center": center,
        "cell": cell,
        "clock": clock,
    }


def render_class(shape: dict, jobs: list[dict], stone: np.ndarray, countdown, config: dict, output: Path) -> list[dict]:
    width, height = int(config["width"]), int(config["height"])
    pad = int(config["box_pad"])
    min_pixels = int(config["min_pixels"])
    quality = int(config["jpeg_quality"])
    sdf, tex_world = algo.make_sdf(shape["mask"], float(config["span"]))
    rows = []
    for job in jobs:
        canvas, active, field, ids = algo.render(
            stone,
            sdf,
            tex_world,
            clock=job["clock"],
            center=job["center"],
            opacity=job["opacity"],
            angle=job["angle"],
            cell=job["cell"],
            width=width,
            height=height,
        )
        labels = [
            yolo_line(shape["id"], box, width, height)
            for box in boxes_from_masks(active, field, ids, pad, width, height, min_pixels)
        ]
        countdown_index = ""
        if job["progress"] < config["countdown_fraction"] and countdown:
            index = min(len(countdown) - 1, int(job["progress"] / config["countdown_fraction"] * len(countdown)))
            blit_countdown(canvas, countdown[index])
            countdown_index = str(index)
        stem = job["stem"]
        image_rel = f"images/{job['split']}/{stem}.jpg"
        label_rel = f"labels/{job['split']}/{stem}.txt"
        cv2.imwrite(str(output / image_rel), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        (output / label_rel).write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
        rows.append({
            "split": job["split"],
            "image": image_rel,
            "class_id": shape["id"],
            "class_name": shape["name"],
            "file": shape["name"],
            "progress": f"{job['progress']:.4f}",
            "opacity": f"{job['opacity']:.4f}",
            "motion": job["mode"] if job["progress"] >= config["countdown_fraction"] else "center",
            "countdown": countdown_index,
            "instances": str(len(labels)),
            "order": job["order"],
        })
    return rows


def write_dataset(config: dict, workers: int) -> None:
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
    train_count = int(config["train_per_class"])
    val_count = int(config["val_per_class"])
    total = len(usable) * (train_count + val_count)
    order = 0
    tasks = []
    for shape in classes:
        if shape["mask"] is None:
            continue
        jobs = []
        for split, count in (("train", train_count), ("val", val_count)):
            for index in range(count):
                job = sample_job(rng, config)
                job["split"] = split
                job["stem"] = f"c{shape['id']:03d}_{split[0]}{index:02d}"
                job["order"] = order
                order += 1
                jobs.append(job)
        tasks.append((shape, jobs))

    worker_count = max(1, min(workers, len(tasks)))
    print(f"{worker_count} 个线程，{len(tasks)} 类，{total} 张", flush=True)
    done = 0
    rows = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(render_class, shape, jobs, stone, countdown, config, output)
            for shape, jobs in tasks
        ]
        for future in as_completed(futures):
            class_rows = future.result()
            rows.extend(class_rows)
            done += len(class_rows)
            with PRINT_LOCK:
                print(f"图片 {done}/{total}", flush=True)

    rows.sort(key=lambda row: row["order"])
    manifest_path = output / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=["split", "image", "class_id", "class_name", "file", "progress", "opacity", "motion", "countdown", "instances"],
        )
        writer.writeheader()
        for row in rows:
            row.pop("order")
            writer.writerow(row)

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
    print(f"写好 {output} ，{len(usable)} 类有图，标签类别共 {len(names)}，{total} 张，{worker_count} 线程", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="多线程用 shader_algo.py 生成 YOLO 检测集")
    parser.add_argument("--config", type=Path, default=ROOT / "algo_config.yaml")
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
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
    write_dataset(config, args.workers)


if __name__ == "__main__":
    main()
