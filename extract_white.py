"""抠出图片中心的纯白区域，并按轮廓去重。

对每张图取靠近画面中心、面积足够大的纯白连通域，并沿连通区域补上仍偏白、
但没到纯白阈值的缺口（例如被略暗一截的顶部），然后只裁下图案本身。
图案为不透明纯白，外接矩形里图案以外的像素 alpha 为 0。文件名用第一次出现该轮廓的原图名。
去重时按面积对齐大小，并搜索各个旋转角度，重叠比例达到阈值视为同一轮廓。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def grow_from_seed(level: np.ndarray, seed: np.ndarray, grow_min: int) -> np.ndarray:
    """从纯白种子长到仍连在一起的偏白区域，并去掉伸进背景的细尖刺。"""
    candidate = (level >= grow_min).astype(np.uint8)
    count, labels = cv2.connectedComponents(candidate, connectivity=8)
    if count <= 1:
        grown = seed
    else:
        hit = np.unique(labels[seed])
        hit = hit[hit != 0]
        grown = seed if hit.size == 0 else np.isin(labels, hit)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(grown.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
    opened[seed] = 255
    count, labels = cv2.connectedComponents((opened > 0).astype(np.uint8), connectivity=8)
    hit = np.unique(labels[seed])
    hit = hit[hit != 0]
    if hit.size == 0:
        return seed
    return np.isin(labels, hit)


def find_white_shape(img: np.ndarray, white_min: int, grow_min: int, min_area: float, max_center_dist: float):
    """返回 (外轮廓, 图案掩膜)。找不到则返回 None。"""
    level = np.min(img, axis=2)
    white = (level >= white_min).astype(np.uint8) * 255
    if int(white.sum() // 255) < min_area:
        return None

    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    height, width = white.shape
    cx0, cy0 = width / 2.0, height / 2.0
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dist = ((cx - cx0) ** 2 + (cy - cy0) ** 2) ** 0.5
        if dist > max_center_dist:
            continue
        if best is None or area > best[0]:
            best = (area, contour, dist)

    if best is None:
        return None

    area, contour, dist = best
    seed = np.zeros(white.shape, dtype=np.uint8)
    cv2.drawContours(seed, [contour], -1, 255, thickness=-1)
    seed_bool = (seed > 0) & (level >= white_min)
    grown = grow_from_seed(level, seed_bool, min(grow_min, white_min))
    shape = grown.astype(np.uint8) * 255
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
    return contour, shape, area, dist


def _prepare_shape(shape: np.ndarray, size: int):
    """裁到图案外接框，并按面积（而不是最远的一个像素）确定缩放。"""
    ys, xs = np.nonzero(shape)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = (shape[y0:y1, x0:x1] > 0).astype(np.uint8)
    moments = cv2.moments(crop)
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    radius = math.sqrt(moments["m00"] / math.pi)
    scale = (size * 0.38) / max(radius, 1.0)
    return crop, cx, cy, scale


def _render(prepared, size: int, angle: float) -> np.ndarray:
    crop, cx, cy, scale = prepared
    matrix = cv2.getRotationMatrix2D((cx, cy), float(angle), scale)
    matrix[0, 2] += size / 2.0 - cx
    matrix[1, 2] += size / 2.0 - cy
    warped = cv2.warpAffine(crop, matrix, (size, size), flags=cv2.INTER_NEAREST)
    return (warped > 0).astype(np.float32).ravel()


class ShapeIndex:
    """按旋转后的重叠比例去重。每 2 度搜一遍，尖角图案再补搜相邻 1 度。"""

    def __init__(self, size: int, iou_thresh: float):
        self.size = size
        self.iou_thresh = iou_thresh
        self.bank = np.empty((32, size * size), dtype=np.float32)
        self.count = 0

    def _scores(self, prepared, angles: list[int]) -> np.ndarray:
        poses = np.stack([_render(prepared, self.size, angle) for angle in angles])
        bank = self.bank[: self.count]
        inter = poses @ bank.T
        union = poses.sum(axis=1)[:, None] + bank.sum(axis=1)[None, :] - inter
        return inter / np.maximum(union, 1.0)

    def find(self, shape: np.ndarray):
        if self.count == 0:
            return None
        prepared = _prepare_shape(shape, self.size)
        angles = list(range(0, 360, 2))
        scores = self._scores(prepared, angles)
        angle_i, shape_i = np.unravel_index(int(scores.argmax()), scores.shape)
        best = float(scores[angle_i, shape_i])
        # 星形这类尖角只在约 1 度内贴合，2 度网格可能停在峰的旁边
        if best >= self.iou_thresh - 0.06:
            center = angles[int(angle_i)]
            fine = self._scores(prepared, [(center - 1) % 360, (center + 1) % 360])
            fine_i = int(fine.argmax())
            fine_best = float(fine.reshape(-1)[fine_i])
            if fine_best > best:
                best = fine_best
                shape_i = fine_i % self.count
        if best >= self.iou_thresh:
            return int(shape_i), best
        return None

    def add(self, shape: np.ndarray) -> int:
        if self.count >= len(self.bank):
            self.bank = np.concatenate([self.bank, np.empty_like(self.bank)], axis=0)
        self.bank[self.count] = _render(_prepare_shape(shape, self.size), self.size, 0)
        self.count += 1
        return self.count - 1


def cutout(shape: np.ndarray) -> np.ndarray:
    """只保留纯白图案的外接矩形。图案不透明，矩形内其余像素完全透明。"""
    ys, xs = np.where(shape > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    alpha = shape[y0:y1, x0:x1]
    bgra = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    foreground = alpha > 0
    bgra[foreground, :3] = 255
    bgra[foreground, 3] = 255
    return bgra


def export_name(path: Path, used: set[str]) -> str:
    """用第一张原图的文件名（换成 png）。重名时加上所在目录名。"""
    name = f"{path.stem}.png"
    if name in used:
        name = f"{path.parent.name}_{path.stem}.png"
    used.add(name)
    return name


def write_preview(out_dir: Path, thumb: int = 72, columns: int = 16):
    files = sorted(out_dir.glob("*.png"))
    if not files:
        return
    thumbs = []
    for path in files:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3 and img.shape[2] == 4:
            bgr = img[..., :3].copy()
            alpha = img[..., 3:4] / 255.0
            bg = np.full_like(bgr, 32)
            bgr = (bgr * alpha + bg * (1 - alpha)).astype(np.uint8)
        else:
            bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = bgr.shape[:2]
        scale = thumb / max(h, w)
        resized = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        canvas = np.full((thumb, thumb, 3), 32, dtype=np.uint8)
        y = (thumb - resized.shape[0]) // 2
        x = (thumb - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        thumbs.append(canvas)

    rows = []
    for i in range(0, len(thumbs), columns):
        chunk = thumbs[i : i + columns]
        if len(chunk) < columns:
            chunk = chunk + [np.full((thumb, thumb, 3), 32, dtype=np.uint8)] * (columns - len(chunk))
        rows.append(np.hstack(chunk))
    sheet = np.vstack(rows)
    cv2.imwrite(str(out_dir / "preview.jpg"), sheet)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    """先写临时文件再替换，避免目标文件被占用时整次结果丢失。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    try:
        tmp.replace(path)
    except OSError:
        fallback = path.with_name(path.stem + ".new" + path.suffix)
        tmp.replace(fallback)
        print(f"无法覆盖 {path.name}，已写成 {fallback.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="抠出中心纯白区域，并按轮廓去重")
    parser.add_argument("--input", type=Path, default=Path("photo1"), help="图片目录，默认 photo1")
    parser.add_argument("--output", type=Path, default=Path("photo1_white"), help="输出目录，默认 photo1_white")
    parser.add_argument("--white", type=int, default=245, help="RGB 三通道都不低于该值视为纯白种子")
    parser.add_argument("--grow", type=int, default=180, help="与纯白连通、且不低于该值的缺口一并补上")
    parser.add_argument("--min-area", type=float, default=1500, help="纯白区域最小面积（像素）")
    parser.add_argument("--max-center-dist", type=float, default=160, help="轮廓中心离画面中心的最大距离")
    parser.add_argument("--iou", type=float, default=0.95, help="试过各个旋转角后，重叠比例达到该值视为同一轮廓")
    parser.add_argument("--size", type=int, default=128, help="旋转比较用的画布边长")
    parser.add_argument("--workers", type=int, default=8, help="读图线程数")
    args = parser.parse_args()

    if not args.input.is_dir():
        raise SystemExit(f"找不到输入目录: {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    for old in args.output.glob("*.png"):
        old.unlink()
    preview_path = args.output / "preview.jpg"
    if preview_path.exists():
        preview_path.unlink()

    index = ShapeIndex(args.size, args.iou)
    used_names: set[str] = set()
    kept = []
    hits = []
    seen = 0
    found = 0
    paths = list(iter_images(args.input))

    def analyze(path: Path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return path, None
        result = find_white_shape(img, args.white, args.grow, args.min_area, args.max_center_dist)
        if result is None:
            return path, None
        _contour, shape, area, dist = result
        return path, (shape, area, dist)

    # 去重时的旋转比对已经占满 CPU，读图线程再开 OpenCV 并行会互相拖慢
    cv2.setNumThreads(1)
    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, item in pool.map(analyze, paths, chunksize=8):
            seen += 1
            if item is None:
                if seen % 500 == 0:
                    print(f"已扫描 {seen} 张，检出 {found}，保留 {index.count}", flush=True)
                continue
            shape, area, dist = item
            found += 1
            matched = index.find(shape)
            rel = path.relative_to(args.input).as_posix()
            if matched is None:
                shape_id = index.add(shape)
                filename = export_name(path, used_names)
                cv2.imwrite(str(args.output / filename), cutout(shape))
                kept.append(
                    {
                        "id": shape_id + 1,
                        "file": filename,
                        "count": 1,
                        "area": int(area),
                        "example": rel,
                        "sources": [path.name],
                    }
                )
                match_iou = 1.0
            else:
                shape_id, match_iou = matched
                kept[shape_id]["count"] += 1
                kept[shape_id]["sources"].append(path.name)
            hits.append(
                {
                    "id": shape_id + 1,
                    "source": rel,
                    "iou": f"{match_iou:.4f}",
                    "area": int(area),
                    "center_dist": f"{dist:.1f}",
                }
            )
            if seen % 500 == 0:
                print(f"已扫描 {seen} 张，检出 {found}，保留 {index.count}", flush=True)

    index_rows = []
    for item in kept:
        row = {key: item[key] for key in ("id", "file", "count", "area", "example")}
        row["sources"] = ";".join(item["sources"])
        index_rows.append(row)
    write_csv(args.output / "index.csv", ["id", "file", "count", "area", "example", "sources"], index_rows)
    write_csv(args.output / "hits.csv", ["id", "source", "iou", "area", "center_dist"], hits)

    write_preview(args.output)
    print(
        f"完成: 扫描 {seen} 张，检出纯白轮廓 {found} 个，去重后 {index.count} 张，输出到 {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
