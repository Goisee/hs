# -*- coding: utf-8 -*-
"""生成「带精确目标轨迹 GT」的合成视频。

目标运动: 一条视频里每 SEG_S(默认 2s) 随机切换一种运动模式, 段间位置连续。
模式池 SEG_MODES: line(直线+撞边反射) / zig(去-回, 必折返) / sine(平滑出去再回来)
                  / arc(圆弧) / lissajous(双正弦不规则曲线)。
各模式都是「相对段起点的偏移函数」且 s=0 时偏移为 0, 因此换段处位置天然连续。

其余参数与训练集(dataset_py_single)一致:
  - 白图从 photo1_white 随机选, span 同配置; cell = span*uniform(cell_mul)
  - opacity = opacity_at(progress, countdown_fraction, fade_fraction)  (倒计时纯白 -> 淡出)
  - 背景 clock = 随机初相 + t (椭圆公转); 渲染用 jitter/rot_amp; overlay img6.png 不标注
  - 自转角速度 SPIN_RAD_S=2.0 rad/s, 与真实游戏 angle=clock*2.0 一致

用法：
    python make_gt_video.py --count 6 --seed 7        # 6 条 16s 视频, 每条内含多段模式
    python make_gt_video.py --mode arc --count 2      # 强制单一模式
    python make_gt_video.py --seg 1.5 --duration 20   # 每段 1.5s、总长 20s
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shader_algo as algo
from gen_algo_dataset import load_countdown
from gen_dataset import (
    blit_countdown,
    load_classes,
    load_config,
    opacity_at,
    resolve,
)

# GPU 渲染后端(有 CUDA 就用, 约 20x 加速); 语义与 shader_algo.render 逐像素一致。
try:
    import shader_algo_torch as algo_gpu
    _HAS_GPU = True
except Exception:
    algo_gpu = None
    _HAS_GPU = False


def render_frame(stone, sdf, tex_world, *, clock, center, opacity, angle, cell,
                 width, height, jitter=1.0, rot_amp=1.0):
    if _HAS_GPU:
        return algo_gpu.render(stone, sdf, tex_world, clock=clock, center=center,
                               opacity=opacity, angle=angle, cell=cell, width=width,
                               height=height, jitter=jitter, rot_amp=rot_amp)
    return algo.render(stone, sdf, tex_world, clock=clock, center=center,
                       opacity=opacity, angle=angle, cell=cell, width=width,
                       height=height, jitter=jitter, rot_amp=rot_amp)

CONFIG_PATH = ROOT / "dataset_py_single" / "algo_single.yaml"
COUNTDOWN_DIR = ROOT / "countdown"
DEFAULT_OUT_DIR = ROOT / "synthetic"
DURATION = 16.0          # 视频时长(秒); progress 0..1 铺满整段, 倒计时/淡出仍按训练集比例
FPS = 30.0
LAUNCH_S = 0.6           # 兼容保留(现由分段锚点保证连续, 不再需要过渡)
SPIN_RAD_S = 2.0         # 目标自转角速度(rad/s), 与真实游戏 angle=clock*2.0 一致
# 分段运动模式池: 一条视频里每 SEG_S 秒随机切换一种, 段间位置连续。
SEG_MODES = ("line", "zig", "sine", "arc", "lissajous")
SEG_S = 2.0              # 每种模式持续约 2 秒
# 每段 = 基础推进(保证持续巡游) + 模式摆动(体现模式特征)。
SEG_TRAVEL_SPEED = (90.0, 140.0)    # 基础推进速度 px/s
SEG_OSC_SPEED = (40.0, 70.0)        # 摆动速度 px/s (小于推进速度, 保证不倒走)
# 图案尺寸与间距: 按实机录屏实测校准(1.mp4 尺寸/画面高 0.283、间距/尺寸 0.83;
# 2.mp4 0.234、1.06)。训练集配置是 span=0.22 / cell_mul=[1.4,1.75], 对应间距/尺寸
# 1.4~1.75, 明显比实机稀疏、图案也偏小, 所以视频生成单独用实机值, 不改训练配置。
GAME_SPAN = 0.26                    # 白图边长 / 画面高 (实机实测 0.234~0.283)
GAME_CELL_MUL = (1.25, 1.40)        # 干扰坑间距 = span * 此倍数
# 实测该组合 -> 尺寸/H 0.255、最近邻间距/H 0.236、间距/尺寸 0.92、每帧 17 框,
# 与实机(0.234~0.283 / 0.233~0.249 / 0.83~1.06 / 16~20)一致。


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    for code in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            print(f"encoder {code}", flush=True)
            return writer
        writer.release()
    raise RuntimeError("写不出 mp4")


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def load_overlay(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"overlay 解不出来 {path}")
    if image.ndim == 3 and image.shape[2] == 4:
        return image
    if image.ndim == 3:
        return np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
    gray = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.dstack([gray, np.full(gray.shape[:2], 255, np.uint8)])


def paste_overlay(canvas: np.ndarray, overlay: np.ndarray, x: int, y: int) -> None:
    oh, ow = overlay.shape[:2]
    x = max(0, min(x, canvas.shape[1] - ow))
    y = max(0, min(y, canvas.shape[0] - oh))
    alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
    region = canvas[y:y + oh, x:x + ow].astype(np.float32)
    canvas[y:y + oh, x:x + ow] = np.clip(
        region * (1.0 - alpha) + overlay[:, :, :3].astype(np.float32) * alpha, 0, 255
    ).astype(np.uint8)


def generate_one(config: dict, rng: np.random.Generator, args, countdown, stone,
                 classes: list[dict], overlay: np.ndarray | None, overlay_scale, tag: str,
                 mode_index: int = 0) -> None:
    width = int(config["width"])
    height = int(config["height"])
    duration = float(args.duration)
    countdown_fraction = float(config["countdown_fraction"])
    fade_fraction = float(config["fade_fraction"])
    spin_turns = config["spin_turns"]
    cell_mul = args.cell_mul if args.cell_mul else GAME_CELL_MUL
    span = float(args.span) if args.span else GAME_SPAN

    # --- 分段运动: 每 SEG_S 秒随机换一种模式, 段间位置连续 ---
    # 各模式都是「相对段起点(锚点)的偏移函数」, 且 s=0 时偏移为 0, 因此换段处位置天然连续。
    margin = 36.0
    seg_s = max(0.3, float(args.seg))
    motion_dur = duration * (1.0 - countdown_fraction)

    def _clamp(v, lo, hi):
        return min(max(v, lo), hi)

    def _reflect(value, low, high):
        s = high - low
        period = s * 2.0
        m = (value - low) % period
        if m < 0:
            m += period
        if m > s:
            m = period - m
        return low + m

    def seg_pos(seg, s, anchor):
        """段内位置 = 基础推进(必前进) + 模式摆动(体现模式特征)。s=0 时回到 anchor。"""
        ax_, ay_ = anchor
        ux, uy = math.cos(seg["ang"]), math.sin(seg["ang"])
        nx, ny = -uy, ux          # 法向
        D = seg["D"]              # 本段净推进距离
        A = seg["A"]              # 摆动幅度
        w, w2 = seg["w"], seg["w2"]
        # 目标中心的活动边界: 必须让整个图形留在画面内, 否则被裁掉一半会让
        # YOLO 只框到可见部分、框心系统性偏移(实测可偏 30px+), 污染跟踪评估。
        m = seg["m"]
        lo_x, hi_x = m, width - m
        lo_y, hi_y = m, height - m
        # 基础推进: 匀速前进 + 撞边反射(连续)
        bx = _reflect(ax_ + ux * D * s, lo_x, hi_x)
        by = _reflect(ay_ + uy * D * s, lo_y, hi_y)
        md = seg["mode"]
        if md == "line":
            ox = oy = 0.0
        elif md == "zig":
            tri = 1.0 - abs(2.0 * s - 1.0)      # 0->1->0
            ox, oy = ux * A * tri, uy * A * tri
        elif md == "sine":
            d = A * math.sin(math.pi * s)        # 0->A->0 平滑
            p = A * 0.5 * math.sin(2.0 * math.pi * w * s)
            ox, oy = ux * d - uy * p, uy * d + ux * p
        elif md == "arc":
            th = math.pi * w * s                 # 0->πw, 起始切线沿 ang
            ox = A * math.sin(th) * ux + A * (1.0 - math.cos(th)) * nx
            oy = A * math.sin(th) * uy + A * (1.0 - math.cos(th)) * ny
        else:  # lissajous
            ox = A * math.sin(w * math.pi * s)
            oy = A * math.sin(w2 * math.pi * s)
        return (_clamp(bx + ox, lo_x, hi_x), _clamp(by + oy, lo_y, hi_y))

    def seg_path_len(seg, anchor, samples: int = 240) -> float:
        pts = [seg_pos(seg, k / samples, anchor) for k in range(samples + 1)]
        return sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                   for k in range(samples))

    # 分段构建: 每段 = 基础推进 D + 模式摆动 A, 逐段串联(锚点 = 上一段终点)。
    # 目标中心的边界按「图形半径」留足, 使整个图形始终完整可见(不被画面裁掉)。
    target_margin = 0.5 * span * height + 10.0
    segments: list[dict] = []
    anchors: list[tuple[float, float]] = []
    cur = (width / 2.0, height / 2.0)
    t_acc = 0.0
    while t_acc < motion_dur - 1e-9:
        dur = min(seg_s, motion_dur - t_acc)
        seg_mode = args.mode or SEG_MODES[int(rng.integers(0, len(SEG_MODES)))]
        v_travel = float(rng.uniform(*SEG_TRAVEL_SPEED))
        v_osc = float(rng.uniform(*SEG_OSC_SPEED))
        w = float(rng.choice([1.0, 1.5]))
        w2 = float(rng.choice([1.0, 1.5]))
        # 摆动幅度 A: 让摆动路径长度 = v_osc*dur(各模式形状不同, 系数不同)
        osc_len_per_A = {
            "line": 1.0,            # 无摆动, A 不起作用
            "zig": 2.0,
            "sine": 2.0,
            "arc": math.pi * w,
            "lissajous": 2.0 * (w + w2),
        }[seg_mode]
        A = v_osc * dur / osc_len_per_A
        seg = {
            "mode": seg_mode,
            "dur": dur,
            "D": v_travel * dur,     # 净推进距离
            "A": A,
            "ang": float(rng.uniform(0.0, math.tau)),
            "w": w,
            "w2": w2,
            "m": target_margin,      # 目标中心边界(保证整个图形在画面内)
        }
        segments.append(seg)
        anchors.append(cur)
        cur = seg_pos(seg, 1.0, cur)
        t_acc += dur

    angle0 = float(rng.uniform(0.0, math.tau))
    cell = span * float(rng.uniform(cell_mul[0], cell_mul[1]))
    clock0 = float(rng.uniform(0.0, 30.0))
    spin_rad_s = SPIN_RAD_S

    # 目标白图: 指定或随机
    if args.white:
        shape = next((c for c in classes if c["name"] == args.white or c["name"].endswith(args.white)), None)
        if shape is None or shape["mask"] is None:
            raise SystemExit(f"找不到目标白图 {args.white}")
    else:
        usable = [c for c in classes if c["mask"] is not None]
        shape = usable[int(rng.integers(0, len(usable)))]
    sdf, tex_world = algo.make_sdf(shape["mask"], span)

    # overlay 随机位置(训练集每张图贴一个, 视频里固定贴一个位置避免闪烁)
    ov_x = ov_y = 0
    if overlay is not None:
        oh, ow = overlay.shape[:2]
        ov_x = int(rng.integers(0, max(1, width - ow + 1)))
        ov_y = int(rng.integers(0, max(1, height - oh + 1)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_{width}x{height}@{FPS:g}fps_{duration:g}s"
    video_path = args.out_dir / f"{stem}.mp4"
    gt_path = args.out_dir / f"{stem}.gt.csv"

    total = int(duration * FPS)
    writer = open_writer(video_path, FPS, (width, height))
    gt_rows: list[dict] = []

    def center_at(progress: float) -> tuple[float, float]:
        """按时间落在哪一段, 取该段模式在段内的位置。倒计时期间固定在画面中心。"""
        cx, cy = width / 2.0, height / 2.0
        if progress <= countdown_fraction:
            return cx, cy
        t_move = (progress - countdown_fraction) * duration
        acc = 0.0
        for idx, seg in enumerate(segments):
            if t_move <= acc + seg["dur"] + 1e-9:
                s = _clamp((t_move - acc) / seg["dur"], 0.0, 1.0)
                return seg_pos(seg, s, anchors[idx])
            acc += seg["dur"]
        return seg_pos(segments[-1], 1.0, anchors[-1])

    try:
        for index in range(total):
            t = index / FPS
            progress = t / duration
            center = center_at(progress)
            opacity = opacity_at(progress, countdown_fraction, fade_fraction)
            # 自转: 训练集用「整条时间轴转 turns 圈」, 摊到 12s 只有 18~42°/s, 明显慢于
            # 真实游戏(make_algo_video.py 用 angle=clock*2.0, 即 2 rad/s≈115°/s)。
            # 这里用角速度驱动(默认 2 rad/s), 保留训练集的随机初相 angle0。
            angle = angle0 + spin_rad_s * t
            clock = clock0 + t
            frame, inside, _field, _ids = render_frame(
                stone, sdf, tex_world,
                clock=clock, center=center, opacity=opacity, angle=angle,
                cell=cell, width=width, height=height,
            )
            if progress < countdown_fraction and countdown:
                sprite = min(len(countdown) - 1, int(progress / countdown_fraction * len(countdown)))
                blit_countdown(frame, countdown[sprite])
            if overlay is not None:
                paste_overlay(frame, overlay, ov_x, ov_y)
            bbox = mask_bbox(inside)
            gt_rows.append({
                "frame": index,
                "clock": f"{t:.6f}",
                "cx": f"{center[0]:.3f}",
                "cy": f"{center[1]:.3f}",
                "opacity": f"{opacity:.4f}",
                "x0": "" if bbox is None else bbox[0],
                "y0": "" if bbox is None else bbox[1],
                "x1": "" if bbox is None else bbox[2],
                "y1": "" if bbox is None else bbox[3],
            })
            writer.write(frame)
            if index % max(1, int(FPS)) == 0:
                print(f"  {index}/{total} t={t:.2f} cx={center[0]:.1f} cy={center[1]:.1f} op={opacity:.2f}", flush=True)
    finally:
        writer.release()

    with gt_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "clock", "cx", "cy", "opacity", "x0", "y0", "x1", "y1"])
        w.writeheader()
        w.writerows(gt_rows)
    print(f"  视频: {video_path}", flush=True)
    print(f"  GT  : {gt_path}  ({len(gt_rows)} 帧)  segments={len(segments)} cell={cell:.3f} "
          f"shape={shape['name']}", flush=True)
    print(f"  模式序列: {' -> '.join(s['mode'] for s in segments)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成与单一训练集同分布的合成视频 + 精确 GT")
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--seed", type=int, default=None, help="随机种子; 缺省用系统随机")
    ap.add_argument("--count", type=int, default=1, help="生成几段(每段不同随机 seed)")
    ap.add_argument("--white", type=str, default="", help="目标白图文件名(缺省随机选一张)")
    ap.add_argument("--duration", type=float, default=DURATION, help="视频时长(秒), 默认 16")
    ap.add_argument("--mode", type=str, default="",
                    choices=[""] + list(SEG_MODES), help="强制单一模式(缺省每段随机)")
    ap.add_argument("--seg", type=float, default=SEG_S, help="每种模式持续秒数, 默认 2.0")
    ap.add_argument("--span", type=float, default=GAME_SPAN,
                    help=f"白图边长/画面高, 默认 {GAME_SPAN}(实机实测)")
    ap.add_argument("--cell-mul", type=float, nargs=2, default=list(GAME_CELL_MUL),
                    metavar=("LO", "HI"), help="干扰坑间距=span*uniform(LO,HI), 默认实机值")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tag", type=str, default="gt")
    args = ap.parse_args()

    config = load_config(args.config)
    required = ["countdown_dir", "white_dir", "index", "width", "height", "span",
                "cell_mul", "countdown_fraction", "fade_fraction", "spin_turns"]
    missing = [k for k in required if k not in config]
    if missing:
        raise SystemExit("配置缺少 " + ", ".join(missing))

    countdown = load_countdown(resolve(config["countdown_dir"]))
    stone = algo.load_stone()
    classes = load_classes(resolve(config["index"]), resolve(config["white_dir"]), 0)

    overlay = None
    overlay_scale = (1.0, 1.0)
    if config.get("overlay"):
        overlay = load_overlay(resolve(config["overlay"]))
        if "overlay_scale" in config:
            overlay_scale = (float(config["overlay_scale"][0]), float(config["overlay_scale"][1]))
        if abs(overlay_scale[0] - 1.0) > 1e-6 or abs(overlay_scale[1] - 1.0) > 1e-6:
            nw = max(1, int(round(overlay.shape[1] * overlay_scale[0])))
            nh = max(1, int(round(overlay.shape[0] * overlay_scale[1])))
            overlay = cv2.resize(overlay, (nw, nh), interpolation=cv2.INTER_AREA if overlay_scale[0] < 1 else cv2.INTER_LINEAR)

    base_seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy)
    for k in range(args.count):
        seed = base_seed + k
        rng = np.random.default_rng(seed)
        tag = f"{args.tag}{k:02d}" if args.count > 1 else args.tag
        print(f"\n===== {tag} (seed={seed}) =====", flush=True)
        generate_one(config, rng, args, countdown, stone, classes, overlay, overlay_scale, tag,
                     mode_index=k)


if __name__ == "__main__":
    main()
