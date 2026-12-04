"""把 shader_algo 的一档画面按时间走成一段视频。

时间跟网页一致：clock 是秒。倒计时 150 个 30ms 节拍（4.5 秒）停在画面中央、不透明。
之后计数超过 150，一档用 100 拍（3 秒）从白淡成浮雕，同时以约 120 像素/秒在画面里反弹。
图形转角是 clock * 2，和网页 snapshot 里的 rotation 一样。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

import shader_algo as algo
from gen_algo_dataset import load_countdown
from gen_dataset import blit_countdown

COUNTDOWN_DIR = Path(__file__).with_name("countdown")
WHITE = Path(r"E:\Code\hs\photo1_white\4.png")
OUT = Path(r"E:\Code\hs\preview\_algo.mp4")

DURATION = 12.0
FPS = 12
COUNTDOWN_S = 150 * 0.03
FADE_TICKS = 100


def opacity_at(clock: float) -> float:
    counter = int(clock / 0.03)
    return max(0.0, 1.0 - max(0, counter - 150) / FADE_TICKS)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    for code in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            print(f"encoder {code}", flush=True)
            return writer
        writer.release()
    raise RuntimeError("写不出 mp4")


def main() -> None:
    frames_only = "--one" in sys.argv
    stone = algo.load_stone()
    countdown = load_countdown(COUNTDOWN_DIR)
    sdf, tex_world = algo.make_sdf(algo._mask_of(WHITE), algo.SPAN)
    out_dir = OUT.parent
    out_dir.mkdir(exist_ok=True)

    angle0 = 0.9
    speed = 120.0
    vx = math.cos(angle0) * speed
    vy = math.sin(angle0) * speed
    x = algo.WIDTH / 2.0
    y = algo.HEIGHT / 2.0

    total = 1 if frames_only else int(DURATION * FPS)
    writer = None if frames_only else open_writer(OUT, FPS, (algo.WIDTH, algo.HEIGHT))
    try:
        for index in range(total):
            clock = index / FPS
            if clock >= COUNTDOWN_S:
                x += vx / FPS
                y += vy / FPS
                if x < 50 or x > algo.WIDTH - 50:
                    vx = -vx
                    x = min(algo.WIDTH - 50, max(50, x))
                if y < 50 or y > algo.HEIGHT - 50:
                    vy = -vy
                    y = min(algo.HEIGHT - 50, max(50, y))
            opacity = opacity_at(clock)
            frame, *_ = algo.render(
                stone,
                sdf,
                tex_world,
                clock=clock,
                center=(x, y),
                opacity=opacity,
                angle=clock * 2.0,
            )
            if clock < COUNTDOWN_S and countdown:
                sprite = min(len(countdown) - 1, int(clock / COUNTDOWN_S * len(countdown)))
                blit_countdown(frame, countdown[sprite])
            if writer is not None:
                writer.write(frame)
            if frames_only or index % FPS == 0:
                still = out_dir / f"_algo_v{index:04d}.jpg"
                cv2.imwrite(str(still), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                print(f"{index}/{total} t={clock:.2f} opacity={opacity:.2f} {still}", flush=True)
    finally:
        if writer is not None:
            writer.release()
    if writer is not None:
        print(OUT, flush=True)


if __name__ == "__main__":
    main()
