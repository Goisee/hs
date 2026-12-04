"""把滑鼠着色器还原成一档的画面算法。

原着色器是反编译后的寄存器代码。图形种类那几千行距离公式没有逐个搬过来，
轮廓改由白图的距离场代替，这和现在 GPU 生成器里的替换是同一处。
土堆坐标加上四层单纯形噪声（只旋转、不回灌），再按末尾的常数做浮雕和涂白：

- 距离 sd 内部为负。覆盖度 t = clamp((sd - 0.03) * -33.333, 0, 1)，再做 t²(3-2t)。
- 噪声幅度乘上一档的噪声 0.1，再乘场增益 2，加进贴图坐标。
- 贴图坐标加 0.5 后乘 5，重复采样土堆贴图。
- 正在跟踪的图形内部按透明度混向白色。周围的干扰图形只参与浮雕。
- 干扰图形和土堆用同一套背景坐标。背景按 -0.3*sin(clock)、-0.2*cos(clock) 平移，坑跟着走，不单独留在屏幕上。
- 白模和干扰图取距离并集，交叠的那一圈浮雕不画。水波只挪白模以外的背景。clock*2 只转这一个图形。

一档：缩放 0.05 只留在注释里供对照。白图边长用 span，和生成器一样按画面尺度放。
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

STONE_PATH = Path(__file__).with_name("stone.png")
WIDTH = 750
HEIGHT = 500
# 着色器 cb0[130].zw，土堆贴图的重复次数
STONE_REPEAT = 5.0
# 0xbcf5c28f，零等值线外再留出的浮雕起点
EMBOSS_BIAS = 0.03
# 0xc2055556，浮雕过渡的陡度
EMBOSS_SLOPE = -33.333336
# cb0[133].x，一档写入的场增益
FIELD_GAIN = 2.0
# cb0[135].y，一档噪声
NOISE = 0.1
# 背景椭圆公转幅度(世界单位, x 画面高)。真实游戏实测约 0.03/0.02
# (10~15 px/s 缓慢漂移); 旧值 0.3/0.2 对应峰值 150px/s, 比真实快 10 倍以上。
BG_AMP_X = 0.3
BG_AMP_Y = 0.2
SPAN = 0.22


def load_stone(path: Path | None = None) -> np.ndarray:
    image_path = STONE_PATH if path is None else path
    raw = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"土堆贴图解不出来 {image_path}")
    return image


def make_sdf(mask: np.ndarray, span: float) -> tuple[np.ndarray, tuple[float, float]]:
    """白图距离场。内部为负。外侧留够距离，避免贴图矩形边界在白模外切出方框。"""
    long_side = max(mask.shape[:2])
    pix = span / float(long_side)
    # 水波在大约 0.13 处才完全放开。这段距离必须落在纹理里，否则会在矩形边上跳变。
    pad = int(math.ceil(0.20 / pix)) + 2
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    hard = np.where(padded > 16, np.uint8(1), np.uint8(0))
    inside = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 3)
    sdf = ((outside - inside) * pix).astype(np.float32)
    return np.ascontiguousarray(sdf), (padded.shape[1] * pix, padded.shape[0] * pix)


def _grids(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(width, dtype=np.float32) + 0.5 - width / 2.0) / height
    ys = (np.arange(height, dtype=np.float32) + 0.5 - height / 2.0) / height
    return np.meshgrid(xs, ys)


def _rotate(x: np.ndarray, y: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def sample_sdf(sdf: np.ndarray, tex_world: tuple[float, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """在局部坐标里采样距离。坐标原点在纹理中心，出界当作形状外部。"""
    u = (x / tex_world[0] + 0.5) * (sdf.shape[1] - 1)
    v = (y / tex_world[1] + 0.5) * (sdf.shape[0] - 1)
    sampled = cv2.remap(
        sdf,
        u.astype(np.float32),
        v.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.25,
    )
    return sampled


def field_distance(
    sdf: np.ndarray,
    tex_world: tuple[float, float],
    x: np.ndarray,
    y: np.ndarray,
    cell: float,
    jitter: float = 1.0,
    rot_amp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """干扰图形。每个格子一个旋转过的白图，距离取最近的那份。

    jitter / rot_amp 是游戏画面里那套随机性：1 表示原来网页着色器的样子
    （每格随机偏移 0.45 格、随机转 0-360°）；0 表示规则网格（每格同一个朝向、
    格点等间距），真实游戏视频里的干扰坑就是规则排布。
    """
    best = np.full(x.shape, 0.25, np.float32)
    ids = np.zeros(x.shape + (2,), np.int16)
    x0 = float(np.min(x))
    x1 = float(np.max(x))
    y0 = float(np.min(y))
    y1 = float(np.max(y))
    i0 = int(math.floor(x0 / cell)) - 1
    i1 = int(math.floor(x1 / cell)) + 1
    j0 = int(math.floor(y0 / cell)) - 1
    j1 = int(math.floor(y1 / cell)) + 1
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            n1 = math.sin(i * 127.1 + j * 311.7) * 43758.5453
            n2 = math.sin(i * 269.5 + j * 183.3) * 43758.5453
            n1, n2 = n1 - math.floor(n1), n2 - math.floor(n2)
            center_x = (i + 0.5) * cell + (n1 - 0.5) * cell * 0.45 * jitter
            center_y = (j + 0.5) * cell + (n2 - 0.5) * cell * 0.45 * jitter
            rot = (n1 - 0.5) * math.tau * rot_amp
            local_x, local_y = _rotate(x - center_x, y - center_y, -rot)
            sd = sample_sdf(sdf, tex_world, local_x, local_y)
            closer = sd < best
            best = np.where(closer, sd, best)
            ids[:, :, 0] = np.where(closer, i, ids[:, :, 0])
            ids[:, :, 1] = np.where(closer, j, ids[:, :, 1])
    return best, ids


def emboss_coverage(sd: np.ndarray) -> np.ndarray:
    """着色器 7521–7529 行：偏置、钳制，再做平滑阶梯。"""
    t = np.clip((sd - EMBOSS_BIAS) * EMBOSS_SLOPE, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cellular(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """着色器里重复出现的那层单纯形格子噪声。返回值大约在 -1 到 1。"""
    skew = (x + y) * 0.36602542
    ix = np.floor(x + skew)
    iy = np.floor(y + skew)
    unskew = (ix + iy) * 0.21132487
    x0 = x - (ix - unskew)
    y0 = y - (iy - unskew)
    lower = (x0 > y0).astype(np.float32)
    x1 = x0 - lower + 0.21132487
    y1 = y0 - (1.0 - lower) + 0.21132487
    x2 = x0 - 0.57735026
    y2 = y0 - 0.57735026

    def weight(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        return np.maximum(0.5 - px * px - py * py, 0.0) ** 4

    def hashed(gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.sin(gx * 127.1 + gy * 311.7) * 43758.5453
        b = np.sin(gx * 268.75 + gy * 183.3) * 43758.5453
        a = (a - np.floor(a)) * 2.0 - 1.0
        b = (b - np.floor(b)) * 2.0 - 1.0
        return a.astype(np.float32), b.astype(np.float32)

    w0, w1, w2 = weight(x0, y0), weight(x1, y1), weight(x2, y2)
    g0 = hashed(ix, iy)
    g1 = hashed(ix + lower, iy + (1.0 - lower))
    g2 = hashed(ix + 1.0, iy + 1.0)
    value = w0 * (g0[0] * x0 + g0[1] * y0) + w1 * (g1[0] * x1 + g1[1] * y1) + w2 * (g2[0] * x2 + g2[1] * y2)
    return value * 70.0


def fbm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """四层单纯形噪声相加。后一层只旋转坐标，不把噪声再喂回去拧坐标。"""
    acc = np.zeros_like(x, dtype=np.float32)
    px, py = x.astype(np.float32), y.astype(np.float32)
    for weight in (0.5, 0.25, 0.125, 0.0625):
        acc += cellular(px, py).astype(np.float32) * weight
        rx = 0.8 * px + 0.6 * py
        ry = -0.6 * px + 0.8 * py
        px, py = rx, ry
    return acc * 0.5 + 0.5


def ripple_layer(image: np.ndarray, clock: float, weight: np.ndarray | None = None) -> np.ndarray:
    """画完图案后再叠水波。weight 为 0 的地方不挪，用来保住白模那一圈浮雕。"""
    height, width = image.shape[:2]
    step = 2
    xs = (np.arange(0, width, step, dtype=np.float32) + 0.5 - width / 2.0) / height
    ys = (np.arange(0, height, step, dtype=np.float32) + 0.5 - height / 2.0) / height
    x, y = np.meshgrid(xs, ys)
    n1 = fbm(x * 1.15 + clock * 0.24, y * 1.15)
    n2 = fbm(x * 1.15 + 1.8, y * 1.15 - clock * 0.18)
    amp = 55.0
    dx = cv2.resize((n1 - 0.5) * amp, (width, height), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize((n2 - 0.5) * amp, (width, height), interpolation=cv2.INTER_LINEAR)
    if weight is not None:
        dx *= weight
        dy *= weight
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(
        image,
        grid_x + dx,
        grid_y + dy,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def sample_stone(stone: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    height, width = stone.shape[:2]
    map_x = (np.mod(u, 1.0) * width).astype(np.float32)
    map_y = (np.mod(v, 1.0) * height).astype(np.float32)
    return cv2.remap(stone, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)


def render(
    stone: np.ndarray,
    sdf: np.ndarray,
    tex_world: tuple[float, float],
    *,
    clock: float = 1.0,
    center: tuple[float, float] = (WIDTH / 2.0, HEIGHT / 2.0),
    opacity: float = 1.0,
    angle: float = 0.0,
    cell: float = SPAN * 1.75,
    width: int = WIDTH,
    height: int = HEIGHT,
    jitter: float = 1.0,
    rot_amp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """画一帧。返回 BGR 图、正在跟踪的掩膜、干扰图形的格子编号。"""
    screen_x, screen_y = _grids(width, height)
    # 着色器在噪声之后把 -sin(clock)*0.3、-cos(clock)*0.2 加进土堆坐标。坑用同一套坐标，所以跟着背景走。
    shift_x = -math.sin(clock) * BG_AMP_X
    shift_y = -math.cos(clock) * BG_AMP_Y
    bg_x = screen_x + shift_x
    bg_y = screen_y + shift_y
    field_sd, field_ids = field_distance(sdf, tex_world, bg_x, bg_y, cell, jitter, rot_amp)

    active_x = (center[0] - width / 2.0) / height
    active_y = (center[1] - height / 2.0) / height
    local_x, local_y = _rotate(screen_x - active_x, screen_y - active_y, angle)
    active_sd = sample_sdf(sdf, tex_world, local_x, local_y)

    # 浮雕按并集只画一次。水波在白模及其浮雕带上的位移是 0，不会把同一圈边再挪出一道。
    union_sd = np.minimum(active_sd, field_sd)
    noise_bg = fbm(bg_x * 2.2, bg_y * 2.2)
    emboss = emboss_coverage(union_sd) * noise_bg * NOISE * FIELD_GAIN
    uv_x = (bg_x + noise_bg * NOISE + emboss + 0.5) * STONE_REPEAT
    uv_y = (bg_y + noise_bg * NOISE + emboss + 0.5) * STONE_REPEAT
    base = sample_stone(stone, uv_x, uv_y)
    quiet = np.clip((active_sd - (EMBOSS_BIAS + 0.01)) / 0.08, 0.0, 1.0).astype(np.float32)
    color = ripple_layer(base, clock, quiet).astype(np.float32)

    inside = active_sd < 0.0
    white = np.array([255.0, 255.0, 255.0], np.float32)
    color[inside] = color[inside] * (1.0 - opacity) + white * opacity
    image = np.clip(color, 0, 255).astype(np.uint8)
    return image, inside, field_sd < 0.0, field_ids


def _mask_of(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, 3]
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def main() -> None:
    stone = load_stone()
    white = Path(r"E:\Code\hs\photo1_white")
    out_dir = Path(r"E:\Code\hs\preview")
    out_dir.mkdir(exist_ok=True)
    shots = (
        (white / "1.png", 1.0, 0.2, 1.0, (WIDTH / 2, HEIGHT / 2)),
        (white / "2.png", 0.65, 0.8, 2.4, (WIDTH * 0.62, HEIGHT * 0.42)),
        (white / "4.png", 0.0, 1.1, 3.6, (WIDTH * 0.38, HEIGHT * 0.62)),
        (white / "cycle_00001_0000001_000.011218s.png", 1.0, -0.4, 4.2, (WIDTH / 2, HEIGHT / 2)),
        (white / "cycle_00003_0000001_000.020550s.png", 0.35, 0.6, 5.5, (WIDTH * 0.7, HEIGHT * 0.55)),
    )
    for index, (path, opacity, angle, clock, center) in enumerate(shots, start=1):
        sdf, tex_world = make_sdf(_mask_of(path), SPAN)
        frame, _, _ = render(
            stone,
            sdf,
            tex_world,
            clock=clock,
            center=center,
            opacity=opacity,
            angle=angle,
        )
        out = out_dir / f"_algo_{index}.jpg"
        cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(out)


if __name__ == "__main__":
    main()
