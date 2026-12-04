# -*- coding: utf-8 -*-
"""shader_algo.render 的 torch GPU 版，语义与 CPU 版逐像素一致。

只重写渲染热点(field_distance / fbm·cellular / sample_sdf / sample_stone / ripple)，
返回签名与 shader_algo.render 相同: (image, inside, field_mask, ids)。
field_mask/ids 在视频生成里用不到，返回 None 占位即可。

注意:
  - GT 来自运动循环算出的 center 坐标，与渲染后端无关; inside 掩膜由 sample_sdf 决定,
    GPU/CPU 线性插值差异 <1e-5, 边界像素至多个别翻转, 不影响 30px 命中半径。
  - cv2.remap(INTER_LINEAR, borderValue) <-> torch grid_sample(align_corners=True) 对应关系见注释。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from shader_algo import (
    EMBOSS_BIAS,
    EMBOSS_SLOPE,
    FIELD_GAIN,
    NOISE,
    STONE_REPEAT,
)

_DEV = "cuda"

# 背景椭圆公转幅度(世界单位, x 画面高)。真实游戏实测约 0.03/0.02(10~15px/s 缓慢漂移);
# 旧值 0.3/0.2 对应峰值约 150px/s, 比真实快 10 倍以上。
BG_AMP_X = 0.3
BG_AMP_Y = 0.2


def _grids(width: int, height: int, dev: str):
    xs = (torch.arange(width, device=dev, dtype=torch.float32) + 0.5 - width / 2.0) / height
    ys = (torch.arange(height, device=dev, dtype=torch.float32) + 0.5 - height / 2.0) / height
    return torch.meshgrid(xs, ys, indexing="xy")


def _rotate(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def _sample_sdf(sdf: torch.Tensor, tex_world, x, y) -> torch.Tensor:
    """等价 shader_algo.sample_sdf: 双线性采样, 出界填 0.25。sdf: (H,W) on dev。"""
    H, W = sdf.shape
    u = (x / tex_world[0] + 0.5) * (W - 1)
    v = (y / tex_world[1] + 0.5) * (H - 1)
    # cv2.remap 像素坐标 [0, W-1] <-> grid_sample align_corners=True 归一化 [0..W-1]->[-1,1]
    un = u / max(1, W - 1) * 2.0 - 1.0
    vn = v / max(1, H - 1) * 2.0 - 1.0
    grid = torch.stack([un, vn], dim=-1)[None]  # (1,H,W,2)
    out = F.grid_sample(sdf[None, None], grid, mode="bilinear",
                        padding_mode="zeros", align_corners=True)[0, 0]
    inside = (u >= 0.0) & (u <= W - 1) & (v >= 0.0) & (v <= H - 1)
    return torch.where(inside, out, torch.full_like(out, 0.25))


def _field_distance(sdf, tex_world, x, y, cell, jitter, rot_amp):
    best = torch.full(x.shape, 0.25, device=x.device, dtype=torch.float32)
    x0 = float(x.min()); x1 = float(x.max())
    y0 = float(y.min()); y1 = float(y.max())
    i0 = int(math.floor(x0 / cell)) - 1
    i1 = int(math.floor(x1 / cell)) + 1
    j0 = int(math.floor(y0 / cell)) - 1
    j1 = int(math.floor(y1 / cell)) + 1
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            n1 = math.sin(i * 127.1 + j * 311.7) * 43758.5453
            n2 = math.sin(i * 269.5 + j * 183.3) * 43758.5453
            n1, n2 = n1 - math.floor(n1), n2 - math.floor(n2)
            cx = (i + 0.5) * cell + (n1 - 0.5) * cell * 0.45 * jitter
            cy = (j + 0.5) * cell + (n2 - 0.5) * cell * 0.45 * jitter
            rot = (n1 - 0.5) * math.tau * rot_amp
            lx, ly = _rotate(x - cx, y - cy, -rot)
            sd = _sample_sdf(sdf, tex_world, lx, ly)
            closer = sd < best
            best = torch.where(closer, sd, best)
    return best


def _cellular(x, y):
    skew = (x + y) * 0.36602542
    ix = torch.floor(x + skew)
    iy = torch.floor(y + skew)
    unskew = (ix + iy) * 0.21132487
    x0 = x - (ix - unskew)
    y0 = y - (iy - unskew)
    lower = (x0 > y0).float()
    x1 = x0 - lower + 0.21132487
    y1 = y0 - (1.0 - lower) + 0.21132487
    x2 = x0 - 0.57735026
    y2 = y0 - 0.57735026

    def weight(px, py):
        return torch.clamp(0.5 - px * px - py * py, 0.0) ** 4

    def hashed(gx, gy):
        a = torch.sin(gx * 127.1 + gy * 311.7) * 43758.5453
        b = torch.sin(gx * 268.75 + gy * 183.3) * 43758.5453
        a = (a - torch.floor(a)) * 2.0 - 1.0
        b = (b - torch.floor(b)) * 2.0 - 1.0
        return a, b

    w0, w1, w2 = weight(x0, y0), weight(x1, y1), weight(x2, y2)
    g0 = hashed(ix, iy)
    g1 = hashed(ix + lower, iy + (1.0 - lower))
    g2 = hashed(ix + 1.0, iy + 1.0)
    return (w0 * (g0[0] * x0 + g0[1] * y0)
            + w1 * (g1[0] * x1 + g1[1] * y1)
            + w2 * (g2[0] * x2 + g2[1] * y2)) * 70.0


def _fbm(x, y):
    acc = torch.zeros_like(x)
    px, py = x, y
    for wgt in (0.5, 0.25, 0.125, 0.0625):
        acc = acc + _cellular(px, py) * wgt
        rx = 0.8 * px + 0.6 * py
        ry = -0.6 * px + 0.8 * py
        px, py = rx, ry
    return acc * 0.5 + 0.5


def _sample_stone(stone: torch.Tensor, u, v) -> torch.Tensor:
    """等价 shader_algo.sample_stone: INTER_NEAREST + BORDER_WRAP。stone: (H,W,3)。"""
    H, W = stone.shape[:2]
    mu = torch.remainder(u, 1.0) * W
    mv = torch.remainder(v, 1.0) * H
    # mu ∈ [0, W): 用 align_corners=False 的像素中心映射 un=(mu+0.5)/W*2-1,
    # 保证 mu∈[0,W) 严格落在 (-1,1) 内。若用 align_corners=True 的 mu/(W-1) 映射,
    # mu 取到 (W-1,W) 时 un>1 会越界, padding 填 0 => 每块平铺缝出现一条黑线。
    # 等价于 cv2.remap(INTER_NEAREST) 的取整位置; padding_mode="border" 仅作兜底。
    un = (mu + 0.5) / W * 2.0 - 1.0
    vn = (mv + 0.5) / H * 2.0 - 1.0
    grid = torch.stack([un, vn], dim=-1)[None]
    st = stone.permute(2, 0, 1)[None].float()  # (1,3,H,W)
    out = F.grid_sample(st, grid, mode="nearest", padding_mode="border", align_corners=False)
    return out[0].permute(1, 2, 0)  # (H,W,3)


def _emboss_coverage(sd):
    t = torch.clamp((sd - EMBOSS_BIAS) * EMBOSS_SLOPE, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ripple(image: torch.Tensor, clock: float, weight: torch.Tensor | None):
    H, W = image.shape[:2]
    step = 2
    xs = (torch.arange(0, W, step, device=image.device, dtype=torch.float32) + 0.5 - W / 2.0) / H
    ys = (torch.arange(0, H, step, device=image.device, dtype=torch.float32) + 0.5 - H / 2.0) / H
    x, y = torch.meshgrid(xs, ys, indexing="xy")
    n1 = _fbm(x * 1.15 + clock * 0.24, y * 1.15)
    n2 = _fbm(x * 1.15 + 1.8, y * 1.15 - clock * 0.18)
    amp = 55.0
    dx = F.interpolate(((n1 - 0.5) * amp)[None, None], size=(H, W), mode="bilinear",
                       align_corners=False)[0, 0]
    dy = F.interpolate(((n2 - 0.5) * amp)[None, None], size=(H, W), mode="bilinear",
                       align_corners=False)[0, 0]
    if weight is not None:
        dx = dx * weight
        dy = dy * weight
    gx = torch.arange(W, device=image.device, dtype=torch.float32)
    gy = torch.arange(H, device=image.device, dtype=torch.float32)
    ggx, ggy = torch.meshgrid(gx, gy, indexing="xy")
    # 采样源坐标 = 输出像素 + 位移, 归一化(align_corners=True)
    un = (ggx + dx) / max(1, W - 1) * 2.0 - 1.0
    vn = (ggy + dy) / max(1, H - 1) * 2.0 - 1.0
    grid = torch.stack([un, vn], dim=-1)[None]
    img = image.permute(2, 0, 1)[None].float()
    out = F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
    return out[0].permute(1, 2, 0)


def render(
    stone_np: np.ndarray,
    sdf_np: np.ndarray,
    tex_world,
    *,
    clock: float = 1.0,
    center=(375.0, 250.0),
    opacity: float = 1.0,
    angle: float = 0.0,
    cell: float = 0.22 * 1.75,
    width: int = 750,
    height: int = 500,
    jitter: float = 1.0,
    rot_amp: float = 1.0,
):
    dev = _DEV
    sdf = torch.from_numpy(np.ascontiguousarray(sdf_np)).to(dev)
    stone = torch.from_numpy(np.ascontiguousarray(stone_np)).to(dev)

    screen_x, screen_y = _grids(width, height, dev)
    shift_x = -math.sin(clock) * BG_AMP_X
    shift_y = -math.cos(clock) * BG_AMP_Y
    bg_x = screen_x + shift_x
    bg_y = screen_y + shift_y
    field_sd = _field_distance(sdf, tex_world, bg_x, bg_y, cell, jitter, rot_amp)

    active_x = (center[0] - width / 2.0) / height
    active_y = (center[1] - height / 2.0) / height
    local_x, local_y = _rotate(screen_x - active_x, screen_y - active_y, angle)
    active_sd = _sample_sdf(sdf, tex_world, local_x, local_y)

    union_sd = torch.minimum(active_sd, field_sd)
    noise_bg = _fbm(bg_x * 2.2, bg_y * 2.2)
    emboss = _emboss_coverage(union_sd) * noise_bg * NOISE * FIELD_GAIN
    uv_x = (bg_x + noise_bg * NOISE + emboss + 0.5) * STONE_REPEAT
    uv_y = (bg_y + noise_bg * NOISE + emboss + 0.5) * STONE_REPEAT
    base = _sample_stone(stone, uv_x, uv_y)
    quiet = torch.clamp((active_sd - (EMBOSS_BIAS + 0.01)) / 0.08, 0.0, 1.0)
    color = _ripple(base, clock, quiet)

    inside = active_sd < 0.0
    white = torch.tensor([255.0, 255.0, 255.0], device=dev)
    color = torch.where(inside[..., None],
                        color * (1.0 - opacity) + white * opacity, color)
    image = torch.clamp(color, 0, 255).to(torch.uint8).cpu().numpy()

    return image, inside.cpu().numpy(), None, None
