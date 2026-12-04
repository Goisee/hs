# -*- coding: utf-8 -*-
"""全局匹配: 把当前帧所有检测框与所有活跃轨迹做二分图最优匹配。

代价函数 = 位置距离 + 速度方向一致性惩罚, 超过门控的匹配置为 GATE(拒绝)。
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _lsa
    _HAS_SCIPY = True
except Exception:  # pragma: no cover - 兜底
    _lsa = None
    _HAS_SCIPY = False

from .hungarian import min_cost_assignment

# 门控: 超过此单帧位移的匹配直接拒绝(防止瞬移到远处假目标)
GATE_DIST = 90.0
# 马氏距离门控: 观测离预测分布超过此值(平方)即拒绝。实测会误伤变速目标(创新量天然大),
# 默认关闭(1e9)。改用提高卡尔曼过程噪声 + 白度锚来处理方向变化。
GATE_MAHA = 1e9
# 目标轨迹的「创新量」门控: 目标正常每帧只走 |v|*dt 左右; 明显超过说明这个检测框是邻坑
# 合并出来的, 此时宁可 coast(不更新, 用预测) 也不要被拉走。
# 实测失败: 目标起跑时速度≈0 -> 期望步长极小 -> 正确匹配也被拒 -> 速度永远不更新(死锁),
# c 集从 98% 掉到 51%。故默认关闭(1e9), 仅保留代码备查。
TARGET_GATE_STEP = 1e9     # 上限 = 此倍数 × 期望步长(|v|*dt)
TARGET_GATE_MIN = 10.0     # 但至少允许这么大(px), 防止低速时过度拒绝


# 速度方向一致性惩罚权重: 交叉时有用, 但目标转向(分段边界)时会把正确匹配误罚。
ANGLE_W = 0.15


def _angle_penalty(dx: float, dy: float, vx: float, vy: float, w: float = ANGLE_W) -> float:
    """速度方向一致性惩罚。

    检测位移方向 (dx,dy) 与轨迹速度 (vx,vy) 的夹角越大, 惩罚越大(0~w*2)。
    迎面交叉时位置几乎重合, 此时沿用原速度方向的候选应当胜出。
    """
    sp = math.hypot(dx, dy)
    sv = math.hypot(vx, vy)
    if sp < 1e-6 or sv < 1e-6:
        return w   # 速度或位移过小, 方向不可靠, 给中等惩罚
    cos = (dx * vx + dy * vy) / (sp * sv)
    cos = max(-1.0, min(1.0, cos))
    return w * (1.0 - cos)     # 同向 0, 反向 2w


def build_cost(tracks: Sequence, detections: Sequence, dt: float = 1.0 / 30.0) -> np.ndarray:
    """构造 (n_tracks x n_dets) 代价矩阵。

    tracks  : 有 predict_pos=(px,py), vel=(vx,vy), last=(lx,ly) 的对象
    detections: 有 cx, cy 的对象
    """
    n = len(tracks)
    m = len(detections)
    C = np.full((n, m), 1e6, dtype=np.float64)
    for i, tr in enumerate(tracks):
        px, py = tr.predict_pos
        vx, vy = tr.vel
        lx, ly = tr.last
        for j, d in enumerate(detections):
            dx = d["cx"] - px
            dy = d["cy"] - py
            dist = math.hypot(dx, dy)
            if dist > GATE_DIST:
                continue                      # 门控拒绝
            # 物理约束门控: 目标在短时间内不可能跳出自身「最长内径」之外
            # (max_jump 由 tracker 按目标框长边估计, 只对目标轨迹启用)
            if getattr(tr, "is_target", False):
                if dist > getattr(tr, "max_jump", 1e9):
                    continue
                # 创新量门控: 远超「速度×dt」的期望步长 -> 是邻坑合并框, 宁可 coast
                step = math.hypot(vx, vy) * dt
                if dist > max(TARGET_GATE_MIN, TARGET_GATE_STEP * step):
                    continue
            # 马氏距离门控: 观测与预测分布差距过大 -> 拒绝(宁肯 coast 也不乱配)
            if getattr(tr, "kf", None) is not None:
                try:
                    if tr.kf.mahalanobis(d["cx"], d["cy"]) > GATE_MAHA:
                        continue
                except Exception:
                    pass
            # 速度方向一致性: 用"检测相对上一位置"的方向与速度方向比较
            mx = d["cx"] - lx
            my = d["cy"] - ly
            pen = _angle_penalty(mx, my, vx, vy)
            C[i, j] = dist + pen * dist       # 惩罚与距离成正比, 避免远距离被方向项淹没
    return C


def match(tracks: Sequence, detections: Sequence, dt: float = 1.0 / 30.0) -> tuple[list, set, set]:
    """执行全局匹配。

    返回 (pairs, matched_track_idx, matched_det_idx), 其中 pairs = [(ti, dj, cost), ...]
    cost >= 1e6 的配对已在内部剔除(视为未匹配)。
    """
    if not tracks or not detections:
        return [], set(), set()
    C = build_cost(tracks, detections, dt)
    if _HAS_SCIPY:
        rows, cols = _lsa(C)
        raw = [(int(i), int(j), float(C[i, j])) for i, j in zip(rows, cols)]
    else:
        raw = min_cost_assignment(C)
    pairs = [(i, j, c) for (i, j, c) in raw if c < 1e6]
    matched_tracks = {i for (i, _j, _c) in pairs}
    matched_dets = {j for (_i, j, _c) in pairs}
    return pairs, matched_tracks, matched_dets
