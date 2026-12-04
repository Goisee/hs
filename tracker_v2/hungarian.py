# -*- coding: utf-8 -*-
"""纯 numpy 匈牙利算法(最小代价二分图匹配), 不依赖 scipy。

实现 CP-algorithms 的 O(n^3) 势能法, 支持矩形矩阵(行数可 <= 列数, 若行多则转置)。
门控用的"拒绝匹配"通过给对应位置填一个很大的代价 GATE 实现, 分配后由调用方判定
代价是否 >= GATE 来视为"未匹配"。
"""
from __future__ import annotations

import numpy as np

INF = 1e18


def min_cost_assignment(cost: np.ndarray) -> list[tuple[int, int, float]]:
    """对 (n_rows x n_cols) 代价矩阵做最小代价分配。

    返回 [(row, col, cost), ...], 每个 row 恰好匹配一次(若行数>列数, 内部转置后
    只保证"较小的一侧"被全覆盖, 另一侧未匹配者不返回)。
    """
    if cost.size == 0:
        return []
    a = np.asarray(cost, dtype=np.float64)
    if a.shape[0] > a.shape[1]:
        # 转置, 保证 n(行) <= m(列)
        at = a.T
        pairs = _solve(at)
        return [(j, i, float(a[i, j])) for (i, j, _c) in pairs]
    pairs = _solve(a)
    return [(i, j, float(a[i, j])) for (i, j, _c) in pairs]


def _solve(a: np.ndarray) -> list[tuple[int, int, float]]:
    """CP-algorithms 匈牙利, a: n x m, n <= m。返回 (row, col, cost)。"""
    n, m = a.shape
    # 1-indexed 工作区
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row = a[i0 - 1]
            ui = u[i0]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - ui - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = []
    for j in range(1, m + 1):
        if p[j] != 0:
            out.append((int(p[j] - 1), int(j - 1), float(a[p[j] - 1, j - 1])))
    return out
