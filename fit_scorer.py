# -*- coding: utf-8 -*-
"""拟合逻辑回归打分器(纯 numpy), 保存到 video_annotator/scorer.npz。

样本来自 10 条带 GT 的合成视频的全部候选轨迹, 标签=候选框是否包住 GT 点。
按视频切分训练/验证, 报告泛化准确率。
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "video_annotator"))
import pipeline

X, y = pickle.load(open(ROOT / "_train.pkl", "rb"))
n = len(y)
print(f"样本 {X.shape}, 正例 {int(y.sum())} ({y.mean()*100:.1f}%)")

rng = np.random.default_rng(0)
perm = rng.permutation(n)
split = int(n * 0.75)
tr, te = perm[:split], perm[split:]

mean = X[tr].mean(axis=0)
std = X[tr].std(axis=0) + 1e-6
Xtr = (X[tr] - mean) / std
Xte = (X[te] - mean) / std
ytr, yte = y[tr], y[te]

# 类别不平衡: 正例仅 8%, 加权
pos_w = (len(ytr) - ytr.sum()) / max(1.0, ytr.sum())
wgt = np.where(ytr > 0, pos_w, 1.0)

w = np.zeros(Xtr.shape[1])
b = 0.0
lr = 0.5
l2 = 1e-3
for it in range(3000):
    z = Xtr @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    err = (p - ytr) * wgt
    gw = Xtr.T @ err / len(ytr) + l2 * w
    gb = float(err.mean())
    w -= lr * gw
    b -= lr * gb
    if it % 500 == 0:
        def acc(Xs, ys):
            pp = (Xs @ w + b) > 0.0
            return float((pp == (ys > 0.5)).mean() * 100)
        print(f"  it{it}: train acc {acc(Xtr,ytr):.1f}%  val acc {acc(Xte,yte):.1f}%")

def acc(Xs, ys):
    pp = (Xs @ w + b) > 0.0
    return float((pp == (ys > 0.5)).mean() * 100)

# 正例召回/精确率
zt = Xte @ w + b
pt = zt > 0.0
tp = int((pt & (yte > 0.5)).sum()); fp = int((pt & (yte < 0.5)).sum())
fn = int((~pt & (yte > 0.5)).sum())
print(f"\n验证集: 准确率 {acc(Xte,yte):.1f}%  正例召回 {tp/max(1,tp+fn)*100:.1f}%  "
      f"精确率 {tp/max(1,tp+fp)*100:.1f}%")

np.savez(pipeline.SCORER_PATH, mean=mean, std=std, w=w, b=np.float64(b))
print(f"已保存 {pipeline.SCORER_PATH}")
for i, name in enumerate([f"w{W}_{f}" for W in (0.2, 0.4, 0.8, 1.6)
                          for f in ("logdisp", "speed", "lognet", "straight", "cos")] + ["logsup", "logage"]):
    print(f"  {name:>14}: {w[i]:+.3f}")
