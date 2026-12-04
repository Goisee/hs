# -*- coding: utf-8 -*-
"""状态机 + 全目标同步追踪(残差坐标版)。

状态: IDLE → LOCKING(开局定真身) → TRACKING → LOST(短时丢失)。
核心:
  1. 真目标与假目标**一起**建轨追踪(卡尔曼 + 全局匈牙利匹配);
  2. 石盘及干扰坑整体刚体平移, 用「所有轨迹速度的中位数」估计背景速度, 把整条
     卡尔曼+匹配管线搬到"相对背景的残差坐标"下 —— 干扰坑静止, 目标成为唯一运动者,
     这样交叉/转向时假目标有自己的固定轨迹, 不会抢走真目标 ID;
  3. 目标丢失时用卡尔曼 predict() 外推 coast, 不立刻换目标;
  4. 预测点越出活动区域时对速度做镜面反弹。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .background import RigidBackground, phase_shift
from .kalman import Kalman2D
from .matcher import match, GATE_DIST

# ---- 状态 ----
IDLE = "IDLE"
LOCKING = "LOCKING"
TRACKING = "TRACKING"
LOST = "LOST"

# ---- 锁定 ----
WHITE_MIN = 400        # 框内纯白像素(每通道>=230)超过此值视为"白色真身"
# 淡出期身份锚: 目标白度仍明显高于干扰(干扰≈0)时强制绑定目标轨迹。
# 实测真实录屏(2.mp4)白模淡出极快(5 帧内从 933 -> 0), 阈值太高会让锚形同虚设,
# 故降低绝对阈值, 并加"必须明显领先第二名"的自校准判据(WHITE_ANCHOR_DOM)防止把
# 偶然偏亮的干扰坑当成锚。
WHITE_ANCHOR = 150
# 领先倍数: 1.0 = 不启用该判据(最白即是锚)。实测加严到 2.0 会让 h01 从 97% 掉到 91%,
# 故默认 1.0; 判据逻辑保留备用。
WHITE_ANCHOR_DOM = 1.0
LOCK_HITS = 3          # 连续多少帧确认同一目标才锁定
LOCK_MAX_SEC = 7.0     # 超过此时长仍未锁定则强制按最中心兜底

# ---- 轨迹生命周期 ----
COAST_MAX = 8          # 目标短时丢失时用预测外推的最大帧数
LOST_MAX = 60          # 目标进入 LOST 后仍继续 coast 的最大帧数
MAX_MISS = 30          # 普通轨迹连续未匹配超过此帧数则删除
MAX_TRACKS = 60        # 轨迹池上限

# ---- 边界反弹 ----
MARGIN = 30.0          # 活动区域距画面边缘的留白(px)

# ---- 运动身份重识别 ----
DISP_WINDOW = 0.8      # 残差离散度统计时间窗(秒)。实测 0.8 最优; 加长(1.1/1.4/1.8)会因目标
                       # 每 2s 换一次运动方向而急剧变差(95.8% -> 88.6% -> 79.7% -> 68.6%)。
DISP_MIN = 12.0        # 离散度超过此值(px)才视为"在独立运动"(目标)
SWITCH_MARGIN = 8.0    # 挑战者离散度需比当前目标高出此值(px)才切换
CAND_RADIUS_SCALE = 1.0  # 目标候选区域半径 = 图形最长内径 × 此系数
REID_AGE_MIN = 3       # 参与重识别的挑战者最小年龄(帧)
REID_ANCHOR_WINDOW = 0.6   # 候选区域锚点: 用目标最近这么多秒的观测位置
# 圆内找不到候选时的兜底放大倍数。实测**放大有害**(会把远处干扰当目标, 留出集 h01 掉到 41%),
# 故只用 1.0(不放大)。
REID_EXPAND = (1.0,)

# ---- 合并框可信度 ----
# 目标与邻坑重叠时 YOLO 会把两者合成一个大框(或贴边只框到一半), 框心会偏 30px+。
# 用「框面积 / 该轨迹自身典型面积」判断: 偏离过大就不采信这个框心, 该帧直接用预测位置。
MERGE_AREA_RATIO = 1.25    # 面积比超过此值(或低于其倒数)判为合并/被裁框
MERGE_MIN_SAMPLES = 8      # 至少积累这么多个干净样本后才开始判断
MERGE_TRUST = 0.35         # 判为可疑框时, 只按此比例把位置往框心拉(阻尼, 保留速度自适应)
# 实测开关: 完全跳过更新 -> 三批合计 92.23%; 阻尼 0.35 -> 92.55%; 关闭 -> 92.89%。
# 即「合并框去偏」在本架构上无效(速度自适应被削弱得不偿失), 默认关闭。
MERGE_DEBIAS = False

# ---- coast 期预测约束 ----
# 目标不会跑出「最后观测位置 + 最长内径」之外(用户给的物理约束)。coast 时把预测点夹在这个
# 圆内并阻尼速度: 否则目标一折返, 卡尔曼仍按原方向外推, 几帧后预测甩过匹配门控, 真目标的
# 检测框就再也配不上 -> 轨迹永久丢失(实测单条视频因此丢 115 帧)。
COAST_VEL_DAMP = 0.7       # 预测点被夹住时, 速度乘以此系数
# 目标优先匹配的门控: 只把离目标预测这么近(px)的检测框优先分给目标
PRIO_GATE = 90.0
# 重识别的防误切: ①切换冷却(避免连续误切, 实测 3 帧内切两次直接把轨迹切飞);
# ②挑战者必须"方向连贯"(框抖动/合并造成的假运动方向乱, 真目标运动方向连贯)。
REID_COOLDOWN_SEC = 0.35
# 冷却期内仍允许「明显更优」的候选立即接管(实测 26% 的失败帧是被冷却硬挡住的)
REID_URGENT_MARGIN = 60.0
# 候选挑选准则: "disp"=取离散度最大; "near"=在确有运动的候选里取离锚点最近。
# 实测假运动轨迹(框抖动/合并)的离散度可能高于真目标, 故 near 更稳。
REID_PICK = "near"
# 在 near 准则下, 允许"在锚点附近且在运动"的候选直接接管(不再要求离散度高于当前目标)。
# 实测**有害**: 会引起大量误切, 留出集 95.82% -> 79.31%。故默认关闭。
REID_NEAR_SWITCH = False
REID_NEAR_FRAC = 0.5       # 候选距锚点 < cand_radius 的此比例 才算"在附近"
# 框面积稳定性作为独立的身份线索: 正确轨迹的框始终是单个图形(面积变异系数 ~0.05),
# 被邻坑合并出来的框面积会跳变(~0.09)。实测 75% 的失败帧里正确轨迹的面积更稳定,
# 但折算进候选打分后只带来 +0.02pp(留出集 95.82% -> 95.84%), 保留即可。
REID_CV_WEIGHT = 2.0
# 航向一致性门控实测无益(关闭时留出集 95.54% > 开启 95.27%), 默认关闭; 逻辑保留备查。
REID_MIN_HEADING = 0.0


@dataclass
class Track:
    id: int
    kf: Kalman2D                 # 状态在残差坐标 [rx, ry, rvx, rvy]
    last: tuple[float, float] = (0.0, 0.0)       # 残差坐标
    predict_pos: tuple[float, float] = (0.0, 0.0)  # 残差坐标
    box: tuple[int, int, int, int] = (0, 0, 0, 0)  # 屏幕坐标(供绘制)
    age: int = 0
    miss: int = 0
    hit_streak: int = 0
    is_target: bool = False
    white: float = 0.0
    conf: float = 0.0
    max_jump: float = 1e9        # 允许的最大单步跳变(px); 仅目标轨迹启用
    hist: deque = field(default_factory=lambda: deque(maxlen=70))  # (t, rx, ry) 残差位置
    # (t, sx, sy) 屏幕观测位置: 供「候选区域锚点」使用(残差坐标会随背景漂移, 不能直接当锚点)
    screen_hist: deque = field(default_factory=lambda: deque(maxlen=40))
    areas: deque = field(default_factory=lambda: deque(maxlen=15))  # 干净框面积样本
    last_obs: tuple[float, float] | None = None   # 最后一次观测到的残差位置(coast 约束锚点)

    @property
    def vel(self) -> tuple[float, float]:
        return self.kf.vel

    @property
    def pos(self) -> tuple[float, float]:
        return self.kf.pos


class MultiTargetTracker:
    """全目标追踪器 + 状态机(残差坐标)。"""

    def __init__(self, process_noise: float = 80.0, use_phase_corr: bool = False):
        self.process_noise = float(process_noise)
        self.use_phase_corr = bool(use_phase_corr)
        self.bg = RigidBackground()
        self.state = IDLE
        self.tracks: list[Track] = []
        self.target_id: int | None = None
        self._next_id = 0
        self._lock_hits = 0
        self._lost_frames = 0
        self.fps = 30.0
        self.dt = 1.0 / 30.0
        self.frame_w = 1
        self.frame_h = 1
        self.lo_x = MARGIN
        self.hi_x = 0
        self.lo_y = MARGIN
        self.hi_y = 0
        self.switch_count = 0
        self._last_target = None
        self._prev_gray = None
        self._now = 0.0
        self._last_reid_t = -1e9
        self.cand_radius = 1e9      # 目标单步跳变上限(图形最长内径), 锁定后确定

    # ------------------------------------------------------------- reset
    def reset(self, fps: float = 30.0, frame_w: int = 1, frame_h: int = 1) -> None:
        self.bg.reset()
        self._prev_gray = None
        self.state = IDLE
        self.tracks = []
        self.target_id = None
        self._next_id = 0
        self._lock_hits = 0
        self._lost_frames = 0
        self.fps = float(fps)
        self.dt = 1.0 / self.fps if self.fps > 0 else 1.0 / 30.0
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.hi_x = max(self.lo_x, frame_w - MARGIN)
        self.hi_y = max(self.lo_y, frame_h - MARGIN)
        self.switch_count = 0
        self._last_target = None
        self.cand_radius = 1e9

    # ------------------------------------------------------------- 主入口
    def update(self, detections: list[dict], t: float, frame=None) -> dict:
        """detections: [{"cx","cy","box","white","conf"}], cx/cy 为屏幕坐标。

        frame 可选: 传入 BGR 帧时用相位相关测背景刚体平移(更准); 不传则回退到
        中位数速度估计。
        """
        if self.state == IDLE:
            self.state = LOCKING
        self._now = t

        # 0) 更新背景: 默认用中位数速度(稳定); 相位相关可选(实测对运动目标/大块白模不稳)
        if frame is not None and self.use_phase_corr:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._prev_gray is not None:
                dx, dy = phase_shift(self._prev_gray, gray)
                self.bg.update_shift((dx, dy), self.dt)
            self._prev_gray = gray

        # 0.5) 把检测框中心转到残差坐标(背景平移移除)
        rdet = []
        for d in detections:
            rx, ry = self.bg.to_residual(d["cx"], d["cy"])
            rdet.append({"cx": rx, "cy": ry, "box": d["box"],
                         "white": d.get("white", 0.0), "conf": d.get("conf", 0.0)})

        # 1) 所有轨迹先预测(残差空间)
        for tr in self.tracks:
            px, py = tr.kf.predict()
            # coast 期物理约束: 目标跑不出「最后观测位置 + 最长内径」, 超了就夹回来并阻尼速度,
            # 避免预测甩飞后把匹配门控关死、真目标永远配不上。
            if tr.is_target and tr.miss > 0 and tr.last_obs is not None:
                lx, ly = tr.last_obs
                dd = math.hypot(px - lx, py - ly)
                if dd > self.cand_radius:
                    s = self.cand_radius / max(1e-6, dd)
                    px = lx + (px - lx) * s
                    py = ly + (py - ly) * s
                    tr.kf.x[0], tr.kf.x[1] = px, py
                    tr.kf.x[2] *= COAST_VEL_DAMP
                    tr.kf.x[3] *= COAST_VEL_DAMP
            tr.predict_pos = (px, py)
            self._reflect(tr)

        # 1.5) 淡出期身份锚: 白度仍明显高于干扰的检测就是真目标(起跑瞬间桥接)
        anchor_det = None
        tt = self._target_track()
        if tt is not None:
            best_j = None
            for j, d in enumerate(rdet):
                if d["white"] >= WHITE_ANCHOR and (best_j is None
                        or d["white"] > rdet[best_j]["white"]):
                    best_j = j
            if best_j is not None:
                # 自校准领先判据: 最白的必须明显领先第二名, 否则不采信(防误锚干扰坑)
                second = 0.0
                for j, d in enumerate(rdet):
                    if j != best_j and d["white"] > second:
                        second = d["white"]
                if rdet[best_j]["white"] < WHITE_ANCHOR_DOM * max(1.0, second):
                    best_j = None
            if best_j is not None:
                d = rdet[best_j]
                tt.kf.update(d["cx"], d["cy"])
                tt.last = (tt.kf.x[0], tt.kf.x[1])
                tt.predict_pos = (tt.kf.x[0], tt.kf.x[1])
                tt.box = tuple(d["box"])
                tt.white = d["white"]
                tt.conf = d["conf"]
                tt.miss = 0
                tt.age += 1
                tt.hit_streak += 1
                tt.hist.append((t, d["cx"], d["cy"]))
                tt.last_obs = (d["cx"], d["cy"])
                tsx, tsy = self.bg.to_screen(d["cx"], d["cy"])
                tt.screen_hist.append((t, tsx, tsy))
                anchor_det = best_j

        # 2) 目标优先匹配: 先把离目标预测最近(且在门控内)的检测框分给目标。
        # 否则目标折返时, 其它轨迹的预测可能恰好更近, 匈牙利会把目标的检测框判给别人,
        # 目标随即进入 coast 并按旧方向外推, 几帧后甩过匹配门控 -> 永久丢失(实测单条丢 115 帧)。
        prio_det = None
        if anchor_det is None:
            tr_t = self._target_track()
            if tr_t is not None:
                px, py = tr_t.predict_pos
                best_j, best_d = None, 1e18
                for j, d in enumerate(rdet):
                    dd = math.hypot(d["cx"] - px, d["cy"] - py)
                    if dd > min(PRIO_GATE, tr_t.max_jump):
                        continue
                    if dd < best_d:
                        best_d, best_j = dd, j
                if best_j is not None:
                    self._observe(tr_t, rdet[best_j], t)
                    prio_det = best_j

        # 3) 全局匹配(残差空间; 已被锚/优先匹配占用的轨迹与检测不再参与)
        skip_tracks = set()
        if anchor_det is not None:
            skip_tracks.add(self.target_id)
        if prio_det is not None:
            skip_tracks.add(self.target_id)
        used_dets = {j for j in (anchor_det, prio_det) if j is not None}
        match_tracks = [tr for tr in self.tracks if tr.id not in skip_tracks]
        match_dets = [d for j, d in enumerate(rdet) if j not in used_dets]
        det_orig = [j for j in range(len(rdet)) if j not in used_dets]
        pairs, _mt, _md = match(match_tracks, match_dets, self.dt)
        track_index = {id(tr): i for i, tr in enumerate(self.tracks)}
        pairs_abs = []
        matched_tracks_abs = set()
        matched_dets_abs = set()
        for ti, dj, c in pairs:
            tr = match_tracks[ti]
            ai = track_index[id(tr)]
            pairs_abs.append((ai, det_orig[dj], c))
            matched_tracks_abs.add(ai)
            matched_dets_abs.add(det_orig[dj])
        # 锚/优先匹配占用的轨迹视为已观测
        for tr in self.tracks:
            if tr.id in skip_tracks:
                matched_tracks_abs.add(track_index[id(tr)])
        for j in used_dets:
            matched_dets_abs.add(j)

        # 4) 更新匹配到的轨迹(残差坐标)
        for ai, dj, _cost in pairs_abs:
            tr = self.tracks[ai]
            d = rdet[dj]
            bx1, by1, bx2, by2 = d["box"]
            area = float(max(1.0, (bx2 - bx1) * (by2 - by1)))
            # 合并框/被裁框判断(只对目标): 面积明显偏离自身典型值 -> 不采信框心
            suspect = False
            if MERGE_DEBIAS and tr.is_target and len(tr.areas) >= MERGE_MIN_SAMPLES:
                med = float(np.median(tr.areas))
                ratio = area / max(1.0, med)
                suspect = (ratio > MERGE_AREA_RATIO) or (ratio < 1.0 / MERGE_AREA_RATIO)
            if suspect:
                # 合并/被裁框: 只把位置按 MERGE_TRUST 比例往框心拉, 保留速度自适应能力
                px, py = tr.predict_pos
                tx = px + MERGE_TRUST * (d["cx"] - px)
                ty = py + MERGE_TRUST * (d["cy"] - py)
                tr.kf.update(tx, ty)
                tr.last = (tr.kf.x[0], tr.kf.x[1])
                tr.predict_pos = (tr.kf.x[0], tr.kf.x[1])
                tr.box = tuple(d["box"])
                tr.white = d["white"]
                tr.conf = d["conf"]
                tr.miss = 0
                tr.age += 1
                tr.hit_streak += 1
                tr.hist.append((t, tx, ty))
                ssx, ssy = self.bg.to_screen(tx, ty)
                tr.screen_hist.append((t, ssx, ssy))
                continue
            tr.kf.update(d["cx"], d["cy"])
            tr.last = (tr.kf.x[0], tr.kf.x[1])
            tr.predict_pos = (tr.kf.x[0], tr.kf.x[1])
            tr.box = tuple(d["box"])
            tr.white = d["white"]
            tr.conf = d["conf"]
            tr.miss = 0
            tr.age += 1
            tr.hit_streak += 1
            tr.hist.append((t, d["cx"], d["cy"]))
            tr.last_obs = (d["cx"], d["cy"])
            ssx, ssy = self.bg.to_screen(d["cx"], d["cy"])
            tr.screen_hist.append((t, ssx, ssy))
            tr.areas.append(area)

        # 4) 未匹配的轨迹 -> miss 累计
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_tracks_abs and not (tr.is_target and anchor_det is not None):
                tr.miss += 1
                tr.hit_streak = 0
                tr.last = tr.predict_pos

        # 5) 未匹配的检测 -> 新轨迹
        for dj, d in enumerate(rdet):
            if dj in matched_dets_abs:
                continue
            if len(self.tracks) >= MAX_TRACKS:
                break
            self.tracks.append(self._new_track(d))

        # 6) 删除久未匹配的普通轨迹
        self.tracks = [tr for tr in self.tracks if tr.is_target or tr.miss <= MAX_MISS]

        # 7) 估计背景速度(中位数, 干扰坑主导)并累计背景位移
        if not self.use_phase_corr:
            self._estimate_background()

        # 8) 状态机推进
        self._step_state(t)

        return self._result()

    # ------------------------------------------------------------- 建轨
    def _observe(self, tr: Track, d: dict, t: float) -> None:
        """用一帧检测更新轨迹(含合并框阻尼去偏与历史记录), 供锚/优先/全局匹配共用。"""
        # 运动能量 EMA: 作为与"位置/运动离散度"完全独立的身份信号
        bx1, by1, bx2, by2 = d["box"]
        area = float(max(1.0, (bx2 - bx1) * (by2 - by1)))
        suspect = False
        if MERGE_DEBIAS and tr.is_target and len(tr.areas) >= MERGE_MIN_SAMPLES:
            med = float(np.median(tr.areas))
            ratio = area / max(1.0, med)
            suspect = (ratio > MERGE_AREA_RATIO) or (ratio < 1.0 / MERGE_AREA_RATIO)
        if suspect:
            px, py = tr.predict_pos
            tx = px + MERGE_TRUST * (d["cx"] - px)
            ty = py + MERGE_TRUST * (d["cy"] - py)
            tr.kf.update(tx, ty)
            tr.last = (tr.kf.x[0], tr.kf.x[1])
            tr.predict_pos = tr.last
            tr.box = tuple(d["box"])
            tr.white = d["white"]
            tr.conf = d["conf"]
            tr.miss = 0
            tr.age += 1
            tr.hit_streak += 1
            tr.hist.append((t, tx, ty))
            tr.last_obs = (tx, ty)
            ssx, ssy = self.bg.to_screen(tx, ty)
            tr.screen_hist.append((t, ssx, ssy))
            return
        tr.kf.update(d["cx"], d["cy"])
        tr.last = (tr.kf.x[0], tr.kf.x[1])
        tr.predict_pos = tr.last
        tr.box = tuple(d["box"])
        tr.white = d["white"]
        tr.conf = d["conf"]
        tr.miss = 0
        tr.age += 1
        tr.hit_streak += 1
        tr.hist.append((t, d["cx"], d["cy"]))
        tr.last_obs = (d["cx"], d["cy"])
        ssx, ssy = self.bg.to_screen(d["cx"], d["cy"])
        tr.screen_hist.append((t, ssx, ssy))
        tr.areas.append(area)

    def _new_track(self, d: dict) -> Track:
        kf = Kalman2D(self.dt, process_noise=self.process_noise)
        kf.init(d["cx"], d["cy"])
        tr = Track(id=self._next_id, kf=kf)
        self._next_id += 1
        tr.last = (d["cx"], d["cy"])
        tr.predict_pos = (d["cx"], d["cy"])
        tr.box = tuple(d["box"])
        tr.white = d.get("white", 0.0)
        tr.conf = d.get("conf", 0.0)
        tr.age = 1
        tr.miss = 0
        return tr

    # ------------------------------------------------------------- 背景估计
        screen_vels = []
        for tr in self.tracks:
            if tr.is_target or tr.age < 2:
                continue
            screen_vels.append((tr.kf.vel[0] + vx, tr.kf.vel[1] + vy))
        if not screen_vels:
            return
        sx = [s[0] for s in screen_vels]
        sy = [s[1] for s in screen_vels]
        self.bg.update((float(np.median(sx)), float(np.median(sy))), self.dt)

    # ------------------------------------------------------------- 边界反弹
    def _reflect(self, tr: Track) -> None:
        px, py = tr.predict_pos                     # 残差
        sx, sy = self.bg.to_screen(px, py)
        vx, vy = tr.kf.vel                          # 残差速度
        reflected = False
        if sx < self.lo_x or sx > self.hi_x:
            vx = -vx
            sx = min(max(sx, self.lo_x), self.hi_x)
            reflected = True
        if sy < self.lo_y or sy > self.hi_y:
            vy = -vy
            sy = min(max(sy, self.lo_y), self.hi_y)
            reflected = True
        if reflected:
            tr.kf.x[2], tr.kf.x[3] = vx, vy
            tr.predict_pos = self.bg.to_residual(sx, sy)

    # ------------------------------------------------------------- 状态机
    def _step_state(self, t: float) -> None:
        if self.state == LOCKING:
            self._do_locking(t)
        elif self.state == TRACKING:
            self._do_tracking()
        elif self.state == LOST:
            self._do_lost()

    def _do_locking(self, t: float) -> None:
        cand = None
        for tr in self.tracks:
            if tr.white >= WHITE_MIN and (cand is None or tr.white > cand.white):
                cand = tr
        if cand is not None:
            if self.target_id == cand.id:
                self._lock_hits += 1
            else:
                self.target_id = cand.id
                self._lock_hits = 1
            cand.is_target = True
            # 用锁定时刻目标框的长边估计「图形最长内径」, 作为目标单步跳变的物理上限:
            # 目标不会在短时间内跳出自己的最大内径之外。
            x1, y1, x2, y2 = cand.box
            side = float(max(x2 - x1, y2 - y1)) * CAND_RADIUS_SCALE
            if side > 10.0:
                self.cand_radius = side
                cand.max_jump = side
            if self._lock_hits >= LOCK_HITS:
                self.state = TRACKING
                self._lost_frames = 0
                # 锁定期目标是白色大块, 面积样本不可用; 进入跟踪后重新累积
                cand.areas.clear()
        else:
            self._lock_hits = max(0, self._lock_hits - 1)
            if t >= LOCK_MAX_SEC and self.target_id is None and self.tracks:
                cx0, cy0 = self.frame_w / 2.0, self.frame_h / 2.0
                sx0, sy0 = self.bg.to_residual(cx0, cy0)
                self.target_id = min(self.tracks,
                                     key=lambda tr: (tr.kf.x[0] - sx0) ** 2
                                     + (tr.kf.x[1] - sy0) ** 2).id
                self._mark_target(self.target_id)
                self.state = TRACKING

    def _do_tracking(self) -> None:
        tt = self._target_track()
        if tt is None:
            self.state = LOCKING
            self.target_id = None
            return
        if tt.miss == 0:
            self._lost_frames = 0
        # 运动身份重识别: 若当前目标轨迹的残差离散度塌了(说明它被抓到静止干扰坑上),
        # 而另一条轨迹明显在独立运动, 就把 target_id 纠正过去。
        self._reidentify()
        if tt.miss > COAST_MAX:
            self.state = LOST
            self._lost_frames = tt.miss

    def _do_lost(self) -> None:
        tt = self._target_track()
        if tt is None:
            self.state = LOCKING
            self.target_id = None
            return
        if tt.miss == 0:
            self.state = TRACKING
            self._lost_frames = 0
            return
        self._lost_frames = tt.miss
        if tt.miss > LOST_MAX:
            self.state = LOCKING
            self.target_id = None
            tt.is_target = False

    # ------------------------------------------------------------- 运动身份重识别
    # ------------------------------------------------------------- 背景估计
    def _estimate_background(self) -> None:
        """用所有非目标轨迹的屏幕速度中位数估计背景速度(干扰坑主导)。"""
        vx, vy = self.bg.velocity()
        vals = []
        for tr in self.tracks:
            if tr.is_target or tr.age < 2:
                continue
            vals.append((tr.kf.vel[0] + vx, tr.kf.vel[1] + vy))
        if len(vals) < 3:
            return
        sx = float(np.median([v[0] for v in vals]))
        sy = float(np.median([v[1] for v in vals]))
        self.bg.update((sx, sy), self.dt)

    def _area_cv(self, tr: Track) -> float:
        """框面积的变异系数(std/mean): 单图形≈0.05, 被邻坑合并的框≈0.09。样本不足返回大值。"""
        if len(tr.areas) < 6:
            return 1.0
        a = np.asarray(tr.areas, dtype=np.float64)
        return float(a.std() / max(1.0, float(a.mean())))

    def _residual_dispersion(self, tr: Track, t: float) -> float:
        """轨迹在残差坐标下的离散度(0.8s 窗内位置离质心的平均距离)。

        干扰坑随背景静止 -> 离散度仅几 px; 目标独立运动 -> 数十 px。
        """
        pts = [(rx, ry) for (tt, rx, ry) in tr.hist if t - tt <= DISP_WINDOW]
        if len(pts) < 5:
            return 0.0
        arr = np.asarray(pts, dtype=np.float64)
        cx, cy = arr.mean(axis=0)
        return float(np.hypot(arr[:, 0] - cx, arr[:, 1] - cy).mean())

    def _residual_heading_cos(self, tr: Track, t: float) -> float:
        """残差轨迹的航向一致性(相邻位移方向的平均余弦)。真运动≈1, 抖动≈0, 乱跳<0。"""
        pts = [(rx, ry) for (t0, rx, ry) in tr.hist if t - t0 <= DISP_WINDOW]
        if len(pts) < 6:
            return 0.0
        dirs = []
        for k in range(1, len(pts)):
            dx = pts[k][0] - pts[k - 1][0]
            dy = pts[k][1] - pts[k - 1][1]
            n = math.hypot(dx, dy)
            if n > 1e-6:
                dirs.append((dx / n, dy / n))
        if len(dirs) < 3:
            return 0.0
        return sum(dirs[k][0] * dirs[k - 1][0] + dirs[k][1] * dirs[k - 1][1]
                   for k in range(1, len(dirs))) / (len(dirs) - 1)

    def _reidentify(self) -> None:
        """目标身份纠正: 在「目标候选区域」内找残差离散度最高的轨迹当作目标。

        候选区域以目标**最近若干观测位置的并集**为锚点(而不是当前这个可能已被带偏的
        位置) —— 否则一旦目标轨迹被邻坑拖走, 圆会跟着错误轨迹一起漂移, 把真目标永久锁在
        圆外。若圆内找不到候选, 半径逐级放大(REID_EXPAND)做兜底。
        """
        tt = self._target_track()
        if tt is None:
            return
        # 切换冷却: 刚切过就不再切, 避免连续误切把轨迹带飞。
        # 但若候选「明显更优」(差值 > REID_URGENT_MARGIN)则允许立即接管 —— 否则可能错过
        # 唯一的纠正窗口(实测 26% 的失败帧正卡在这里)。
        cooling = (self._now - self._last_reid_t) < REID_COOLDOWN_SEC
        cur_disp = self._residual_dispersion(tt, self._now)

        # 区域锚点: 目标最近 REID_ANCHOR_WINDOW 秒的屏幕观测位置
        anchors = [(sx, sy) for (t0, sx, sy) in tt.screen_hist
                   if self._now - t0 <= REID_ANCHOR_WINDOW]
        if not anchors:
            ax, ay = self.bg.to_screen(tt.predict_pos[0], tt.predict_pos[1])
            anchors = [(ax, ay)]

        best_tr, best_disp, best_key = None, -1.0, None
        best_near = 1e18
        for expand in REID_EXPAND:
            radius = self.cand_radius * expand
            best_tr, best_disp, best_key = None, -1.0, None
            for tr in self.tracks:
                if tr.id == self.target_id or tr.age < REID_AGE_MIN:
                    continue
                # 候选必须是近期真的被观测到的轨迹(不能拿外推值当候选)
                if tr.miss > 3:
                    continue
                sx, sy = self.bg.to_screen(tr.predict_pos[0], tr.predict_pos[1])
                dmin = min(math.hypot(sx - a[0], sy - a[1]) for a in anchors)
                if dmin > radius:
                    continue
                d = self._residual_dispersion(tr, self._now)
                if d < DISP_MIN:
                    continue          # 必须在独立运动, 静止干扰坑直接排除
                if REID_MIN_HEADING > 0.0 and \
                        self._residual_heading_cos(tr, self._now) < REID_MIN_HEADING:
                    continue
                key = (-dmin) if REID_PICK == "near" else d
                if REID_CV_WEIGHT > 0.0:
                    key -= REID_CV_WEIGHT * self._area_cv(tr) * self.cand_radius
                if best_key is None or key > best_key:
                    best_tr, best_disp, best_key = tr, d, key
                    best_near = dmin
            if best_tr is not None:
                break
        if best_tr is None or best_disp < DISP_MIN:
            return
        if best_disp <= cur_disp + SWITCH_MARGIN:
            return
        if cooling and best_disp <= cur_disp + REID_URGENT_MARGIN:
            return
        # 切换到同一候选区域内、明显在独立运动的轨迹
        tt.is_target = False
        tt.max_jump = 1e9
        self.target_id = best_tr.id
        best_tr.is_target = True
        best_tr.max_jump = self.cand_radius
        self._lost_frames = 0
        self._last_reid_t = self._now

    def _mark_target(self, tid: int) -> None:
        for tr in self.tracks:
            if tr.id == tid:
                tr.is_target = True
                x1, y1, x2, y2 = tr.box
                side = float(max(x2 - x1, y2 - y1)) * CAND_RADIUS_SCALE
                if side > 10.0:
                    self.cand_radius = side
                    tr.max_jump = side
                return

    def _target_track(self) -> Track | None:
        if self.target_id is None:
            return None
        for tr in self.tracks:
            if tr.id == self.target_id:
                return tr
        return None

    def _result(self) -> dict:
        tt = self._target_track()
        cur = self.target_id
        if cur != self._last_target:
            if self._last_target is not None:
                self.switch_count += 1
            self._last_target = cur
        if tt is None:
            return {"state": self.state, "target_id": None, "target_pos": None,
                    "target_box": None, "target_vel": (0.0, 0.0), "is_coast": False}
        # 目标位置/速度转回屏幕坐标(供标注与评估)
        sx, sy = self.bg.to_screen(tt.predict_pos[0], tt.predict_pos[1])
        bvx, bvy = self.bg.velocity()
        return {
            "state": self.state,
            "target_id": tt.id,
            "target_pos": (sx, sy),
            "target_box": tt.box,
            "target_vel": (tt.kf.vel[0] + bvx, tt.kf.vel[1] + bvy),
            "is_coast": tt.miss > 0,
        }
