# -*- coding: utf-8 -*-
"""tracker_v2 —— 按「状态机 + 全目标同步追踪(卡尔曼+全局匹配) + 交叉桥接 + 平滑控鼠」架构
实现的目标追踪器。依赖纯 numpy(无 scipy), 模型复用 runs/single_v2/weights/best.pt。

模块:
  kalman    2D 常速度卡尔曼滤波
  hungarian 纯 numpy 匈牙利算法(最小代价二分图匹配)
  matcher   匹配代价(位置距离+速度方向一致性+门控)与全局分配
  tracker   状态机(IDLE/LOCKING/TRACKING/LOST) + 多目标追踪 + coast + 边界反弹
  oneeuro   一欧元滤波(高频平滑)
  aimer     前瞻补偿 + 独立 60Hz 控鼠线程
  vision    YOLO 推理(ROI 裁剪 / conf / NMS IoU)
  app       tkinter 视频播放器(真目标红框, 干扰绿框, 速度箭头)
  evaluate  基于 GT 的准确率评估
"""
__version__ = "2.0.0"
