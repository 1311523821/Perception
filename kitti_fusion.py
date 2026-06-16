#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
Camera-LiDAR 后融合（Late Fusion）测距系统
==============================================================================
基于 KITTI 数据集的激光雷达与单目相机后融合感知管线。

数据流：
  图像(.png)  ──→  YOLOv8  ──→  2D Bounding Boxes
                                        │
  LiDAR(.bin) ──→ ×外参(Tr_velo_to_cam) ──→ ×内参(P2) ──→ 投影到2D像素
                                        │
                                        └──→  ROI 空间匹配 ──→ 中位数测距 ──→ 可视化

用法:
  # 单帧模式（调试用）
  python kitti_fusion.py --mode single --image_id 000000

  # 批量模式（生成连续帧视频）
  python kitti_fusion.py --mode batch --output output.mp4

作者: AI Perception Demo
日期: 2025-06-16
==============================================================================
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# ==============================================================================
# 第零部分：配置管理
# ==============================================================================

class Config:
    """全局配置——集中管理所有路径、阈值和超参数"""

    # ---- 数据路径 ----
    DATA_ROOT: str = "data/kitti"  # KITTI 数据集根目录
    IMAGE_DIR: str = "image_2"     # 左相机图像子目录
    LIDAR_DIR: str = "velodyne"    # 激光雷达点云子目录
    CALIB_DIR: str = "calib"       # 标定文件子目录

    # ---- 模型 ----
    YOLO_MODEL: str = "yolov8n.pt"        # YOLOv8 nano（速度最快，适合 Demo）
    DETECTION_CONF: float = 0.35           # 检测置信度阈值
    TARGET_CLASSES: List[int] = [2]        # COCO: 2=car, 还可以加 5=bus, 7=truck

    # ---- 点云过滤 ----
    MIN_DEPTH: float = 0.5    # 最小深度（米），剔除太近的噪声点
    MAX_DEPTH: float = 80.0   # 最大深度（米），超过此距离的 LiDAR 点不可靠

    # ---- 可视化 ----
    FONT_SCALE: float = 0.7
    FONT_THICKNESS: int = 2
    BOX_THICKNESS: int = 2
    BOX_COLOR: Tuple[int, int, int] = (0, 255, 0)       # 绿色框
    TEXT_COLOR: Tuple[int, int, int] = (0, 255, 255)     # 黄色文字
    TEXT_BG_COLOR: Tuple[int, int, int] = (0, 0, 0)      # 黑色背景

    # ---- 输出 ----
    OUTPUT_DIR: str = "output"
    VIDEO_FPS: int = 1


# ==============================================================================
# 第一部分：标定数据解析
# ==============================================================================

class Calibration:
    """
    KITTI 标定数据容器。

    存储并解析相机内参矩阵 P2（3×4 投影矩阵）和
    激光雷达到相机的外参矩阵 Tr_velo_to_cam（3×4 刚体变换）。

    KITTI 标定文件格式示例:
        P0: 7.215377e+02 0.0 6.095593e+02 0.0 0.0 7.215377e+02 1.728540e+02 0.0 0.0 0.0 1.0 0.0
        P1: ...
        P2: 7.215377e+02 0.0 6.095593e+02 4.485728e+01 ...  ← 左彩色相机（我们用这个）
        P3: ...
        R0_rect: 9.999239e-01 9.837760e-03 -7.445048e-03 ...
        Tr_velo_to_cam: 7.533745e-03 -9.999714e-01 -6.166020e-04 ...
        Tr_imu_to_velo: ...
    """

    def __init__(self, calib_file_path: str):
        """
        解析 KITTI 标定文件。

        Args:
            calib_file_path: 标定 .txt 文件路径
        """
        self.P2: Optional[np.ndarray] = None             # 3×4 内参投影矩阵
        self.R0_rect: Optional[np.ndarray] = None        # 3×3 整流旋转矩阵
        self.Tr_velo_to_cam: Optional[np.ndarray] = None # 3×4 雷达到相机外参

        self._parse(calib_file_path)
        self._validate()

    def _parse(self, filepath: str) -> None:
        """逐行解析标定文件，提取矩阵"""
        data: Dict[str, np.ndarray] = {}

        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # 每行格式: "矩阵名: v1 v2 v3 ... v12"
                parts = line.split(":")
                if len(parts) != 2:
                    continue

                name = parts[0].strip()
                values = np.array([float(x) for x in parts[1].strip().split()])

                # P0~P3: 3×4 投影矩阵
                if name.startswith("P"):
                    data[name] = values.reshape(3, 4)
                # R0_rect: 3×3 整流旋转矩阵 -> 扩展为 4×4 齐次形式
                elif name == "R0_rect":
                    rmat = values.reshape(3, 3)
                    # 扩展为 4×4，方便与 Tr_velo_to_cam 做矩阵乘法
                    rmat_ext = np.eye(4, dtype=np.float32)
                    rmat_ext[:3, :3] = rmat
                    data[name] = rmat_ext
                # Tr_velo_to_cam: 3×4 → 扩展为 4×4
                elif name == "Tr_velo_to_cam":
                    tmat = values.reshape(3, 4)
                    tmat_ext = np.eye(4, dtype=np.float32)
                    tmat_ext[:3, :4] = tmat
                    data[name] = tmat_ext

        self.P2 = data.get("P2")
        self.R0_rect = data.get("R0_rect", np.eye(4, dtype=np.float32))
        self.Tr_velo_to_cam = data.get("Tr_velo_to_cam")

    def _validate(self) -> None:
        """确保关键标定数据齐全"""
        if self.P2 is None:
            raise ValueError("标定文件中未找到 P2 矩阵！请确认 calib 文件格式正确。")
        if self.Tr_velo_to_cam is None:
            raise ValueError("标定文件中未找到 Tr_velo_to_cam 矩阵！")

    @property
    def velo_to_cam_transform(self) -> np.ndarray:
        """
        获取完整的 LiDAR → 相机坐标系变换矩阵（4×4）。

        变换链: LiDAR → (Tr_velo_to_cam) → (R0_rect) → 相机坐标系

        Returns:
            4×4 齐次变换矩阵
        """
        return self.R0_rect @ self.Tr_velo_to_cam

    def __repr__(self) -> str:
        return (
            f"Calibration(\n"
            f"  P2 shape={self.P2.shape},\n"
            f"  R0_rect applied={not np.allclose(self.R0_rect, np.eye(4))},\n"
            f"  Tr_velo_to_cam shape={self.Tr_velo_to_cam.shape}\n"
            f")"
        )


# ==============================================================================
# 第二部分：数据读取
# ==============================================================================

def load_image(image_path: str) -> np.ndarray:
    """
    读取 KITTI 图像。

    Args:
        image_path: 图像文件路径 (.png)

    Returns:
        RGB 格式的 numpy 数组 (H, W, 3)
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_lidar_points(lidar_path: str) -> np.ndarray:
    """
    读取 KITTI .bin 格式的 LiDAR 点云。

    KITTI bin 格式: 每 4 个 float32 为一组 (x, y, z, reflectance)
    共 N 个点，文件大小 = N × 4 × 4 字节。

    Args:
        lidar_path: 点云文件路径 (.bin)

    Returns:
        NumPy 数组，shape (N, 4)，列为 [x, y, z, reflectance]
    """
    points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
    return points


# ==============================================================================
# 第三部分：YOLOv8 视觉检测
# ==============================================================================

class ObjectDetector:
    """
    基于 YOLOv8 的 2D 目标检测器。

    封装模型加载、推理、以及按类别过滤的逻辑。
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        """
        Args:
            model_path: YOLO 模型路径（自动下载）
            conf_threshold: 置信度阈值
        """
        print(f"[检测器] 加载 YOLO 模型: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect_cars(
        self, image: np.ndarray, target_classes: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        检测图像中的车辆并返回 2D Bounding Box。

        Args:
            image: RGB 图像 (H, W, 3)
            target_classes: 目标类别 ID 列表，默认 [2]=car

        Returns:
            检测结果列表，每个元素:
                {
                    "bbox": [x1, y1, x2, y2],  # int, 像素坐标
                    "confidence": float,         # 置信度
                    "class_id": int,             # COCO 类别 ID
                    "class_name": str,           # 类别名
                }
        """
        if target_classes is None:
            target_classes = [2]  # COCO class 2 = car

        results = self.model(image, conf=self.conf_threshold, verbose=False)

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()    # [N, 4] 左上+右下
            confs = result.boxes.conf.cpu().numpy()     # [N]
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)  # [N]

            for box, conf, cls_id in zip(boxes, confs, cls_ids):
                if cls_id not in target_classes:
                    continue

                detections.append({
                    "bbox": [int(b) for b in box],
                    "confidence": float(conf),
                    "class_id": cls_id,
                    "class_name": self.model.names.get(cls_id, str(cls_id)),
                })

        return detections


# ==============================================================================
# 第四部分：点云空间变换与投影 ⭐ 核心算法 ⭐
# ==============================================================================

def project_lidar_to_image(
    lidar_points: np.ndarray,  # (N, 4): x, y, z, reflectance
    calib: Calibration,
    image_width: int,
    image_height: int,
    min_depth: float = 0.5,
    max_depth: float = 80.0,
) -> np.ndarray:
    """
    将 LiDAR 点云投影到 2D 图像平面。

    完整的数学变换链路：

        ┌─────────────┐      ┌──────────────────┐      ┌─────────┐
        │ LiDAR 坐标系  │ ─×── │ Tr_velo_to_cam   │ ─→   │ 相机坐标系│
        │ (x, y, z, 1) │      │ + R0_rect (4×4)  │      │ (X, Y, Z)│
        └─────────────┘      └──────────────────┘      └────┬────┘
                                                            │
                                          ┌─────────────────┘
                                          ▼
                                    ┌─────────┐      ┌──────────────┐
                                    │ × P2    │ ─→   │ (u·Z, v·Z, Z)│
                                    │ (3×4)   │      └──────┬───────┘
                                    └─────────┘             │
                                              ┌─────────────┘
                                              ▼
                                       齐次除法 ÷ Z
                                              │
                                              ▼
                                     ┌─────────────────┐
                                     │ 2D 像素 (u, v)  │
                                     └─────────────────┘

    视场过滤（两次剔除）:
        第一次: Z < min_depth 或 Z > max_depth → 剔除（深度不可靠）
        第二次: u ∉ [0, W) 或 v ∉ [0, H) → 剔除（超出图像边界）

    Args:
        lidar_points: LiDAR 点云 (N, 4)，列 = [x, y, z, reflectance]
        calib: 标定数据对象
        image_width: 图像宽度（像素）
        image_height: 图像高度（像素）
        min_depth: 最小有效深度（米）
        max_depth: 最大有效深度（米）

    Returns:
        投影后的点数组，shape (M, 5)，列为 [u, v, depth, x_lidar, reflectance]
        其中 M ≤ N（被过滤掉部分点）
        如果没有任何有效投影，返回 shape (0, 5) 的空数组
    """
    N = lidar_points.shape[0]
    if N == 0:
        return np.empty((0, 5), dtype=np.float32)

    # ---- Step 1: 齐次坐标扩展 ----
    # LiDAR 点 (N, 4) → 齐次 (N, 4) = [x, y, z, 1]
    ones = np.ones((N, 1), dtype=np.float32)
    lidar_homo = np.hstack([lidar_points[:, :3], ones])  # (N, 4)

    # ---- Step 2: LiDAR → 相机 3D 坐标系 ----
    # 变换矩阵 = R0_rect @ Tr_velo_to_cam (4×4)
    transform = calib.velo_to_cam_transform  # (4, 4)
    cam_points = (transform @ lidar_homo.T).T  # (N, 4) → (4, 4) @ (4, N) → (4, N).T → (N, 4)

    X, Y, Z = cam_points[:, 0], cam_points[:, 1], cam_points[:, 2]

    # ---- 视场过滤 1: 深度方向剔除 ----
    # 相机坐标系 Z 轴朝前，Z < 0 表示点在相机后方，必须剔除
    depth_mask = (Z >= min_depth) & (Z <= max_depth)
    if not np.any(depth_mask):
        return np.empty((0, 5), dtype=np.float32)

    X, Y, Z = X[depth_mask], Y[depth_mask], Z[depth_mask]
    reflectance = lidar_points[depth_mask, 3]
    x_orig = lidar_points[depth_mask, 0]

    M = X.shape[0]  # 过滤后点数

    # ---- Step 3: 相机 3D → 2D 像素平面 ----
    # P2 是 3×4 投影矩阵: [u·Z, v·Z, Z]^T = P2 · [X, Y, Z, 1]^T
    cam_homo = np.vstack([X, Y, Z, np.ones(M, dtype=np.float32)])  # (4, M)
    proj = calib.P2 @ cam_homo  # (3, 4) @ (4, M) = (3, M)

    u = proj[0, :] / proj[2, :]  # u = (u·Z) / Z
    v = proj[1, :] / proj[2, :]  # v = (v·Z) / Z
    depth = proj[2, :]           # 深度 = Z（P2 投影后的 Z 分量）

    # ---- 视场过滤 2: 图像边界剔除 ----
    in_fov = (
        (u >= 0) & (u < image_width) &
        (v >= 0) & (v < image_height)
    )
    if not np.any(in_fov):
        return np.empty((0, 5), dtype=np.float32)

    # ---- Step 4: 组装输出 ----
    projected = np.column_stack([
        u[in_fov],              # 0: u 像素坐标
        v[in_fov],              # 1: v 像素坐标
        depth[in_fov],          # 2: 真实深度 Z（米）
        x_orig[in_fov],         # 3: LiDAR 原始 x 坐标
        reflectance[in_fov],    # 4: 反射率
    ])

    return projected


# ==============================================================================
# 第五部分：ROI 深度匹配（深度融合的核心逻辑）
# ==============================================================================

def _depth_histogram_peak(depths: np.ndarray,
                           bin_width: float = 0.5,
                           peak_radius: float = 2.0) -> Tuple[float, np.ndarray, Dict]:
    """
    深度直方图寻峰 —— 从 2D 框截取的点云中分离目标与背景。

    核心思路：
      2D 框裁剪可能混入背景点（如车后的灌木丛、墙面）。
      对框内点云的深度值做直方图统计，找到最密集的深度区间（峰值），
      仅保留峰值附近的点，滤除远处的背景噪声。

    算法：
      1. 以 bin_width 为步长，构建深度直方图（范围 0.5~80m）
      2. 3-bin 滑动平均平滑直方图，抑制随机波动
      3. 找到点数最多的 bin → 即目标的"主深度层"
      4. 保留峰值 ±peak_radius 范围内的点

    Args:
        depths: 框内点的深度数组 (N,)
        bin_width: 直方图 bin 宽度（米），默认 0.5m
        peak_radius: 峰值保留半径（米），默认 ±2.0m

    Returns:
        (peak_depth, keep_mask, hist_data):
          - peak_depth: 峰值中心深度（米）
          - keep_mask: 布尔数组，True 表示属于主峰的点
          - hist_data: dict，含 bins/raw/smooth/peak_idx/peak_center，供可视化
    """
    d_min, d_max = max(0.5, np.min(depths)), min(80.0, np.max(depths))
    n_bins = max(5, int((d_max - d_min) / bin_width) + 1)
    bins = np.linspace(d_min, d_max, n_bins + 1)

    hist_raw, _ = np.histogram(depths, bins=bins)

    # 3-bin 滑动平均平滑
    if len(hist_raw) >= 3:
        hist_smooth = np.convolve(hist_raw, np.ones(3)/3, mode='same')
    else:
        hist_smooth = hist_raw.astype(np.float64)

    # 找峰值 bin
    peak_idx = int(np.argmax(hist_smooth))
    peak_center = (bins[peak_idx] + bins[peak_idx + 1]) / 2.0

    # 保留峰值附近的点
    keep_mask = np.abs(depths - peak_center) <= peak_radius

    hist_data = {
        "bins": bins,
        "hist_raw": hist_raw,
        "hist_smooth": hist_smooth,
        "peak_idx": peak_idx,
        "peak_center": peak_center,
        "d_min": d_min,
        "d_max": d_max,
    }

    return peak_center, keep_mask, hist_data


def match_points_to_boxes(
    projected_points: np.ndarray,  # (M, 5): [u, v, depth, ...]
    boxes: List[Dict],
    min_points: int = 5,
    use_depth_filter: bool = True,
) -> List[Dict]:
    """
    将投影到 2D 平面的 LiDAR 点与 YOLO 检测框进行空间匹配，
    通过深度直方图寻峰滤除背景点，对保留点做中位数滤波输出物理距离。

    算法流程:
        for each detected box:
            1. 找出落在 2D 框内部的所有投影 LiDAR 点
            2. 深度直方图寻峰 → 分离目标与背景
            3. 仅保留峰值附近的点
            4. 中位数滤波 → 输出距离
            5. 记录过滤前后点数，用于置信度评估

    Args:
        projected_points: 投影后的 LiDAR 点 (M, 5)，列 = [u, v, depth, x, reflectance]
        boxes: YOLO 检测框列表，每个含 "bbox" 键
        min_points: 框内最少点数阈值
        use_depth_filter: 是否启用深度直方图过滤

    Returns:
        带有 "distance_m" 字段的检测框列表。
    """
    for box_info in boxes:
        x1, y1, x2, y2 = box_info["bbox"]

        # ---- 1. 找出落在 2D 框内部的所有投影点 ----
        u = projected_points[:, 0]
        v = projected_points[:, 1]

        in_box_mask = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
        points_in_box = projected_points[in_box_mask]

        n_total = points_in_box.shape[0]
        if n_total < min_points:
            box_info["distance_m"] = None
            box_info["num_lidar_points"] = n_total
            continue

        depths = points_in_box[:, 2]  # 第 2 列是深度

        # ---- 2. 深度直方图寻峰 —— 滤除背景点 ----
        if use_depth_filter and n_total >= 20:
            peak_depth, keep_mask, hist_data = _depth_histogram_peak(depths)
            depths_filtered = depths[keep_mask]
            n_filtered = depths_filtered.shape[0]

            # 如果滤后点数太少，退回使用全部点
            if n_filtered < min_points:
                depths_filtered = depths
                n_filtered = n_total
                box_info["depth_filtered"] = False
            else:
                box_info["depth_filtered"] = True
                box_info["depth_peak_m"] = round(float(peak_depth), 2)
                box_info["depth_histogram"] = hist_data  # 保存直方图数据
        else:
            depths_filtered = depths
            n_filtered = n_total
            box_info["depth_filtered"] = False

        # ---- 3. 中位数滤波 ----
        # 中位数比均值更鲁棒：不受少数离群点影响
        median_depth = float(np.median(depths_filtered))

        box_info["distance_m"] = median_depth
        box_info["num_lidar_points"] = n_filtered
        box_info["num_lidar_points_raw"] = n_total
        box_info["depth_std"] = float(np.std(depths_filtered))

    return boxes


# ==============================================================================
# 第六部分：可视化
# ==============================================================================

def draw_results(
    image: np.ndarray,
    boxes: List[Dict],
    projected_points: Optional[np.ndarray] = None,
    show_lidar_points: bool = True,
) -> np.ndarray:
    """
    在图像上绘制检测框、距离标签和投影点云。

    Args:
        image: RGB 图像 (H, W, 3)
        boxes: 带 distance_m 的检测框列表
        projected_points: 投影后的 LiDAR 点（可选，用于可视化点云分布）
        show_lidar_points: 是否显示投影点

    Returns:
        带标注的 BGR 图像（可直接用 cv2.imwrite 保存）
    """
    # 转换为 BGR 以便 OpenCV 处理
    vis = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # ---- 按深度着色投影点（借鉴 kitti_object_vis 的 HSV 映射） ----
    if show_lidar_points and projected_points is not None and projected_points.shape[0] > 0:
        depth = projected_points[:, 2]

        # HSV 色彩映射: cmap_index = int(640.0 / depth)
        #   depth=5m  → idx=128 (绿色)
        #   depth=10m → idx=64  (青色)
        #   depth=20m → idx=32  (蓝色)
        #   depth=40m → idx=16  (深蓝)
        #   depth=80m → idx=8   (紫色)
        color_idx = np.clip((640.0 / depth).astype(np.int32), 0, 179)

        # 构建 HSV 查找表 (色调 0-179, 饱和度 255, 明度 255)
        hsv_lut = np.zeros((180, 1, 3), dtype=np.uint8)
        hsv_lut[:, 0, 0] = np.arange(180, dtype=np.uint8)  # H
        hsv_lut[:, 0, 1] = 255                               # S
        hsv_lut[:, 0, 2] = 255                               # V
        bgr_lut = cv2.cvtColor(hsv_lut, cv2.COLOR_HSV2BGR)[:, 0, :]

        # 采样以避免绘图过慢（最多画 15000 个点）
        n_pts = projected_points.shape[0]
        if n_pts > 15000:
            sample_idx = np.random.choice(n_pts, 15000, replace=False)
            pts_sample = projected_points[sample_idx]
            color_idx_sample = color_idx[sample_idx]
            depth_sample = depth[sample_idx]
        else:
            pts_sample = projected_points
            color_idx_sample = color_idx
            depth_sample = depth

        # 按深度从远到近排序（近的点最后画，覆盖在上面）
        sort_idx = np.argsort(-depth_sample)
        for i in sort_idx:
            pt = pts_sample[i]
            u, v = int(pt[0]), int(pt[1])
            color = tuple(int(c) for c in bgr_lut[color_idx_sample[i]])
            cv2.circle(vis, (u, v), radius=1, color=color, thickness=-1)

    # ---- 类别颜色映射 ----
    CLASS_COLORS = {
        "Car":        (0, 255, 0),    # 绿色
        "Pedestrian": (255, 255, 0),  # 青色
        "Cyclist":    (255, 0, 255),  # 紫色
        "Truck":      (0, 128, 255),  # 橙色
        "Van":        (255, 128, 0),  # 蓝色
        "Tram":       (128, 128, 0),  # 深青
    }

    # ---- 绘制检测框和距离 ----
    for box_info in boxes:
        x1, y1, x2, y2 = box_info["bbox"]
        dist = box_info.get("distance_m")
        n = box_info.get("num_lidar_points", 0)
        n_raw = box_info.get("num_lidar_points_raw", n)
        cls_name = box_info.get("class_name", "Car")
        filtered = box_info.get("depth_filtered", False)

        # 根据类别选择颜色；深度过滤成功用实色框，否则用虚线感（稍暗）
        if dist is not None:
            color = CLASS_COLORS.get(cls_name, (0, 255, 0))
            if not filtered and n_raw > n:
                # 有背景点被滤除但最终保留点数不足 → 用稍暗色调
                color = tuple(int(c * 0.7) for c in color)
        else:
            color = (0, 140, 255)  # 橙色: 距离不可靠

        # 画框
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness=2)

        # ---- 构造标签 ----
        if dist is not None:
            label = f"{cls_name}: {dist:.1f} m"
            if filtered and n_raw > n + 10:
                label += f" (-{n_raw - n}bg)"  # 标注滤除了多少背景点
        else:
            label = f"{cls_name}: ? m (pts={n})"

        # ---- 绘制带背景的文字 ----
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )

        # 文字背景（避免被图像干扰可读性）
        text_y = max(y1 - 10, th + 5)  # 防止超出图像顶部
        cv2.rectangle(
            vis,
            (x1, text_y - th - 5),
            (x1 + tw + 4, text_y + 3),
            (0, 0, 0),
            thickness=-1,
        )

        # 文字
        cv2.putText(
            vis,
            label,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # draw_results 内部使用 BGR 绘制，返回前转为 RGB（与文档一致）
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def save_depth_histograms(
    boxes: List[Dict],
    save_path: str,
    image_width: int = 800,
    bar_color_bg: Tuple[int, int, int] = (120, 120, 120),
    bar_color_peak: Tuple[int, int, int] = (0, 200, 100),
):
    """
    将当前帧所有目标的深度直方图独立保存为一张汇总图。

    每行一个目标，左列显示目标信息（类别、距离、点数），
    右列显示深度直方图（峰值区域高亮，标注峰值深度）。

    Args:
        boxes: 带 depth_histogram 的检测框列表
        save_path: 输出图片路径
        image_width: 图片宽度
        bar_color_bg: 背景柱颜色（灰色）
        bar_color_peak: 峰值柱颜色（绿色）
    """
    # 筛选有直方图数据的目标
    valid = [b for b in boxes if b.get("depth_histogram") is not None]
    if not valid:
        return

    n = len(valid)
    row_h = 90
    margin = 40
    left_w = 220
    img_h = row_h * n + margin * 2
    img_w = image_width

    img = np.full((img_h, img_w, 3), 30, dtype=np.uint8)

    for i, box_info in enumerate(valid):
        y0 = margin + i * row_h
        hist_data = box_info["depth_histogram"]
        cls_name = box_info.get("class_name", "?")
        dist = box_info.get("distance_m")
        n_pts = box_info.get("num_lidar_points", 0)
        n_raw = box_info.get("num_lidar_points_raw", n_pts)
        peak = box_info.get("depth_peak_m")

        # ---- 左列：目标信息 ----
        cls_label = f"#{i+1}  {cls_name}"
        cv2.putText(img, cls_label, (8, y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

        if dist is not None:
            dist_label = f"dist: {dist:.2f} m  (peak: {peak:.1f} m)" if peak else f"dist: {dist:.2f} m"
        else:
            dist_label = "dist: N/A"
        cv2.putText(img, dist_label, (8, y0 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

        bg_removed = n_raw - n_pts
        pts_label = f"pts: {n_pts}  (-{bg_removed} bg)"
        cv2.putText(img, pts_label, (8, y0 + 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1, cv2.LINE_AA)

        # ---- 右列：直方图 ----
        plot_x = left_w
        plot_y = y0 + 6
        plot_w = img_w - plot_x - 12
        plot_h = row_h - 14

        bins = hist_data["bins"]
        hist = hist_data["hist_raw"]
        peak_idx = hist_data["peak_idx"]

        h_max = np.max(hist)
        if h_max <= 0:
            continue
        hist_norm = hist / h_max * (plot_h - 4)

        n_bins = len(hist)
        bar_w = max(1, plot_w // n_bins)

        for j in range(n_bins):
            bx = plot_x + j * bar_w
            bh = max(1, int(hist_norm[j]))
            by = plot_y + plot_h - bh
            # 峰值 ±4 bins (≈ ±2m) 用高亮色
            if abs(j - peak_idx) <= 4:
                c = bar_color_peak
            else:
                c = bar_color_bg
            cv2.rectangle(img, (bx, by), (bx + bar_w - 1, by + bh), c, -1)

        # 峰值竖线
        peak_x = plot_x + peak_idx * bar_w + bar_w // 2
        cv2.line(img, (peak_x, plot_y), (peak_x, plot_y + plot_h), (0, 220, 255), 1)

        # 峰值深度标注
        peak_label = f"{hist_data['peak_center']:.1f}m"
        (tw, th), _ = cv2.getTextSize(peak_label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        tx = min(peak_x - tw // 2, img_w - tw - 4)
        cv2.putText(img, peak_label, (max(2, tx), plot_y + plot_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA)

    cv2.imwrite(save_path, img)


# ==============================================================================
# 第七部分：单帧处理管线（Pipeline 入口）
# ==============================================================================

class FusionPipeline:
    """
    Camera-LiDAR 后融合管线——将所有模块串联成一个完整的推理流程。
    """

    def __init__(self, data_root: str, yolo_model: str = "yolov8n.pt",
                 use_gt: bool = False):
        """
        Args:
            data_root: KITTI 数据集根目录
            yolo_model: YOLO 模型路径
            use_gt: 是否使用 Ground Truth 框（合成数据模式）
        """
        self.data_root = Path(data_root)
        self.image_dir = self.data_root / "image_2"
        self.lidar_dir = self.data_root / "velodyne"
        self.calib_dir = self.data_root / "calib"
        self.use_gt = use_gt

        # 验证目录存在
        for d in [self.image_dir, self.lidar_dir, self.calib_dir]:
            if not d.exists():
                raise FileNotFoundError(f"数据目录不存在: {d}")

        # 初始化模块
        if not use_gt:
            self.detector = ObjectDetector(model_path=yolo_model)
        else:
            self.detector = None

        self.calib_cache: Dict[str, Calibration] = {}  # 缓存已解析的标定
        self.gt_data: Dict[str, List[Dict]] = {}       # GT 框缓存

        # 加载 GT 数据（如果存在）
        gt_path = self.data_root / "scene_gt.json"
        if gt_path.exists():
            with open(gt_path, "r", encoding="utf-8") as f:
                self.gt_data = json.load(f)
            print(f"[管线] 已加载 GT 框: {gt_path} ({len(self.gt_data)} 帧)")

        detection_mode = "GT 真实框" if use_gt else "YOLOv8"
        print(f"[管线] 初始化完成 (检测模式: {detection_mode})")
        print(f"  图像目录: {self.image_dir}")
        print(f"  点云目录: {self.lidar_dir}")
        print(f"  标定目录: {self.calib_dir}")

    def get_detections(self, image_id: str, image: np.ndarray) -> List[Dict]:
        """
        获取 2D 检测框：use_gt=True 用 GT，否则跑 YOLO。
        """
        # GT 模式（仅当显式指定 --use_gt 时，不回退到 YOLO）
        if self.use_gt:
            dets = []
            for b in self.gt_data.get(image_id, []):
                dets.append({
                    "bbox": b["bbox"],
                    "confidence": b.get("confidence", 1.0),
                    "class_id": b.get("class_id", 2),
                    "class_name": b.get("class_name", "Car"),
                })
            return dets  # 即使空列表也显式返回，不会回退到 YOLO

        # YOLO 模式
        if self.detector is not None:
            return self.detector.detect_cars(image)

        return []

    def get_calibration(self, image_id: str) -> Calibration:
        """获取指定帧的标定（带缓存）"""
        if image_id in self.calib_cache:
            return self.calib_cache[image_id]

        # KITTI 标定文件命名: <image_id>.txt
        calib_path = self.calib_dir / f"{image_id}.txt"
        if not calib_path.exists():
            # 备选: 尝试 calib.txt（某些数据集的固定名称）
            calib_path = self.calib_dir / "calib.txt"

        calib = Calibration(str(calib_path))
        self.calib_cache[image_id] = calib
        return calib

    def process_single_frame(self, image_id: str,
                              hist_save_dir: Optional[str] = None) -> np.ndarray:
        """
        处理单帧数据：读取 → 检测 → 投影 → 匹配 → 可视化。

        Args:
            image_id: 图像文件名（不含扩展名），如 "000000"
            hist_save_dir: 直方图输出目录（可选），如 "output/histograms"

        Returns:
            带标注的可视化图像 (numpy RGB array)
        """
        # ---- 1. 数据读取 ----
        img_path = self.image_dir / f"{image_id}.png"
        lidar_path = self.lidar_dir / f"{image_id}.bin"

        image = load_image(str(img_path))
        points = load_lidar_points(str(lidar_path))
        calib = self.get_calibration(image_id)

        image_h, image_w = image.shape[:2]

        print(f"\n[帧 {image_id}] 图像: {image_w}×{image_h}, 点云: {points.shape[0]} 点")

        # ---- 2. 视觉检测（YOLOv8 或 GT） ----
        t0 = time.time()
        detections = self.get_detections(image_id, image)
        t_detect = time.time() - t0
        mode_label = "(GT)" if self.use_gt else "(YOLO)"
        print(f"  -> 检测到 {len(detections)} 辆车 {mode_label} ({t_detect*1000:.1f} ms)")

        # ---- 3. LiDAR 点云投影 ----
        t0 = time.time()
        projected = project_lidar_to_image(
            lidar_points=points,
            calib=calib,
            image_width=image_w,
            image_height=image_h,
            min_depth=Config.MIN_DEPTH,
            max_depth=Config.MAX_DEPTH,
        )
        t_proj = time.time() - t0
        print(f"  → 有效投影点: {projected.shape[0]} / {points.shape[0]} ({t_proj*1000:.1f} ms)")

        # ---- 4. ROI 匹配 + 测距 ----
        t0 = time.time()
        boxes_with_depth = match_points_to_boxes(projected, detections)
        t_match = time.time() - t0
        print(f"  → 深度匹配完成 ({t_match*1000:.1f} ms)")

        # 打印测距结果
        for i, b in enumerate(boxes_with_depth):
            d = b.get("distance_m")
            n = b.get("num_lidar_points", 0)
            n_raw = b.get("num_lidar_points_raw", n)
            cls_name = b.get("class_name", "目标")
            filtered = b.get("depth_filtered", False)
            peak = b.get("depth_peak_m")

            if d is not None:
                extra = ""
                if filtered and peak is not None:
                    removed = n_raw - n
                    extra = f" [峰值{peak:.1f}m 滤除{removed}背景点]"
                print(f"    {cls_name}{i+1}: {d:.2f} m (LiDAR点: {n}){extra}")
            else:
                print(f"    {cls_name}{i+1}: 未匹配 (LiDAR点: {n})")

        # ---- 4.5 独立保存深度直方图 ----
        if hist_save_dir is not None:
            Path(hist_save_dir).mkdir(parents=True, exist_ok=True)
            hist_path = str(Path(hist_save_dir) / f"{image_id}_hist.png")
            save_depth_histograms(boxes_with_depth, hist_path)

        # ---- 5. 可视化 ----
        t0 = time.time()
        vis = draw_results(image, boxes_with_depth, projected, show_lidar_points=True)
        t_vis = time.time() - t0

        print(f"  → 可视化完成 ({t_vis*1000:.1f} ms)")
        print(f"  → 总耗时: {(t_detect+t_proj+t_match+t_vis)*1000:.1f} ms")

        return vis

    def process_batch(self, output_path: str = "output/fusion_demo.mp4") -> None:
        """
        批量处理所有连续帧，生成带距离标注的视频。

        Args:
            output_path: 输出视频文件路径
        """
        # 收集所有帧 ID
        image_files = sorted(self.image_dir.glob("*.png"))
        if not image_files:
            raise FileNotFoundError(f"未在 {self.image_dir} 中找到任何 .png 图像")

        image_ids = [f.stem for f in image_files]
        print(f"\n[批量处理] 共 {len(image_ids)} 帧 → {output_path}")

        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # 读第一帧确定视频尺寸
        first_frame = load_image(str(self.image_dir / f"{image_ids[0]}.png"))
        h, w = first_frame.shape[:2]

        # 初始化 VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, Config.VIDEO_FPS, (w, h))

        try:
            for idx, img_id in enumerate(image_ids):
                print(f"\n{'='*60}")
                print(f"帧 {idx+1}/{len(image_ids)}: {img_id}")

                vis = self.process_single_frame(img_id)

                # process_single_frame 返回的是 RGB，VideoWriter 需要 BGR
                vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

                # 统一尺寸（KITTI 图像尺寸可能不一致）
                if vis_bgr.shape[0] != h or vis_bgr.shape[1] != w:
                    vis_bgr = cv2.resize(vis_bgr, (w, h))

                writer.write(vis_bgr)

            print(f"\n{'='*60}")
            print(f"✅ 视频已保存: {output_path}")

        finally:
            writer.release()

        # 也保存最后一帧作为封面/截图
        screenshot_path = str(Path(output_path).with_suffix(".png"))
        cv2.imwrite(screenshot_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"✅ 截图已保存: {screenshot_path}")


# ==============================================================================
# 第八部分：命令行入口
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Camera-LiDAR 后融合测距系统 Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 单帧模式
  python kitti_fusion.py --mode single --image_id 000000

  # 批量模式（生成视频）
  python kitti_fusion.py --mode batch --output output/my_demo.mp4

  # 指定数据目录
  python kitti_fusion.py --data_root D:/KITTI/training --mode single --image_id 000000
        """,
    )

    parser.add_argument(
        "--mode", type=str, required=True, choices=["single", "batch"],
        help="运行模式: single=单帧调试, batch=批量生成视频"
    )
    parser.add_argument(
        "--image_id", type=str, default="000000",
        help="单帧模式的图像 ID（不含扩展名），默认 000000"
    )
    parser.add_argument(
        "--data_root", type=str, default="data/kitti",
        help="KITTI 数据集根目录，默认 data/kitti"
    )
    parser.add_argument(
        "--output", type=str, default="output/fusion_demo.mp4",
        help="视频输出路径（仅 batch 模式），默认 output/fusion_demo.mp4"
    )
    parser.add_argument(
        "--model", type=str, default="yolov8n.pt",
        help="YOLO 模型路径，默认 yolov8n.pt"
    )
    parser.add_argument(
        "--use_gt", action="store_true",
        help="使用 Ground Truth 框（合成数据模式），替代 YOLO 检测"
    )

    args = parser.parse_args()

    # 更新配置
    Config.DATA_ROOT = args.data_root

    # 初始化管线
    pipeline = FusionPipeline(
        data_root=args.data_root,
        yolo_model=args.model,
        use_gt=args.use_gt,
    )

    if args.mode == "single":
        # ---- 单帧模式 ----
        vis = pipeline.process_single_frame(args.image_id)

        # 显示结果
        cv2.imshow("Camera-LiDAR Fusion", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print("\n按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # 保存截图
        output_dir = Path(Config.OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / f"fusion_{args.image_id}.png"
        cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f"截图已保存: {save_path}")

    elif args.mode == "batch":
        # ---- 批量模式 ----
        pipeline.process_batch(output_path=args.output)


if __name__ == "__main__":
    main()
