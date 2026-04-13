"""
RANSAC 算法演示脚本
===================
模拟点云数据，展示平面拟合和焊缝直线检测两个核心功能。

运行方式:
    python demo_ransac.py
"""

import numpy as np
import sys
import os

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(__file__))

from ransac import (
    PlaneRANSAC,
    LineRANSAC,
    MultiLineRANSAC,
    plane_model_to_str,
    line_model_to_str,
)


# ─────────────────────────────────────────────
# 工具：打印分隔标题
# ─────────────────────────────────────────────
def section(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


# ─────────────────────────────────────────────
# 演示 1：平面 RANSAC 拟合
# ─────────────────────────────────────────────
def demo_plane_fitting() -> None:
    section("演示 1：平面 RANSAC 拟合")

    rng = np.random.default_rng(42)
    N_total = 600
    N_inliers = 400

    # 构造 z = 0 平面上的内点（加高斯噪声）
    xy = rng.uniform(-1, 1, (N_inliers, 2))
    z_noise = rng.normal(0, 0.005, N_inliers)
    plane_pts = np.column_stack([xy, z_noise])

    # 随机噪声（外点）
    outliers = rng.uniform(-1, 1, (N_total - N_inliers, 3))

    points = np.vstack([plane_pts, outliers])
    rng.shuffle(points)

    print(f"点云总数: {len(points)}")
    print(f"真实内点数: {N_inliers}  ({N_inliers/N_total:.0%})")
    print(f"真实平面: z = 0  →  [0, 0, 1, 0]")

    fitter = PlaneRANSAC(
        threshold=0.02,
        max_iterations=500,
        min_inlier_ratio=0.5,
        confidence=0.99,
        random_seed=0,
    )
    result = fitter.fit(points)

    print(f"\n[结果]")
    print(f"  收敛:     {result.converged}")
    print(f"  迭代次数: {result.num_iterations}")
    print(f"  内点数:   {result.num_inliers}  (比例 {result.inlier_ratio:.1%})")
    print(f"  平均残差: {result.mean_residual:.6f}")
    print(f"  平面方程: {plane_model_to_str(result.best_model)}")

    # 分割演示
    inliers, outliers_seg, _ = fitter.segment(points)
    print(f"\n[分割]")
    print(f"  平面内点: {len(inliers)}")
    print(f"  平面外点: {len(outliers_seg)}")


# ─────────────────────────────────────────────
# 演示 2：焊缝直线 RANSAC 拟合
# ─────────────────────────────────────────────
def demo_line_fitting() -> None:
    section("演示 2：焊缝直线 RANSAC 拟合")

    rng = np.random.default_rng(7)
    N_total = 500
    N_inliers = 300

    # 真实焊缝：沿方向 (1, 0.5, 0) 的直线，过点 (0, 0, 0)
    true_direction = np.array([1.0, 0.5, 0.0])
    true_direction /= np.linalg.norm(true_direction)
    true_point = np.array([0.0, 0.0, 0.0])

    t_vals = rng.uniform(-0.8, 0.8, N_inliers)
    seam_pts = true_point + np.outer(t_vals, true_direction)
    seam_pts += rng.normal(0, 0.005, seam_pts.shape)  # 少量噪声

    # 随机外点（模拟点云背景）
    outliers = rng.uniform(-1, 1, (N_total - N_inliers, 3))

    points = np.vstack([seam_pts, outliers])
    rng.shuffle(points)

    print(f"点云总数: {len(points)}")
    print(f"真实内点数: {N_inliers}  ({N_inliers/N_total:.0%})")
    print(f"真实直线:  过原点，方向 {np.round(true_direction, 4)}")

    fitter = LineRANSAC(
        threshold=0.02,
        max_iterations=500,
        min_inlier_ratio=0.3,
        confidence=0.99,
        random_seed=0,
    )
    result = fitter.fit(points)

    print(f"\n[结果]")
    print(f"  收敛:     {result.converged}")
    print(f"  迭代次数: {result.num_iterations}")
    print(f"  内点数:   {result.num_inliers}  (比例 {result.inlier_ratio:.1%})")
    print(f"  平均残差: {result.mean_residual:.6f}")
    print(f"  直线参数: {line_model_to_str(result.best_model)}")

    # 提取线段端点
    if result.inlier_mask is not None:
        start, end = fitter.get_line_segment(
            result.best_model, points, result.inlier_mask
        )
        length = fitter.line_length(result.best_model, points, result.inlier_mask)
        print(f"\n[线段]")
        print(f"  起点: {np.round(start, 4)}")
        print(f"  终点: {np.round(end, 4)}")
        print(f"  长度: {length:.4f}")

    # 方向角误差
    est_dir = result.best_model[3:]
    dot = abs(float(np.dot(est_dir, true_direction)))
    angle_err = np.degrees(np.arccos(np.clip(dot, 0, 1)))
    print(f"\n  方向误差: {angle_err:.4f}°")


# ─────────────────────────────────────────────
# 演示 3：多段焊缝检测
# ─────────────────────────────────────────────
def demo_multi_line() -> None:
    section("演示 3：多段焊缝检测（迭代 RANSAC）")

    rng = np.random.default_rng(21)

    # 构造三条焊缝线段
    seam_configs = [
        {"point": [0, 0, 0],    "direction": [1, 0, 0],   "t": (-0.8, 0.8), "n": 150},
        {"point": [0, 1, 0],    "direction": [0, 1, 0.2], "t": (-0.6, 0.6), "n": 120},
        {"point": [-0.5, 0.5, 0], "direction": [0.7, 0.7, 0], "t": (-0.5, 0.5), "n": 100},
    ]

    all_pts = []
    for cfg in seam_configs:
        d = np.array(cfg["direction"], dtype=float)
        d /= np.linalg.norm(d)
        p = np.array(cfg["point"], dtype=float)
        t = rng.uniform(*cfg["t"], cfg["n"])
        pts = p + np.outer(t, d) + rng.normal(0, 0.005, (cfg["n"], 3))
        all_pts.append(pts)

    # 加随机背景点
    background = rng.uniform(-1, 1, (200, 3))
    all_pts.append(background)
    points = np.vstack(all_pts)
    rng.shuffle(points)

    print(f"点云总数: {len(points)}  (含 {len(seam_configs)} 条焊缝 + 背景)")

    fitter = LineRANSAC(
        threshold=0.03,
        max_iterations=500,
        min_inlier_ratio=0.2,   # 多段检测时每条线占比较低
        random_seed=0,
    )
    detector = MultiLineRANSAC(fitter, max_lines=5, min_inliers=30)
    results = detector.detect(points)

    print(f"\n检测到 {len(results)} 条焊缝线段:")
    for i, res in enumerate(results):
        length = fitter.line_length(
            res.best_model, points, np.isin(np.arange(len(points)), res.global_inlier_indices)
        )
        print(
            f"  [{i+1}] 内点: {res.num_inliers:3d}  "
            f"长度: {length:.3f}  "
            f"参数: {line_model_to_str(res.best_model)}"
        )


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────
if __name__ == "__main__":
    demo_plane_fitting()
    demo_line_fitting()
    demo_multi_line()
    print("\n" + "=" * 60)
    print("  全部演示完成")
    print("=" * 60 + "\n")
