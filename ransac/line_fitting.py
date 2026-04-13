"""
基于 RANSAC 的三维直线拟合
===========================
专为点云焊缝识别设计，提供：
  - 3D 空间直线 RANSAC 拟合
  - 焊缝中心线提取
  - 多段焊缝检测（迭代 RANSAC）

直线以参数式存储: [point_on_line (3,), direction (3,)] → shape (6,)
    P(t) = point_on_line + t * direction,  t ∈ ℝ
"""

import numpy as np
from typing import List, Optional, Tuple

from .ransac_base import RANSACBase, RANSACResult


class LineRANSAC(RANSACBase):
    """
    RANSAC 三维直线拟合器。

    最小样本数为 2（两点确定一直线）。
    残差定义为点到直线的欧氏距离。

    Parameters
    ----------
    threshold : float
        内点判定阈值（点到直线距离）。
    max_iterations : int
        最大迭代次数。
    min_inlier_ratio : float
        收敛判定的最小内点比例。
    confidence : float
        置信度（自适应迭代）。
    min_line_length : float
        直线段的最小长度（过滤过短的检测结果），0 表示不过滤。
    random_seed : int | None
        随机种子。

    Examples
    --------
    >>> import numpy as np
    >>> from ransac.line_fitting import LineRANSAC
    >>> t = np.linspace(0, 1, 200)
    >>> pts = np.column_stack([t, 0.5*t + 0.1, np.zeros(200)])
    >>> pts += np.random.randn(200, 3) * 0.005
    >>> fitter = LineRANSAC(threshold=0.02)
    >>> result = fitter.fit(pts)
    >>> print(result.best_model)  # [px, py, pz, dx, dy, dz]
    """

    min_samples: int = 2

    def __init__(
        self,
        threshold: float = 0.01,
        max_iterations: int = 1000,
        min_inlier_ratio: float = 0.3,
        confidence: float = 0.99,
        min_line_length: float = 0.0,
        random_seed: Optional[int] = None,
    ):
        super().__init__(
            threshold=threshold,
            max_iterations=max_iterations,
            min_inlier_ratio=min_inlier_ratio,
            confidence=confidence,
            random_seed=random_seed,
        )
        self.min_line_length = min_line_length

    # ------------------------------------------------------------------
    # 实现抽象接口
    # ------------------------------------------------------------------

    def fit_model(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """
        用两点拟合三维直线。

        Returns
        -------
        model : (6,) ndarray  [px, py, pz, dx, dy, dz]
                point_on_line = model[:3]
                direction     = model[3:]  (单位向量)
        """
        p0, p1 = samples[0], samples[1]
        direction = p1 - p0
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            return None  # 两点重合，退化
        direction = direction / norm
        return np.concatenate([p0, direction])

    def residuals(self, model: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        计算各点到三维直线的距离。

        距离公式: ||(P - P0) × d|| / ||d||
        由于 d 已归一化，分母为 1。
        """
        p0 = model[:3]
        d = model[3:]
        diff = points - p0          # (N, 3)
        # 叉积的模 = 点到直线的距离
        cross = np.cross(diff, d)   # (N, 3)
        return np.linalg.norm(cross, axis=1)

    def is_degenerate(self, samples: np.ndarray) -> bool:
        """检测两点重合。"""
        return np.linalg.norm(samples[1] - samples[0]) < 1e-10

    def _refine(
        self, points: np.ndarray, inlier_mask: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        使用内点做最小二乘直线拟合（PCA/SVD 法）。
        """
        inliers = points[inlier_mask]
        if len(inliers) < self.min_samples:
            return None
        return fit_line_least_squares(inliers)

    # ------------------------------------------------------------------
    # 焊缝专用接口
    # ------------------------------------------------------------------

    def get_line_segment(
        self, model: np.ndarray, points: np.ndarray, inlier_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从内点中提取直线段的端点（投影最大/最小值）。

        Parameters
        ----------
        model       : (6,) ndarray  直线模型
        points      : (N, 3) ndarray  全部点
        inlier_mask : (N,) bool ndarray

        Returns
        -------
        start : (3,) ndarray  直线段起点
        end   : (3,) ndarray  直线段终点
        """
        p0 = model[:3]
        d = model[3:]
        inliers = points[inlier_mask]
        # 将内点投影到直线参数 t
        t_vals = (inliers - p0) @ d
        t_min, t_max = t_vals.min(), t_vals.max()
        start = p0 + t_min * d
        end = p0 + t_max * d
        return start, end

    def line_length(
        self, model: np.ndarray, points: np.ndarray, inlier_mask: np.ndarray
    ) -> float:
        """计算直线段长度。"""
        start, end = self.get_line_segment(model, points, inlier_mask)
        return float(np.linalg.norm(end - start))


class MultiLineRANSAC:
    """
    迭代 RANSAC 多段直线检测器。

    通过反复运行 RANSAC 并移除已检测内点，实现多条焊缝线段的提取。

    Parameters
    ----------
    line_fitter : LineRANSAC
        单次直线 RANSAC 拟合器。
    max_lines : int
        最多检测的直线数量。
    min_inliers : int
        每次迭代要求的最小内点数，低于此值则停止。

    Examples
    --------
    >>> detector = MultiLineRANSAC(LineRANSAC(threshold=0.02), max_lines=3)
    >>> lines = detector.detect(point_cloud)
    >>> for r in lines:
    ...     print(r.num_inliers, r.best_model)
    """

    def __init__(
        self,
        line_fitter: LineRANSAC,
        max_lines: int = 5,
        min_inliers: int = 20,
    ):
        self.fitter = line_fitter
        self.max_lines = max_lines
        self.min_inliers = min_inliers

    def detect(self, points: np.ndarray) -> List[RANSACResult]:
        """
        迭代检测多条直线。

        Parameters
        ----------
        points : (N, 3) ndarray

        Returns
        -------
        results : List[RANSACResult]
            每个元素对应一条检测到的直线，inlier_mask 为相对于 *当前剩余点* 的掩码，
            result.extra['global_indices'] 保存相对于原始点云的全局索引。
        """
        remaining_idx = np.arange(len(points))
        results: List[RANSACResult] = []

        for _ in range(self.max_lines):
            if len(remaining_idx) < self.fitter.min_samples:
                break

            current_pts = points[remaining_idx]
            result = self.fitter.fit(current_pts)

            if not result.converged or result.num_inliers < self.min_inliers:
                break

            # 检查直线长度约束
            if self.fitter.min_line_length > 0 and result.inlier_mask is not None:
                length = self.fitter.line_length(
                    result.best_model, current_pts, result.inlier_mask
                )
                if length < self.fitter.min_line_length:
                    # 移除这些点但不记录结果
                    remaining_idx = remaining_idx[~result.inlier_mask]
                    continue

            # 记录全局索引
            if result.inlier_mask is not None:
                global_inlier_idx = remaining_idx[result.inlier_mask]
                # 将全局索引附加到结果中（作为自定义属性）
                result.__dict__["global_inlier_indices"] = global_inlier_idx
                results.append(result)
                # 移除当前内点，继续检测下一条线
                remaining_idx = remaining_idx[~result.inlier_mask]
            else:
                break

        return results


# ------------------------------------------------------------------
# 独立工具函数
# ------------------------------------------------------------------

def fit_line_least_squares(points: np.ndarray) -> np.ndarray:
    """
    使用 PCA/SVD 对点集做最小二乘三维直线拟合。

    主方向（最大方差方向）即为直线方向。

    Parameters
    ----------
    points : (N, 3) ndarray   N >= 2

    Returns
    -------
    model : (6,) ndarray [px, py, pz, dx, dy, dz]
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    direction = Vt[0]  # 最大奇异值行（主方向）
    direction = direction / np.linalg.norm(direction)
    return np.concatenate([centroid, direction])


def line_model_to_str(model: np.ndarray, decimals: int = 4) -> str:
    """将直线模型参数格式化为可读字符串。"""
    p = np.round(model[:3], decimals)
    d = np.round(model[3:], decimals)
    return (
        f"Point: ({p[0]}, {p[1]}, {p[2]})  "
        f"Direction: ({d[0]}, {d[1]}, {d[2]})"
    )
