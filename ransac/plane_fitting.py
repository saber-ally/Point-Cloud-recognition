"""
基于 RANSAC 的平面拟合
=======================
点云中平面分割的核心模块，常用于：
  - 地面 / 工作台平面提取
  - 焊缝所在曲面的背景分割
  - 法向量估计的鲁棒基准

平面方程: ax + by + cz + d = 0，参数以单位法向量存储: [a, b, c, d]
"""

import numpy as np
from typing import Optional, Tuple

from .ransac_base import RANSACBase, RANSACResult


class PlaneRANSAC(RANSACBase):
    """
    RANSAC 平面拟合器。

    最小样本数为 3（三点确定一平面）。
    残差定义为点到平面的欧氏距离。

    Parameters
    ----------
    threshold : float
        内点判定阈值（点到平面距离，单位与点云一致）。
    max_iterations : int
        最大迭代次数。
    min_inlier_ratio : float
        认为收敛的最小内点比例。
    confidence : float
        置信度（自适应迭代终止条件）。
    random_seed : int | None
        随机种子。

    Examples
    --------
    >>> import numpy as np
    >>> from ransac.plane_fitting import PlaneRANSAC
    >>> pts = np.random.randn(500, 3)
    >>> pts[:300, 2] = 0.0  # z=0 平面的内点
    >>> pts[:300, 2] += np.random.randn(300) * 0.005  # 加少量噪声
    >>> fitter = PlaneRANSAC(threshold=0.02)
    >>> result = fitter.fit(pts)
    >>> print(result.best_model)   # [a, b, c, d]
    """

    min_samples: int = 3

    # ------------------------------------------------------------------
    # 实现抽象接口
    # ------------------------------------------------------------------

    def fit_model(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """
        用三点拟合平面（叉乘法求法向量）。

        Returns
        -------
        model : (4,) ndarray [a, b, c, d]  满足 ax+by+cz+d=0，且 [a,b,c] 为单位向量
        """
        p0, p1, p2 = samples[0], samples[1], samples[2]
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            return None  # 三点共线，退化
        normal = normal / norm
        d = -float(np.dot(normal, p0))
        return np.array([*normal, d], dtype=np.float64)

    def residuals(self, model: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        计算各点到平面的垂直距离。

        |ax + by + cz + d| / sqrt(a²+b²+c²)
        由于 [a,b,c] 已归一化，分母为 1。
        """
        normal = model[:3]
        d = model[3]
        return np.abs(points @ normal + d)

    def is_degenerate(self, samples: np.ndarray) -> bool:
        """检测三点共线（叉乘结果接近零向量）。"""
        v1 = samples[1] - samples[0]
        v2 = samples[2] - samples[0]
        return np.linalg.norm(np.cross(v1, v2)) < 1e-10

    def _refine(
        self, points: np.ndarray, inlier_mask: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        使用内点做最小二乘平面拟合（SVD 法），比三点法更精确。
        """
        inliers = points[inlier_mask]
        if len(inliers) < self.min_samples:
            return None
        return fit_plane_least_squares(inliers)

    # ------------------------------------------------------------------
    # 便捷接口
    # ------------------------------------------------------------------

    def segment(
        self, points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, "RANSACResult"]:
        """
        分割点云为平面内点和外点。

        Returns
        -------
        inliers  : (M, 3) ndarray  平面内点
        outliers : (K, 3) ndarray  平面外点
        result   : RANSACResult
        """
        result = self.fit(points)
        if result.inlier_mask is None:
            return np.empty((0, points.shape[1])), points.copy(), result
        inliers = points[result.inlier_mask]
        outliers = points[~result.inlier_mask]
        return inliers, outliers, result


# ------------------------------------------------------------------
# 独立工具函数
# ------------------------------------------------------------------

def fit_plane_least_squares(points: np.ndarray) -> np.ndarray:
    """
    使用 SVD 对点集做最小二乘平面拟合。

    适用于内点数量充足时的精化步骤。

    Parameters
    ----------
    points : (N, 3) ndarray   N >= 3

    Returns
    -------
    model : (4,) ndarray [a, b, c, d]
    """
    centroid = points.mean(axis=0)
    centered = points - centroid
    # SVD：最小奇异值对应的右奇异向量即为法向量
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1]  # 最小奇异值行
    normal = normal / np.linalg.norm(normal)
    d = -float(np.dot(normal, centroid))
    return np.array([*normal, d], dtype=np.float64)


def plane_model_to_str(model: np.ndarray, decimals: int = 4) -> str:
    """将平面模型参数格式化为可读字符串。"""
    a, b, c, d = np.round(model, decimals)
    sign_d = "+" if d >= 0 else "-"
    return f"{a}x {'+' if b>=0 else '-'} {abs(b)}y {'+' if c>=0 else '-'} {abs(c)}z {sign_d} {abs(d)} = 0"
