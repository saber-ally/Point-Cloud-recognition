"""
RANSAC (Random Sample Consensus) 基础框架
==========================================
通用 RANSAC 算法抽象基类，支持任意模型的鲁棒估计。

参考文献:
    Fischler, M.A. & Bolles, R.C. (1981).
    "Random sample consensus: a paradigm for model fitting with applications
    to image analysis and automated cartography."
    Communications of the ACM, 24(6), 381–395.
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class RANSACResult:
    """RANSAC 拟合结果"""
    # 最优模型参数
    best_model: Optional[np.ndarray] = None
    # 内点索引（相对于输入点云）
    inlier_mask: Optional[np.ndarray] = None
    # 内点数量
    num_inliers: int = 0
    # 实际迭代次数
    num_iterations: int = 0
    # 平均内点残差
    mean_residual: float = float("inf")
    # 是否收敛（找到满足条件的模型）
    converged: bool = False

    @property
    def inlier_ratio(self) -> float:
        """内点占比"""
        if self.inlier_mask is None or len(self.inlier_mask) == 0:
            return 0.0
        return self.num_inliers / len(self.inlier_mask)


class RANSACBase(ABC):
    """
    RANSAC 算法抽象基类。

    子类需实现:
        - min_samples: 最小采样点数（类属性）
        - fit_model(samples)    : 用最小样本拟合模型
        - residuals(model, pts) : 计算各点到模型的残差
        - is_degenerate(samples): （可选）检测退化样本

    Parameters
    ----------
    threshold : float
        判定内点的最大残差阈值。
    max_iterations : int
        最大迭代次数上限（自适应模式下为上限）。
    min_inlier_ratio : float
        期望内点比例，用于自适应计算所需迭代次数。
    confidence : float
        置信度（0~1），用于自适应迭代次数计算。
    random_seed : int | None
        随机种子，保证可重复性。
    """

    min_samples: int  # 子类必须定义

    def __init__(
        self,
        threshold: float = 0.01,
        max_iterations: int = 1000,
        min_inlier_ratio: float = 0.5,
        confidence: float = 0.99,
        random_seed: Optional[int] = None,
    ):
        if not (0 < confidence < 1):
            raise ValueError("confidence 必须在 (0, 1) 之间")
        if threshold <= 0:
            raise ValueError("threshold 必须大于 0")

        self.threshold = threshold
        self.max_iterations = max_iterations
        self.min_inlier_ratio = min_inlier_ratio
        self.confidence = confidence
        self.rng = np.random.default_rng(random_seed)

    # ------------------------------------------------------------------
    # 抽象接口
    # ------------------------------------------------------------------

    @abstractmethod
    def fit_model(self, samples: np.ndarray) -> Optional[np.ndarray]:
        """
        使用最小样本集拟合模型。

        Parameters
        ----------
        samples : (min_samples, D) ndarray
            采样点。

        Returns
        -------
        model : ndarray or None
            模型参数向量；若样本退化则返回 None。
        """

    @abstractmethod
    def residuals(self, model: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        计算所有点到模型的残差（距离）。

        Parameters
        ----------
        model  : ndarray   模型参数
        points : (N, D) ndarray

        Returns
        -------
        residuals : (N,) ndarray  非负残差值
        """

    def is_degenerate(self, samples: np.ndarray) -> bool:
        """
        （可选）检测退化样本（默认不检测）。
        子类可重写此方法以跳过退化情况。
        """
        return False

    # ------------------------------------------------------------------
    # 核心算法
    # ------------------------------------------------------------------

    def _adaptive_max_iterations(self, inlier_ratio: float) -> int:
        """
        根据当前内点比例动态计算所需最大迭代次数。

        公式: N = log(1 - confidence) / log(1 - w^m)
        其中 w 为内点比例，m 为最小样本数。
        """
        if inlier_ratio >= 1.0:
            return 1
        eps = 1e-10
        denom = np.log(max(1 - inlier_ratio ** self.min_samples, eps))
        n_iters = int(np.ceil(np.log(1 - self.confidence) / denom))
        return min(n_iters, self.max_iterations)

    def fit(self, points: np.ndarray) -> RANSACResult:
        """
        对点集执行 RANSAC 拟合。

        Parameters
        ----------
        points : (N, D) ndarray
            输入点集，N 为点数，D 为维度。

        Returns
        -------
        RANSACResult
        """
        n_pts = len(points)
        if n_pts < self.min_samples:
            raise ValueError(
                f"点数 ({n_pts}) 少于最小样本数 ({self.min_samples})"
            )

        result = RANSACResult()
        best_num_inliers = 0
        best_residual_sum = float("inf")
        dynamic_max_iter = self.max_iterations

        for iteration in range(self.max_iterations):
            if iteration >= dynamic_max_iter:
                break

            # 1. 随机采样最小样本集
            sample_idx = self.rng.choice(n_pts, size=self.min_samples, replace=False)
            samples = points[sample_idx]

            # 2. 退化检测
            if self.is_degenerate(samples):
                continue

            # 3. 用最小样本拟合假设模型
            model = self.fit_model(samples)
            if model is None:
                continue

            # 4. 计算所有点残差，统计内点
            res = self.residuals(model, points)
            inlier_mask = res < self.threshold
            num_inliers = int(inlier_mask.sum())

            # 5. 更新最优模型（内点数优先，同等则取残差之和更小者）
            inlier_residual_sum = float(res[inlier_mask].sum()) if num_inliers > 0 else float("inf")
            if num_inliers > best_num_inliers or (
                num_inliers == best_num_inliers
                and inlier_residual_sum < best_residual_sum
            ):
                best_num_inliers = num_inliers
                best_residual_sum = inlier_residual_sum
                result.best_model = model
                result.inlier_mask = inlier_mask
                result.num_inliers = num_inliers

                # 自适应更新迭代次数上限
                current_ratio = num_inliers / n_pts
                dynamic_max_iter = self._adaptive_max_iterations(current_ratio)

            result.num_iterations = iteration + 1

        # 6. 用全体内点重新拟合（可选精化）
        if result.best_model is not None and result.num_inliers >= self.min_samples:
            refined = self._refine(points, result.inlier_mask)
            if refined is not None:
                result.best_model = refined

            # 以最终模型重新计算内点
            res = self.residuals(result.best_model, points)
            result.inlier_mask = res < self.threshold
            result.num_inliers = int(result.inlier_mask.sum())

            inlier_res = res[result.inlier_mask]
            result.mean_residual = float(inlier_res.mean()) if len(inlier_res) > 0 else 0.0
            result.converged = result.inlier_ratio >= self.min_inlier_ratio

        return result

    def _refine(
        self, points: np.ndarray, inlier_mask: np.ndarray
    ) -> Optional[np.ndarray]:
        """用内点重新拟合模型（精化）。子类可重写以实现最小二乘精化。"""
        inliers = points[inlier_mask]
        if len(inliers) < self.min_samples:
            return None
        return self.fit_model(inliers)

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_vector(v: np.ndarray) -> np.ndarray:
        """归一化向量，若零向量则原样返回。"""
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-10 else v
