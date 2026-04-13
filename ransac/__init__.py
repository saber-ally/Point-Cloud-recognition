"""
ransac — 点云 RANSAC 鲁棒估计工具包
=====================================
提供基于 RANSAC 的平面与直线（焊缝）拟合算法。

模块
----
ransac_base    : RANSAC 抽象基类与结果数据类
plane_fitting  : 平面 RANSAC 拟合（地面 / 背景分割）
line_fitting   : 三维直线 RANSAC 拟合（焊缝中心线提取）

快速示例
--------
>>> from ransac import PlaneRANSAC, LineRANSAC
>>> import numpy as np
>>> pts = np.random.randn(500, 3)
>>> plane_result = PlaneRANSAC(threshold=0.02).fit(pts)
>>> line_result  = LineRANSAC(threshold=0.02).fit(pts)
"""

from .ransac_base import RANSACBase, RANSACResult
from .plane_fitting import PlaneRANSAC, fit_plane_least_squares, plane_model_to_str
from .line_fitting import (
    LineRANSAC,
    MultiLineRANSAC,
    fit_line_least_squares,
    line_model_to_str,
)

__all__ = [
    "RANSACBase",
    "RANSACResult",
    "PlaneRANSAC",
    "fit_plane_least_squares",
    "plane_model_to_str",
    "LineRANSAC",
    "MultiLineRANSAC",
    "fit_line_least_squares",
    "line_model_to_str",
]
