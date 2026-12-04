"""把 10 口注水井的井总注水，按历史层比例分配到 20 个层。"""

from __future__ import annotations

import numpy as np

N_INJ = 10
N_LAYER = 20


def allocate_layer_injection(
    well_total: np.ndarray,
    layer_hist: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """按历史层比例把井总注水分配到各层。

    :param well_total: [10]，t+1 的物理井总注水
    :param layer_hist: [10, 20]，同一 t+1 的历史层注水，层序 Z=1…20
    :return: [10, 20]，每口井各层之和等于 well_total
    """
    total = np.asarray(well_total, dtype=np.float64).reshape(-1)
    hist = np.asarray(layer_hist, dtype=np.float64)
    if total.shape != (N_INJ,) or hist.shape != (N_INJ, N_LAYER):
        raise ValueError(
            f"expected well_total {(N_INJ,)} and layer_hist {(N_INJ, N_LAYER)}, "
            f"got {total.shape} and {hist.shape}"
        )
    if not np.isfinite(total).all() or not np.isfinite(hist).all():
        raise ValueError("well_total and layer_hist must be finite")
    if eps < 0.0:
        raise ValueError("eps must be non-negative")

    hist_sum = hist.sum(axis=1)
    layer = np.empty_like(hist)
    usable = np.abs(hist_sum) >= float(eps)
    if np.any(usable):
        layer[usable] = hist[usable] * (total[usable] / hist_sum[usable])[:, None]
    if np.any(~usable):
        layer[~usable] = total[~usable][:, None] / float(N_LAYER)
    return layer.astype(np.float32, copy=False)


def cap_layer_injection(layer_iw: np.ndarray, layer_max: float) -> np.ndarray:
    """某口井的最大层注水超过训练上限时，该井 20 层同乘一个系数。"""
    layer = np.asarray(layer_iw, dtype=np.float64).copy()
    if layer.ndim != 2:
        raise ValueError(f"layer_iw 应为二维，实际 {layer.shape}")
    peak = layer.max(axis=1)
    over = peak > float(layer_max)
    if np.any(over):
        layer[over] *= (float(layer_max) / peak[over])[:, None]
    return layer.astype(np.float32)
