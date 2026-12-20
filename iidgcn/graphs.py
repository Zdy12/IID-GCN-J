"""Bivariate partial entropy decomposition and channel-specific graph construction."""

import numpy as np


def _log2(p: np.ndarray) -> np.ndarray:
    """Zero-frequency terms have zero contribution to the empirical sum."""
    return np.log2(p, out=np.zeros_like(p), where=p > 0)


def ped_features(series: np.ndarray) -> np.ndarray:
    """Convert one participant's [time, ROI] series into [R, U, S] matrices in bits."""
    x = np.asarray(series)
    if x.ndim != 2 or min(x.shape) < 2:
        raise ValueError("Expected [time, ROI] with at least two samples and two ROIs")
    if x.dtype.kind not in "buif" or not np.isfinite(x).all():
        raise ValueError("Time series must contain finite real numbers")
    x = x.astype(np.float64, copy=False)
    t, m = x.shape

    # z > 0 iff x > mean, including when the signal is constant (sigma + eps > 0).
    states = (x > x.mean(axis=0)).astype(np.float64)
    ones = states.sum(axis=0)
    i, j = np.triu_indices(m, k=1)
    n11 = (states.T @ states)[i, j]
    n10 = ones[i] - n11
    n01 = ones[j] - n11
    n00 = t - n11 - n10 - n01
    counts = np.column_stack((n00, n01, n10, n11))

    marginal = np.column_stack((t - ones, ones)) / t
    joint = counts / t
    h = -(marginal * _log2(marginal)).sum(axis=1)
    h_joint = -(joint * _log2(joint)).sum(axis=1)

    # For binary states, P1(a) + P2(b) - P(a,b) = 1 - P(1-a,1-b).
    # Reversing [00, 01, 10, 11] pairs each event with its complement.
    union = (t - counts[:, ::-1]) / t
    redundancy = -(joint * _log2(union)).sum(axis=1)
    u1, u2 = h[i] - redundancy, h[j] - redundancy
    synergy = h_joint - redundancy - u1 - u2
    weights = np.stack((redundancy, (u1 + u2) / 2, synergy))
    np.maximum(weights, 0, out=weights)  # Remove roundoff below zero.

    features = np.zeros((3, m, m), dtype=np.float64)
    features[:, i, j] = features[:, j, i] = weights
    return features


def topk_adjacency(features: np.ndarray, k: int = 30) -> np.ndarray:
    """Keep an edge if either endpoint selects it. Ties favor lower ROI indices.

    Input and output have shape [3, M, M] or [N, 3, M, M]. The full features
    remain unchanged for use as the node inputs and in the residual gate.
    """
    f = np.asarray(features)
    if f.ndim not in (3, 4) or f.shape[-3] != 3 or f.shape[-1] != f.shape[-2]:
        raise ValueError("Expected [3, M, M] or [N, 3, M, M] features")
    if f.dtype.kind not in "uif" or not f.size:
        raise ValueError("Expected nonempty real-valued feature matrices")
    m = f.shape[-1]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k < m:
        raise ValueError("k must be an integer satisfying 1 <= k < number of ROIs")

    # Limit sorting workspace to one participant, even for an entire cohort.
    batch = f[None] if f.ndim == 3 else f
    out = np.empty_like(batch)
    diagonal = np.arange(m)
    for n, matrices in enumerate(batch):
        if not np.isfinite(matrices).all() or (matrices < 0).any():
            raise ValueError(f"Participant {n} has nonfinite or negative PED weights")
        if matrices[:, diagonal, diagonal].any() or not np.array_equal(
            matrices, matrices.swapaxes(-1, -2)
        ):
            raise ValueError(f"Participant {n} needs symmetric matrices with zero diagonals")

        order_key = -matrices.astype(np.float64, copy=False)
        order_key[:, diagonal, diagonal] = np.inf
        indices = np.argsort(order_key, axis=-1, kind="stable")[..., :k]
        selected = np.zeros(matrices.shape, dtype=bool)
        np.put_along_axis(selected, indices, True, axis=-1)
        keep = selected | selected.swapaxes(-1, -2)
        out[n] = np.where(keep, matrices, 0)
    return out[0] if f.ndim == 3 else out

