"""Participant-level inputs for training and prediction."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graphs import ped_features


@dataclass
class Cohort:
    features: np.ndarray  # [N, 3, 90, 90] in redundancy, uniqueness, synergy order
    labels: np.ndarray | None
    ids: np.ndarray


def _check_features(features: np.ndarray) -> np.ndarray:
    if features.shape[1:] != (3, 90, 90) or features.dtype.kind not in "iuf":
        raise ValueError("features must be real-valued with shape [N, 3, 90, 90]")
    features = np.asarray(features, dtype=np.float64, order="C")
    tol = 1e-8
    roi = np.arange(90)
    for i, f in enumerate(features):
        if not np.isfinite(f).all() or f.min() < -tol or f.max() > 1 + tol:
            raise ValueError(f"Row {i} requires finite binary PED weights in [0, 1] bits")
        if np.abs(f[:, roi, roi]).max() > tol:
            raise ValueError(f"Row {i} must have zero diagonals")
        transpose = f.swapaxes(-1, -2)
        if np.abs(f - transpose).max() > tol:
            raise ValueError(f"Row {i} must have symmetric PED matrices")
        # Canonicalize floating-point noise before ranking neighbors.
        f[:] = 0.5 * f + 0.5 * transpose
        np.clip(f, 0, 1, out=f)
        f[:, roi, roi] = 0
    return features


def _from_series(series: np.ndarray, lengths: np.ndarray | None) -> np.ndarray:
    if series.ndim != 3 or series.shape[2] != 90 or series.dtype.kind not in "biuf":
        raise ValueError("series must be real-valued with shape [N, T, 90]")
    n, t, _ = series.shape
    if lengths is None:
        lengths = np.full(n, t)
    if (
        lengths.shape != (n,)
        or lengths.dtype.kind not in "iu"
        or (lengths < 2).any()
        or (lengths > t).any()
    ):
        raise ValueError("lengths must contain N integers between 2 and T")
    features = np.empty((n, 3, 90, 90), dtype=np.float64)
    for i, length in enumerate(lengths):
        # Remove padding before estimating each regional mean and joint distribution.
        features[i] = ped_features(series[i, :length])
    return features


def _participant_ids(ids: np.ndarray | None, n: int) -> np.ndarray:
    if ids is None:
        return np.arange(n).astype(str)
    if ids.shape != (n,) or ids.dtype.kind not in "iuUS":
        raise ValueError("ids must contain N integers or strings")
    ids = np.char.decode(ids, "utf-8") if ids.dtype.kind == "S" else ids.astype(str)
    if any(not s or s.strip() != s or not s.isprintable() for s in ids):
        raise ValueError("ids must be nonempty, printable, and free of outer whitespace")
    if np.unique(ids).size != n:
        raise ValueError("Duplicate ids detected. Use one row per participant.")
    return ids


def load_data(path: str | Path, *, require_labels: bool = True) -> Cohort:
    """Read an NPZ containing either full PED matrices or preprocessed ROI series."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected an .npz archive")
    with archive as data:
        if ("features" in data) == ("series" in data):
            raise ValueError("Provide exactly one of features or series")
        if "features" in data and "lengths" in data:
            raise ValueError("lengths only applies to series")
        x = data["features"] if "features" in data else data["series"]
        if not x.ndim or not x.shape[0]:
            raise ValueError("At least one participant is required")
        n = len(x)
        ids = _participant_ids(data.get("ids"), n)
        labels = data.get("labels")
        if labels is None:
            if require_labels:
                raise ValueError("Training requires labels")
        else:
            if (
                labels.shape != (n,)
                or labels.dtype.kind not in "iu"
                or not np.isin(labels, [0, 1]).all()
            ):
                raise ValueError("labels must contain N integers, 0 for HC or 1 for MDD")
            labels = labels.astype(np.int64, copy=False)
        if "features" in data:
            features = _check_features(x)
        else:
            features = _from_series(x, data.get("lengths"))
    return Cohort(features, labels, ids)

