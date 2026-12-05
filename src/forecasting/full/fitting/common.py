"""Shared physical-fitting types, imputation and uncertainty estimation."""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import lsq_linear

from src.observations import Observation, ObservationBlock


@dataclass
class Fit:
    """Numerical fit; missing reconstruction/error is represented by None."""

    parameters: dict[str, float] = field(default_factory=dict)
    sd: dict[str, float | None] = field(default_factory=dict)
    error: float | None = None
    residual: float | None = None
    rank: int = 0
    condition: float | None = None
    success: bool = False
    prediction: list | None = None
    note: str = ""


def filled(b: ObservationBlock) -> np.ndarray:
    """Nearest-available sample imputation on the original array index grid."""
    a = np.asarray(b.values, float)
    if b.mask is None or b.mask.all():
        return a.copy()
    if not b.mask.any():
        return np.zeros_like(a)
    # Nearest measured sample; never use the withheld clean sibling.
    return a[
        tuple(
            distance_transform_edt(
                ~b.mask, return_distances=False, return_indices=True
            )
        )
    ]


def responses(o: Observation) -> list[ObservationBlock]:
    """Return measured responses, excluding known inputs."""
    return [b for b in o.blocks if b.role == "response"]


def error(
    blocks: list[ObservationBlock], pred: list[np.ndarray], sl: slice
) -> float:
    """Compute block-average normalized squared error on available samples."""
    out = []
    for b, v in zip(blocks, pred):
        y = np.asarray(b.values)[sl]
        p = np.asarray(v)[sl]
        m = np.ones_like(y, bool) if b.mask is None else b.mask[sl]
        out.append(np.sum((p[m] - y[m]) ** 2) / max(np.sum(y[m] ** 2), 1e-20))
    return float(np.mean(out))


def uncertainty(
    J: np.ndarray, r: np.ndarray, names: list[str]
) -> tuple[dict, int, float | None]:
    """Estimate local standard deviations, rank and scaled design condition."""
    J = np.asarray(J)
    r = np.asarray(r).ravel()
    scl = np.maximum(np.linalg.norm(J, axis=0), 1e-20)
    a = J / scl
    s = np.linalg.svd(a, compute_uv=False)
    rank = int(np.sum(s > max(s[0] * 1e-6, 1e-12)))
    cond = float(s[0] / s[-1]) if rank == len(names) else None
    sd = {k: None for k in names}
    if cond is not None and cond < 1e4 and len(r) > len(names):
        cov = (
            np.linalg.pinv(J.T @ J, rcond=1e-12)
            * np.dot(r, r)
            / max(1, len(r) - len(names))
        )
        sd = dict(
            zip(
                names,
                np.maximum(
                    np.sqrt(np.maximum(cov.diagonal(), 0)), 1e-10
                ).tolist(),
            )
        )
    return sd, rank, cond


def linfit(
    A: np.ndarray, y: np.ndarray, names: list[str], bounds: tuple = (0, np.inf)
) -> tuple:
    """Scaled bounded linear least squares with approximate uncertainty."""
    A = np.asarray(A).reshape(-1, len(names))
    y = np.asarray(y).ravel()
    norm = max(np.linalg.norm(y), 1e-20)
    scale = np.maximum(np.linalg.norm(A, axis=0), 1e-20)
    lo, hi = [np.broadcast_to(v, len(names)) * scale for v in bounds]
    f = lsq_linear(A / scale, y, bounds=(lo, hi), max_iter=60)
    p = f.x / scale
    r = A @ p - y
    sd, rank, cond = uncertainty(A, r, names)
    return (
        dict(zip(names, p.tolist())),
        sd,
        rank,
        cond,
        float(np.dot(r, r) / norm**2),
    )
