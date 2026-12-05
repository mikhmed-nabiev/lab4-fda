"""Integer and fractional circuit fitting with public excitation."""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from src.forecasting.full.fitting.common import (
    Fit,
    error,
    filled,
    responses,
    uncertainty,
)
from src.observations import Observation
from src.physics import circuits


def rlc(o: Observation, bits: tuple[int, ...], warm: dict | None = None) -> Fit:
    """Fit integer or fractional memory circuit with optional resistance."""
    t = o.supports["s0"].coordinates[0]
    u = filled(o.blocks[0])
    b = responses(o)[0]
    y = filled(b)
    cut = int(0.65 * len(t))
    frac, res = bits
    _, td = circuits.references()
    h = t[1] - t[0]
    w = circuits.REFERENCE_OMEGA
    size = len(t)

    # Use the existing accelerated GL inversion, with public measured voltage.
    def decode(z):
        L, C = np.exp(z[:2])
        R = np.exp(z[2]) if res else 0.0
        alpha, beta = z[2 + res :] if frac else (1.0, 1.0)
        p = {
            "Lf" if frac else "L": float(L * w ** (1 - beta)),
            "Q" if frac else "C": float(C * w ** (1 - alpha)),
        }
        if res:
            p["R"] = float(R)
        if frac:
            p.update(alpha=float(alpha), beta=float(beta))
        return p, alpha, beta, R

    def predict(z):
        p, a, b, R = decode(z)
        k = td.gl_weights(b, size) * p.get("Lf", p.get("L")) * h ** (
            -b
        ) + td.gl_weights(-a, size) * h**a / p.get("Q", p.get("C"))
        k[0] += R
        k0 = k[0]
        k /= k0
        g = np.ones(1)
        while len(g) < size:
            n = min(2 * len(g), size)
            r = -fftconvolve(k[:n], g)[:n]
            r[0] += 2
            g = fftconvolve(g, r)[:n]
        v = u.copy()
        v[0] = 0.0
        pred = fftconvolve(g, v / k0)[:size]
        pred[0] = 0.0
        if not np.isfinite(pred).all():
            raise ValueError("unstable GL inversion")
        return pred

    lo = (
        list(np.log([0.00015, 0.15e-6]))
        + ([np.log(0.001)] if res else [])
        + ([0.65, 0.65] if frac else [])
    )
    hi = (
        list(np.log([0.006, 6e-6]))
        + ([np.log(60.0)] if res else [])
        + ([1.0, 1.0] if frac else [])
    )
    z0 = (
        list(np.log([0.001, 1e-6]))
        + ([np.log(10.0)] if res else [])
        + ([0.9, 0.9] if frac else [])
    )
    if warm:
        a, beta = warm.get("alpha", 1.0), warm.get("beta", 1.0)
        z0[0] = np.log(
            warm.get("L", warm.get("Lf", 0.001 * w ** (1 - beta)))
            / (w ** (1 - beta) if "Lf" in warm else 1.0)
        )
        z0[1] = np.log(
            warm.get("C", warm.get("Q", 1e-6 * w ** (1 - a)))
            / (w ** (1 - a) if "Q" in warm else 1.0)
        )
        if res:
            z0[2] = np.log(max(warm.get("R", 10.0), 0.001))
        if frac:
            z0[-2:] = [a, beta]
    m = np.ones(size, bool) if b.mask is None else b.mask
    idx = np.flatnonzero(m[:cut])[:: max(1, cut // 400)]
    scale = max(np.linalg.norm(y[idx]), 1e-12)

    def residual(z):
        return (predict(z)[idx] - y[idx]) / scale

    f = least_squares(
        residual,
        np.clip(z0, lo, hi),
        bounds=(lo, hi),
        max_nfev=24,
        ftol=1e-6,
        xtol=1e-6,
    )
    p, *_ = decode(f.x)
    pred = predict(f.x)
    internal, rank, cond = uncertainty(f.jac, f.fun, list(range(len(f.x))))
    sd = {k: None for k in p}
    if res and internal[2] is not None:
        sd["R"] = p["R"] * internal[2]
    return Fit(
        p,
        sd,
        error([b], [pred], slice(cut, None)),
        float(np.dot(f.fun, f.fun)),
        rank,
        cond,
        bool(np.isfinite(pred).all()),
        [pred],
        f"GL public-grid; optimizer converged={f.success}",
    )
