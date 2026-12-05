"""Euler and Navier–Stokes parameter fitting on public fields."""

import numpy as np

from src.forecasting.full.fitting.common import (
    Fit,
    error,
    filled,
    linfit,
    responses,
)
from src.forecasting.full.fitting.waves import spectral
from src.observations import Observation
from src.physics import constrained, coupled
from src.physics import fit_adapters as pm


def euler(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Fit pressure closure and reconstruct measured conservative fields."""
    axes = o.supports["s0"].coordinates
    t, x, y = axes
    blocks = responses(o)
    q = np.concatenate(
        [
            filled(blocks[0])[..., None],
            filled(blocks[1]),
            filled(blocks[2])[..., None],
        ],
        -1,
    )
    cut = int(0.65 * len(t))
    if np.min(q[..., 0]) <= 0:
        raise ValueError("nonpositive public density")
    mid = "M06" if bits[0] else "M15"
    qq = q[:cut]

    def diff(flux: np.ndarray) -> np.ndarray:
        return np.gradient(flux[..., 0], x, axis=1) + np.gradient(
            flux[..., 1], y, axis=2
        )

    f0 = pm.euler_flux(mid, qq, 1.0)[0]
    f1 = pm.euler_flux(mid, qq, 2.0)[0]
    sl = (slice(1, -1), slice(2, -2), slice(2, -2))
    A = diff(f1 - f0)[sl][..., 1:]
    Y = (-np.gradient(qq, t[:cut], axis=0) - diff(f0))[sl][..., 1:]
    scale = np.maximum(np.sqrt(np.mean(Y**2, axis=(0, 1, 2))), 1e-8)
    p, sd, r, c, err = linfit(
        (A / scale)[..., None], Y / scale, ["gamma_minus_one"], (0.05, 1.0)
    )
    gamma = 1 + p["gamma_minus_one"]
    rho, m, E = q[0, ..., 0], q[0, ..., 1:3], q[0, ..., 3]
    v = m / rho[..., None]
    pressure = (gamma - 1) * (
        E - (0.5 * np.sum(m * m, -1) / rho if bits[0] else 0.0)
    )
    prim = np.concatenate(
        (rho[..., None], v, np.zeros_like(rho[..., None]), pressure[..., None]),
        -1,
    )[:, :, None, :]
    _, solver, ctrl = coupled.reference_modules()
    spacing = (x[1] - x[0], y[1] - y[0], 1.0)
    if bits[0]:
        z = solver.primitive_to_conservative(
            solver.EulerSolver(gamma=gamma, cfl=0.4).solve(prim, t, spacing),
            gamma,
        )
    else:
        z = ctrl.solve_pressure_control(prim, t, spacing, gamma, cfl=0.4)
    z = z[:, :, :, 0, :]
    pred = [z[..., 0], z[..., 1:3], z[..., 4]]
    return Fit(
        {"gamma": gamma},
        {"gamma": sd["gamma_minus_one"]},
        error(blocks, pred, slice(cut, None)),
        err,
        r,
        c,
        True,
        pred,
        "flux residual fit; original public-grid finite-volume rollout",
    )


def navier_stokes(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Estimate viscosity and reconstruct the velocity with spectral evolution."""
    axes = o.supports["s0"].coordinates
    t, x, y = axes
    b = responses(o)[0]
    u = filled(b)
    cut = int(0.65 * len(t))
    w = spectral(u[..., 0], axes, 2) - spectral(u[..., 1], axes, 1)
    # Sign convention matches the original solver (negative physical curl).
    s = slice(1, cut - 1)
    lap = spectral(w, axes, 1, 2) + spectral(w, axes, 2, 2)
    adv = u[..., 0] * spectral(w, axes, 1) + u[..., 1] * spectral(w, axes, 2)
    p, sd, r, c, err = linfit(
        lap[s][..., None],
        (np.gradient(w, t, axis=0) + adv)[s],
        ["nu"],
        (0.001, 0.5),
    )
    solver = pm.pilots._load_file(
        constrained.NS_SOURCE / "all_solvers.py", "_lab4_ns_spectral"
    )
    d = solver.solve_scipy(x, y, t, w[0], p["nu"])
    pred = np.stack((d["u"], d["v"]), -1)
    if len(pred) != len(t):
        raise ValueError("short NS rollout")
    return Fit(
        p,
        sd,
        error([b], [pred], slice(cut, None)),
        err,
        r,
        c,
        True,
        [pred],
        "vorticity residual, original spectral solver; pressure latent",
    )
