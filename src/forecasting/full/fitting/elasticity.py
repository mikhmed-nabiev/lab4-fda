"""Constitutive and plane-strain force-balance fitting."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from src.forecasting.full.fitting.common import (
    Fit,
    error,
    filled,
    linfit,
    responses,
)
from src.observations import Observation
from src.physics import constitutive


def yeoh(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Fit homogeneous stress with optional quadratic strain energy."""
    x = o.supports["s0"].coordinates[:, 0]
    b = responses(o)[0]
    y = filled(b)
    cut = max(5, int(0.65 * len(x)))
    s = x * x + 2 / x - 3
    d = 2 * x - 2 / x**2
    names = ["C10", "C20"] if bits[0] else ["C10"]
    A = np.column_stack((d, 2 * s * d))[:, : len(names)]
    m = np.ones(len(x), bool) if b.mask is None else b.mask
    p, sd, r, c, err = linfit(A[:cut][m[:cut]], y[:cut][m[:cut]], names)
    pred = A @ list(p.values())
    return Fit(
        p,
        sd,
        error([b], [pred], slice(cut, None)),
        err,
        r,
        c,
        True,
        [pred],
        "closed-form nominal stress",
    )


def plate(
    o: Observation,
    bits: tuple[int, ...],
    warm: dict | None = None,
    *,
    isolate_suffix: bool = False,
) -> Fit:
    """Fit plate constitutive coefficients using measured-displacement force balance."""
    mid = "M18" if bits[1] else "M17" if bits[0] else "M09"
    d = o.supports["s0"]
    coords = d.coordinates
    conn = d.connectivity
    loads = np.unique(coords[:, 0])
    n = len(coords) // len(loads)
    e = len(conn) // len(loads)
    cut = len(loads) - 1

    def load_values(block, samples):
        if not isolate_suffix:
            return filled(block)
        values = []
        for sl in (slice(None, cut * samples), slice(cut * samples, None)):
            mask = block.mask[sl] if block.mask is not None else None
            values.append(
                filled(replace(block, values=block.values[sl], mask=mask))
            )
        return np.concatenate(values)

    u = load_values(o.blocks[0], n)
    R = load_values(o.blocks[1], 4)
    codes = o.blocks[2].values
    known = o.blocks[3].values
    u = np.where(codes != 0, known, u)
    geometry = []
    rhs = []
    for i in range(len(loads)):
        sl = slice(i * n, (i + 1) * n)
        el = conn[i * e : (i + 1) * e] - i * n
        grad, area = constitutive.mesh_geometry(coords[sl, 1:], el)
        F = np.broadcast_to(np.eye(3), (e, 3, 3)).copy()
        F[:, :2, :2] += np.einsum("eai,eaj->eij", u[sl][el], grad)
        bc = codes[sl]
        rr = R[4 * i : 4 * i + 4]
        scale = max(np.linalg.norm(rr), 1e-8)
        geometry.append((F, grad, area, el, bc, scale))
        rhs.append(np.r_[np.zeros((bc == 0).sum()), rr] / scale)

    def forces(p, data):
        rows = []
        for F, grad, area, el, bc, scale in data:
            P, *_ = constitutive.analytic_stress(mid, F, p)
            f = np.zeros((n, 2))
            np.add.at(
                f,
                el.ravel(),
                (
                    area[:, None, None]
                    * np.einsum("eij,eaj->eai", P[:, :2, :2], grad)
                ).reshape(-1, 2),
            )
            rows.append(
                np.r_[f[bc == 0], [f[bc == k].sum() for k in range(1, 5)]]
                / scale
            )
        return rows

    names = (
        ["mu", "D1"]
        if mid == "M18"
        else ["C10", "C01", "D1"]
        if mid == "M17"
        else ["C10", "D1"]
    )

    def profile(j):
        v = []
        for k in names:
            p = {name: float(name == k) for name in names}
            p["J_m"] = j
            v.append(forces(p, geometry[:cut] if isolate_suffix else geometry))
        A = np.column_stack([np.concatenate(a[:cut]) for a in v])
        Y = np.concatenate(rhs[:cut])
        p, sd, r, c, err = linfit(A, Y, names)
        return p, sd, r, c, err

    j = 100.0
    if mid == "M18":
        bound_data = geometry[:cut] if isolate_suffix else geometry
        if any(np.min(np.linalg.det(F)) <= 0 for F, *_ in bound_data):
            raise ValueError("Inverted element")
        minj = max(
            5.0,
            1.01
            * max(
                float(
                    np.max(
                        np.sum(F * F, axis=(1, 2))
                        * np.linalg.det(F) ** (-2 / 3)
                        - 3
                    )
                )
                for F, *_ in bound_data
            ),
        )
        j = float(
            np.exp(
                minimize_scalar(
                    lambda z: profile(np.exp(z))[-1],
                    bounds=(np.log(minj), np.log(max(2000.0, minj * 2))),
                    method="bounded",
                    options={"maxiter": 10},
                ).x
            )
        )
    p, sd, r, c, err = profile(j)
    if mid == "M18":
        p["J_m"] = j
        sd["J_m"] = None
    note = "force balance on measured displacement only; no forward FEM reconstruction"
    try:
        residual = forces(p, geometry[-1:])[0] - rhs[-1]
        score = float(
            np.dot(residual, residual) / max(np.dot(rhs[-1], rhs[-1]), 1e-12)
        )
    except ValueError as exc:
        if not isolate_suffix:
            raise
        score = None
        note = f"held-out force balance unavailable ({exc})"
    return Fit(
        p,
        sd,
        None,
        score,
        r,
        c,
        True,
        None,
        note,
    )


def plate_forward_example(
    o: Observation, bits: tuple[int, ...], parameters: dict
) -> dict:
    """Independent final-load FEM reconstruction from public mesh/boundary only.

    This expensive solve is used for a representative diagnostic, not the
    exhaustive candidate-fitting benchmark.
    """
    data, _, _, _, scenarios = constitutive.references()
    d = o.supports["s0"]
    coords = d.coordinates
    loads = np.unique(coords[:, 0])
    n = len(coords) // len(loads)
    e = len(d.connectivity) // len(loads)
    xy = coords[-n:, 1:]
    el = d.connectivity[-e:] - (len(loads) - 1) * n
    grad, area = constitutive.mesh_geometry(xy, el)
    codes = o.blocks[2].values[-n:]
    prescribed = o.blocks[3].values[-n:]
    p = parameters
    if bits[1]:
        material = scenarios.gent(p["J_m"], p["mu"], p["D1"])
    elif bits[0]:
        material = scenarios.mooney_rivlin(
            p["C01"] / max(p["C10"], 1e-15), 2 * (p["C10"] + p["C01"]), p["D1"]
        )
    else:
        material = scenarios.neo_hookean(p["C10"], p["D1"])
    step = data.FieldStep(
        int(loads[-1]),
        xy,
        prescribed,
        codes,
        el,
        grad,
        area,
        np.zeros(4),
        np.zeros((n, 2)),
        np.zeros((e, 2, 2)),
        np.zeros((e, 2, 2)),
    )
    result = scenarios.fem.solve_equilibrium(
        material, material.theta, step, max_iterations=2500, tolerance=1e-7
    )
    reaction = scenarios.fem.predicted_reactions(
        material, material.theta, result.displacement, step
    )
    b = o.blocks[0]
    y = b.values[-n:]
    m = np.ones_like(y, bool) if b.mask is None else b.mask[-n:]
    u = result.displacement
    F = np.broadcast_to(np.eye(3), (e, 3, 3)).copy()
    F[:, :2, :2] += np.einsum("eai,eaj->eij", u[el], grad)
    _, J, margin = constitutive.analytic_stress(
        "M18" if bits[1] else "M17" if bits[0] else "M09", F, p
    )
    if (
        not result.success
        or result.gradient_norm > 1e-5
        or np.min(J) <= 0
        or (margin is not None and np.min(margin) <= 0)
    ):
        raise ValueError(
            f"FEM equilibrium not verified: {result.message}, force={result.gradient_norm}"
        )
    r = o.blocks[1]
    ry = r.values[-4:]
    rm = np.ones(4, bool) if r.mask is None else r.mask[-4:]
    return dict(
        displacement=u,
        reaction=reaction,
        displacement_nmse=float(
            np.sum((u[m] - y[m]) ** 2) / max(np.sum(y[m] ** 2), 1e-20)
        ),
        reaction_nmse=float(
            np.sum((reaction[rm] - ry[rm]) ** 2)
            / max(np.sum(ry[rm] ** 2), 1e-20)
        ),
        iterations=result.iterations,
        gradient_norm=result.gradient_norm,
    )
