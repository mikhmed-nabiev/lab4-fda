"""Randomized, matched adapters for the Step 6.3 preflight.

The original pilot builders are intentionally unchanged. The functions here
reuse their graph constructors and validators and the original source solvers.
"""

from dataclasses import dataclass, replace
from time import perf_counter

import mpmath as mp
import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.signal import fftconvolve
from scipy.special import binom

from src.graph import require
from src.observations import Domain, Observation, ObservationBlock
from src.physics import (
    circuits,
    constitutive,
    constrained,
    coupled,
    pilots,
)

COHORTS = {
    "scalar": ("M01", "M02", "M03", "M03_zero"),
    "acoustics": ("M04", "M05"),
    "euler": ("M06", "M15"),
    "ns": ("M07",),
    "maxwell": ("M08",),
    "plate": ("M09", "M17", "M18"),
    "yeoh": ("M10", "M10_linear"),
    "rlc": ("M11", "M12", "M11_zero", "M12_zero"),
}
DIFFICULTIES = ("representative", "weak", "challenging")


def relative(a, b):
    return float(
        np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-30)
    )


def uniform(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def draw_config(cohort, difficulty, rng):
    """One private design draw shared by all members of a cohort."""
    i = DIFFICULTIES.index(difficulty)

    def u(a, b):
        return uniform(rng, a, b)

    def logu(a, b):
        return float(np.exp(u(np.log(a), np.log(b))))

    n, nt = ((24, 33), (24, 33), (32, 49))[i]
    c = dict(n=n, nt=nt, category=difficulty)
    if cohort == "scalar":
        modes = [(1, 1)] if i == 1 else [(1, 1), (2, 1), (1, 2), (3, 2)]
        if i != 1:
            modes = [modes[j] for j in rng.permutation(len(modes))]
        a = rng.normal(size=len(modes)) / np.array(
            [np.hypot(*m) for m in modes]
        )
        a *= u(0.7, 1.3) / np.linalg.norm(a)
        c.update(
            modes=modes,
            amplitudes=a.tolist(),
            velocity=(
                np.zeros_like(a) if i == 1 else rng.normal(0, 0.6, len(a))
            ).tolist(),
            lx=u(0.8, 1.2),
            ly=u(0.8, 1.2),
            T=(u(0.8, 1.1) if i < 2 else u(1.2, 1.4)),
            c=u(0.65, 1.35),
            gamma=([u(0.15, 0.6), u(0.03, 0.05), u(0.85, 1.0)][i]),
            alpha=([logu(0.02, 0.06), logu(0.015, 0.03), u(0.07, 0.08)][i]),
            beta=([u(0.12, 0.4), u(0.02, 0.04), u(0.4, 0.5)][i]),
        )
    elif cohort == "acoustics":
        c.update(
            T=[u(0.55, 0.7), u(0.4, 0.45), u(0.72, 0.8)][i],
            rho0=u(0.8, 1.2),
            K0=u(0.7, 1.4),
            ar=u(0.05, 0.25),
            ak=u(0.05, 0.25),
            epsilon=[u(0.15, 0.25), u(0.05, 0.07), u(0.30, 0.35)][i],
            frequency=[u(1.3, 2.0), u(0.8, 1.0), u(2.2, 2.5)][i],
            phase=u(0, 2 * np.pi),
            modes=(rng.integers(1, 4, 4)).tolist(),
            phases=rng.uniform(0, 2 * np.pi, 6).tolist(),
            p_amp=u(0.12, 0.28),
            v_amp=u(0.05, 0.15),
        )
    elif cohort == "euler":
        c.update(
            n=32,
            T=[u(0.09, 0.12), u(0.08, 0.1), u(0.15, 0.18)][i],
            gamma=[u(1.35, 1.55), u(1.3, 1.5), u(1.60, 1.65)][i],
            rho0=u(0.85, 1.15),
            p0=u(0.85, 1.15),
            amp=[u(0.06, 0.12), u(0.05, 0.08), u(0.16, 0.20)][i],
            mach=[u(0.3, 0.45), u(0.03, 0.08), u(0.55, 0.65)][i],
            phase=rng.uniform(0, 2 * np.pi, 4).tolist(),
            k=1 if i < 2 else 2,
        )
    elif cohort == "ns":
        modes = [(1, 1)] if i == 1 else [(1, 1), (2, 1), (1, -2), (3, 1)]
        c.update(
            T=[u(0.5, 0.7), u(0.4, 0.5), u(0.85, 1.0)][i],
            nu=[logu(0.06, 0.12), logu(0.1, 0.2), u(0.03, 0.04)][i],
            speed=[u(0.7, 1.0), u(0.4, 0.6), u(1.1, 1.2)][i],
            modes=modes,
            coefficients=rng.uniform(0.3, 1, len(modes)).tolist(),
            phases=rng.uniform(0, 2 * np.pi, len(modes)).tolist(),
        )
    elif cohort == "maxwell":
        modes = (
            [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
            if i == 1
            else [(1, 0, 0), (0, 1, 1), (1, 1, 1), (1, 0, -1)]
        )
        polar = []
        for k in modes:
            a = rng.normal(size=3)
            k = np.asarray(k)
            a -= k * np.dot(k, a) / np.dot(k, k)
            a /= np.linalg.norm(a)
            polar.append(a.tolist())
        c.update(
            n=12 if i < 2 else 16,
            nt=17 if i < 2 else 25,
            length=u(0.02, 0.04),
            duration_factor=[u(0.8, 1.1), u(0.8, 0.9), u(1.3, 1.5)][i],
            epsilon=[u(3, 5), u(5, 6), u(2, 2.3)][i],
            modes=modes,
            polarizations=polar,
            amplitudes=rng.uniform(0.2, 1, len(modes)).tolist(),
            phases=rng.uniform(0, 2 * np.pi, len(modes)).tolist(),
            directions=rng.choice([-1, 1], len(modes)).tolist(),
        )
        c["initial_epsilon"] = c["epsilon"]
    elif cohort == "plate":
        c.update(
            mu=[logu(0.8, 1.3), logu(0.6, 0.9), u(1.45, 1.6)][i],
            D1=logu(1.0, 3.0),
            kappa=[u(0.3, 0.8), u(0.1, 0.15), u(1.2, 1.5)][i],
            J_m=[u(30, 60), u(85, 100), u(15, 18)][i],
            top=[u(0.8, 1.0), u(0.6, 0.7), u(1.1, 1.2)][i],
            ratio=[u(0.45, 0.7), u(0.25, 0.4), u(0.85, 1.0)][i],
        )
    elif cohort == "yeoh":
        c.update(
            C10=logu(0.1, 0.4),
            ratio=[u(0.07, 0.14), u(0.01, 0.03), u(0.20, 0.25)][i],
            upper=[u(2.3, 2.8), u(1.1, 1.3), u(2.8, 3.0)][i],
            count=30 if i < 2 else 60,
        )
    elif cohort == "rlc":
        c.update(
            R=logu(5, 20),
            L=logu(0.0005, 0.002),
            C=logu(0.5e-6, 2e-6),
            alpha=[u(0.8, 0.9), u(0.985, 0.999), u(0.75, 0.79)][i],
            beta=[u(0.8, 0.9), u(0.98, 0.999), u(0.75, 0.79)][i],
            T=[u(0.5e-3, 0.65e-3), u(0.45e-3, 0.55e-3), u(0.68e-3, 0.75e-3)][i],
            amplitude=u(0.5, 1.5),
            protocol=("multisine", "step", "pulse")[i],
            frequencies=[u(0.5, 0.8), u(1.5, 2.0)],
            mix=u(0.3, 0.7),
            intervals=1600 if i < 2 else 3200,
        )
    else:
        raise ValueError(cohort)
    return c


@dataclass
class Generated:
    observation: Observation
    graph: object
    parameters: dict
    bindings: dict
    metrics: dict
    gates: dict
    generation_seconds: float
    validation_seconds: float


def result(obs, graph, params, bindings, metrics, gates, started, generated):
    return Generated(
        obs,
        graph,
        params,
        bindings,
        metrics,
        gates,
        generated - started,
        perf_counter() - generated,
    )


def grid_obs(
    axes, fields, *, names=("t", "x", "y"), units=None, location="vertex"
):
    d = Domain(
        "grid",
        names,
        units or ("normalized",) * len(axes),
        axes,
        location=location,
    )
    blocks = []
    bindings = {}
    for i, (name, a) in enumerate(fields.items()):
        q = f"q{i}"
        shape = a.shape[len(axes) :]
        blocks.append(
            ObservationBlock(
                q,
                "vector field" if shape else "scalar field",
                "normalized",
                "response",
                "s0",
                shape,
                a,
            )
        )
        bindings[q] = name
    return Observation("pending", {"s0": d}, blocks), bindings


def scalar_exact(model, t, eig, a, v, params):
    if model.startswith("M03"):
        return a * np.exp(
            -t[:, None] * (params["alpha"] * eig + params.get("beta", 0.0))
        )
    g = params.get("gamma", 0.0)
    w = np.sqrt(params["c"] ** 2 * eig - g * g + 0j)
    return (
        np.exp(-g * t[:, None])
        * (
            a * np.cos(t[:, None] * w)
            + (v + g * a) / w * np.sin(t[:, None] * w)
        )
    ).real


def scalar(model, c):
    start = perf_counter()
    modal, *_ = pilots.generators()
    modes = modal.RectModes(
        modes=tuple(map(tuple, c["modes"])), lx=c["lx"], ly=c["ly"]
    )
    a, v = np.asarray(c["amplitudes"]), np.asarray(c["velocity"])
    mid = model.split("_")[0]
    params = {"c": c["c"]} if mid != "M03" else {"alpha": c["alpha"]}
    if mid == "M02":
        params["gamma"] = c["gamma"]
    if model == "M03":
        params["beta"] = c["beta"]
    graph = pilots.pilot_graph(mid, reduced=model.endswith("_zero"))
    # Independent fine sample for validation, then exact nested public points.
    t = np.linspace(0, c["T"], 4 * (c["nt"] - 1) + 1)
    x = np.linspace(0, c["lx"], 4 * (c["n"] - 1) + 1)
    # Construct the second axis from its own endpoint; multiplying by a ratio
    # can round the last vertex outside the original rectangular modal domain.
    y = np.linspace(0, c["ly"], len(x))
    if mid == "M03":
        amps = modal.solve_heat(
            t, modes, a, alpha=params["alpha"], beta=params.get("beta", 0.0)
        )
    else:
        amps, _ = modal.solve_membrane(
            t,
            modes,
            a,
            velocity=v,
            c=params["c"],
            gamma=params.get("gamma", 0.0),
        )
    pts = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    u = modal.reconstruct(amps, modes, pts).reshape(len(t), len(x), len(y))
    field = "T" if mid == "M03" else "u"
    obs, bindings = grid_obs(
        (t[::4], x[::4], y[::4]), {field: u[::4, ::4, ::4].copy()}
    )
    end = perf_counter()
    exact = scalar_exact(mid, t, modes.eigenvalues, a, v, params)
    err = relative(amps, exact)
    residual = pilots.equation_residual(graph, u, params, (t, x, y))
    metrics = dict(
        analytic_error=err, equation_residual=residual, numerical_error=err
    )
    return result(
        obs,
        graph,
        params,
        bindings,
        metrics,
        dict(analytic=err < 1e-7, equation=residual < 0.01),
        start,
        end,
    )


def acoustic_at(model, c, n, nt):
    t = np.linspace(0, c["T"], nt)
    x = np.arange(n) / n
    X, Y = np.meshgrid(2 * np.pi * x, 2 * np.pi * x, indexing="ij")
    k = c["modes"]
    ph = c["phases"]
    mph = c.get("material_phases", ph[:3])
    rho = c["rho0"] * (
        1 + c["ar"] * np.cos(k[0] * X + mph[0]) * np.sin(k[1] * Y + mph[1])
    )
    K = c["K0"] * (1 + c["ak"] * np.sin(k[2] * X + k[3] * Y + mph[2]))
    p0 = 0.7 + c["p_amp"] * (np.cos(X + ph[3]) + 0.5 * np.sin(2 * Y + ph[4]))
    v0 = c["v_amp"] * np.stack((np.sin(Y + ph[5]), np.cos(X + Y + ph[0])), -1)
    modulation, _, _ = coupled.reference_modules()
    solver = modulation.ModulatedCompressibilitySolver(
        grid=(n, n),
        bounds=(0.0, 1.0, 0.0, 1.0),
        boundary_conditions=((2, 2), (2, 2)),
        amplitude=c["epsilon"] if model == "M05" else 0.0,
        frequency=c["frequency"],
        phase=c["phase"],
    )
    wave = 2 * np.pi * np.fft.fftfreq(n, 1 / n)

    def derivative(a, axis):
        k = wave[:, None] if axis == 0 else wave[None, :]
        return np.fft.ifft(1j * k * np.fft.fft(a, axis=axis), axis=axis).real

    def rhs(time, flat):
        p, u, v = flat.reshape(3, n, n)
        b = solver.modulation(time)
        rate = solver.modulation_rate(time)
        return np.stack(
            (
                -K / b * (derivative(u, 0) + derivative(v, 1)) - rate / b * p,
                -derivative(p, 0) / rho,
                -derivative(p, 1) / rho,
            )
        ).ravel()

    sol = solve_ivp(
        rhs,
        (0, t[-1]),
        np.stack((p0, v0[..., 0], v0[..., 1])).ravel(),
        t_eval=t,
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    require(sol.success, sol.message)
    q = sol.y.T.reshape(nt, 3, n, n)
    support = Domain("grid", ("x", "y"), ("normalized",) * 2, (x, x))
    params = {
        name: {"support": support.to_dict(), "values": a.tolist()}
        for name, a in (("rho", rho), ("K", K))
    }
    if model == "M05":
        params.update(
            epsilon=c["epsilon"], frequency=c["frequency"], phase=c["phase"]
        )
    return (t, x, x), {"p": q[:, 0], "v": np.moveaxis(q[:, 1:], 1, -1)}, params


def acoustics(model, c):
    start = perf_counter()
    n = c["n"]
    nt = 4 * (c["nt"] - 1) + 1
    axes, f, p = acoustic_at(model, c, 3 * n, nt)
    public = {k: v[::4, ::3, ::3].copy() for k, v in f.items()}
    # Store material samples on the public coordinates, not fine-grid arrays.
    support = Domain(
        "grid", ("x", "y"), ("normalized",) * 2, (axes[1][::3], axes[2][::3])
    )
    pp = {
        k: (
            {
                "support": support.to_dict(),
                "values": np.asarray(v["values"])[::3, ::3].tolist(),
            }
            if isinstance(v, dict)
            else v
        )
        for k, v in p.items()
    }
    obs, bindings = grid_obs((axes[0][::4], axes[1][::3], axes[2][::3]), public)
    end = perf_counter()
    ax2, f2, _ = acoustic_at(model, c, 2 * n, nt)
    err = max(relative(public[k], f2[k][::4, ::2, ::2]) for k in public)
    graph = coupled.coupled_graph(model)
    residual = coupled.residuals(graph, f, p, axes)
    positivity = min(float(np.min(p[k]["values"])) for k in ("rho", "K"))
    metrics = dict(
        equation_residuals=residual,
        refinement_error=err,
        numerical_error=err,
        minimum_material=positivity,
        minimum_b=1 - c["epsilon"] if model == "M05" else 1.0,
    )
    return result(
        obs,
        graph,
        pp,
        bindings,
        metrics,
        dict(
            material=positivity > 0,
            equation=max(residual) < 0.01,
            refinement=err < 0.01,
        ),
        start,
        end,
    )


def euler_initial(c, n):
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(2 * np.pi * x, 2 * np.pi * x, indexing="ij")
    k = c["k"]
    a = c["amp"]
    ph = c["phase"]
    rho = c["rho0"] * (1 + a * np.sin(k * X + ph[0]) * np.cos(Y + ph[1]))
    p = c["p0"] * (1 + a * np.cos(X + k * Y + ph[2]))
    initial_gamma = c.get("initial_gamma", c["gamma"])
    speed = c["mach"] * np.sqrt(initial_gamma * c["p0"] / c["rho0"])
    variation = c.get("velocity_variation", 0.2)
    vph = c.get("velocity_phases", [ph[0], ph[3]])
    v = speed * np.stack(
        (
            0.8 + variation * np.sin(Y + vph[0]),
            0.6 + variation * np.cos(k * X + vph[1]),
        ),
        -1,
    )
    E = p / (initial_gamma - 1) + 0.5 * rho * np.sum(v * v, axis=-1)
    return x, np.stack((rho, rho * v[..., 0], rho * v[..., 1], E), -1)


def euler_at(model, c, n, t, initial=None):
    _, euler, ctrl = coupled.reference_modules()
    x, q = euler_initial(c, n)
    if initial is not None:
        q = initial
    rho, m, E = q[..., 0], q[..., 1:3], q[..., 3]
    vel = m / rho[..., None]
    p = (c["gamma"] - 1) * (
        E - (0.5 * np.sum(m * m, -1) / rho if model == "M06" else 0.0)
    )
    prim = np.concatenate(
        (rho[..., None], vel, np.zeros_like(rho[..., None]), p[..., None]), -1
    )[:, :, None, :]
    if model == "M06":
        out = euler.EulerSolver(gamma=c["gamma"], cfl=0.4).solve(
            prim, t, (1 / n, 1 / n, 1.0)
        )
        out = euler.primitive_to_conservative(out, c["gamma"])
    else:
        out = ctrl.solve_pressure_control(
            prim, t, (1 / n, 1 / n, 1.0), c["gamma"], cfl=0.4
        )
    return out[:, :, :, 0, :][..., [0, 1, 2, 4]]


def euler_flux(model, q, gamma):
    rho, m, E = q[..., 0], q[..., 1:3], q[..., 3]
    v = m / rho[..., None]
    p = (gamma - 1) * (
        E - (0.5 * np.sum(m * m, -1) / rho if model == "M06" else 0.0)
    )
    f = q[..., :, None] * v[..., None, :]
    f[..., 1, 0] += p
    f[..., 2, 1] += p
    f[..., 3, :] += p[..., None] * v
    return f, p, v


def weak_euler(model, q, t, gamma):
    """Physical flux weak balance, including a global boundary-flux test.

    Scale by RMS spatial flux-gradient activity integrated over time; using
    changes in an individual nearly stationary moment is ill-conditioned.
    """
    n = q.shape[1]
    h = 1 / n
    f, p, v = euler_flux(model, q, gamma)
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    scale = np.sqrt(
        np.mean(
            (
                np.gradient(f[..., 0], h, axis=1)
                + np.gradient(f[..., 1], h, axis=2)
            )
            ** 2,
            axis=(0, 1, 2),
        )
    ) * (t[-1] - t[0])
    errors = []
    for k, mode_y in ((1, 1), (2, 1), (1, 2)):
        # phi, grad(phi) analytic; boundary term zero for these test functions.
        phi = np.sin(k * np.pi * X) * np.sin(mode_y * np.pi * Y)
        dx = k * np.pi * np.cos(k * np.pi * X) * np.sin(mode_y * np.pi * Y)
        dy = mode_y * np.pi * np.sin(k * np.pi * X) * np.cos(mode_y * np.pi * Y)
        moment = np.mean((q[-1] - q[0]) * phi[..., None], axis=(0, 1))
        flux = np.mean(
            f[..., 0] * dx[..., None] + f[..., 1] * dy[..., None], axis=(1, 2)
        )
        imbalance = moment - simpson(flux, x=t, axis=0)
        errors.append(np.abs(imbalance) / np.maximum(scale, 1e-12))
    boundary = np.mean(f[:, -1, :, :, 0] - f[:, 0, :, :, 0], axis=1) + np.mean(
        f[:, :, -1, :, 1] - f[:, :, 0, :, 1], axis=1
    )
    global_error = np.abs(
        np.mean(q[-1] - q[0], axis=(0, 1)) + simpson(boundary, x=t, axis=0)
    ) / np.maximum(scale, 1e-12)
    return float(np.max(errors)), float(np.max(global_error)), float(p.min())


def euler_step(model, c, initial):
    """Independent Rusanov one-step check on the actual conservative IC."""
    n = initial.shape[0]
    dt = 1e-6
    actual = euler_at(model, c, n, np.array([0.0, dt]), initial)[1]
    f, p, v = euler_flux(model, initial, c["gamma"])
    rho = initial[..., 0]
    g = c["gamma"]
    change = np.zeros_like(initial)
    for axis in range(2):
        a = v[..., axis]
        speed = (
            abs(a) + np.sqrt(g * p / rho)
            if model == "M06"
            else (g + 1) / 2 * abs(a)
            + np.sqrt(((g - 1) * a / 2) ** 2 + g * p / rho)
        )

        def sides(z):
            pad = [(0, 0)] * z.ndim
            pad[axis] = (1, 1)
            z = np.pad(z, pad, mode="edge")
            return np.take(z, np.arange(n + 1), axis=axis), np.take(
                z, np.arange(1, n + 2), axis=axis
            )

        L, R = sides(initial)
        fl, fr = sides(f[..., axis])
        sl, sr = sides(speed)
        face = (fl + fr - np.maximum(sl, sr)[..., None] * (R - L)) / 2
        change -= n * np.diff(face, axis=axis)
    return relative(actual - initial, dt * change)


def restrict(q, n):
    r = q.shape[1] // n
    return q.reshape(len(q), n, r, n, r, 4).mean(axis=(2, 4))


def euler(model, c):
    start = perf_counter()
    n = c["n"]
    t = np.linspace(0, c["T"], c["nt"])
    # Two grids prescribed by Step 6.3; a failed refinement is reported,
    # rather than quietly accepting a coarser threshold.
    fine = euler_at(model, c, 256, t)
    pub = restrict(fine, n)
    f = {"rho": pub[..., 0], "m": pub[..., 1:3], "E": pub[..., 3]}
    x = (np.arange(n) + 0.5) / n
    obs, bindings = grid_obs((t, x, x), f, location="cell_center")
    end = perf_counter()
    coarse = euler_at(model, c, 128, t)
    coarse_pub = restrict(coarse, n)
    errors = [
        relative(pub[..., k], coarse_pub[..., k]) for k in (0, slice(1, 3), 3)
    ]
    dynamic = [
        relative(
            pub[..., k] - pub[0, ..., k],
            coarse_pub[..., k] - coarse_pub[0, ..., k],
        )
        for k in (0, slice(1, 3), 3)
    ]
    w, b, pmin = weak_euler(model, fine, t, c["gamma"])
    wc, bc, _ = weak_euler(model, coarse, t, c["gamma"])
    step = euler_step(model, c, fine[0])
    metrics = dict(
        refinement_errors=errors,
        dynamic_refinement_errors=dynamic,
        numerical_error=max(errors),
        weak_residual=w,
        boundary_flux_residual=b,
        coarse_weak_residual=wc,
        coarse_boundary_flux_residual=bc,
        discrete_step_error=step,
        minimum_pressure=pmin,
        minimum_density=float(fine[..., 0].min()),
    )
    params = {"gamma": c["gamma"]}
    return result(
        obs,
        coupled.coupled_graph(model),
        params,
        bindings,
        metrics,
        dict(
            positive=pmin > 0 and metrics["minimum_density"] > 0,
            discrete=step < 1e-8,
            refinement=max(errors) < 0.01,
            weak=max(w, b) < 0.01,
        ),
        start,
        end,
    )


def ns_at(c, n, nt):
    previous = pilots.sys.dont_write_bytecode
    pilots.sys.dont_write_bytecode = True
    try:
        solver = pilots._load_file(
            constrained.NS_SOURCE / "all_solvers.py", "_lab4_ns_spectral"
        )
    finally:
        pilots.sys.dont_write_bytecode = previous
    x = np.arange(n) * 2 * np.pi / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    w = np.zeros((n, n))
    vx = w.copy()
    vy = w.copy()
    for (kx, ky), a, ph in zip(c["modes"], c["coefficients"], c["phases"]):
        angle = kx * X + ky * Y + ph
        w -= (kx * kx + ky * ky) * a * np.cos(angle)
        vx -= ky * a * np.sin(angle)
        vy += kx * a * np.sin(angle)
    w *= c["speed"] / np.sqrt(np.mean(vx * vx + vy * vy))
    t = np.linspace(0, c["T"], nt)
    d = solver.solve_scipy(x, x, t, w, c["nu"])
    return (t, x, x), {"u": np.stack((d["u"], d["v"]), -1)}


def ns(model, c):
    start = perf_counter()
    n = c["n"]
    nt = 4 * (c["nt"] - 1) + 1
    axes, f = ns_at(c, 3 * n, nt)
    public = f["u"][::4, ::3, ::3].copy()
    obs, bindings = grid_obs(
        (axes[0][::4], axes[1][::3], axes[2][::3]), {"u": public}
    )
    end = perf_counter()
    _, coarse = ns_at(c, 2 * n, nt)
    err = relative(public, coarse["u"][::4, ::2, ::2])
    p = {"nu": c["nu"]}
    m = constrained.diagnostics("M07", f, p, axes)
    m.update(refinement_error=err, numerical_error=err)
    return result(
        obs,
        constrained.constrained_graph("M07"),
        p,
        bindings,
        m,
        dict(
            divergence=max(m["divergence_relative_residuals"]) < 1e-3,
            equation=max(m["evolution_relative_residuals"]) < 0.01,
            vorticity=m["vorticity_relative_residual"] < 0.01,
            refinement=err < 0.01,
        ),
        start,
        end,
    )


def maxwell_at(c, n, nt):
    waves, light = constrained.maxwell_reference()
    length = c["length"]
    x = np.arange(n) * length / n
    t = np.linspace(0, c["duration_factor"] * length / light, nt)
    pts = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    E = np.zeros((nt, n, n, n, 3))
    H = np.zeros_like(E)
    ratio = np.sqrt(c["initial_epsilon"] / c["epsilon"])
    a, b = (1 + ratio) / 2, (1 - ratio) / 2
    # Reuse the original mode evaluator on isolated one-mode declarations.
    for k, p, amp, phase, direction in zip(
        c["modes"],
        c["polarizations"],
        c["amplitudes"],
        c["phases"],
        c["directions"],
    ):
        k = np.asarray(k, float)
        waves.__globals__["MODES"] = [(k, np.asarray(p), amp)]
        shifted = pts + phase * length * k / (2 * np.pi * np.dot(k, k))
        for j, time in enumerate(t):
            e1, h1 = waves(shifted, direction * time, c["epsilon"], length)
            e2, h2 = waves(shifted, -direction * time, c["epsilon"], length)
            E[j] += a * e1 + b * e2
            H[j] += direction * (a * h1 - b * h2)
    return (
        (t, x, x, x),
        {"e": E, "h": H},
        {"c": light, "epsilon_r": c["epsilon"], "mu_r": 1.0},
    )


def maxwell(model, c):
    start = perf_counter()
    axes, f, p = maxwell_at(c, c["n"], c["nt"])
    obs, bindings = grid_obs(
        axes, f, names=("t", "x", "y", "z"), units=("s", "m", "m", "m")
    )
    end = perf_counter()
    # Refine independently sampled spatial and time grid; 2x resolution.
    a2, f2, _ = maxwell_at(c, 2 * c["n"], 2 * (c["nt"] - 1) + 1)
    err = max(relative(f[k], f2[k][::2, ::2, ::2, ::2]) for k in f)
    m = constrained.diagnostics("M08", f2, p, a2)
    maxk = max(np.linalg.norm(k) for k in c["modes"])
    samples_per_period = (
        (c["nt"] - 1) * np.sqrt(c["epsilon"]) / (c["duration_factor"] * maxk)
    )
    spatial_samples = c["n"] / max(abs(x) for k in c["modes"] for x in k)
    m.update(
        numerical_error=err,
        refinement_error=err,
        samples_per_period=float(samples_per_period),
        samples_per_axis_wavelength=float(spatial_samples),
    )
    return result(
        obs,
        constrained.constrained_graph("M08"),
        p,
        bindings,
        m,
        dict(
            divergence=max(m["divergence_relative_residuals"]) < 1e-3,
            equation=max(m["evolution_relative_residuals"]) < 0.01,
            energy=m["relative_energy_drift"] < 1e-6,
            aliasing=spatial_samples >= 8 and samples_per_period >= 8,
        ),
        start,
        end,
    )


def plate(model, c):
    start = perf_counter()
    data, *_, scenarios = constitutive.references()
    templates = data.read_field_steps(
        constitutive.ELASTICITY / "data/raw/euclid_plate_hole",
        constitutive.LOADS,
    )
    templates = [
        replace(s, displacement=s.displacement * c["top"]) for s in templates
    ]
    # Source plate's right/top pull ratio is 0.5.
    scale = c["ratio"] / 0.5
    true = (
        scenarios.neo_hookean(c["mu"] / 2, c["D1"])
        if model == "M09"
        else scenarios.mooney_rivlin(
            c["kappa"], shear_modulus=c["mu"], d1=c["D1"]
        )
        if model == "M17"
        else scenarios.gent(c["J_m"], shear_modulus=c["mu"], d1=c["D1"])
    )
    params = dict(zip(true.parameter_names, true.values))
    steps = scenarios.simulate(true, templates, x_scale=scale, cache_dir=None)
    obs = constitutive.plane_observation("pending", steps)
    end = perf_counter()
    checks = []
    for s in steps:
        m, *_ = constitutive.plane_diagnostics(
            model,
            s.coordinates,
            s.connectivity,
            s.displacement,
            s.dirichlet_codes,
            s.reactions,
            params,
        )
        checks.append(m)
    # Numerical force residual is not a displacement error estimate.
    m = {
        k: (min if k.startswith("minimum") else max)(a[k] for a in checks)
        for k in checks[0]
    }
    # Repeat the last load with a perturbed free-node warm start and
    # tighter tolerance; this checks equilibrium-solver reproducibility,
    # not mesh convergence.
    final = steps[-1]
    initial = final.displacement.copy()
    free = final.dirichlet_codes == 0
    initial[free] += 1e-5 * np.sin(np.arange(free.sum()))
    repeat = scenarios.fem.solve_equilibrium(
        true,
        true.theta,
        final,
        initial_displacement=initial,
        tolerance=1e-10,
        max_iterations=10000,
    )
    repeat_r = scenarios.fem.predicted_reactions(
        true, true.theta, repeat.displacement, final
    )
    m["solver_repeat_error"] = max(
        relative(repeat.displacement, final.displacement),
        relative(repeat_r, final.reactions),
    )
    m["solver_repeat_force"] = repeat.gradient_norm
    m["numerical_error"] = None
    m["load_metrics"] = checks
    return result(
        obs,
        constitutive.constitutive_graph(model),
        params,
        {"q0": "u"},
        m,
        dict(
            domain=m["minimum_J"] > 0
            and m.get("minimum_gent_margin", 1.0) > 1e-12,
            equilibrium=m["free_force_max"] < 1e-5
            and m["free_force_relative_l2"] < 1e-4,
            reaction=m["reaction_max_error"] < 1e-8,
            derivative=m["graph_stress_max_error"] < 1e-8,
            repeated_equilibrium=m["solver_repeat_error"] < 1e-3
            and repeat.gradient_norm < 1e-5,
        ),
        start,
        end,
    )


def yeoh(model, c):
    start = perf_counter()
    data, kin, mech, models, _ = constitutive.references()
    x = np.linspace(1, c["upper"], c["count"])
    params = {"C10": c["C10"]}
    if model == "M10":
        params["C20"] = c["C10"] * c["ratio"]
    y = (
        mech.nominal_stress(
            models.yeoh_variant(2 if model == "M10" else 1),
            data.UNIAXIAL,
            kin.as_tensor(x),
            kin.as_tensor(list(params.values())),
        )
        .detach()
        .numpy()
    )
    obs = Observation(
        "pending",
        {"s0": Domain("points", ("stretch",), ("1",), x[:, None])},
        [
            ObservationBlock(
                "q0", "nominal stress", "normalized", "response", "s0", (), y
            )
        ],
    )
    end = perf_counter()
    m = constitutive.yeoh_diagnostics(x, y, params)
    err = max(m.values()) / max(np.max(abs(y)), 1e-30)
    m["numerical_error"] = float(err)
    return result(
        obs,
        constitutive.constitutive_graph("M10", model == "M10"),
        params,
        {"q0": "nominal_stress"},
        m,
        dict(stress=err < 1e-10),
        start,
        end,
    )


def rlc_parameters(model, c):
    w = 1 / np.sqrt(c["L"] * c["C"])
    p = {"R": c["R"]} if not model.endswith("_zero") else {}
    if model.startswith("M11"):
        p.update(L=c["L"], C=c["C"])
    else:
        p.update(
            Lf=float(c["L"] * w ** (1 - c["beta"])),
            Q=float(c["C"] * w ** (1 - c["alpha"])),
            alpha=c["alpha"],
            beta=c["beta"],
        )
    return p


def rlc_voltage(t, c):
    w = c.get("excitation_omega", 1 / np.sqrt(c["L"] * c["C"]))
    A = c["amplitude"]
    if c["protocol"] == "step":
        return A * np.where(np.asarray(t) > 0, 1.0, 0.0)
    if c["protocol"] == "broadband":
        return A * sum(
            a * np.sin(f * w * t) for a, f in zip(c["weights"], c["tones"])
        )
    if c["protocol"] == "multisine":
        return A * (
            c["mix"] * np.sin(c["frequencies"][0] * w * t)
            + (1 - c["mix"]) * np.sin(c["frequencies"][1] * w * t)
        )
    # Smooth nonnegative difference-of-exponentials pulse with known Laplace transform.
    return A * (np.exp(-0.4 * w * t) - np.exp(-2 * w * t))


def gl_response(model, p, c, t):
    _, td = circuits.references()
    return td.gl_series_rlc(
        p.get("R", 0.0),
        p.get("L", p.get("Lf")),
        p.get("C", p.get("Q")),
        rlc_voltage(t, c),
        t,
        alpha=p.get("alpha", 1.0),
        beta=p.get("beta", 1.0),
    )["i"]


def rlc_continuum(model, p, c, t, dps=45):
    _, td = circuits.references()
    if model.startswith("M11"):
        sol = td.ode_series_rlc(
            p.get("R", 0.0),
            p["L"],
            p["C"],
            lambda x: float(rlc_voltage(x, c)),
            np.r_[0.0, t],
            method="DOP853",
            rtol=1e-10,
            atol=1e-13,
        )
        require(sol.success, sol.message)
        return sol.y[1, 1:]
    with mp.workdps(dps):
        w = (
            mp.mpf(c["excitation_omega"])
            if "excitation_omega" in c
            else 1 / mp.sqrt(mp.mpf(c["L"]) * mp.mpf(c["C"]))
        )
        A = mp.mpf(c["amplitude"])
        L, Q, a, b = (mp.mpf(p[k]) for k in ("Lf", "Q", "alpha", "beta"))
        R = mp.mpf(p.get("R", 0.0))
        mix = mp.mpf(c["mix"])
        w1, w2 = (w * mp.mpf(z) for z in c["frequencies"])

        def F(s):
            if c["protocol"] == "step":
                V = A / s
            elif c["protocol"] == "multisine":
                V = A * (
                    mix * w1 / (s * s + w1 * w1)
                    + (1 - mix) * w2 / (s * s + w2 * w2)
                )
            elif c["protocol"] == "broadband":
                V = A * sum(
                    mp.mpf(a) * (w * mp.mpf(f)) / (s * s + (w * mp.mpf(f)) ** 2)
                    for a, f in zip(c["weights"], c["tones"])
                )
            else:
                V = A * (1 / (s + mp.mpf(".4") * w) - 1 / (s + 2 * w))
            return V / (R + L * s**b + 1 / (Q * s**a))

        return td.talbot(F, t, dps=dps)


def rlc(model, c):
    start = perf_counter()
    p = rlc_parameters(model, c)
    N = c["intervals"]
    stride = c.get("internal_factor", 8)
    n = stride * N
    t = np.linspace(0, c["T"], n + 1)
    i = gl_response(model, p, c, t)
    public = i[::stride].copy()
    tp = t[::stride]
    v = rlc_voltage(tp, c)
    obs = Observation(
        "pending",
        {"s0": Domain("grid", ("t",), ("s",), (tp,))},
        [
            ObservationBlock(
                "q0", "applied voltage", "V", "excitation", "s0", (), v
            ),
            ObservationBlock(
                "q1", "current", "A", "response", "s0", (), public
            ),
        ],
    )
    end = perf_counter()
    t2 = np.linspace(0, c["T"], n // 2 + 1)
    j = gl_response(model, p, c, t2)
    refine = relative(public, j[:: (stride // 2)])
    # Evaluate the signed binomial convolution independently using FFT
    # rather than quadratic direct convolution at the fine validation grid.
    h = t[1] - t[0]
    indices = np.arange(len(t))

    def op(order):
        # scipy.special.binom is undefined for negative integer upper
        # arguments. The integer integral weights follow the exact
        # generalized binomial identity, not that undefined extension.
        weights = (
            binom(-order + indices - 1, indices)
            if order < 0 and float(order).is_integer()
            else (-1.0) ** indices * binom(order, indices)
        )
        return h ** (-order) * fftconvolve(weights, i)[: len(i)]

    voltage = (
        p.get("R", 0.0) * i
        + p.get("L", p.get("Lf")) * op(p.get("beta", 1.0))
        + op(-p.get("alpha", 1.0)) / p.get("C", p.get("Q"))
    )
    residual = relative(voltage[1:], rlc_voltage(t, c)[1:])
    sent = np.unique(np.linspace(1, N, 33, dtype=int))
    # Longer, oscillatory inputs require more inverse-Laplace precision,
    # not a looser acceptance gate.
    dps = int(c.get("reference_dps", 45))
    ref = rlc_continuum(model, p, c, tp[sent], dps)
    continuum = relative(public[sent], ref)
    precision = 0.0
    if model.startswith("M12"):
        precision = relative(
            ref[[0, len(ref) // 2, -1]],
            rlc_continuum(
                model, p, c, tp[sent[[0, len(ref) // 2, -1]]], dps + 15
            ),
        )
    m = dict(
        discrete_residual=residual,
        refinement_error=refine,
        continuum_error=continuum,
        inversion_precision=precision,
        numerical_error=max(refine, continuum),
        internal_intervals=n,
        dynamic_refinement_error=relative(
            public - public[0], j[:: (stride // 2)] - j[0]
        ),
    )
    graph = circuits.circuit_graph(model.split("_")[0], resistor="R" in p)
    return result(
        obs,
        graph,
        p,
        {"q0": "voltage", "q1": "current"},
        m,
        dict(
            discrete=residual < 1e-8,
            refinement=refine < 0.01,
            continuum=continuum < 0.01,
            inversion_precision=precision < 1e-8,
            zero_history=i[0] == 0.0,
        ),
        start,
        end,
    )


GENERATORS = {
    "scalar": scalar,
    "acoustics": acoustics,
    "euler": euler,
    "ns": ns,
    "maxwell": maxwell,
    "plate": plate,
    "yeoh": yeoh,
    "rlc": rlc,
}
