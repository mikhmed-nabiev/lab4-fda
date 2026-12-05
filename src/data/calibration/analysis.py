"""Private calibration diagnostics: finite-budget candidates, never certified distances."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize_scalar
from scipy.signal import fftconvolve

from src.data.calibration import build as cal
from src.data.preflight import run as pf
from src.dataset import Dataset
from src.physics import constitutive
from src.physics import fit_adapters as pm


def relative_arrays(a, b):
    return float(
        np.sqrt(np.mean([pm.relative(x, y) ** 2 for x, y in zip(a, b)]))
    )


def residual_arrays(a, b):
    return np.concatenate(
        [(x - y).ravel() / max(np.linalg.norm(y), 1e-30) for x, y in zip(a, b)]
    ) / np.sqrt(len(a))


def rlc_fast(mid, p, c, t):
    """Algebraic acceleration of the original GL triangular Toeplitz system.

    Newton polynomial inversion solves the SAME discretization (zero history).
    Generation remains the original direct recurrence. Equation residual and
    direct recurrence agreement are independently checked for fitted candidates.
    """
    _, td = pm.circuits.references()
    n = len(t)
    h = t[1] - t[0]
    a = (
        td.gl_weights(p.get("beta", 1.0), n)
        * p.get("Lf", p.get("L"))
        * h ** (-p.get("beta", 1.0))
    )
    a += (
        td.gl_weights(-p.get("alpha", 1.0), n)
        * h ** p.get("alpha", 1.0)
        / p.get("Q", p.get("C"))
    )
    a[0] += p.get("R", 0.0)
    scale = a[0]
    a /= scale
    g = np.ones(1)
    while len(g) < n:
        m = min(2 * len(g), n)
        r = -fftconvolve(a[:m], g)[:m]
        r[0] += 2
        g = fftconvolve(g, r)[:m]
    voltage = pm.rlc_voltage(t, c).copy()
    voltage[0] = 0.0
    i = fftconvolve(g, voltage / scale)[:n]
    i[0] = 0.0
    error = pm.relative(fftconvolve(a, i)[:n], voltage / scale)
    if error > 1e-8 or not np.isfinite(i).all():
        raise ValueError(f"GL inverse residual {error}")
    return i


def rlc_fit(source, target, c, obs, level):
    t = obs.supports["s0"].coordinates[0]
    y = pf.responses(obs)[0].values
    scale = np.linalg.norm(y)
    w = pm.circuits.REFERENCE_OMEGA

    def setup(mid):
        frac = mid.startswith("M12")
        names = (
            ([] if mid.endswith("_zero") else ["R"])
            + ["L", "C"]
            + (["alpha", "beta"] if frac else [])
        )
        low = dict(R=0.001, L=0.0002, C=0.2e-6, alpha=0.65, beta=0.65)
        high = dict(R=40.0, L=0.004, C=4e-6, alpha=1.0, beta=1.0)
        start = dict(R=10.0, L=0.001, C=1e-6, alpha=0.88, beta=0.88)

        def encode(p):
            return np.array(
                [
                    p[k] if k in ("alpha", "beta") else np.log(p[k])
                    for k in names
                ]
            )

        def decode(z):
            p = {
                k: float(v if k in ("alpha", "beta") else np.exp(v))
                for k, v in zip(names, z)
            }
            if frac:
                p["Lf"] = p.pop("L") * w ** (1 - p["beta"])
                p["Q"] = p.pop("C") * w ** (1 - p["alpha"])
            return p

        return encode(start), encode(low), encode(high), decode, encode

    x0, lo, hi, decode, _ = setup(target)

    def pred(z, stride):
        return rlc_fast(
            target,
            decode(z),
            c,
            np.linspace(0, t[-1], stride * (len(t) - 1) + 1),
        )[::stride]

    def solve(x, stride, n):
        return least_squares(
            lambda z: (pred(z, stride) - y) / scale,
            x,
            bounds=(lo, hi),
            max_nfev=n,
            ftol=2e-7,
            xtol=2e-7,
        )

    starts = [x0, (lo + hi) / 2]
    if target == "M11_zero":
        # Undamped phase matching has many local minima. At fixed L*C the
        # response scales exactly as 1/L, so use a bounded resonance scan and
        # analytic amplitude profiling for independent additional starts.
        Llo, Clo = np.exp(lo)
        Lhi, Chi = np.exp(hi)
        grid = []
        for omega in np.geomspace(
            1 / np.sqrt(Lhi * Chi), 1 / np.sqrt(Llo * Clo), 64
        ):
            amin = max(Llo, 1 / (omega**2 * Chi))
            amax = min(Lhi, 1 / (omega**2 * Clo))
            if amin > amax * (1 + 1e-12):
                continue
            refL = np.sqrt(amin * amax)
            z = np.clip(np.log([refL, 1 / (omega**2 * refL)]), lo, hi)
            v = pred(z, 2)
            a = np.dot(v, y) / max(np.dot(v, v), 1e-30)
            L = np.clip(refL / max(a, 1e-30), amin, amax)
            z2 = np.clip(np.log([L, 1 / (omega**2 * L)]), lo, hi)
            grid.append((np.linalg.norm(pred(z2, 2) - y), z2))
        starts.extend(z for _, z in sorted(grid, key=lambda p: p[0])[:2])
    trial_fits = [solve(z, 2, 35) for z in starts]
    f = min(trial_fits, key=lambda f: np.linalg.norm(f.fun))
    # Polish on the actual accepted grid, not only a cheaper surrogate.
    fine = solve(f.x, level, 22)
    candidate = pred(fine.x, level)
    coarse = pred(fine.x, level // 2)
    p = decode(fine.x)
    ref = pm.gl_response(
        target, p, c, np.linspace(0, t[-1], level * (len(t) - 1) + 1)
    )[::level]
    agreement = pm.relative(ref, candidate)
    if agreement > 1e-8:
        raise ValueError(f"GL fitting acceleration mismatch {agreement}")
    sent = np.unique(np.linspace(1, len(t) - 1, 11, dtype=int))
    continuum = pm.rlc_continuum(
        target, p, c, t[sent], int(c.get("reference_dps", 45)) + 10
    )
    continuum_error = pm.relative(ref[sent], continuum)
    refine_error = pm.relative(ref, coarse)
    _, _, _, sd, se = setup(source)
    true = pm.rlc_parameters(source, c)
    if source.startswith("M12"):
        true = {
            **true,
            "L": true["Lf"] / w ** (1 - true["beta"]),
            "C": true["Q"] / w ** (1 - true["alpha"]),
        }
    z = se(true)
    tt = np.linspace(0, t[-1], level * (len(t) - 1) + 1)
    J = pf.finite_jac(
        lambda z: rlc_fast(source, sd(z), c, tt)[::level] / scale, z
    )
    return dict(
        separation=pm.relative(ref, y),
        fit_resolution_difference=max(refine_error, continuum_error),
        candidate_refinement_error=refine_error,
        candidate_continuum_error=continuum_error,
        candidate_numerically_accepted=refine_error < 0.01
        and continuum_error < 0.01,
        direct_gl_agreement=agreement,
        successful=bool(fine.success),
        nfev=int(fine.nfev + sum(x.nfev for x in trial_fits)),
        local_parameter_sensitivity=pf.sensitivity(J),
        candidate_parameters=p,
        note="Independent starts at 2x (additional bounded resonance scan for no-R classical alternative), observation-space polish at accepted GL grid; original recurrence and continuum verification. Boundary integer/zero limits allowed.",
    )


def acoustic_fit(source, target, c, obs, level):
    n = c["n"]
    actual = [b.values for b in pf.responses(obs)]
    names = ["rho0", "K0", "ar", "ak"]
    x0 = [1.0, 1.0, 0.15, 0.15, 0.0, 0.0, 0.0]
    lo = [0.6, 0.5, 0.0, 0.0, -2 * np.pi, -2 * np.pi, -2 * np.pi]
    hi = [1.5, 1.7, 0.4, 0.4, 2 * np.pi, 2 * np.pi, 2 * np.pi]
    if target == "M05":
        x0 += [0.1, 1.5, 0.0]
        lo += [0.0, 0.5, -2 * np.pi]
        hi += [0.5, 3.0, 2 * np.pi]

    def predict(z, mid, factor):
        conf = {
            **c,
            **dict(zip(names, map(float, z[:4]))),
            "material_phases": list(map(float, z[4:7])),
        }
        if mid == "M05":
            conf.update(
                zip(("epsilon", "frequency", "phase"), map(float, z[7:]))
            )
        _, f, _ = pm.acoustic_at(mid, conf, n * factor, c["nt"])
        return [f[k][:, ::factor, ::factor] for k in ("p", "v")]

    def objective(z, k):
        return residual_arrays(predict(z, target, k), actual)

    f = least_squares(
        lambda z: objective(z, 1), x0, bounds=(lo, hi), max_nfev=14, ftol=1e-6
    )
    # Small fine-grid polish budget; status and discrepancy reported explicitly.
    fine = least_squares(
        lambda z: objective(z, 2), f.x, bounds=(lo, hi), max_nfev=5, ftol=1e-6
    )
    b = predict(fine.x, target, 2)
    a = predict(fine.x, target, 3)
    z = np.array(
        [c[k] for k in names]
        + c["material_phases"]
        + (
            [c[k] for k in ("epsilon", "frequency", "phase")]
            if source == "M05"
            else []
        )
    )
    scales = np.maximum(abs(z), 0.1)
    J = pf.finite_jac(
        lambda v: residual_arrays(predict(v * scales, source, 2), actual),
        z / scales,
    )
    return dict(
        separation=relative_arrays(a, actual),
        fit_resolution_difference=relative_arrays(a, b),
        successful=bool(fine.success),
        nfev=int(f.nfev + fine.nfev),
        local_parameter_sensitivity=pf.sensitivity(J),
        note="Bounded response fit with fixed Fourier support/initial fields; 2x polish, 3x evaluation; phase/map nuisance search is local.",
    )


def euler_fit(source, target, c, obs, level):
    t = obs.supports["s0"].coordinates[0]
    n = c["n"]
    actual = [b.values for b in pf.responses(obs)]

    def predict(g, mid, k):
        q = pm.restrict(pm.euler_at(mid, {**c, "gamma": float(g)}, k, t), n)
        return [q[..., 0], q[..., 1:3], q[..., 3]]

    def objective(g, k):
        return np.linalg.norm(residual_arrays(predict(g, target, k), actual))

    f = minimize_scalar(
        lambda g: objective(g, 64),
        bounds=(1.15, 1.8),
        method="bounded",
        options={"xatol": 0.0005, "maxiter": 20},
    )
    # Refine the fitted gamma using three 128² evaluations and quadratic interpolation.
    h = 0.005
    center = float(f.x)
    xs = np.clip([center - h, center, center + h], 1.15, 1.8)
    ys = [objective(g, 128) ** 2 for g in xs]
    best = float(xs[np.argmin(ys)])
    if len(set(xs)) == 3:
        p = np.polyfit(xs - center, ys, 2)
        if p[0] > 0:
            best = float(np.clip(center - p[1] / (2 * p[0]), xs[0], xs[-1]))
    low = predict(best, target, 128)
    high = predict(best, target, level)
    # In weak regimes the coarse numerical error can exceed the closure gap.
    # Use a 128-grid finite derivative only as a search direction, then accept
    # the update by its actual objective at the common accepted fine grid.
    fine_polished = False
    if level == 256 and c["category"] == "weak":
        h = 0.001
        D = (
            residual_arrays(predict(best + h, target, 128), actual)
            - residual_arrays(predict(best - h, target, 128), actual)
        ) / (2 * h)
        R = residual_arrays(high, actual)
        candidate = float(
            np.clip(best - np.dot(D, R) / max(np.dot(D, D), 1e-30), 1.15, 1.8)
        )
        trial = predict(candidate, target, level)
        if np.linalg.norm(residual_arrays(trial, actual)) < np.linalg.norm(R):
            best = candidate
            high = trial
            low = predict(best, target, 128)
            fine_polished = True
    if level > 256:
        low = predict(best, target, level // 2)
    J = (
        residual_arrays(predict(c["gamma"] + 0.002, source, 128), actual)
        - residual_arrays(predict(c["gamma"] - 0.002, source, 128), actual)
    ) / (0.004 / c["gamma"])
    return dict(
        separation=relative_arrays(high, actual),
        fit_resolution_difference=relative_arrays(high, low),
        successful=bool(f.success),
        candidate_gamma=best,
        nfev=int(f.nfev + 4),
        local_parameter_sensitivity=pf.sensitivity(J[:, None]),
        fine_polished=fine_polished,
        note="64² bounded search, 128² local polish and sensitivity, accepted common-grid evaluation. Weak 256² cases get a fine-objective Gauss–Newton update; candidate resolution proxy uses half-grid. Not a certified optimum.",
    )


def plate_fit(source, target, c, obs, level):
    # Fit force balance at the measured displacement; do not misreport this
    # as an observation-space optimum. All three constitutive laws supported.
    coords = obs.supports["s0"].coordinates
    conn = obs.supports["s0"].connectivity
    u, R, codes = [b.values for b in obs.blocks[:3]]
    n = len(coords) // 4
    e = len(conn) // 4
    geom = []
    rhs = []
    for i in range(4):
        sl = slice(i * n, (i + 1) * n)
        el = conn[i * e : (i + 1) * e] - i * n
        bc = codes[sl]
        grad, area = constitutive.mesh_geometry(coords[sl, 1:], el)
        F = np.broadcast_to(np.eye(3), (e, 3, 3)).copy()
        F[:, :2, :2] += np.einsum("eai,eaj->eij", u[sl][el], grad)
        scale = np.linalg.norm(R[4 * i : 4 * i + 4])
        geom.append((F, grad, area, el, bc, scale))
        rhs.append(
            np.r_[np.zeros((bc == 0).sum()), R[4 * i : 4 * i + 4]] / scale
        )
    b = np.concatenate(rhs)

    def forces(mid, p):
        out = []
        for F, grad, area, el, bc, scale in geom:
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
            out.append(
                np.r_[f[bc == 0], [f[bc == k].sum() for k in range(1, 5)]]
                / scale
            )
        return np.concatenate(out)

    def solve(j=100.0):
        if target == "M18":
            params = [dict(mu=1.0, D1=0.0, J_m=j), dict(mu=0.0, D1=1.0, J_m=j)]
        elif target == "M17":
            params = [
                dict(C10=1.0, C01=0.0, D1=0.0),
                dict(C10=0.0, C01=1.0, D1=0.0),
                dict(C10=0.0, C01=0.0, D1=1.0),
            ]
        else:
            params = [dict(C10=1.0, D1=0.0), dict(C10=0.0, D1=1.0)]
        A = np.column_stack([forces(target, p) for p in params])
        fit = lsq_linear(A, b, bounds=(0.0, 5.0))
        return fit, A

    if target == "M18":
        active_domain = max(
            float(
                np.max(
                    np.sum(F * F, axis=(1, 2)) * np.linalg.det(F) ** (-2 / 3)
                    - 3
                )
            )
            for F, *_ in geom
        )
        low = max(15.0, 1.001 * active_domain)
        fitj = minimize_scalar(
            lambda logj: np.linalg.norm(solve(np.exp(logj))[0].fun),
            bounds=(np.log(low), np.log(2000)),
            method="bounded",
            options={"maxiter": 14},
        )
        j = float(np.exp(fitj.x))
        f, A = solve(j)
        cand = {**c, "mu": float(f.x[0]), "D1": float(f.x[1]), "J_m": j}
    elif target == "M17":
        f, A = solve()
        cand = {
            **c,
            "mu": float(2 * (f.x[0] + f.x[1])),
            "D1": float(f.x[2]),
            "kappa": float(f.x[1] / max(f.x[0], 1e-12)),
        }
    else:
        f, A = solve()
        cand = {**c, "mu": float(2 * f.x[0]), "D1": float(f.x[1])}
    g = pm.plate(target, cand)
    # Source local conditioning in constitutive force space (not response Jacobian).
    if source == "M09":
        p = {"C10": c["mu"] / 2, "D1": c["D1"]}
    elif source == "M17":
        p = {
            "C10": c["mu"] / 2 / (1 + c["kappa"]),
            "C01": c["mu"] / 2 * c["kappa"] / (1 + c["kappa"]),
            "D1": c["D1"],
        }
    elif source == "M18":
        p = {"mu": c["mu"], "D1": c["D1"], "J_m": c["J_m"]}
    names = list(p)
    z = np.asarray(list(p.values()))
    J = pf.finite_jac(
        lambda v: forces(source, dict(zip(names, v * z))) / np.linalg.norm(b),
        np.ones(len(z)),
    )
    return dict(
        separation=pf.distance(obs, g.observation),
        successful=bool(f.success),
        candidate_numerically_accepted=all(g.gates.values()),
        weak_fit_relative_residual=float(
            np.linalg.norm(f.fun) / np.linalg.norm(b)
        ),
        candidate_parameters=g.parameters,
        local_parameter_sensitivity=pf.sensitivity(J),
        sensitivity_space="weak force balance",
        fit_resolution_difference=g.metrics["solver_repeat_error"],
        note="Weak-form nuisance fit followed by independently regenerated FEM; no mesh convergence and no observation-space minimization.",
    )


FITS = {
    "scalar": lambda a, b, c, o, level: pf.scalar_fit(a, b, c, o),
    "yeoh": lambda a, b, c, o, level: pf.yeoh_fit(a, b, c, o),
    "acoustics": acoustic_fit,
    "euler": euler_fit,
    "plate": plate_fit,
    "rlc": rlc_fit,
}


def mask_distance(a, b, pert):
    return relative_arrays(
        [x.values[z.mask] for x, z in zip(pf.responses(a), pf.responses(pert))],
        [y.values[z.mask] for y, z in zip(pf.responses(b), pf.responses(pert))],
    )


def measurement(a, b, kind):
    if kind == "mask":
        return dict(
            measurement_discrepancy=None,
            coverage=float(np.mean([np.mean(z.mask) for z in pf.responses(b)])),
        )
    return dict(measurement_discrepancy=pf.distance(a, b), coverage=1.0)


def snapshot(obs, co):
    arrays = []
    for b in pf.responses(obs):
        a = (
            b.values[:1]
            if co == "yeoh"
            else b.values[: len(b.values) // 4]
            if co == "plate"
            else b.values[0]
        )
        v = np.asarray(a).ravel()
        arrays.append(v[np.linspace(0, len(v) - 1, 64, dtype=int)])
    return np.concatenate(arrays)


def metadata_features(obs):
    v = []
    for s in obs.supports.values():
        axes = (
            s.coordinates
            if isinstance(s.coordinates, tuple)
            else (s.coordinates,)
        )
        for a in axes:
            v.extend([a.size, np.min(a), np.max(a), np.mean(a), np.std(a)])
    for b in obs.blocks:
        v.extend([b.values.size, b.values.ndim, *b.values.shape])
    return np.asarray(v, float)


def group_cv(rows, feature, seed=44):
    """Four group-disjoint folds; group bootstrap, not IID record CI."""
    groups = sorted({r["group"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    if len(groups) < 4 or len({r["label"] for r in rows}) < 2:
        return None
    scores = {}
    classes = sorted({r["label"] for r in rows})
    for test in np.array_split(groups, 4):
        train = [r for r in rows if r["group"] not in test]
        X = np.stack([r[feature] for r in train])
        y = np.asarray([r["label"] for r in train])
        std = X.std(0)
        std[std < 1e-12] = 1.0
        for r in rows:
            if r["group"] not in test:
                continue
            d = np.sum(((X - r[feature]) / std) ** 2, axis=1)
            near = y[np.isclose(d, d.min(), rtol=1e-9, atol=1e-12)]
            # Fractional expected accuracy over all tied nearest labels.
            scores.setdefault(r["group"], []).append(
                float(np.mean(near == r["label"]))
            )
    vals = np.array([np.mean(s) for s in scores.values()])
    boot = rng.choice(vals, (2000, len(vals)), replace=True).mean(1)
    return dict(
        accuracy=float(vals.mean()),
        group_bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        chance=1 / len(classes),
        groups=len(vals),
        classes=len(classes),
    )


def analyze_group(g, data):
    co = g["cohort"]
    gid = g["group"]
    c = g["config"]
    level = g["level"]
    truth = {t.observation_id: t for t in data.truth}
    obs = {o.id: o for o in data.observations}
    base = {
        t.provenance["structure"]: obs[t.observation_id]
        for t in data.truth
        if t.provenance["group"] == gid
        and t.provenance["variant"] == "base"
        and t.provenance["kind"] == "generated"
    }
    pert = {
        t.provenance["structure"]: obs[t.observation_id]
        for t in data.truth
        if t.provenance["group"] == gid
        and t.provenance["kind"] == "measurement_perturbation"
    }
    iv = {i.pair_id: i for i in data.interventions}
    degrees = Counter()
    incoming = Counter()
    outgoing = Counter()
    replay = 0
    meta = 0
    excitation = 0
    for p in data.pairs:
        if truth[p.reference].provenance["group"] != gid:
            continue
        assert truth[p.modified].provenance["group"] == gid
        degrees.update([p.reference, p.modified])
        incoming[p.modified] += 1
        outgoing[p.reference] += 1
        if iv[p.id].category == "structural":
            meta += pf.metadata(obs[p.reference]) != pf.metadata(
                obs[p.modified]
            )
            excitation += any(
                not np.array_equal(a.values, b.values)
                for a, b in zip(obs[p.reference].blocks, obs[p.modified].blocks)
                if a.role != "response"
            )
        elif iv[p.id].category == "observation":
            s = g["measurement"]
            expected = pf.perturb(
                obs[p.reference],
                co,
                s["kind"],
                s["seed"],
                s["sigma"],
                s["missing"],
            )
            replay += sum(
                not np.array_equal(a.values, b.values)
                or not np.array_equal(a.mask, b.mask)
                for a, b in zip(expected, obs[p.modified].blocks)
            )
    rows = []
    best = g["attempts"][-1]
    measures = {
        r["structure"]: r["metrics"]
        for r in best["results"]
        if r["variant"] == "base" and r["level"] == level
    }
    for mid, o in base.items():
        rows.append(
            dict(
                group=gid,
                label=mid,
                metadata=metadata_features(o).tolist(),
                initial=snapshot(o, co).tolist(),
                pair_topology=[degrees[o.id], incoming[o.id], outgoing[o.id]],
            )
        )
    fits = []
    for a, b, _ in pf.STRUCTURAL[co]:
        for source, target in ((a, b), (b, a)):
            t = perf_counter()
            o = base[source]
            q = base[target]
            p = pert[source]
            m = measurement(o, p, g["measurement"]["kind"])
            e1 = measures[source]["numerical_error"]
            e2 = measures[target]["numerical_error"]
            result = dict(
                group=gid,
                cohort=co,
                profile=g["profile"],
                regime=g["regime"],
                source=source,
                target=target,
                matched=pf.distance(o, q),
                matched_masked=mask_distance(o, q, p)
                if m["coverage"] < 1
                else None,
                source_numerical_error=e1,
                target_numerical_error=e2,
                measurement_kind=g["measurement"]["kind"],
                **m,
            )
            try:
                with pf.Memory() as mem:
                    result.update(FITS[co](source, target, c, o, level))
                result["peak_rss_mib"] = mem.peak
                # Measured noise/shuffle discrepancy is not a probabilistic bound;
                # missingness and unknown FEM discretization are reported separately.
                err = result.get("fit_resolution_difference", 0.0)
                result["best_feasible_observation_distance"] = (
                    min(result["matched"], result["separation"])
                    if result.get("candidate_numerically_accepted", True)
                    else result["matched"]
                )
                numerical = None if e1 is None or e2 is None else e1 + e2 + err
                result["numerical_proxy"] = numerical
                result["fit_resolution_qualified"] = bool(
                    numerical is not None
                    and err < 0.01
                    and err < max(result["separation"] * 0.25, 1e-7)
                )
                den = (
                    None
                    if numerical is None or m["measurement_discrepancy"] is None
                    else numerical + m["measurement_discrepancy"]
                )
                result["candidate_over_uncertainty"] = (
                    None
                    if den is None or den == 0
                    else result["separation"] / den
                )
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            result["seconds"] = perf_counter() - t
            fits.append(result)
            print(
                co,
                g["index"],
                source,
                "->",
                target,
                "matched",
                round(result["matched"], 5),
                "fit",
                result.get("separation"),
                result.get("error"),
                "s",
                round(result["seconds"], 1),
                flush=True,
            )
    return dict(
        group=gid,
        cohort=co,
        fits=fits,
        rows=rows,
        replay_mismatches=replay,
        metadata_mismatches=meta,
        excitation_mismatches=excitation,
    )


def run(path, cohorts=None, retry_errors=False, indices=None, force=False):
    path = Path(path)
    out = path / "private_diagnostics"
    out.mkdir(exist_ok=True)
    start = perf_counter()
    groups = [
        json.loads(p.read_text())
        for p in (path / "private_groups").glob("*.json")
    ]
    groups = [
        g
        for g in groups
        if g["accepted"]
        and (cohorts is None or g["cohort"] in cohorts)
        and (indices is None or g["index"] in indices)
    ]
    cache = None
    data = None
    reports = []
    for g in sorted(
        groups, key=lambda g: (list(pm.COHORTS).index(g["cohort"]), g["index"])
    ):
        p = out / (g["group"] + ".json")
        if p.exists():
            prev = json.loads(p.read_text())
            if not force and (
                not retry_errors or not any("error" in f for f in prev["fits"])
            ):
                reports.append(prev)
                continue
            prefix = "coarse-" if force else "failed-"
            p.rename(p.with_name(prefix + p.name))
        if cache != g["shard"]:
            data = Dataset.load(path / g["shard"])
            cache = g["shard"]
        d = analyze_group(g, data)
        cal.write_json(p, d)
        reports.append(d)
    leak = {}
    for co in pm.COHORTS:
        rows = [
            {
                **r,
                **{
                    k: np.asarray(r[k])
                    for k in ("metadata", "initial", "pair_topology")
                },
            }
            for d in reports
            if d["cohort"] == co
            for r in d["rows"]
        ]
        if rows:
            leak[co] = {
                k: group_cv(rows, k)
                for k in ("metadata", "initial", "pair_topology")
            }
    print("Leakage:", json.dumps(leak), flush=True)
    fits = [f for d in reports for f in d["fits"]]
    for f in fits:
        if "separation" in f:
            f.setdefault(
                "best_feasible_observation_distance",
                min(f["matched"], f["separation"]),
            )
    return dict(
        groups=len(reports),
        fits=fits,
        leakage=leak,
        replay_mismatches=sum(d["replay_mismatches"] for d in reports),
        metadata_mismatches=sum(d["metadata_mismatches"] for d in reports),
        excitation_mismatches=sum(d["excitation_mismatches"] for d in reports),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--cohorts", nargs="+", choices=list(pm.COHORTS))
    p.add_argument("--summary", default="private_calibration_diagnostics.json")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    cal.write_json(
        a.directory / a.summary,
        run(a.directory, a.cohorts, a.retry_errors, a.indices, a.force),
    )
