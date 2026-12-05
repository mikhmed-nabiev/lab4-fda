"""Additional bounded alternative fits and leakage diagnostics on preflight data."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import least_squares, lsq_linear, minimize_scalar

from src.data.preflight.run import (
    Memory,
    distance,
    jsonable,
    perturb,
    responses,
)
from src.dataset import Dataset
from src.physics import constitutive
from src.physics import fit_adapters as pm


def euler_fit(source, target, c, obs):
    """Fit gamma, preserving the same conservative initial state at both resolutions."""
    t = obs.supports["s0"].coordinates[0]
    n = c["n"]
    actual = [b.values for b in responses(obs)]

    def generate(g, n_internal):
        config = {**c, "gamma": float(g), "initial_gamma": c["gamma"]}
        q = pm.restrict(pm.euler_at(target, config, n_internal, t), n)
        return [q[..., 0], q[..., 1:3], q[..., 3]]

    def residual(values):
        return np.concatenate(
            [
                (a - b).ravel() / max(np.linalg.norm(b), 1e-30)
                for a, b in zip(values, actual)
            ]
        )

    fit = minimize_scalar(
        lambda g: np.linalg.norm(residual(generate(g, 64))),
        bounds=(1.15, 1.8),
        method="bounded",
        options=dict(xatol=1e-3, maxiter=20),
    )
    coarse = generate(fit.x, 64)
    fine = generate(fit.x, 256)
    return dict(
        separation=float(
            np.sqrt(
                np.mean([pm.relative(a, b) ** 2 for a, b in zip(fine, actual)])
            )
        ),
        coarse_fit_separation=float(
            np.sqrt(
                np.mean(
                    [pm.relative(a, b) ** 2 for a, b in zip(coarse, actual)]
                )
            )
        ),
        fit_resolution_difference=max(
            pm.relative(a, b) for a, b in zip(coarse, fine)
        ),
        successful=bool(fit.success),
        nfev=int(fit.nfev),
        candidate_gamma=float(fit.x),
        note="Bounded gamma fit at 64²; evaluation at 256²; identical conservative initial fields; no claim of global minimum",
    )


def acoustic_fit(source, target, c, obs):
    """Conditional nuisance fit over material-map amplitudes, phases and modulation."""
    n = c["n"]
    actual = [b.values for b in responses(obs)]
    names = ["rho0", "K0", "ar", "ak"]
    x0 = [1.0, 1.0, 0.15, 0.15, 0.0, 0.0, 0.0]
    lo = [0.6, 0.5, 0.01, 0.01, -2 * np.pi, -2 * np.pi, -2 * np.pi]
    hi = [1.5, 1.7, 0.4, 0.4, 2 * np.pi, 2 * np.pi, 2 * np.pi]
    if target == "M05":
        x0 += [0.1, 1.5, 0.0]
        lo += [0.001, 0.5, -2 * np.pi]
        hi += [0.5, 3.0, 2 * np.pi]

    def decode(z):
        out = {
            **c,
            **dict(zip(names, map(float, z[:4]))),
            "material_phases": list(map(float, z[4:7])),
        }
        if target == "M05":
            out.update(
                zip(("epsilon", "frequency", "phase"), map(float, z[7:]))
            )
        return out

    def predict(z, factor=1):
        _, f, _ = pm.acoustic_at(target, decode(z), n * factor, c["nt"])
        return [f[k][:, ::factor, ::factor] for k in ("p", "v")]

    def residual(z):
        return np.concatenate(
            [
                (a - b).ravel() / np.linalg.norm(b)
                for a, b in zip(predict(z), actual)
            ]
        )

    fit = least_squares(
        residual, x0, bounds=(lo, hi), max_nfev=18, ftol=1e-6, xtol=1e-6
    )
    coarse = predict(fit.x)
    fine = predict(fit.x, 3)
    return dict(
        separation=float(
            np.sqrt(
                np.mean([pm.relative(a, b) ** 2 for a, b in zip(fine, actual)])
            )
        ),
        fit_resolution_difference=max(
            pm.relative(a, b) for a, b in zip(coarse, fine)
        ),
        successful=bool(fit.success),
        nfev=int(fit.nfev),
        note="One-start bounded response fit; fixed measured initial fields, private material Fourier support fixed, material phases/amplitudes and applicable modulation independently optimized",
    )


def plate_fit(source, target, c, obs):
    """Weak-form nuisance fit then regenerate; NOT an observation-space minimum."""
    assert target == "M09"
    coords = obs.supports["s0"].coordinates
    conn = obs.supports["s0"].connectivity
    u = obs.blocks[0].values
    R = obs.blocks[1].values
    codes = obs.blocks[2].values
    columns = []
    rhs = []
    for i in range(4):
        n = len(coords) // 4
        e = len(conn) // 4
        sl = slice(i * n, (i + 1) * n)
        x = coords[sl, 1:]
        el = conn[i * e : (i + 1) * e] - i * n
        disp = u[sl]
        bc = codes[sl]
        grad, area = constitutive.mesh_geometry(x, el)
        F = np.broadcast_to(np.eye(3), (e, 3, 3)).copy()
        F[:, :2, :2] += np.einsum("eai,eaj->eij", disp[el], grad)
        scale = np.linalg.norm(R[4 * i : 4 * i + 4])
        cols = []
        for cc, dd in ((1.0, 0.0), (0.0, 1.0)):
            P, *_ = constitutive.analytic_stress(
                "M09", F, {"C10": cc, "D1": dd}
            )
            f = np.zeros_like(disp)
            np.add.at(
                f,
                el.ravel(),
                (
                    area[:, None, None]
                    * np.einsum("eij,eaj->eai", P[:, :2, :2], grad)
                ).reshape(-1, 2),
            )
            cols.append(
                np.r_[f[bc == 0], [f[bc == k].sum() for k in range(1, 5)]]
                / scale
            )
        columns.append(np.column_stack(cols))
        rhs.append(
            np.r_[np.zeros((bc == 0).sum()), R[4 * i : 4 * i + 4]] / scale
        )
    A = np.concatenate(columns)
    b = np.concatenate(rhs)
    fit = lsq_linear(A, b, bounds=([0.1, 0.5], [1.2, 5.0]))
    r = pm.plate("M09", {**c, "mu": 2 * float(fit.x[0]), "D1": float(fit.x[1])})
    return dict(
        separation=distance(obs, r.observation),
        successful=bool(fit.success),
        candidate_numerically_accepted=all(r.gates.values()),
        weak_fit_relative_residual=float(
            np.linalg.norm(A @ fit.x - b) / np.linalg.norm(b)
        ),
        candidate_parameters=r.parameters,
        note="Fit weak-form forces/reactions on observed displacement; regenerate true equilibrium once. Candidate distance is not optimized observational separation and is only an upper bound.",
    )


def near_duplicate_audit(data, report):
    """Aligned ordinal subsampling heuristic, not proof of trajectory independence."""
    truth = {t.observation_id: t for t in data.truth}
    groups = {g["group"]: g for g in report["groups"]}
    entries = []
    for o in data.observations:
        p = truth[o.id].provenance
        if p["kind"] != "generated" or p["variant"] != "base":
            continue
        g = groups[p["group"]]
        arrays = []
        for b in responses(o):
            a = b.values
            # Compare same ordinal coordinates, using at most 12 samples per
            # sample axis. Mesh blocks keep all nodes for stable correspondence.
            if g["cohort"] != "plate":
                for axis in range(a.ndim - len(b.value_shape)):
                    a = np.take(
                        a,
                        np.linspace(
                            0,
                            a.shape[axis] - 1,
                            min(12, a.shape[axis]),
                            dtype=int,
                        ),
                        axis=axis,
                    )
            arrays.append(a)
        entries.append((o.id, g["group"], g["cohort"], g["partition"], arrays))
    minimum = {}
    flagged = []
    checked = 0
    for i, (aid, ag, co, ap, a) in enumerate(entries):
        for bid, bg, co2, bp, b in entries[i + 1 :]:
            if co != co2 or ag == bg or ap == bp or len(a) != len(b):
                continue
            if any(x.shape != y.shape for x, y in zip(a, b)):
                continue
            d = float(
                np.sqrt(np.mean([pm.relative(x, y) ** 2 for x, y in zip(a, b)]))
            )
            checked += 1
            minimum[co] = min(minimum.get(co, float("inf")), d)
            if d < 1e-3:
                flagged.append([aid, bid, d])
    return dict(
        pairs_checked=checked,
        minimum_by_cohort=minimum,
        flags=flagged,
        method="ordinal subsampling on response blocks; not invariant to arbitrary coordinate transforms",
    )


def weak_stream(model, q, t, gamma):
    """Same weak tests as the base run, streamed over time to bound memory."""
    n = q.shape[1]
    h = 1 / n
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    tests = [
        (
            np.sin(k * np.pi * X) * np.sin(mode_y * np.pi * Y),
            k * np.pi * np.cos(k * np.pi * X) * np.sin(mode_y * np.pi * Y),
            mode_y * np.pi * np.sin(k * np.pi * X) * np.cos(mode_y * np.pi * Y),
        )
        for k, mode_y in ((1, 1), (2, 1), (1, 2))
    ]
    activity = np.zeros(4)
    moments = []
    boundary = []
    minp = float("inf")
    for a in q:
        f, p, _ = pm.euler_flux(model, a, gamma)
        minp = min(minp, float(p.min()))
        div = np.gradient(f[..., 0], h, axis=0) + np.gradient(
            f[..., 1], h, axis=1
        )
        activity += np.mean(div**2, axis=(0, 1))
        moments.append(
            [
                np.mean(
                    f[..., 0] * dx[..., None] + f[..., 1] * dy[..., None],
                    axis=(0, 1),
                )
                for _, dx, dy in tests
            ]
        )
        boundary.append(
            np.mean(f[-1, :, :, 0] - f[0, :, :, 0], axis=0)
            + np.mean(f[:, -1, :, 1] - f[:, 0, :, 1], axis=0)
        )
    scale = np.maximum(np.sqrt(activity / len(t)) * (t[-1] - t[0]), 1e-12)
    error = [
        np.abs(np.mean((q[-1] - q[0]) * phi[..., None], axis=(0, 1)) - integral)
        / scale
        for (phi, _, _), integral in zip(tests, simpson(moments, x=t, axis=0))
    ]
    b = (
        np.abs(
            np.mean(q[-1] - q[0], axis=(0, 1)) + simpson(boundary, x=t, axis=0)
        )
        / scale
    )
    return float(np.max(error)), float(np.max(b)), minp


def retry_rejected(attempt, obs):
    c = attempt["config"]
    model = attempt["structure"]
    if attempt["cohort"] == "rlc":
        r = pm.rlc(model, {**c, "internal_factor": 16})
        return dict(
            metrics=r.metrics,
            gates=r.gates,
            generation_seconds=r.generation_seconds,
            validation_seconds=r.validation_seconds,
        )
    if attempt["cohort"] == "euler":
        t = obs.supports["s0"].coordinates[0]
        n = c["n"]
        started = perf_counter()
        q = pm.euler_at(model, c, 512, t)
        pub = pm.restrict(q, n)
        end = perf_counter()
        original = np.concatenate(
            (
                obs.blocks[0].values[..., None],
                obs.blocks[1].values,
                obs.blocks[2].values[..., None],
            ),
            -1,
        )
        errors = [
            pm.relative(pub[..., k], original[..., k])
            for k in (0, slice(1, 3), 3)
        ]
        dynamic = [
            pm.relative(
                pub[..., k] - pub[0, ..., k],
                original[..., k] - original[0, ..., k],
            )
            for k in (0, slice(1, 3), 3)
        ]
        weak, boundary, p = weak_stream(model, q, t, c["gamma"])
        step = pm.euler_step(model, c, q[0])
        rho = float(q[..., 0].min())
        return dict(
            metrics=dict(
                refinement_errors=errors,
                dynamic_refinement_errors=dynamic,
                weak_residual=weak,
                boundary_flux_residual=boundary,
                discrete_step_error=step,
                minimum_pressure=p,
                minimum_density=rho,
                internal_grid=512,
            ),
            gates=dict(
                positive=p > 0 and rho > 0,
                discrete=step < 1e-8,
                refinement=max(errors) < 0.01,
                weak=max(weak, boundary) < 0.01,
            ),
            generation_seconds=end - started,
            validation_seconds=perf_counter() - end,
        )
    return None


def run(path):
    path = Path(path)
    start = perf_counter()
    data = Dataset.load(path)
    report = json.loads((path / "private_validation.json").read_text())
    by = {t.observation_id: t for t in data.truth}
    obs = {o.id: o for o in data.observations}
    group_map = {g["group"]: g for g in report["groups"]}
    records = {
        (a["group"], a["structure"]): a
        for a in report["attempts"]
        if a["variant"] == "base" and a["status"] == "accepted"
    }
    fits = []
    for gid, g in group_map.items():
        co = g["cohort"]
        cat = g["intended_category"]
        if cat == "challenging":
            continue
        if co == "euler":
            pairs = [("M06", "M15"), ("M15", "M06")]
            fn = euler_fit
        elif co == "acoustics":
            pairs = [("M05", "M04"), ("M04", "M05")]
            fn = acoustic_fit
        elif co == "plate":
            pairs = [("M17", "M09"), ("M18", "M09")]
            fn = plate_fit
        else:
            continue
        for a, b in pairs:
            if (gid, a) not in records or (gid, b) not in records:
                continue
            entry = dict(
                group=gid, cohort=co, category=cat, source=a, alternative=b
            )
            t = perf_counter()
            try:
                with Memory() as mem:
                    entry.update(
                        fn(
                            a,
                            b,
                            g["config"],
                            obs[records[gid, a]["observation_id"]],
                        )
                    )
                e1 = records[gid, a]["metrics"]["numerical_error"]
                e2 = records[gid, b]["metrics"]["numerical_error"]
                eta = (
                    None
                    if e1 is None or e2 is None
                    else g["perturbation"]["sigma"]
                    + e1
                    + e2
                    + entry.get("fit_resolution_difference", 0.0)
                )
                entry.update(
                    noise_scale=g["perturbation"]["sigma"],
                    uncertainty_proxy=eta,
                    ratio_to_uncertainty=None
                    if eta is None
                    else entry["separation"] / eta,
                    sampled_peak_rss_mib=mem.peak,
                )
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["seconds"] = perf_counter() - t
            fits.append(entry)
            print(
                co,
                cat,
                a,
                "->",
                b,
                entry.get("separation"),
                entry.get("error"),
                entry["seconds"],
                flush=True,
            )
    # Test parameter interventions against the actual initial observed state.
    ivs = {iv.pair_id: iv for iv in data.interventions}
    initial = {}
    excitation_mismatch = 0
    perturbation_mismatch = 0
    same_graph_mismatch = 0
    for pair in data.pairs:
        iv = ivs[pair.id]
        a, b = obs[pair.reference], obs[pair.modified]
        g = group_map[by[a.id].provenance["group"]]
        for x, y in zip(a.blocks, b.blocks):
            if x.role != "response" and (
                not np.array_equal(x.values, y.values)
                or not np.array_equal(x.mask, y.mask)
            ):
                excitation_mismatch += 1
        if iv.category == "observation":
            expected = perturb(
                a,
                g["cohort"],
                iv.mechanism,
                iv.settings["seed"],
                iv.settings["sigma"],
                iv.settings["missing"],
            )
            perturbation_mismatch += sum(
                not np.array_equal(x.values, y.values)
                or not np.array_equal(x.mask, y.mask)
                for x, y in zip(expected, b.blocks)
            )
            same_graph_mismatch += (
                by[a.id].graph.to_dict() != by[b.id].graph.to_dict()
            )
        if iv.category == "parameter" and g["cohort"] not in {"plate", "yeoh"}:
            initial[g["cohort"]] = max(
                pm.relative(x.values[0], y.values[0])
                for x, y in zip(responses(a), responses(b))
            )
    retries = []
    for a in report["attempts"]:
        if a["status"] != "rejected" or a["cohort"] not in {"euler", "rlc"}:
            continue
        entry = dict(
            group=a["group"],
            structure=a["structure"],
            observation_id=a["observation_id"],
        )
        t = perf_counter()
        try:
            with Memory() as mem:
                entry.update(retry_rejected(a, obs[a["observation_id"]]))
            entry.update(
                accepted=bool(all(entry["gates"].values())),
                sampled_peak_rss_mib=mem.peak,
            )
        except Exception as exc:
            entry.update(error=f"{type(exc).__name__}: {exc}", accepted=False)
        entry["seconds"] = perf_counter() - t
        retries.append(entry)
        print(
            "retry",
            a["structure"],
            entry["accepted"],
            entry.get("metrics"),
            flush=True,
        )
    out = dict(
        fits=fits,
        refinement_retries=retries,
        near_duplicate_audit=near_duplicate_audit(data, report),
        matched_parameter_initial_state_errors=initial,
        wall_seconds=perf_counter() - start,
        known_excitation_block_mismatches=excitation_mismatch,
        perturbation_replay_mismatches=perturbation_mismatch,
        measurement_graph_mismatches=same_graph_mismatch,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    with (path / "private_alternatives.json").open("x") as stream:
        json.dump(jsonable(out), stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
