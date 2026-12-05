"""Bounded, group-atomic production generator; calibration is a distinct namespace."""

import argparse
import hashlib
import json
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.preflight import run as pf
from src.data.preflight.analysis import weak_stream
from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import require
from src.observations import Observation
from src.physics import fit_adapters as pm

PROFILES = {
    "scalar": (
        "single_mode",
        "distinct_zero_velocity",
        "distinct_modal_velocity",
        "rich_modal_velocity",
    ),
    "acoustics": ("short_slow", "moderate", "long", "fast"),
    "euler": (
        "low_variation",
        "independent_velocity",
        "strong_variation",
        "strong_short",
    ),
    "ns": ("single_shell", "multishell", "mixed_modes", "rich_modes"),
    "maxwell": (
        "single_shell",
        "mixed_shell",
        "counterpropagating",
        "rich_modes",
    ),
    "plate": ("low_load", "balanced_pull", "asymmetric_pull", "large_load"),
    "yeoh": ("narrow", "medium", "wide", "very_wide"),
    "rlc": ("step", "multisine", "pulse", "broadband"),
}
REGIMES = ("representative", "weak", "challenging")
RELEASE_SPLITS = (
    ("train", 48),
    ("validation", 8),
    ("interpolation", 8),
    ("parameter_extrapolation", 8),
    ("condition_extrapolation", 8),
)
HELD_OUT = ("M02", "M05", "M15", "M10", "M17", "M18", "M12")


def seed_for(namespace, *parts):
    payload = json.dumps([namespace, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def opaque(namespace, *parts):
    return (
        "x-"
        + hashlib.sha256(json.dumps([namespace, *parts]).encode()).hexdigest()[
            :24
        ]
    )


def plan(namespace, calibration=True):
    """Reserve independent slots; production planning does not generate data."""
    slots = []
    for cohort in pm.COHORTS:
        if calibration:
            splits = ["calibration"] * 12
        else:
            splits = [split for split, n in RELEASE_SPLITS for _ in range(n)]
        for i, split in enumerate(splits):
            profiles = PROFILES[cohort]
            if not calibration and cohort == "euler":
                # Strong-short was a useful stress test, but exhausted two
                # common-refinement draws in calibration. Use already tested
                # moderate/strong independent-velocity protocols instead.
                profiles = (
                    "low_variation",
                    "independent_velocity",
                    "strong_variation",
                    "independent_velocity",
                )
            slots.append(
                dict(
                    group=opaque(namespace, cohort, i, "group"),
                    cohort=cohort,
                    index=i,
                    partition=split,
                    seed=seed_for(namespace, cohort, i, "draw"),
                    profile=profiles[(i // 3) % 4],
                    regime=REGIMES[i % 3],
                )
            )
    return slots


def release_manifest(namespace="lab4-release-2026-v1"):
    slots = plan(namespace, False)
    # Group-level membership is fixed before generation, and every descendant
    # inherits it. Held-out folds filter labels AND pair edges in train/val.
    folds = {
        mid: dict(
            exclude_from_train_validation=[mid],
            test_partition="interpolation",
            test_required_structure=mid,
            exclude_pair_if_endpoint_hidden=True,
            exclude_equivalent_representations=True,
        )
        for mid in HELD_OUT
    }
    partitions = {
        name: [s["group"] for s in slots if s["partition"] == name]
        for name, _ in RELEASE_SPLITS
    }
    for mid, fold in folds.items():
        cohort = next(k for k, v in pm.COHORTS.items() if mid in v)
        fold["train_groups"] = partitions["train"]
        fold["validation_groups"] = partitions["validation"]
        fold["test_groups"] = [
            s["group"]
            for s in slots
            if s["partition"] == "interpolation" and s["cohort"] == cohort
        ]
    return dict(
        namespace=namespace,
        generated=False,
        groups=slots,
        partitions=partitions,
        held_out_folds=folds,
        supplementary_impedance=dict(
            groups_per_cohort=20, cohort="rlc", inherits_lineage=True
        ),
        note="Private reservation manifest, not generated evaluation records.",
    )


def design_config(slot, attempt):
    """Cross acquisition profile with material regime, using independent draw seeds."""
    rng = np.random.default_rng(seed_for(slot["seed"], attempt))

    def u(a, b):
        return float(rng.uniform(a, b))

    co = slot["cohort"]
    pr = slot["profile"]
    reg = slot["regime"]
    c = pm.draw_config(co, reg, rng)
    c["acquisition_profile"] = pr
    # Public resolution is independent of the structural label and material regime.
    high = bool(rng.integers(2))
    if co in {"scalar", "acoustics", "ns"}:
        c.update(n=32 if high else 24, nt=49 if high else 33)
    if co == "euler":
        c.update(n=32, nt=33)
    if co == "maxwell":
        c.update(n=16 if high else 12, nt=25 if high else 17)
    if co == "yeoh":
        c["count"] = 60 if high else 30
    if co == "scalar":
        k = (
            1
            if pr == "single_mode"
            else 6
            if pr == "rich_modal_velocity"
            else 4
        )
        allm = [(i, j) for i in range(1, 4) for j in range(1, 4)]
        # Avoid nearly equal eigenvalues in multi-mode experiments.
        modes = []
        eigen = []
        for j in rng.permutation(len(allm)):
            m = allm[j]
            e = (m[0] / c["lx"]) ** 2 + (m[1] / c["ly"]) ** 2
            if all(abs(e - v) > 0.2 for v in eigen):
                modes.append(m)
                eigen.append(e)
            if len(modes) == k:
                break
        a = rng.choice([-1, 1], len(modes)) * rng.uniform(0.5, 1.0, len(modes))
        a *= u(0.7, 1.3) / np.linalg.norm(a)
        velocities = (
            np.zeros(len(a))
            if pr in {"single_mode", "distinct_zero_velocity"}
            else (
                rng.choice([-1, 1], len(a))
                * rng.uniform(0.15, 0.45, len(a))
                * np.abs(a)
                * np.pi
                * np.sqrt(eigen)
                * c["c"]
            )
        )
        c.update(
            modes=[list(m) for m in modes],
            amplitudes=a.tolist(),
            velocity=velocities.tolist(),
            T=u(0.85, 1.05) if k <= 4 else u(1.1, 1.35),
        )
    elif co == "acoustics":
        settings = {
            "short_slow": (0.4, 0.48, 0.8, 1.1),
            "moderate": (0.55, 0.65, 1.2, 1.7),
            "long": (0.72, 0.8, 1.4, 1.9),
            "fast": (0.6, 0.75, 2.0, 2.5),
        }
        a, b, f, g = settings[pr]
        c.update(
            T=u(a, b),
            frequency=u(f, g),
            material_phases=rng.uniform(0, 2 * np.pi, 3).tolist(),
        )
    elif co == "euler":
        # Smooth low-wavenumber fields reduce numerical diffusion while
        # independent velocity phases make kinetic pressure corrections vary.
        c.update(
            k=1,
            T=u(0.08, 0.115),
            velocity_phases=rng.uniform(0, 2 * np.pi, 2).tolist(),
            velocity_variation=u(
                *{
                    "low_variation": (0.15, 0.25),
                    "independent_velocity": (0.35, 0.5),
                    "strong_variation": (0.55, 0.7),
                    "strong_short": (0.55, 0.7),
                }[pr]
            ),
        )
        if pr == "strong_short":
            c["T"] = u(0.08, 0.09)
        c["amp"] = min(c["amp"], 0.13)
        c["initial_gamma"] = c["gamma"]
    elif co == "ns":
        modes = (
            [(1, 1)]
            if pr == "single_shell"
            else [(1, 1), (2, 1), (1, -2)]
            if pr == "multishell"
            else [(1, 0), (1, 2), (2, -1), (3, 1)]
            if pr == "mixed_modes"
            else [(1, 1), (2, 1), (1, -2), (3, 1), (1, 3)]
        )
        c.update(
            modes=modes,
            coefficients=rng.uniform(0.3, 1, len(modes)).tolist(),
            phases=rng.uniform(0, 2 * np.pi, len(modes)).tolist(),
        )
    elif co == "maxwell":
        if pr == "single_shell":
            modes = [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
        else:
            modes = [(1, 0, 0), (0, 1, 1), (1, 1, 1), (1, 0, -1)]
        if pr == "rich_modes":
            modes += [(0, 1, 0), (1, -1, 0)]
        pol = []
        for k in modes:
            k = np.asarray(k)
            a = rng.normal(size=3)
            a -= k * np.dot(k, a) / np.dot(k, k)
            a /= np.linalg.norm(a)
            pol.append(a.tolist())
        c.update(
            modes=modes,
            polarizations=pol,
            amplitudes=rng.uniform(0.2, 1, len(modes)).tolist(),
            phases=rng.uniform(0, 2 * np.pi, len(modes)).tolist(),
            directions=(
                [1] * len(modes)
                if pr == "mixed_shell"
                else rng.choice([-1, 1], len(modes)).tolist()
            ),
        )
    elif co == "plate":
        limits = {
            "low_load": (0.6, 0.72, 0.25, 0.45),
            "balanced_pull": (0.8, 0.95, 0.7, 0.9),
            "asymmetric_pull": (0.85, 1.05, 0.25, 0.4),
            "large_load": (1.05, 1.2, 0.75, 1.0),
        }
        a, b, d, e = limits[pr]
        c.update(top=u(a, b), ratio=u(d, e))
    elif co == "yeoh":
        c["upper"] = u(
            *{
                "narrow": (1.1, 1.3),
                "medium": (1.6, 1.9),
                "wide": (2.2, 2.5),
                "very_wide": (2.7, 3.0),
            }[pr]
        )
    elif co == "rlc":
        c["protocol"] = pr
        c["intervals"] = 3200 if high else 1600
        c["T"] = u(0.45e-3, 0.75e-3)
        c["excitation_omega"] = float(1 / np.sqrt(c["L"] * c["C"]))
        # The calibration used the nominal circuit frequency to exercise the
        # original generator. Production randomizes the known excitation
        # relative to it so a pulse cannot encode the exact private LC product.
        if slot["partition"] != "calibration":
            c["excitation_omega"] *= u(0.85, 1.15)
        if pr == "broadband":
            c["tones"] = [
                u(0.22, 0.4),
                u(0.6, 0.85),
                u(1.25, 1.65),
                u(2.0, 2.6),
            ]
            a = rng.uniform(0.3, 1, 4)
            c["weights"] = (a / a.sum()).tolist()
        c["reference_dps"] = max(
            45,
            int(
                max(c.get("tones", c["frequencies"]))
                * c["excitation_omega"]
                * c["T"]
                / 2
            )
            + 35,
        )
    # The reserved production extrapolation partitions use disjoint ranges.
    if slot["partition"] == "parameter_extrapolation":
        key, lo, hi = {
            "scalar": ("c", 1.5, 1.8),
            "acoustics": ("rho0", 1.3, 1.5),
            "euler": ("gamma", 1.7, 1.8),
            "ns": ("nu", 0.25, 0.35),
            "maxwell": ("epsilon", 6.5, 8),
            "plate": ("mu", 1.8, 2.2),
            "yeoh": ("C10", 0.45, 0.6),
            "rlc": ("R", 22, 30),
        }[co]
        c[key] = u(lo, hi)
        c["ood_parameter"] = [key, lo, hi]
        # Not all members express the changed parameter: scalar heat controls
        # and resistance-free circuits also get an active out-of-range scale.
        if co == "scalar":
            c["alpha"] = u(0.09, 0.12)
        if co == "rlc":
            c["L"] = u(0.0022, 0.0028)
        if co == "euler":
            c["initial_gamma"] = c["gamma"]
        if co == "maxwell":
            c["initial_epsilon"] = c["epsilon"]
    if slot["partition"] == "condition_extrapolation":
        # Deliberate disjoint acquisition/experimental condition, not a new law.
        if co == "scalar":
            c["T"] = u(1.5, 1.65)
        elif co == "acoustics":
            c["T"] = u(0.9, 1.0)
        elif co == "euler":
            c["T"] = u(0.13, 0.15)
        elif co == "ns":
            c["T"] = u(1.1, 1.2)
        elif co == "maxwell":
            c["length"] = u(0.045, 0.05)
        elif co == "plate":
            c["ratio"] = u(0.1, 0.2)
        elif co == "yeoh":
            c["upper"] = u(3.1, 3.4)
        elif co == "rlc":
            c["T"] = u(0.8e-3, 0.9e-3)
            c["reference_dps"] += 15
    return pf.jsonable(c)


def shift_bounded(value, lo, hi, factor=1.08):
    require(lo <= value <= hi, "Draw outside assigned parameter bounds")
    new = value * factor if value * factor <= hi else value / factor
    if new < lo or new > hi:
        new = (value + (hi if value < (hi + lo) / 2 else lo)) / 2
    require(lo <= new <= hi and new != value, "Invalid bounded variant")
    return float(new)


def parameter_config(co, mid, c):
    out = dict(c)
    # The weak RLC order stratum is preserved: vary a coefficient, not order.
    key, lo, hi = {
        "scalar": ("alpha", 0.015, 0.08)
        if mid.startswith("M03")
        else ("c", 0.65, 1.35),
        "acoustics": ("K0", 0.7, 1.4),
        "euler": ("gamma", 1.25, 1.65),
        "ns": ("nu", 0.03, 0.2),
        "maxwell": ("epsilon", 2.0, 6.0),
        "plate": ("mu", 0.6, 1.6),
        "yeoh": ("C10", 0.1, 0.4),
        "rlc": ("L", 0.0005, 0.002)
        if mid.endswith("_zero")
        else ("R", 5.0, 20.0),
    }[co]
    if "ood_parameter" in c:
        if co == "scalar" and mid.startswith("M03"):
            key, lo, hi = "alpha", 0.09, 0.12
        elif co == "rlc" and mid.endswith("_zero"):
            key, lo, hi = "L", 0.0022, 0.0028
        else:
            key, lo, hi = c["ood_parameter"]
    else:
        # Preserve the design material stratum, in addition to the global interval.
        i = REGIMES.index(c["category"])
        if co == "scalar" and mid.startswith("M03"):
            lo, hi = [(0.02, 0.06), (0.015, 0.03), (0.07, 0.08)][i]
        elif co == "euler":
            lo, hi = [(1.35, 1.55), (1.3, 1.5), (1.60, 1.65)][i]
        elif co == "ns":
            lo, hi = [(0.06, 0.12), (0.1, 0.2), (0.03, 0.04)][i]
        elif co == "maxwell":
            lo, hi = [(3.0, 5.0), (5.0, 6.0), (2.0, 2.3)][i]
        elif co == "plate":
            lo, hi = [(0.8, 1.3), (0.6, 0.9), (1.45, 1.6)][i]
    out[key] = shift_bounded(c[key], lo, hi)
    if co == "euler":
        out["initial_gamma"] = c["initial_gamma"]
    if co == "maxwell":
        out["initial_epsilon"] = c["initial_epsilon"]
    # Known voltage does not change with reference circuit scales.
    return out, key


def condition_config(co, c):
    out = dict(c)
    key, lo, hi = {
        "scalar": ("T", 0.8, 1.4),
        "acoustics": ("T", 0.4, 0.8),
        "euler": ("T", 0.08, 0.12),
        "ns": ("T", 0.4, 1.0),
        "maxwell": ("duration_factor", 0.8, 1.5),
        "plate": ("ratio", 0.25, 1.0),
        "yeoh": ("upper", 1.1, 3.0),
        "rlc": ("T", 0.45e-3, 0.75e-3),
    }[co]
    if not lo <= c[key] <= hi:
        lo, hi = {
            "scalar": (1.5, 1.65),
            "acoustics": (0.9, 1.0),
            "euler": (0.13, 0.15),
            "ns": (1.1, 1.2),
            "plate": (0.1, 0.2),
            "yeoh": (3.1, 3.4),
            "rlc": (0.8e-3, 0.9e-3),
        }[co]
    out[key] = shift_bounded(c[key], lo, hi, 1.12)
    return out, key


def specs_for(slot, c, calibration):
    co = slot["cohort"]
    i = slot["index"]
    models = pm.COHORTS[co]
    items = [(mid, "base", c, None) for mid in models]
    # Exactly 3 parameter and 2 condition groups/structure during calibration.
    # The 80-group release has exactly 20 and 10, distributed across partitions.
    if i in {1, 5, 9} if calibration else i % 4 == 1:
        for mid in models:
            v, k = parameter_config(co, mid, c)
            items.append((mid, "parameter", v, k))
    if i in {3, 8} if calibration else i % 8 == 3:
        for mid in models:
            v, k = condition_config(co, c)
            items.append((mid, "condition", v, k))
    return items


def euler_level(mid, c, grid, previous=None):
    """Reuse the coarse public trajectory when refining, not a separate coarse label."""
    t = np.linspace(0, c["T"], c["nt"])
    n = c["n"]
    started = perf_counter()
    if previous is None:
        q0 = pm.euler_at(mid, c, grid // 2, t)
        previous = pm.restrict(q0, n)
        del q0
    q = pm.euler_at(mid, c, grid, t)
    pub = pm.restrict(q, n)
    generated = perf_counter()
    weak, boundary, p = weak_stream(mid, q, t, c["gamma"])
    step = pm.euler_step(mid, c, q[0])
    rho = float(q[..., 0].min())
    err = [
        pm.relative(pub[..., j], previous[..., j]) for j in (0, slice(1, 3), 3)
    ]
    dyn = [
        pm.relative(
            pub[..., j] - pub[0, ..., j], previous[..., j] - previous[0, ..., j]
        )
        for j in (0, slice(1, 3), 3)
    ]
    del q
    x = (np.arange(n) + 0.5) / n
    obs, bindings = pm.grid_obs(
        (t, x, x),
        {"rho": pub[..., 0], "m": pub[..., 1:3], "E": pub[..., 3]},
        location="cell_center",
    )
    metrics = dict(
        refinement_errors=err,
        dynamic_refinement_errors=dyn,
        weak_residual=weak,
        boundary_flux_residual=boundary,
        discrete_step_error=step,
        minimum_pressure=p,
        minimum_density=rho,
        internal_grid=grid,
        numerical_error=max(err),
    )
    gates = dict(
        positive=p > 0 and rho > 0,
        discrete=step < 1e-8,
        refinement=max(err) < 0.01,
        weak=max(weak, boundary) < 0.01,
    )
    return pm.result(
        obs,
        pm.coupled.coupled_graph(mid),
        {"gamma": c["gamma"]},
        bindings,
        metrics,
        gates,
        started,
        generated,
    ), pub


def generate_group(slot, c, calibration=True):
    """Return ALL accepted siblings or none; explicit bounded common refinement."""
    specs = specs_for(slot, c, calibration)
    co = slot["cohort"]
    levels = (
        (256, 512) if co == "euler" else (8, 16, 32) if co == "rlc" else (None,)
    )
    previous = {}
    history = []
    for level in levels:
        objects = {}
        rows = []
        for mid, variant, config, target in specs:
            key = (mid, variant)
            started = perf_counter()
            row = dict(
                structure=mid, variant=variant, level=level, config=config
            )
            try:
                with pf.Memory() as mem:
                    if co == "euler":
                        g, pub = euler_level(
                            mid, config, level, previous.get(key)
                        )
                        previous[key] = pub
                    else:
                        cc = (
                            {**config, "internal_factor": level}
                            if co == "rlc"
                            else config
                        )
                        g = pm.GENERATORS[co](mid, cc)
                ok = all(g.gates.values())
                row.update(
                    gates=g.gates,
                    metrics=g.metrics,
                    accepted=bool(ok),
                    generation_seconds=g.generation_seconds,
                    validation_seconds=g.validation_seconds,
                    peak_rss_mib=mem.peak,
                )
                objects[key] = (g, config, target)
            except Exception as exc:
                row.update(accepted=False, error=f"{type(exc).__name__}: {exc}")
            row["elapsed_seconds"] = perf_counter() - started
            rows.append(pf.jsonable(row))
        history.extend(rows)
        if all(r["accepted"] for r in rows):
            return objects, history, level
        # Repeating all siblings is intentional even if one passed.
        # Exceptions and FEM domain failures cannot be fixed by refining time.
        if co not in {"euler", "rlc"} or any("error" in r for r in rows):
            break
    return None, history, None


def measurement_settings(slot):
    # Exact 60/20/20 (up to rounding) with independently shuffled assignment.
    n = 12 if slot["partition"] == "calibration" else 80
    rng = np.random.default_rng(
        seed_for(slot["cohort"], n, "measurement_policy")
    )
    kinds = ["add_noise"] * round(0.6 * n) + ["mask"] * round(0.2 * n)
    kinds += ["shuffle"] * (n - len(kinds))
    kinds = rng.permutation(kinds)
    rg = np.random.default_rng(seed_for(slot["seed"], "measurement"))
    return dict(
        kind=str(kinds[slot["index"]]),
        seed=int(rg.integers(2**31)),
        sigma=float(np.exp(rg.uniform(np.log(0.005), np.log(0.03)))),
        missing=float(rg.uniform(0.05, 0.2)),
        window=5,
    )


def make_dataset(slot, objects, configs, level):
    data = Dataset([], [], [], [])
    gid = slot["group"]
    co = slot["cohort"]
    settings = measurement_settings(slot)
    entries = {}

    def pair(a, b, category, target, mechanism, details):
        pid = opaque(gid, a.id, b.id, category)
        data.pairs.append(Pair(pid, a.id, b.id))
        data.interventions.append(
            Intervention(
                pid, category, target, mechanism, details, {"group": gid}
            )
        )

    for (mid, variant), (g, c, target) in objects.items():
        oid = opaque(gid, mid, variant)
        obs = replace(g.observation, id=oid)
        truth = GroundTruth(
            oid,
            mid.split("_")[0],
            g.graph,
            g.parameters,
            dict(
                kind="generated",
                group=gid,
                structure=mid,
                variant=variant,
                config=c,
                resolution=level,
                accepted=True,
            ),
            g.bindings,
        )
        data.observations.append(obs)
        data.truth.append(truth)
        entries[mid, variant] = (obs, truth)
    for a, b, target in pf.STRUCTURAL[co]:
        pair(
            entries[a, "base"][0],
            entries[b, "base"][0],
            "structural",
            target,
            "replace",
            {"structures": [a, b]},
        )
    for (mid, variant), (obs, truth) in entries.items():
        base, bt = entries[mid, "base"]
        if variant == "parameter":
            changed = [
                k for k, v in bt.parameters.items() if truth.parameters[k] != v
            ]
            require(changed, "Parameter did not change")
            pair(
                base,
                obs,
                "parameter",
                changed[0],
                "scale",
                {"changed_parameters": changed},
            )
        elif variant == "condition":
            require(
                bt.parameters == truth.parameters,
                "Condition changed generating parameters",
            )
            pair(
                base, obs, "condition", objects[mid, variant][2], "replace", {}
            )
    for mid in pm.COHORTS[co]:
        obs, truth = entries[mid, "base"]
        oid = opaque(gid, mid, "measurement")
        blocks = pf.perturb(
            obs,
            co,
            settings["kind"],
            settings["seed"],
            settings["sigma"],
            settings["missing"],
        )
        out = Observation(oid, obs.supports, blocks)
        data.observations.append(out)
        data.truth.append(
            replace(
                truth,
                observation_id=oid,
                provenance={
                    **truth.provenance,
                    "kind": "measurement_perturbation",
                    "reference": obs.id,
                },
            )
        )
        pair(
            obs,
            out,
            "observation",
            "all_observed",
            settings["kind"],
            {k: v for k, v in settings.items() if k != "kind"},
        )
    data.validate()
    return data, settings


def write_json(path, obj):
    with Path(path).open("x") as f:
        json.dump(pf.jsonable(obj), f, indent=2, allow_nan=False)


def combine(datasets, seed):
    data = Dataset([], [], [], [])
    for d in datasets:
        data.observations.extend(d.observations)
        data.truth.extend(d.truth)
        data.pairs.extend(d.pairs)
        data.interventions.extend(d.interventions)
    rng = np.random.default_rng(seed)
    for x in (data.observations, data.truth, data.pairs, data.interventions):
        rng.shuffle(x)
    data.validate()
    return data


def inference_view(data, observation_ids=None):
    """Primary single-record forecasting view, without directed pair topology.

    The complete archive preserves physical intervention relationships. Serving
    mixed structural edges as a single public network exposes label-specific
    degrees and orientation; this view deliberately does not expose that graph.
    """
    ids = None if observation_ids is None else set(observation_ids)
    return dict(
        schema="lab4-public-v1",
        observations=[
            o.to_dict() for o in data.observations if ids is None or o.id in ids
        ],
        pairs=[],
    )


def partition_records(data, slots, partition, held_out=None):
    """Private lineage-based selection. No descendant crosses partitions."""
    groups = {s["group"] for s in slots if s["partition"] == partition}
    ids = {
        t.observation_id
        for t in data.truth
        if t.provenance["group"] in groups
        and (
            held_out is None
            or (
                (t.provenance["structure"] != held_out)
                if partition in ("train", "validation")
                else (t.provenance["structure"] == held_out)
            )
        )
    }
    pairs = [
        p.id for p in data.pairs if p.reference in ids and p.modified in ids
    ]
    return sorted(ids), sorted(pairs)


def run(
    output,
    namespace="lab4-calibration-2026-v1",
    cohorts=None,
    *,
    calibration=True,
    limit=None,
    indices=None,
    attempt_start=0,
    max_attempts=3,
    profile_override=None,
):
    if not calibration:
        require(
            len(namespace) >= 64
            and namespace
            not in {"lab4-release-2026-v1", "lab4-calibration-2026-v1"},
            "Production requires the private reservation namespace, not the published calibration namespace",
        )
    output = Path(output)
    require(not output.exists(), "Output already exists")
    output.mkdir(parents=True)
    slots = plan(namespace, calibration)
    if cohorts:
        slots = [s for s in slots if s["cohort"] in cohorts]
    if indices is not None:
        slots = [s for s in slots if s["index"] in indices]
    if profile_override is not None:
        require(
            calibration
            and attempt_start > 0
            and all(profile_override in PROFILES[s["cohort"]] for s in slots),
            "Profile replacement is only for an explicit bounded calibration recovery",
        )
        slots = [
            {**s, "original_profile": s["profile"], "profile": profile_override}
            for s in slots
        ]
    if limit is not None:
        slots = slots[:limit]
    write_json(
        output / "private_release_plan.json",
        release_manifest() if calibration else release_manifest(namespace),
    )
    start = perf_counter()
    manifest = []
    shardbuf = []
    groupbuf = []
    shard_counter = 0
    # Per-group checkpoint reports are written as the run proceeds.
    (output / "private_groups").mkdir()

    def flush():
        nonlocal shard_counter, shardbuf, groupbuf
        if not shardbuf:
            return
        shard = opaque(namespace, "shard", shard_counter)
        d = combine(shardbuf, seed_for(namespace, shard, "shuffle"))
        p = output / shard
        d.save(p)
        restored = Dataset.load(p)
        require(
            len(restored.observations) == len(d.observations),
            "Shard round-trip count mismatch",
        )
        for a, b in zip(d.observations, restored.observations):
            require(a.to_dict() == b.to_dict(), "Observation mismatch")
        require(
            pf.jsonable(d.private_dict())
            == pf.jsonable(restored.private_dict()),
            "Private mismatch",
        )
        if not calibration:
            # The trusted archive retains all pairs; the default shareable
            # production artifact is separately written without pair topology.
            with (p / "inference.json").open("x") as f:
                json.dump(
                    inference_view(d), f, separators=(",", ":"), allow_nan=False
                )
            public, edges = Dataset.read_public(p / "inference.json")
            require(
                len(public) == len(d.observations) and not edges,
                "Unsafe inference export",
            )
        for g in groupbuf:
            g["shard"] = shard
        for g in groupbuf:
            write_json(output / "private_groups" / (g["group"] + ".json"), g)
        shardbuf = []
        groupbuf = []
        shard_counter += 1

    for slot in slots:
        t = perf_counter()
        attempts = []
        accepted = None
        print(
            slot["cohort"],
            slot["index"],
            slot["profile"],
            slot["regime"],
            flush=True,
        )
        for k in range(attempt_start, attempt_start + max_attempts):
            c = design_config(slot, k)
            objs, h, level = generate_group(slot, c, calibration)
            attempts.append(
                dict(
                    attempt=k,
                    config=c,
                    results=h,
                    accepted=objs is not None,
                    level=level,
                )
            )
            if objs is not None:
                accepted = (objs, c, level)
                break
            print(
                "  rejected group",
                k,
                "failed",
                [
                    (
                        r["structure"],
                        r["variant"],
                        r.get("error"),
                        [x for x, y in r.get("gates", {}).items() if not y],
                    )
                    for r in h
                    if not r["accepted"]
                ][-6:],
                flush=True,
            )
        g = {**slot, "attempts": attempts, "accepted": accepted is not None}
        if accepted:
            objs, c, level = accepted
            data, settings = make_dataset(slot, objs, c, level)
            g.update(
                config=c,
                level=level,
                measurement=settings,
                observation_ids=[o.id for o in data.observations],
                pair_ids=[p.id for p in data.pairs],
            )
            shardbuf.append(data)
            groupbuf.append(g)
        g["seconds"] = perf_counter() - t
        manifest.append(g)
        if not accepted:
            write_json(output / "private_groups" / (g["group"] + ".json"), g)
        if len(shardbuf) >= 3:
            flush()
        print(
            "  accepted" if accepted else "  exhausted",
            "level",
            g.get("level"),
            "seconds",
            round(g["seconds"], 2),
            flush=True,
        )
        if not accepted and not calibration:
            print(
                "Production halted on exhausted matched slot; reservation remains unchanged.",
                flush=True,
            )
            break
    flush()
    write_json(
        output / "private_manifest.json",
        dict(
            namespace=namespace,
            groups=manifest,
            completed=len(manifest) == len(slots)
            and all(g["accepted"] for g in manifest),
            reserved_slot_count=len(slots),
            counts=dict(
                accepted=sum(s["accepted"] for s in manifest),
                attempted=len(manifest),
                observations=sum(
                    len(s.get("observation_ids", [])) for s in manifest
                ),
                pairs=sum(len(s.get("pair_ids", [])) for s in manifest),
                shards=shard_counter,
            ),
            wall_seconds=perf_counter() - start,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--namespace", default="lab4-calibration-2026-v1")
    p.add_argument("--cohorts", nargs="+", choices=list(pm.COHORTS))
    p.add_argument(
        "--release-plan",
        type=Path,
        help="Private reservation manifest; explicit production opt-in",
    )
    p.add_argument("--limit", type=int, help="Optional bounded group count")
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--attempt-start", type=int, default=0)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--profile-override")
    a = p.parse_args()
    if a.release_plan:
        reservation = json.loads(a.release_plan.read_text())
        ns = reservation["namespace"]
        require(
            reservation == pf.jsonable(release_manifest(ns)),
            "Reservation does not match production planning rules",
        )
        run(a.output, ns, a.cohorts, calibration=False, limit=a.limit)
    else:
        run(
            a.output,
            a.namespace,
            a.cohorts,
            limit=a.limit,
            indices=a.indices,
            attempt_start=a.attempt_start,
            max_attempts=a.max_attempts,
            profile_override=a.profile_override,
        )
