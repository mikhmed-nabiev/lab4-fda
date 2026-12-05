"""Execute only the three-group-per-cohort Step 6.3 preflight.

All acceptance decisions, generator settings and lineage are private.
Numerically rejected but finite records remain in this diagnostic archive;
they are explicitly not release data.
"""

import argparse
import hashlib
import json
import resource
import threading
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import require
from src.observations import Observation
from src.physics import circuits, pilots
from src.physics import fit_adapters as pm

STRUCTURAL = {
    "scalar": [("M01", "M02", "gamma"), ("M03", "M03_zero", "beta")],
    "acoustics": [("M04", "M05", "modulation")],
    "euler": [("M06", "M15", "pressure_closure")],
    "ns": [],
    "maxwell": [],
    "plate": [
        ("M09", "M17", "second_invariant"),
        ("M09", "M18", "finite_stretch_limit"),
    ],
    "yeoh": [("M10", "M10_linear", "C20")],
    "rlc": [
        ("M11", "M12", "fractional_orders"),
        ("M11", "M11_zero", "R"),
        ("M12", "M12_zero", "R"),
    ],
}
PARAMETER_VARIANTS = {
    "scalar": ("M02", "c", 1.08),
    "acoustics": ("M05", "epsilon", 1.15),
    "euler": ("M06", "gamma", 1.04),
    "ns": ("M07", "nu", 1.15),
    "maxwell": ("M08", "epsilon", 1.12),
    "plate": ("M09", "mu", 1.12),
    "yeoh": ("M10", "C10", 1.12),
    "rlc": ("M11", "R", 1.15),
}


def jsonable(x):
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def rms(x):
    # Canonical reduction order, independent of solver view/JSON layout.
    return float(np.sqrt(np.mean(np.abs(np.ascontiguousarray(x)) ** 2)))


def responses(o):
    return [b for b in o.blocks if b.role == "response"]


def distance(a, b):
    return float(
        np.sqrt(
            np.mean(
                [
                    pm.relative(x.values, y.values) ** 2
                    for x, y in zip(responses(a), responses(b))
                ]
            )
        )
    )


def initial_distance(a, b, cohort):
    if cohort == "plate":
        return None  # no temporal initial state
    if cohort == "yeoh":
        return None
    return float(
        np.sqrt(
            np.mean(
                [
                    pm.relative(x.values[0], y.values[0]) ** 2
                    for x, y in zip(responses(a), responses(b))
                ]
            )
        )
    )


def sensitivity(J):
    s = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(s > max(s[0], 1e-30) * 1e-7))
    return dict(
        singular_values=s.tolist(),
        rank=rank,
        parameter_count=J.shape[1],
        condition=float(s[0] / s[-1]) if s[-1] > 0 else None,
    )


def finite_jac(fn, z):
    eye = np.eye(len(z)) * 1e-5
    return np.column_stack([(fn(z + d) - fn(z - d)) / 2e-5 for d in eye])


def scalar_fit(source, target, config, obs):
    """Conditional alternative fit with measured initial field and modal support."""
    modal, *_ = pilots.generators()
    modes = modal.RectModes(
        modes=tuple(map(tuple, config["modes"])),
        lx=config["lx"],
        ly=config["ly"],
    )
    t, x, y = obs.supports["s0"].coordinates
    pts = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    basis = modes.basis(pts)
    data = responses(obs)[0].values.reshape(len(t), -1)
    amplitudes = np.linalg.lstsq(basis, data.T, rcond=None)[0].T
    first = amplitudes[0]
    eig = modes.eigenvalues

    def setup(mid):
        if mid.startswith("M03"):
            names = ["alpha"] + ([] if mid.endswith("_zero") else ["beta"])
            x0 = [0.04] + ([0.2] if len(names) == 2 else [])
            lo = [0.015] + ([0.02] if len(names) == 2 else [])
            hi = [0.12] + ([1.0] if len(names) == 2 else [])

            def predict(z):
                return pm.scalar_exact(
                    mid,
                    t,
                    eig,
                    first,
                    np.zeros_like(first),
                    dict(zip(names, z)),
                )

            ztrue = [config[k] for k in names]
        else:
            names = ["c"] + (["gamma"] if mid == "M02" else [])
            x0 = [1.0] + ([0.2] if mid == "M02" else []) + [0.0] * len(first)
            lo = [0.65] + ([0.03] if mid == "M02" else []) + [-5.0] * len(first)
            hi = [1.8] + ([1.6] if mid == "M02" else []) + [5.0] * len(first)

            def predict(z):
                return pm.scalar_exact(
                    mid, t, eig, first, z[len(names) :], dict(zip(names, z))
                )

            ztrue = [config[k] for k in names] + config["velocity"]
        return (
            np.array(x0),
            np.array(lo),
            np.array(hi),
            predict,
            np.array(ztrue),
        )

    x0, lo, hi, predict, _ = setup(target)
    scale = np.linalg.norm(amplitudes)
    fit = least_squares(
        lambda z: (predict(z) - amplitudes).ravel() / scale,
        x0,
        bounds=(lo, hi),
        max_nfev=120,
    )
    candidate = predict(fit.x) @ basis.T
    _, _, _, forward, ztrue = setup(source)
    # Parameter directions only (initial modal velocity is a separate nuisance).
    param_count = 2 if source in {"M02", "M03"} else 1
    scales = np.maximum(np.abs(ztrue[:param_count]), 1e-8)
    J = finite_jac(
        lambda z: (
            forward(np.r_[z * scales, ztrue[param_count:]]) / scale
        ).ravel(),
        ztrue[:param_count] / scales,
    )
    return dict(
        separation=pm.relative(candidate, data),
        successful=bool(fit.success),
        nfev=int(fit.nfev),
        local_parameter_sensitivity=sensitivity(J),
        note="Measured initial field projected on private sampled modal support; wave initial velocities fitted as nuisances",
    )


def yeoh_fit(source, target, c, obs):
    x = obs.supports["s0"].coordinates[:, 0]
    y = responses(obs)[0].values
    d = 2 * x - 2 / x**2
    s = x * x + 2 / x - 3
    X = np.column_stack((d, 2 * s * d))
    Xt = X if target == "M10" else X[:, :1]
    # Physical positive bounds, with a near-zero quadratic limit allowed.
    fit = lsq_linear(
        Xt,
        y,
        bounds=(
            [0.05, 0.0] if target == "M10" else [0.05],
            [0.6, 0.2] if target == "M10" else [0.6],
        ),
    )
    local = X[:, : 2 if source == "M10" else 1]
    p = np.array([c["C10"], c["C10"] * c["ratio"]])[: local.shape[1]]
    return dict(
        separation=pm.relative(Xt @ fit.x, y),
        successful=bool(fit.success),
        nfev=int(fit.nit),
        local_parameter_sensitivity=sensitivity(local * p / np.linalg.norm(y)),
        note="Bounded linear least squares on the same measured stretches; closure includes zero quadratic coefficient",
    )


def rlc_fit(source, target, c, obs):
    """Fit independent nuisance parameters; excitation is held fixed."""
    t = obs.supports["s0"].coordinates[0]
    y = responses(obs)[0].values
    stride = 2
    fine = np.linspace(0, c["T"], stride * (len(t) - 1) + 1)
    w = circuits.REFERENCE_OMEGA

    def setup(mid):
        frac = mid.startswith("M12")
        resistance = not mid.endswith("_zero")
        names = (
            (["R"] if resistance else [])
            + ["L", "C"]
            + (["alpha", "beta"] if frac else [])
        )
        initial = {"R": 10.0, "L": 1e-3, "C": 1e-6, "alpha": 0.88, "beta": 0.88}
        lo = {"R": 0.05, "L": 0.0003, "C": 0.3e-6, "alpha": 0.65, "beta": 0.65}
        hi = {"R": 40.0, "L": 0.003, "C": 3e-6, "alpha": 0.9999, "beta": 0.9999}

        def encode(p):
            return np.array(
                [
                    np.log(p[k]) if k not in {"alpha", "beta"} else p[k]
                    for k in names
                ]
            )

        def decode(z):
            p = {
                k: float(np.exp(a) if k not in {"alpha", "beta"} else a)
                for k, a in zip(names, z)
            }
            if frac:
                p["Lf"] = p.pop("L") * w ** (1 - p["beta"])
                p["Q"] = p.pop("C") * w ** (1 - p["alpha"])
            return p

        return encode(initial), encode(lo), encode(hi), decode, encode, names

    x0, lo, hi, decode, _, _ = setup(target)
    scale = np.linalg.norm(y)

    def predict(z):
        return pm.gl_response(target, decode(z), c, fine)[::stride]

    # Two independent starts, capped work. Both are independent of the true material.
    starts = [x0, (lo + hi) / 2]
    fits = [
        least_squares(
            lambda z: (predict(z) - y) / scale,
            z,
            bounds=(lo, hi),
            max_nfev=45,
            ftol=1e-7,
            xtol=1e-7,
        )
        for z in starts
    ]
    fit = min(fits, key=lambda f: np.linalg.norm(f.fun))
    final_t = np.linspace(0, c["T"], 8 * (len(t) - 1) + 1)
    final = pm.gl_response(target, decode(fit.x), c, final_t)[::8]
    _, _, _, src_decode, src_encode, names = setup(source)
    true = pm.rlc_parameters(source, c)
    if source.startswith("M12"):
        true = {
            **true,
            "L": true["Lf"] / w ** (1 - true["beta"]),
            "C": true["Q"] / w ** (1 - true["alpha"]),
        }
    z = src_encode(true)
    J = finite_jac(
        lambda z: (
            pm.gl_response(source, src_decode(z), c, fine)[::stride] / scale
        ),
        z,
    )
    return dict(
        separation=pm.relative(final, y),
        coarse_fit_separation=pm.relative(predict(fit.x), y),
        fit_resolution_difference=pm.relative(final, predict(fit.x)),
        successful=bool(fit.success),
        nfev=int(sum(f.nfev for f in fits)),
        local_parameter_sensitivity=sensitivity(J),
        note="Two-start bounded fit on 2x public GL grid, candidate evaluated at original 8x grid; local sensitivity on 2x grid",
    )


FITTERS = {"scalar": scalar_fit, "yeoh": yeoh_fit, "rlc": rlc_fit}


def perturb(obs, cohort, kind, seed, sigma, missing):
    """Unified policy, preserving known excitations and shared sample supports."""
    rng = np.random.default_rng(seed)
    order = None
    blocks = []
    if kind == "shuffle":
        count = (
            len(np.unique(obs.supports["s0"].coordinates[:, 0]))
            if cohort == "plate"
            else len(responses(obs)[0].values)
        )
        _, _, shuffle = pilots.generators()
        order = shuffle(np.arange(count), 5, rng)
    for b in obs.blocks:
        if b.role != "response":
            blocks.append(b)
            continue
        a = b.values
        if kind == "add_noise":
            blocks.append(
                replace(b, values=a + sigma * rms(a) * rng.normal(size=a.shape))
            )
        elif kind == "mask":
            avail = rng.random(a.shape) >= missing
            blocks.append(
                replace(b, values=np.where(avail, a, 0.0), mask=avail)
            )
        else:
            out = a.reshape((len(order), -1) + b.value_shape)[order].reshape(
                a.shape
            )
            blocks.append(replace(b, values=out))
    return blocks


def metadata(o):
    return {
        **o.to_dict(),
        "id": None,
        "blocks": [
            {
                k: v
                for k, v in b.to_dict().items()
                if k not in {"values", "mask"}
            }
            for b in o.blocks
        ],
    }


def rss_mib():
    return (
        int(Path("/proc/self/statm").read_text().split()[1])
        * resource.getpagesize()
        / 2**20
    )


class Memory:
    """Sample whole-process RSS; OS high-water mark is also recorded."""

    def __enter__(self):
        self.start = rss_mib()
        self.peak = self.start
        self.stop = threading.Event()

        def run():
            while not self.stop.wait(0.03):
                self.peak = max(self.peak, rss_mib())

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, rss_mib())


def run_preflight(output, seed=631203):
    output = Path(output)
    require(not output.exists(), "Refusing to overwrite preflight")
    rng = np.random.default_rng(seed)
    ids = np.random.default_rng(seed + 1)

    def opaque(p):
        return f"{p}-{ids.bytes(12).hex()}"

    data = Dataset([], [], [], [])
    report = dict(seed=seed, groups=[], attempts=[], separation=[], fits=[])
    total = perf_counter()

    def pair(a, b, category, target, mechanism, settings, gid):
        pid = opaque("p")
        data.pairs.append(Pair(pid, a[0].id, b[0].id))
        data.interventions.append(
            Intervention(
                pid, category, target, mechanism, settings, {"group": gid}
            )
        )

    for cohort, models in pm.COHORTS.items():
        policies = rng.permutation(["add_noise", "mask", "shuffle"])
        for index, diff in enumerate(pm.DIFFICULTIES):
            gid = opaque("g")
            config = jsonable(pm.draw_config(cohort, diff, rng))
            sigma = float(np.exp(rng.uniform(np.log(0.005), np.log(0.03))))
            missing = pm.uniform(rng, 0.05, 0.20)
            kind = str(policies[index])
            noise_seed = int(rng.integers(2**31))
            group = dict(
                group=gid,
                cohort=cohort,
                intended_category=diff,
                config=config,
                partition=("train", "validation", "test")[index],
                perturbation=dict(
                    kind=kind, sigma=sigma, missing=missing, seed=noise_seed
                ),
            )
            report["groups"].append(group)
            print(f"{cohort}/{diff}", flush=True)
            base = {}

            def generate(mid, c, variant="base"):
                attempt = dict(
                    group=gid,
                    cohort=cohort,
                    structure=mid,
                    variant=variant,
                    intended_category=diff,
                    config=c,
                )
                start = perf_counter()
                try:
                    with Memory() as mem:
                        generated = pm.GENERATORS[cohort](mid, c)
                    obs = replace(generated.observation, id=opaque("o"))
                    obs.validate()
                    generated.graph.validate()
                    passed = all(generated.gates.values())
                    truth = GroundTruth(
                        obs.id,
                        mid.split("_")[0],
                        generated.graph,
                        generated.parameters,
                        dict(
                            kind="generated",
                            group=gid,
                            variant=variant,
                            structure=mid,
                            config=c,
                            diagnostic_only=True,
                            accepted=bool(passed),
                        ),
                        generated.bindings,
                    )
                    truth.validate()
                    data.observations.append(obs)
                    data.truth.append(truth)
                    attempt.update(
                        status="accepted" if passed else "rejected",
                        observation_id=obs.id,
                        metrics=generated.metrics,
                        gates=generated.gates,
                        generation_seconds=generated.generation_seconds,
                        validation_seconds=generated.validation_seconds,
                        sampled_peak_rss_mib=mem.peak,
                        rss_start_mib=mem.start,
                    )
                    print(
                        f"  {mid} {variant}: {attempt['status']} ({generated.generation_seconds:.2f}s + "
                        f"{generated.validation_seconds:.2f}s)",
                        flush=True,
                    )
                    return obs, truth, attempt
                except Exception as exc:
                    attempt.update(
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                        failed_seconds=perf_counter() - start,
                    )
                    if "mem" in locals():
                        attempt["sampled_peak_rss_mib"] = mem.peak
                    print(f"  {mid} FAILED: {exc}", flush=True)
                    return None
                finally:
                    report["attempts"].append(attempt)

            for mid in models:
                entry = generate(mid, config)
                if entry is not None:
                    base[mid] = entry
            # Preserve all finite diagnostic records, including failed numerical gates.
            for a, b in combinations(base, 2):
                aa, bb = base[a], base[b]
                d = distance(aa[0], bb[0])
                ea = aa[2]["metrics"]["numerical_error"]
                eb = bb[2]["metrics"]["numerical_error"]
                bound = None if ea is None or eb is None else ea + eb
                report["separation"].append(
                    dict(
                        group=gid,
                        cohort=cohort,
                        category=diff,
                        a=a,
                        b=b,
                        matched_separation=d,
                        initial_separation=initial_distance(
                            aa[0], bb[0], cohort
                        ),
                        numerical_bound_proxy=bound,
                        noise_scale=sigma,
                        matched_vs_uncertainty=None
                        if bound is None
                        else d / max(sigma + bound, 1e-30),
                        metadata_match=metadata(aa[0]) == metadata(bb[0]),
                        both_numerically_accepted=aa[2]["status"]
                        == bb[2]["status"]
                        == "accepted",
                    )
                )
            for a, b, target in STRUCTURAL[cohort]:
                if a in base and b in base:
                    pair(
                        base[a],
                        base[b],
                        "structural",
                        target,
                        "replace",
                        {"structures": [a, b]},
                        gid,
                    )
                    if cohort in FITTERS:
                        for source, dest in ((a, b), (b, a)):
                            start = perf_counter()
                            fit = dict(
                                group=gid,
                                cohort=cohort,
                                category=diff,
                                source=source,
                                alternative=dest,
                            )
                            try:
                                with Memory() as mem:
                                    fit.update(
                                        FITTERS[cohort](
                                            source,
                                            dest,
                                            config,
                                            base[source][0],
                                        )
                                    )
                                ea = base[source][2]["metrics"][
                                    "numerical_error"
                                ]
                                eb = base[dest][2]["metrics"]["numerical_error"]
                                # Proxy only: alternative fit error includes optimization and grid error.
                                bound = (
                                    None
                                    if ea is None or eb is None
                                    else ea
                                    + eb
                                    + fit.get("fit_resolution_difference", 0.0)
                                )
                                fit.update(
                                    numerical_bound_proxy=bound,
                                    noise_scale=sigma,
                                    ratio_to_uncertainty=None
                                    if bound is None
                                    else fit["separation"] / (sigma + bound),
                                    sampled_peak_rss_mib=mem.peak,
                                )
                            except Exception as exc:
                                fit.update(error=f"{type(exc).__name__}: {exc}")
                            fit["seconds"] = perf_counter() - start
                            report["fits"].append(fit)
            if index == 0:
                mid, key, factor = PARAMETER_VARIANTS[cohort]
                if mid in base:
                    c = {**config, key: config[key] * factor}
                    if cohort == "euler":
                        c["initial_gamma"] = config["gamma"]
                    other = generate(mid, c, "parameter")
                    if other is not None:
                        # Config names differ from graph parameter names in the plate/acoustic adapters.
                        changed = next(
                            k
                            for k, v in base[mid][1].parameters.items()
                            if other[1].parameters[k] != v
                        )
                        pair(
                            base[mid],
                            other,
                            "parameter",
                            changed,
                            "scale",
                            {"factor": factor},
                            gid,
                        )
            for mid, (o, t, _) in base.items():
                blocks = perturb(o, cohort, kind, noise_seed, sigma, missing)
                modified = Observation(opaque("o"), o.supports, blocks)
                mt = GroundTruth(
                    modified.id,
                    t.model_id,
                    t.graph,
                    t.parameters,
                    {
                        **t.provenance,
                        "kind": "measurement_perturbation",
                        "reference": o.id,
                    },
                    t.field_bindings,
                )
                data.observations.append(modified)
                data.truth.append(mt)
                pair(
                    (o, t),
                    (modified, mt),
                    "observation",
                    "all_observed",
                    kind,
                    dict(
                        seed=noise_seed, sigma=sigma, missing=missing, window=5
                    ),
                    gid,
                )
    rng.shuffle(data.observations)
    rng.shuffle(data.pairs)
    rng.shuffle(data.truth)
    data.validate()
    report["audit"] = audit(data, report)
    report["record_sizes_bytes"] = {
        o.id: len(json.dumps(o.to_dict(), separators=(",", ":")))
        for o in data.observations
    }
    start = perf_counter()
    data.save(output)
    restored = Dataset.load(output)
    # Check equality one record at a time to avoid materializing a second full JSON tree.
    for a, b in zip(data.observations, restored.observations):
        require(a.to_dict() == b.to_dict(), "Public round-trip mismatch")
    require(
        jsonable(data.private_dict()) == jsonable(restored.private_dict())
        and data.pairs == restored.pairs,
        "Private or pair round-trip mismatch",
    )
    report["serialization_seconds"] = perf_counter() - start
    report["wall_seconds"] = perf_counter() - total
    report["peak_rss_mib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    report["archive_bytes"] = {
        p.name: p.stat().st_size for p in output.iterdir()
    }
    report["counts"] = dict(
        observations=len(data.observations),
        pairs=len(data.pairs),
        attempts=dict(Counter(a["status"] for a in report["attempts"])),
        fits=len(report["fits"]),
    )
    with (output / "private_validation.json").open("x") as stream:
        json.dump(jsonable(report), stream, indent=2, allow_nan=False)
    print(json.dumps(report["counts"]), flush=True)
    return report


def audit(data, report):
    by = {t.observation_id: t for t in data.truth}
    partition = {g["group"]: g["partition"] for g in report["groups"]}
    groups = {oid: t.provenance["group"] for oid, t in by.items()}
    crosses = sum(
        partition[groups[p.reference]] != partition[groups[p.modified]]
        for p in data.pairs
    )
    mismatch = sum(
        groups[p.reference] != groups[p.modified] for p in data.pairs
    )
    hash_partitions = {}
    duplicate = 0
    for o in data.observations:
        h = hashlib.sha256()
        for b in responses(o):
            h.update(str(b.values.shape).encode())
            h.update(b.values.tobytes())
        key = h.hexdigest()
        part = partition[groups[o.id]]
        if key in hash_partitions and hash_partitions[key] != part:
            duplicate += 1
        hash_partitions[key] = part
        pub = o.to_dict()
        require(
            set(pub) == {"id", "supports", "blocks"}, "Public schema changed"
        )
    return dict(
        cross_partition_pairs=crosses,
        cross_group_pairs=mismatch,
        exact_cross_partition_duplicates=duplicate,
        matched_metadata_mismatches=sum(
            not r["metadata_match"] for r in report["separation"]
        ),
        public_schema="existing allowlist",
        permutation_rng_separate_from_id_rng=True,
        group_partition_assignment="illustrative only; same lineage retained",
        statistical_leakage_freedom_established=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=631203)
    args = parser.parse_args()
    run_preflight(args.output, args.seed)


if __name__ == "__main__":
    main()
