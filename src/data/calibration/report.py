"""Summarize measured calibration diagnostics and render scientific figures."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data.calibration import build as cal
from src.data.preflight import run as pf
from src.physics import fit_adapters as pm


def quant(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return (
        dict(
            n=len(x),
            min=float(min(x)),
            median=float(np.median(x)),
            max=float(max(x)),
        )
        if x
        else dict(n=0)
    )


def summarize(path):
    path = Path(path)
    manifest = json.loads((path / "private_manifest.json").read_text())
    diag = json.loads(
        (path / "private_calibration_diagnostics.json").read_text()
    )
    structures = defaultdict(
        lambda: {
            "attempts": 0,
            "passed": 0,
            "accepted": 0,
            "metrics": defaultdict(list),
            "seconds": [],
        }
    )
    cohorts = {}
    allrows = []
    rejections = []
    accepted_rows = []
    for g in manifest["groups"]:
        co = g["cohort"]
        s = cohorts.setdefault(
            co,
            dict(
                groups=0,
                accepted=0,
                first_draw_accepted=0,
                refined=0,
                seconds=0.0,
                draws=0,
                levels=Counter(),
                bytes=0,
            ),
        )
        s["groups"] += 1
        s["accepted"] += g["accepted"]
        s["first_draw_accepted"] += g["accepted"] and len(g["attempts"]) == 1
        s["seconds"] += g["seconds"]
        s["draws"] += len(g["attempts"])
        s["levels"][str(g.get("level"))] += 1
        s["refined"] += bool(g.get("level") in (512, 16, 32))
        for attempt in g["attempts"]:
            for r in attempt["results"]:
                st = structures[r["structure"]]
                st["attempts"] += 1
                st["passed"] += r["accepted"]
                allrows.append(r)
                if not r["accepted"]:
                    rejections.append(
                        dict(
                            group=g["group"],
                            cohort=co,
                            profile=g["profile"],
                            regime=g["regime"],
                            **r,
                        )
                    )
        if not g["accepted"]:
            continue
        for row in g["attempts"][-1]["results"]:
            if row["level"] != g["level"]:
                continue
            r = {
                **row,
                "group": g["group"],
                "cohort": co,
                "profile": g["profile"],
                "regime": g["regime"],
            }
            accepted_rows.append(r)
            st = structures[r["structure"]]
            st["accepted"] += 1
            st["seconds"].append(r["elapsed_seconds"])
            for k, v in r["metrics"].items():
                if isinstance(v, (int, float)) or v is None:
                    st["metrics"][k].append(v)
                elif (
                    isinstance(v, list)
                    and v
                    and all(isinstance(x, (int, float)) for x in v)
                ):
                    st["metrics"][k].append(max(v))
    for co, s in cohorts.items():
        shards = {
            g["shard"]
            for g in manifest["groups"]
            if g["cohort"] == co and g["accepted"]
        }
        s["bytes"] = sum(
            (path / sh / f).stat().st_size
            for sh in shards
            for f in ("public.json", "private.json")
        )
        s["observations"] = sum(
            len(g.get("observation_ids", []))
            for g in manifest["groups"]
            if g["cohort"] == co
        )
    for st in structures.values():
        st["metrics"] = {k: quant(v) for k, v in st["metrics"].items()}
        st["seconds"] = quant(st["seconds"])
    dirs = defaultdict(list)
    profiles = defaultdict(list)
    for f in diag["fits"]:
        dirs[f"{f['source']} -> {f['target']}"].append(f)
        profiles[(f["cohort"], f["profile"], f["source"], f["target"])].append(
            f
        )

    def fs(rows):
        return dict(
            n=len(rows),
            fit_count=sum("separation" in f for f in rows),
            qualified=sum(
                bool(f.get("fit_resolution_qualified")) for f in rows
            ),
            optimization_success=sum(bool(f.get("successful")) for f in rows),
            candidate_gate_failures=sum(
                f.get("candidate_numerically_accepted") is False for f in rows
            ),
            rank_deficient=sum(
                f.get("local_parameter_sensitivity", {}).get("rank", 0)
                < f.get("local_parameter_sensitivity", {}).get(
                    "parameter_count", 0
                )
                for f in rows
            ),
            compared_to_uncertainty=sum(
                f.get("candidate_over_uncertainty") is not None for f in rows
            ),
            below_uncertainty=sum(
                f.get("candidate_over_uncertainty") is not None
                and f["candidate_over_uncertainty"] <= 1
                for f in rows
            ),
            matched=quant([f["matched"] for f in rows]),
            fitted=quant([f.get("separation") for f in rows]),
            under_uncertainty=quant(
                [f.get("candidate_over_uncertainty") for f in rows]
            ),
            sensitivity_condition=quant(
                [
                    f.get("local_parameter_sensitivity", {}).get("condition")
                    for f in rows
                ]
            ),
            numerical_proxy=quant([f.get("numerical_proxy") for f in rows]),
            seconds=quant([f["seconds"] for f in rows]),
        )

    out = dict(
        counts=manifest["counts"],
        cohorts=cohorts,
        structures=structures,
        directions={k: fs(v) for k, v in dirs.items()},
        profiles={" | ".join(k): fs(v) for k, v in profiles.items()},
        rejections=rejections,
        leakage=diag["leakage"],
        generation_wall_seconds=manifest["wall_seconds"],
        peak_rss_mib=manifest["peak_rss_mib"],
        physical_generation_seconds=sum(
            r.get("generation_seconds", 0.0) for r in allrows
        ),
        numerical_validation_seconds=sum(
            r.get("validation_seconds", 0.0) for r in allrows
        ),
        fit_peak_rss_mib=max(
            [f.get("peak_rss_mib", 0.0) for f in diag["fits"]] + [0.0]
        ),
        total_fit_seconds=sum(f["seconds"] for f in diag["fits"]),
        fit_error_count=sum("error" in f for f in diag["fits"]),
        serialized_bytes=sum(
            (path / sh / f).stat().st_size
            for sh in {g["shard"] for g in manifest["groups"] if g["accepted"]}
            for f in ("public.json", "private.json")
        ),
        public_bytes=sum(
            (path / sh / "public.json").stat().st_size
            for sh in {g["shard"] for g in manifest["groups"] if g["accepted"]}
        ),
        replay_mismatches=diag["replay_mismatches"],
        metadata_mismatches=diag["metadata_mismatches"],
        excitation_mismatches=diag["excitation_mismatches"],
    )
    return out, accepted_rows, diag["fits"]


def plots(path, summary, rows, fits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.dpi": 140,
        }
    )
    rng = np.random.default_rng(42)

    def strip(ax, x, ys, color, label=None):
        if ys:
            ax.scatter(
                x + rng.uniform(-0.11, 0.11, len(ys)),
                np.maximum(ys, 1e-16),
                color=color,
                s=19,
                alpha=0.75,
                label=label,
            )

    # Dimensionless acceptance-gate fractions; distinct tolerances, not one universal accuracy measure.
    selectors = {
        "scalar": lambda m: max(
            m["analytic_error"] / 1e-7, m["equation_residual"] / 0.01
        ),
        "acoustics": lambda m: max(
            max(m["equation_residuals"]) / 0.01, m["refinement_error"] / 0.01
        ),
        "euler": lambda m: max(
            max(m["refinement_errors"]) / 0.01,
            m["weak_residual"] / 0.01,
            m["boundary_flux_residual"] / 0.01,
            m["discrete_step_error"] / 1e-8,
        ),
        "ns": lambda m: max(
            max(m["divergence_relative_residuals"]) / 1e-3,
            max(m["evolution_relative_residuals"]) / 0.01,
            m["vorticity_relative_residual"] / 0.01,
            m["refinement_error"] / 0.01,
        ),
        "maxwell": lambda m: max(
            max(m["divergence_relative_residuals"]) / 1e-3,
            max(m["evolution_relative_residuals"]) / 0.01,
            m["relative_energy_drift"] / 1e-6,
        ),
        "plate": lambda m: max(
            m["free_force_max"] / 1e-5,
            m["free_force_relative_l2"] / 1e-4,
            m["reaction_max_error"] / 1e-8,
            m["graph_stress_max_error"] / 1e-8,
            m["solver_repeat_error"] / 1e-3,
            m["solver_repeat_force"] / 1e-5,
        ),
        "yeoh": lambda m: m["numerical_error"] / 1e-10,
        "rlc": lambda m: max(
            m["discrete_residual"] / 1e-8,
            m["refinement_error"] / 0.01,
            m["continuum_error"] / 0.01,
            m["inversion_precision"] / 1e-8,
        ),
    }
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for i, co in enumerate(pm.COHORTS):
        strip(
            ax[0],
            i,
            [selectors[co](r["metrics"]) for r in rows if r["cohort"] == co],
            "#3073a8",
        )
    ax[0].axhline(1, color="#b7413e", ls="--", label="Gate threshold")
    ax[0].set(
        yscale="log",
        ylabel="Largest residual / its gate",
        xticks=range(8),
        xticklabels=pm.COHORTS,
        title="Accepted physical records",
    )
    ax[0].tick_params(axis="x", rotation=35)
    ax[0].legend()
    for i, co in enumerate(("euler", "rlc")):
        for r in rows:
            if r["cohort"] != co:
                continue
            m = r["metrics"]
            x = max(m.get("refinement_errors", [m.get("refinement_error", 0)]))
            y = max(
                m.get(
                    "dynamic_refinement_errors",
                    [m.get("dynamic_refinement_error", 0)],
                )
            )
            ax[1].scatter(
                max(x, 1e-16),
                max(y, 1e-16),
                color=("#345f9b", "#bf7541")[i],
                s=17,
                alpha=0.7,
                label=co
                if not any(h.get_label() == co for h in ax[1].collections)
                else None,
            )
    ax[1].axvline(0.01, ls="--", color="#b7413e")
    ax[1].axhline(0.01, ls=":", color="gray")
    ax[1].set(
        xscale="log",
        yscale="log",
        xlabel="Total-field refinement error",
        ylabel="Dynamic-field refinement error",
        title="Refinement: total vs dynamic scale",
    )
    ax[1].legend()
    fig.savefig(path / "numerical_accuracy.png")
    plt.close(fig)
    dirs = list(summary["directions"])
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    for i, d in enumerate(dirs):
        rr = [f for f in fits if f"{f['source']} -> {f['target']}" == d]
        a = [max(f["matched"], 1e-12) for f in rr]
        b = [max(f["separation"], 1e-12) for f in rr if "separation" in f]
        ax.scatter(
            a,
            np.full(len(a), i - 0.14) + rng.uniform(-0.07, 0.07, len(a)),
            color="#397fb4",
            s=19,
            alpha=0.75,
            label="Matched" if i == 0 else None,
        )
        ax.scatter(
            b,
            np.full(len(b), i + 0.14) + rng.uniform(-0.07, 0.07, len(b)),
            color="#bc693e",
            s=19,
            alpha=0.75,
            label="After candidate fit" if i == 0 else None,
        )
    ax.set(
        xscale="log",
        yticks=range(len(dirs)),
        yticklabels=dirs,
        xlabel="Relative observation separation",
        title="Directional alternative fits (finite-budget candidate distances)",
    )
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(path / "structural_separation.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    colors = {
        "scalar": "#397fb4",
        "acoustics": "#56a477",
        "euler": "#bc693e",
        "yeoh": "#8e69ab",
        "rlc": "#44636d",
    }
    lower = []
    upper = []
    for co, color in colors.items():
        r = [
            f
            for f in fits
            if f["cohort"] == co
            and f.get("numerical_proxy") is not None
            and f.get("measurement_discrepancy") is not None
            and "separation" in f
        ]
        xx = [
            max(f["numerical_proxy"] + f["measurement_discrepancy"], 1e-12)
            for f in r
        ]
        yy = [max(f["separation"], 1e-12) for f in r]
        if xx:
            ax.scatter(xx, yy, s=23, alpha=0.75, color=color, label=co)
            lower.extend(xx + yy)
            upper.extend(xx + yy)
    if lower:
        lo, hi = min(lower), max(upper)
        ax.plot(
            [lo, hi],
            [lo, hi],
            ls="--",
            color="gray",
            label="Equal to uncertainty proxy",
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Numerical proxy + actual perturbation distance",
        ylabel="Candidate separation",
        title="Separation relative to actual uncertainty\nMasks and unknown FEM mesh error excluded",
    )
    ax.legend()
    fig.savefig(path / "uncertainty_margin.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    models = list(
        pm.COHORTS["scalar"]
        + pm.COHORTS["acoustics"]
        + pm.COHORTS["euler"]
        + pm.COHORTS["plate"]
        + pm.COHORTS["yeoh"]
        + pm.COHORTS["rlc"]
    )
    for i, m in enumerate(models):
        vals = [
            f["local_parameter_sensitivity"]["condition"]
            for f in fits
            if f["source"] == m
            and f.get("local_parameter_sensitivity", {}).get("condition")
            is not None
        ]
        strip(ax, i, vals, "#4a9179")
    ax.set(
        yscale="log",
        xticks=range(len(models)),
        xticklabels=models,
        ylabel="Jacobian condition number (log scale)",
        title="Local conditioning; plate uses force-space Jacobian",
    )
    ax.tick_params(axis="x", rotation=50)
    fig.savefig(path / "parameter_sensitivity.png")
    plt.close(fig)
    # Compare design profiles only within each cohort; display all 3 regimes, no inferred difficulty labels.
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    informative = {
        "scalar": {("M02", "M01"), ("M03", "M03_zero")},
        "acoustics": {("M05", "M04")},
        "euler": {("M15", "M06"), ("M06", "M15")},
        "plate": {("M17", "M09"), ("M18", "M09")},
        "yeoh": {("M10", "M10_linear")},
        "rlc": {("M12", "M11"), ("M11", "M11_zero"), ("M12", "M12_zero")},
    }
    for ax, co in zip(
        axs.ravel(), ("scalar", "acoustics", "euler", "plate", "yeoh", "rlc")
    ):
        for i, p in enumerate(cal.PROFILES[co]):
            rr = [
                f
                for f in fits
                if f["cohort"] == co
                and f["profile"] == p
                and "separation" in f
                and (f["source"], f["target"]) in informative[co]
            ]
            for k, reg in enumerate(cal.REGIMES):
                v = [f["separation"] for f in rr if f["regime"] == reg]
                strip(
                    ax,
                    i + (k - 1) * 0.19,
                    v,
                    ["#397fb4", "#8a8a8a", "#bc693e"][k],
                    reg if i == 0 else None,
                )
        ax.set(
            yscale="log",
            xticks=range(4),
            xticklabels=[x.replace("_", "\n") for x in cal.PROFILES[co]],
            title=co,
            ylabel="Candidate separation",
        )
        ax.legend(fontsize=8)
    fig.suptitle(
        "Acquisition profiles × material regimes (richer → reduced, both Euler directions)"
    )
    fig.savefig(path / "acquisition_profiles.png")
    plt.close(fig)


def write_report(path, summary, rows, fits):
    """Machine-derived tables; methodology and limitations are explicit."""
    path = Path(path)
    manifest = json.loads((path / "private_manifest.json").read_text())
    audit = json.loads((path / "private_audit.json").read_text())
    corrections = (
        json.loads((path / "private_corrections.json").read_text())
        if (path / "private_corrections.json").exists()
        else {"groups": {}, "seconds": 0}
    )

    def fmt(x):
        return "—" if x is None else f"{x:.4g}"

    def qfmt(q, k="median"):
        return fmt(q.get(k))

    def rangefmt(q):
        return f"{qfmt(q, 'min')}–{qfmt(q, 'max')}" if q["n"] else "—"

    c = summary["counts"]
    lines = [
        "# Step 6.4 — calibration and release protocol",
        "",
        "Calibration is diagnostic, not training or test data. Original repositories and previous archives are unchanged.",
        "",
        f"**Actual batch:** {c['accepted']}/{c['attempted']} matched groups, {c['observations']} observations and {c['pairs']} pairs in {c['shards']} original shards. All values below are computed from the saved private reports. Corrected parameter subgroups are recorded separately. {manifest.get('unused_replay_groups', 0)} deterministic replay checkpoints from an overlapping execution leg were quarantined; they are not independent groups and are not in the selected manifest.",
        "",
        "## Numerical calibration",
        "",
        "| Cohort | Accepted / intended | Draws | First draw accepted | Final internal levels | Physical generation + validation (s) | Serialized MiB |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for co, s in summary["cohorts"].items():
        lines.append(
            f"| {co} | {s['accepted']}/{s['groups']} | {s['draws']} | {s['first_draw_accepted']} | {', '.join(k + ': ' + str(v) for k, v in s['levels'].items())} | {s['seconds']:.1f} | {s['bytes'] / 2**20:.1f} |"
        )
    lines += [
        "",
        "Rows below count every individual physical solve, including lower-resolution attempts and rejected draws. Final rows exclude failed numerical attempts; bounds correction overlays are separate. Errors use the existing gates, **not** a common universal error definition.",
        "",
        "| Structure | Passed / all solves | Final physical records | Worst accepted numerical diagnostics |",
        "|---|---:|---:|---|",
    ]
    keys = {
        "scalar": ["analytic_error", "equation_residual"],
        "acoustics": [
            "equation_residuals",
            "refinement_error",
            "minimum_material",
        ],
        "euler": [
            "refinement_errors",
            "dynamic_refinement_errors",
            "weak_residual",
            "boundary_flux_residual",
            "discrete_step_error",
            "minimum_pressure",
            "minimum_density",
        ],
        "ns": [
            "evolution_relative_residuals",
            "divergence_relative_residuals",
            "vorticity_relative_residual",
            "refinement_error",
            "vorticity_transport_rms",
        ],
        "maxwell": [
            "evolution_relative_residuals",
            "divergence_relative_residuals",
            "relative_energy_drift",
            "samples_per_period",
            "samples_per_axis_wavelength",
        ],
        "plate": [
            "free_force_max",
            "free_force_relative_l2",
            "reaction_max_error",
            "graph_stress_max_error",
            "solver_repeat_error",
            "minimum_J",
            "minimum_gent_margin",
        ],
        "yeoh": ["numerical_error"],
        "rlc": [
            "discrete_residual",
            "continuum_error",
            "refinement_error",
            "dynamic_refinement_error",
            "inversion_precision",
        ],
    }
    for co, models in pm.COHORTS.items():
        for mid in models:
            st = summary["structures"].get(mid)
            if not st:
                continue
            v = "; ".join(
                f"{k}={qfmt(st['metrics'][k], 'min' if k.startswith('minimum') or k.startswith('samples_per') else 'max')}"
                for k in keys[co]
                if k in st["metrics"]
            )
            lines.append(
                f"| {mid} | {st['passed']}/{st['attempts']} | {st['accepted']} | {v} |"
            )
    lines += [
        "",
        f"Numerically failed individual solves: {len(summary['rejections'])}. Every failed sibling triggered common refinement or whole-draw rejection; see the private manifest for all failures and exact configurations. Dynamic Euler error is an additional diagnostic, not a replacement gate. The 1% original total-field/refinement and weak-balance gates were preserved. RLC uses identical GL discretization in both orders; validation against DOP853 / inverse Laplace is independent. FEM repeat tolerance checks nonlinear equilibrium convergence, **not mesh convergence**.",
        "",
        "![Numerical accuracy](../dataset/calibration_v1/figures/numerical_accuracy.png)",
        "",
        "## Structural separation",
        "",
        "Relative distance is the RMS of per-response-block symmetric relative L2 distances. Matched distance holds the design draw fixed. Candidate distance uses an independently optimized nuisance vector with known experimental conditions fixed; a finite-budget fit is an achievable distance and **not a certified global minimum**. The best feasible distance also includes the original matched alternative. Plate fits minimize weak-force residuals and rerun FEM, not direct response-space error. For masks, retained-coordinate matched distances are recorded separately; masks are not additive noise.",
        "",
        "| Direction | Fits | Matched median (range) | Candidate median (range) | Resolution-qualified / fitted | Local condition median |",
        "|---|---:|---|---|---:|---:|",
    ]
    for d, s in summary["directions"].items():
        lines.append(
            f"| {d} | {s['fit_count']}/{s['n']} | {qfmt(s['matched'])} ({rangefmt(s['matched'])}) | {qfmt(s['fitted'])} ({rangefmt(s['fitted'])}) | {s['qualified']}/{s['fit_count']} | {qfmt(s['sensitivity_condition'])} |"
        )
    lines += [
        "",
        "Qualification requires a fit-resolution difference below 1% and below one quarter of the candidate separation (absolute floor 1e-7); this is a diagnostic, not a guarantee. Plate has no mesh-error estimate and is intentionally unqualified by that rule. Numerical proxy adds generation refinement/reference errors and candidate resolution discrepancy. The actual Gaussian/shuffle displacement is measured from paired observations. Zero or tiny feasible distances demonstrate ambiguity; large finite-budget distances do not prove distinguishability.",
        "",
        "| Direction | Candidate numerical gate failures | Candidate ≤ uncertainty proxy / comparable observations | Optimizer reported success | Rank-deficient local Jacobians |",
        "|---|---:|---:|---:|---:|",
    ]
    for d, s in summary["directions"].items():
        lines.append(
            f"| {d} | {s['candidate_gate_failures']} | {s['below_uncertainty']}/{s['compared_to_uncertainty']} | {s['optimization_success']}/{s['fit_count']} | {s['rank_deficient']} |"
        )
    lines += [
        "",
        "![Directional separation](../dataset/calibration_v1/figures/structural_separation.png)",
        "",
        "![Separation vs uncertainty](../dataset/calibration_v1/figures/uncertainty_margin.png)",
        "",
        "![Local sensitivity](../dataset/calibration_v1/figures/parameter_sensitivity.png)",
        "",
        "## Acquisition protocols",
        "",
        "Four protocols × three intended material regimes per cohort, one independent draw per cell. The comparison is diagnostic and not a controlled estimate of an acquisition effect across populations. Exact times, material values, modes, phases, loading and perturbation settings are private per-group configurations.",
        "",
        "| Cohort | Four tested protocols | Public acquisition |",
        "|---|---|---|",
    ]
    public = {
        "scalar": "24² or 32², 33 or 49 times, random rectangular domain",
        "acoustics": "same periodic grid/time options, randomized positive material maps",
        "euler": "32² cell averages × 33 snapshots, common 256²/512² internal",
        "ns": "24² or 32² periodic grid, 33/49 times",
        "maxwell": "12³ or 16³, 17/25 times, vector E and H",
        "plate": "original 4 loads and unstructured mesh; known prescribed boundary condition",
        "yeoh": "30/60 stretch points",
        "rlc": "1601/3201 current and voltage samples; common GL 8/16/32×",
    }
    for co, p in cal.PROFILES.items():
        lines.append(f"| {co} | {', '.join(p)} | {public[co]} |")
    lines += [
        "",
        "Candidate-distance medians across the material regimes in each acquisition profile (one draw per regime; descriptive only).",
        "",
        "| Direction | Protocol medians |",
        "|---|---|",
    ]
    for co in ("scalar", "acoustics", "euler", "plate", "yeoh", "rlc"):
        for a, b, _ in pf.STRUCTURAL[co]:
            source, target = (
                (b, a)
                if a in ("M01", "M04", "M09", "M06", "M11")
                and b not in ("M11_zero",)
                else (a, b)
            )
            vals = []
            for p in cal.PROFILES[co]:
                q = (
                    summary["profiles"]
                    .get(f"{co} | {p} | {source} | {target}", {})
                    .get("fitted", {})
                )
                vals.append(f"{p}: {qfmt(q)}")
            lines.append(f"| {source} → {target} | {'; '.join(vals)} |")
    lines += [
        "",
        "![Acquisition profiles](../dataset/calibration_v1/figures/acquisition_profiles.png)",
        "",
        "The single-mode heat case is exactly confounded through alpha·lambda + beta. Undamped/damped, ordinary/modulated acoustics, quadratic/linear Yeoh, classical/fractional RLC, resistance-free RLC, Mooney–Rivlin/Neo-Hookean and Gent/Neo-Hookean have nested or limiting directions. A richer model can reproduce a reduced one at an inactive coefficient or limit; those limit graphs are not active labels. Finite candidate bounds may prevent exact nesting. Euler closure discrimination is not nested and is particularly sensitive to dynamic errors. The strong-short representative slot required three complete draws; production excludes this profile, substituting the already-calibrated independent-velocity profile. For NS, vorticity transport in a single shell may vanish; multishell configurations probe nonlinear transport.",
        "",
        "For the two singleton-model cohorts, finite observed response sensitivity is response distance divided by the absolute log-parameter step (not a Jacobian condition number).",
        "",
        "| Cohort | Observed finite sensitivity (3 parameter pairs) |",
        "|---|---|",
    ]
    for co in ("ns", "maxwell"):
        v = [
            x["finite_sensitivity"]
            for x in audit["matched_parameter_sensitivity"]
            if x["cohort"] == co
        ]
        lines.append(f"| {co} | {', '.join(fmt(x) for x in v)} |")
    lines += [
        "",
        "## Leakage and independence",
        "",
        "| Cohort | Chance | Metadata-only | Initial-only | Pair topology only |",
        "|---|---:|---:|---:|---:|",
    ]
    for co, v in summary["leakage"].items():
        a = v["metadata"]
        b = v["initial"]
        d = v["pair_topology"]

        def lfmt(x):
            return (
                "—"
                if x is None
                else f"{x['accuracy']:.3f} [{x['group_bootstrap_95'][0]:.3f}, {x['group_bootstrap_95'][1]:.3f}]"
            )

        lines.append(
            f"| {co} | {fmt(a['chance']) if a else '—'} | {lfmt(a)} | {lfmt(b)} | {lfmt(d)} |"
        )
    lines += [
        "",
        "Group-disjoint 4-fold nearest-neighbor probe; intervals bootstrap groups, not records. Exact ties average over tied labels, explaining degenerate intervals. This small, balanced, paired design cannot establish leakage freedom. Plate earliest load is a physical response, not a time-zero snapshot. No classifier is meaningful in single-structure cohorts.",
        "",
        f"Matched metadata mismatches: {summary['metadata_mismatches']}; known-excitation mismatches: {summary['excitation_mismatches']}; perturbation replay mismatches: {summary['replay_mismatches']}; cross-group pair edges: {audit['cross_group_pairs']}; exact cross-group response duplicates: {len(audit['exact_cross_group_response_duplicates'])}; ordinal near-duplicate flags: {len(audit['near_duplicate_flags'])} over {audit['near_duplicate_ordinal_pairs']} comparisons. Seed overlap between calibration and reserved release: {audit['calibration_release_seed_overlap']}.",
        "",
        "The directed pair topology is a confirmed shortcut. Keep the full scientific archive trusted; the production runner writes a distinct `inference.json` (same public schema, no pair edges) in each shard. Any paired auxiliary task must avoid exposing directed structural role or the complete relation network. The public calibration namespace is reproducible and not an anonymization key: the final reservation uses a private random namespace, with deterministic keyed record/group identities; do not publish it or private lineage.",
        "",
        "## Parameter-bound correction",
        "",
        f"The initial leg was started before the narrower within-regime bounds were applied to parameter interventions. The audit identified {len(audit['parameter_regime_corrections'])} discrepancies. New production draws enforce both nominal and material-stratum intervals. The original batch is preserved; corrected groups use the overlay manifest and must never be appended as independent records. {len(corrections['groups'])} corrected groups, {corrections['seconds']:.1f} s.",
        "",
        "## Final reserved protocol",
        "",
        "The final private reservation is `dataset/calibration_v1/private_release_plan_v2.json`. It reserves 80 independent groups per cohort: 48 training, 8 validation, 8 interpolation, 8 parameter-extrapolation and 8 condition-extrapolation; held-out structure folds exclude the selected active graph and every pair edge touching it from train/validation. All descendants inherit the same group partition. Calibration is excluded entirely. The primary collection has 1,520 base records, 1,520 measurement copies, 380 parameter and 190 condition variants (3,610 records). Optional 80 impedance records retain their own graph/observation semantics and are not new model families. Total planned ceiling: 3,690 records. No production group has been generated.",
        "",
        "Recommended sampling is the bounded distributions in `calibration.design_config`, with four protocol choices balanced across groups and weak regimes retained as explicitly intended controls; no target difficulty mixture is imposed. U denotes uniform; L denotes log-uniform. Within each row, structure siblings share the design draw. The split-separated intervals are reserved, not experimentally verified.",
        "",
        "| Cohort | Nominal generating distribution and experimental conditions | Parameter extrapolation | Condition extrapolation |",
        "|---|---|---|---|",
        "| Scalar | c U(.65,1.35); gamma U(.03,.05)/U(.15,.6)/U(.85,1); alpha L(.015,.03)/L(.02,.06)/U(.07,.08); beta U(.02,.04)/U(.12,.4)/U(.4,.5); domain sides U(.8,1.2); 1/4/4/6 distinct modes, randomized amplitudes and zero or signed modal velocities; T .85–1.35 | c 1.5–1.8; alpha .09–.12 | T 1.5–1.65 |",
        "| Acoustics | rho0 U(.8,1.2), K0 U(.7,1.4), map amplitudes U(.05,.25), random phases; epsilon .05–.07/.15–.25/.30–.35; four duration/frequency windows (.4–.48,.8–1.1),(.55–.65,1.2–1.7),(.72–.8,1.4–1.9),(.6–.75,2–2.5) | rho0 1.3–1.5 | T .9–1 |",
        "| Euler | gamma 1.3–1.5/1.35–1.55/1.6–1.65, rho0/p0 .85–1.15; Mach scales .03–.08/.3–.45/.55–.65; amplitude ≤.13, k=1; independent velocity variations .15–.25/.35–.5/.55–.7; duration .08–.115 | gamma 1.7–1.8 | T .13–.15 |",
        "| NS | nu L(.1,.2)/L(.06,.12)/U(.03,.04); speed .4–.6/.7–1/1.1–1.2; T .4–1, one to five modes with independent phases, including multishell excitation | nu .25–.35 | T 1.1–1.2 |",
        "| Maxwell | epsilon 5–6/3–5/2–2.3; length .02–.04 m; duration factor .8–1.5; random transverse polarizations, directions and mode amplitudes; no aliasing below 8 samples/wavelength or period | epsilon 6.5–8 | length .045–.05 m |",
        "| Plate | mu L(.6,.9)/L(.8,1.3)/U(1.45,1.6), D1 L(1,3), kappa .1–.15/.3–.8/1.2–1.5, Jm 85–100/30–60/15–18; top load scales .6–1.2, pull ratio .25–1, four validated load distributions | mu 1.8–2.2 | pull ratio .1–.2 |",
        "| Yeoh | C10 L(.1,.4); C20/C10 .01–.03/.07–.14/.20–.25; stretches to 1.1–1.3, 1.6–1.9, 2.2–2.5, 2.7–3 | C10 .45–.6 | stretch max 3.1–3.4 |",
        "| RLC | R L(5,20), L L(.0005,.002), C L(.5e-6,2e-6); alpha and beta near 1, .8–.9, or .75–.79; voltage amplitude .5–1.5, T .45–.75 ms; step, two-tone, smooth pulse, four-tone broadband. Production additionally jitters nominal excitation frequency by U(.85,1.15) to prevent exact LC inference; the jitter itself is not calibrated | R 22–30 and L 2.2–2.8 mH | T .8–.9 ms |",
        "",
        "The private reservation and all random starts are deterministic after its namespace is created. The full group is rejected when any numerical gate fails; at most 3 draws, common Euler 256→512², common GL 8→16→32×. The public resolution is unchanged under numerical refinement. Measurement perturbations are created only after acceptance, drawn per group (60/20/20 noise/mask/shuffle, noise log-uniform 0.5–3% RMS, mask 5–20%, shuffle window 5), with the same policy across siblings. The private per-group records retain actual attempts, configurations, resolutions and seeds.",
        "",
        "## Cost and decision",
        "",
        f"Generation wall time across the overlapping legs: {summary['generation_wall_seconds']:.1f} s. Sum of physical generation timings: {summary['physical_generation_seconds']:.1f} s; numerical validation: {summary['numerical_validation_seconds']:.1f} s. Largest sampled/process generation RSS: {summary['peak_rss_mib']:.1f} MiB; candidate fit RSS: {summary['fit_peak_rss_mib']:.1f} MiB. Directional candidate calculation time (sum of final fits, excluding superseded attempts): {summary['total_fit_seconds']:.1f} s. Original archive size: {summary['serialized_bytes'] / 2**20:.1f} MiB, {summary['serialized_bytes'] / c['observations'] / 2**20:.2f} MiB per record on average. Scaling accepted groups from 12 to 80 gives approximately {sum(s['seconds'] for s in summary['cohorts'].values()) * 80 / 12 / 3600:.2f} sequential generation hours plus serialization/rejection overhead and {summary['serialized_bytes'] * 80 / 12 / 2**30:.2f} GiB of JSON, before supplementary impedance. Alternative fitting is a calibration/evaluation diagnostic, not a required per-training-record cost. Actual OOD cost is unverified.",
        "",
        f"The separate topology-free inference exports add approximately {summary['public_bytes'] * 80 / 12 / 2**30:.2f} GiB (nearly the public observation data size). Reserve about {(summary['serialized_bytes'] + summary['public_bytes']) * 80 / 12 / 2**30:.2f} GiB plus overhead for trusted archives and inference export together.",
        "",
        "**Readiness: conditional GO for staged primary generation; NO-GO for an unattended fixed 3,690-record release.** Numerical acceptance is necessary but not sufficient for structural supervision. The 3,610-record primary reservation is the recommended target with a hard stop on exhausted slots; supplemental impedance is optional and is not generated by this production runner. Do not equate successful simulation with reliable discrimination. Use only the topology-free inference view and corrected effective selection; preserve uncertainty reports and flag unresolved alternatives. Euler dynamic convergence, FEM mesh discretization and finite alternative search restrict scientific claims; held-out parameter/condition intervals have been reserved, not calibrated. The full dataset has not been generated.",
        "",
        "## Reproduction",
        "",
        "All paths are relative to `lab4`. The raw calibration is `dataset/calibration_v1`, with a disjoint `remaining/` execution leg and a merged private manifest. Exact attempts and all 19 structures are in `private_manifest.json`; individual fit/measurement diagnostics are in `private_calibration_diagnostics.json`; aggregate numbers are in `private_calibration_summary.json`. `private_audit.json` and `private_corrections.json` define the effective selection. The modules `calibration`, `calibration_analysis`, `calibration_audit`, `calibration_corrections`, `calibration_merge`, `calibration_report` contain the implementation. The inference-time schema remains unchanged.",
        "",
    ]
    target = Path(path).resolve().parents[1] / "docs/12_calibration.md"
    with target.open("x") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    s, r, f = summarize(a.directory)
    cal.write_json(a.directory / "private_calibration_summary.json", s)
    plots(a.directory / "figures", s, r, f)
    write_report(a.directory, s, r, f)
