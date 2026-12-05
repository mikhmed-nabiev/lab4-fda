"""Bounded observation-first comparison on the unchanged held-out groups."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data.preflight.run import jsonable
from src.forecasting.full.cache import load
from src.forecasting.full.criteria import evidence
from src.forecasting.full.data import load_group
from src.forecasting.full.forecast import load_forecaster
from src.forecasting.full.forward import run_forecast
from src.forecasting.full.grammar import CHOICES, COHORTS, SLOTS
from src.forecasting.full.local_criteria import fit_record
from src.forecasting.full.metrics import direct, evaluate, summary
from src.forecasting.full.model import probabilities
from src.forecasting.full.training import OBSERVATION_MODES, train
from src.forecasting.scalar.experiment import PARTITIONS
from src.physics.dependencies import configure_dependencies

PRIMARY = "pde_no_evidence"
METHODS = (
    PRIMARY,
    "ode_observation",
    "direct_observation",
    "pde_sequential",
    "pde_evidence",
    "physical",
)
HELDOUT = PARTITIONS[2:]
_MODELS = {}
_NORMALIZATION = {}
_ROOT = None


def train_controls(previous: Path, output: Path) -> None:
    """Use the original fixed budget, training/validation only."""
    from shutil import copy2

    output.mkdir(parents=True, exist_ok=True)
    if (output / "training.json").exists() or (
        output / "results.json"
    ).exists():
        raise FileExistsError("Choose a new output directory for training")
    for name in ("pde_no_evidence.pt", "normalization.npz"):
        copy2(previous / name, output / name)
    torch.set_num_threads(2)
    training, norm = load(previous, "train")
    valid, _ = load(previous, "validation", norm)
    report = {}
    for name in ("ode_observation", "direct_observation"):
        start = perf_counter()
        model, history, checkpoint = train(training, valid, name, 42, 30)
        torch.save(model.state_dict(), output / f"{name}.pt")
        report[name] = {
            "history": history,
            "checkpoint": checkpoint,
            "seconds": perf_counter() - start,
        }
    (output / "training.json").write_text(json.dumps(report, indent=2))


def initialize_worker(root: Path, output: Path) -> None:
    """Workers see public observations and checkpoints, never target metadata."""
    global _MODELS, _NORMALIZATION, _ROOT
    torch.set_num_threads(1)
    configure_dependencies()
    _ROOT = root
    for mode in OBSERVATION_MODES:
        _MODELS[mode], _NORMALIZATION = load_forecaster(output, mode)


def public_group(job: tuple) -> list[dict]:
    """Run all observation-first methods independently on one public group."""
    group, ids = job
    observations = {obs.id: obs for obs in load_group(_ROOT, group)}
    rows = []
    for observation_id in ids:
        obs = observations[observation_id]
        for method in METHODS[:4]:
            sequential = method == "pde_sequential"
            result = run_forecast(
                _MODELS[PRIMARY if sequential else method],
                obs,
                _NORMALIZATION,
                sequential=sequential,
            )
            final = result["checkpoints"][len(result["probabilities"])]
            rows.append(
                {
                    "id": observation_id,
                    "method": method,
                    "cohort": result["cohort"],
                    "index": result["index"],
                    "trajectory": result["probabilities"].tolist(),
                    "fit": fit_record(final["fit"]),
                    "decisions": final["decisions"],
                    "checkpoints": {
                        step: {
                            "index": item["index"],
                            "fit": fit_record(item["fit"]),
                            "decisions": item["decisions"],
                            "details": item["details"],
                            "features": item["features"].tolist(),
                            "force": item.get("force"),
                        }
                        for step, item in result["checkpoints"].items()
                    },
                    "fit_calls": result["fit_calls"],
                    **{
                        key: result[key]
                        for key in (
                            "preprocessing_seconds",
                            "neural_seconds",
                            "fit_seconds",
                            "criterion_seconds",
                        )
                    },
                }
            )
    return rows


def aggregate_cost(rows: list[dict]) -> dict:
    """Count attempted distinct fits, including reductions and failures."""
    counts = defaultdict(int)
    for row in rows:
        for call in row["fit_calls"]:
            counts[call["phase"]] += 1
    result = {
        key: sum(row[key] for row in rows)
        for key in (
            "preprocessing_seconds",
            "neural_seconds",
            "fit_seconds",
            "criterion_seconds",
        )
    }
    result.update(
        fits=sum(counts.values()), fit_phases=dict(counts), records=len(rows)
    )
    result["seconds"] = sum(
        result[key]
        for key in (
            "preprocessing_seconds",
            "neural_seconds",
            "fit_seconds",
            "criterion_seconds",
        )
    )
    return result


def time_historical_criterion(previous: Path, report: dict) -> None:
    """Remeasure the historical hybrid's criterion processing without new fits."""
    for partition in HELDOUT:
        rows = json.loads((previous / f"{partition}.json").read_text())["rows"]
        for cohort in COHORTS:
            seconds = 0.0
            for row in rows:
                if row["cohort"] != cohort:
                    continue
                start = perf_counter()
                evidence(cohort, row["fits"])
                seconds += perf_counter() - start
            hybrid = report["cost"][f"pde_evidence/{partition}/{cohort}"]
            hybrid["seconds"] += seconds - (hybrid["criterion_seconds"] or 0)
            hybrid["criterion_seconds"] = seconds
            report["cost"][f"physical/{partition}/{cohort}"][
                "criterion_seconds"
            ] = 0.0
    report["timing_note"] = (
        "New methods: independent per-record measured preprocessing, neural, criterion and physical call seconds. "
        "Historical exhaustive fit seconds reused; cached hybrid neural/criterion processing and physical "
        "selection remeasured per record. Cumulative worker seconds, not parallel wall time. File I/O excluded."
    )


def run(root: Path, previous: Path, output: Path, workers: int = 4) -> None:
    """Freeze all predictors, evaluate once, and retain historical baselines.

    New methods actually fit their selected/reduced graphs; historical
    exhaustive timings are the saved candidate-fitting seconds. Their tiny
    post-fit neural/selection costs are separately remeasured on cached inputs.
    """
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(
            "Choose a separate output directory for evaluation"
        )
    start = perf_counter()
    old_report = json.loads((previous / "results.json").read_text())
    old_predictions = json.loads((previous / "predictions.json").read_text())
    old_pairs = json.loads((previous / "interventions.json").read_text())
    old_traces = json.loads((previous / "trajectories.json").read_text())
    _, flat_norm = load_forecaster(output, PRIMARY)
    norm = {c: (flat_norm[f"{c}_mean"], flat_norm[f"{c}_sd"]) for c in COHORTS}
    # Only opaque committed group and observation IDs cross the worker boundary.
    metadata = {
        p: json.loads((previous / f"{p}.json").read_text()) for p in HELDOUT
    }
    groups = defaultdict(list)
    for data in metadata.values():
        for row in data["rows"]:
            groups[row["group"]].append(row["id"])
    records = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=initialize_worker,
        initargs=(root, output),
    ) as pool:
        for i, batch in enumerate(pool.map(public_group, groups.items()), 1):
            records.update({(row["method"], row["id"]): row for row in batch})
            if i % 10 == 0 or i == len(groups):
                print(f"Public group {i}/{len(groups)}", flush=True)

    # Evaluation-only metadata is joined after all direct forecasts have run.
    result_rows, pairs, traces, diagnostics = {}, {}, {}, {}
    report = {
        "seed": 42,
        "epochs": 30,
        "feedback_checkpoint": 4,
        "training": {
            PRIMARY: old_report["training"][PRIMARY]
            | {
                "seconds": old_report["seconds"][PRIMARY],
                "reused": True,
            }
        }
        | json.loads((output / "training.json").read_text()),
        "metrics": {},
        "cost": {},
        "paired": {},
        "partitions": list(HELDOUT),
    }
    hybrid, _ = load_forecaster(previous, "pde_evidence")
    for partition in HELDOUT:
        data, _ = load(previous, partition, norm)
        for cohort, cached in data.items():
            rows = cached["rows"]
            for method in METHODS[:4]:
                key = f"{method}/{partition}/{cohort}"
                rr = [records[method, row["id"]] for row in rows]
                evaluation_rows = []
                for row, fresh in zip(rows, rr):
                    # metrics.evaluate only reads the predicted entry.
                    sparse = [None] * len(CHOICES[cohort])
                    sparse[fresh["index"]] = fresh["fit"]
                    evaluation_rows.append(
                        row
                        | {
                            "fits": sparse,
                            "decisions": fresh["decisions"],
                        }
                    )
                result_rows[key], pairs[key] = evaluate(
                    {"rows": evaluation_rows, "pairs": cached["pairs"]},
                    cohort,
                    np.array([item["index"] for item in rr]),
                )
                traces[key] = [item["trajectory"] for item in rr]
                diagnostics[key] = rr
                report["cost"][key] = aggregate_cost(rr)
            # Use frozen physical decisions/diagnostics, not a new search.
            timings = {"pde_evidence": 0.0, "physical": 0.0}
            with torch.no_grad():
                for i, row in enumerate(rows):
                    t = perf_counter()
                    p = probabilities(
                        hybrid(
                            cached["x"][i : i + 1],
                            cached["mask"][i : i + 1],
                            cached["physical"][i : i + 1],
                        )[0],
                        cohort,
                    )[0].numpy()
                    timings["pde_evidence"] += perf_counter() - t
                    np.testing.assert_allclose(
                        p,
                        old_traces[f"pde_evidence/{partition}/{cohort}"][i],
                        rtol=1e-5,
                        atol=2e-6,
                    )
                    t = perf_counter()
                    direct(
                        {"rows": [row]}, cohort, old_report["physical_penalty"]
                    )
                    timings["physical"] += perf_counter() - t
            for method in METHODS[4:]:
                key = f"{method}/{partition}/{cohort}"
                result_rows[key], pairs[key] = (
                    old_predictions[key],
                    old_pairs[key],
                )
                if method == "pde_evidence":
                    traces[key] = old_traces[key]
                fit_seconds = sum(row["seconds"] for row in rows)
                prep = report["cost"][f"{PRIMARY}/{partition}/{cohort}"][
                    "preprocessing_seconds"
                ]
                # Physical baseline does not need the neural feature encoder.
                prep = prep if method == "pde_evidence" else 0.0
                report["cost"][key] = {
                    "preprocessing_seconds": prep,
                    "neural_seconds": timings[method],
                    "fit_seconds": fit_seconds,
                    "criterion_seconds": None,
                    "fits": sum(len(row["fits"]) for row in rows),
                    "fit_phases": {
                        "exhaustive_preforecast": sum(
                            len(row["fits"]) for row in rows
                        )
                    },
                    "records": len(rows),
                    "seconds": prep + fit_seconds + timings[method],
                    "historical_fit_timing": True,
                }

    for method in METHODS:
        report["metrics"][method] = {}
        for partition in (*HELDOUT, "heldout"):
            parts = HELDOUT if partition == "heldout" else (partition,)
            report["metrics"][method][partition] = {}
            for cohort in (*COHORTS, "all", "competing"):
                cohorts = (
                    COHORTS
                    if cohort == "all"
                    else (
                        [c for c in COHORTS if SLOTS[c]]
                        if cohort == "competing"
                        else [cohort]
                    )
                )
                keys = [f"{method}/{p}/{c}" for p in parts for c in cohorts]
                rr = [row for key in keys for row in result_rows[key]]
                pp = [row for key in keys for row in pairs[key]]
                report["metrics"][method][partition][cohort] = summary(rr, pp)
        print(
            method,
            report["metrics"][method]["heldout"]["competing"]["exact"],
            flush=True,
        )
        for comparator in METHODS:
            if method != PRIMARY or comparator == PRIMARY:
                continue
            by_group = defaultdict(list)
            for p in HELDOUT:
                for c in COHORTS:
                    if not SLOTS[c]:
                        continue
                    for a, b in zip(
                        result_rows[f"{PRIMARY}/{p}/{c}"],
                        result_rows[f"{comparator}/{p}/{c}"],
                    ):
                        assert a["id"] == b["id"]
                        by_group[a["group"]].append(
                            float(a["exact"]) - float(b["exact"])
                        )
            means = np.array([np.mean(v) for v in by_group.values()])
            boot = (
                np.random.default_rng(2026)
                .choice(means, (5000, len(means)), replace=True)
                .mean(1)
            )
            report["paired"][comparator] = {
                "groups": len(means),
                "difference": float(means.mean()),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
    report["evaluation_wall_seconds"] = perf_counter() - start
    time_historical_criterion(previous, report)
    for name, value in (
        ("results", report),
        ("predictions", result_rows),
        ("interventions", pairs),
        ("trajectories", traces),
        ("diagnostics", diagnostics),
    ):
        (output / f"{name}.json").write_text(
            json.dumps(
                jsonable(value),
                indent=2 if name == "results" else None,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-controls", action="store_true")
    args = parser.parse_args()
    if args.train_controls:
        train_controls(args.previous, args.output)
    run(args.root, args.previous, args.output, args.workers)
