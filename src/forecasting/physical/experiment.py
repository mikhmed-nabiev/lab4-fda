"""Evaluate fit_graph on committed scalar DAGs and frozen direct predictions."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.forecasting.physical.scalar import GraphFit, fit_graph
from src.forecasting.structure import encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation

METHODS = ("pde_raw", "pde_constrained", "ode_raw", "ode_constrained")
FORWARD_THRESHOLD = 0.1
WEAK_THRESHOLD = 0.1


def _stat(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "median": None, "p90": None}
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
    }


def _relative(value, truth):
    return abs(value - truth) / abs(truth) if truth != 0 else None


def _parameter_errors(fit, names, truth):
    """Use the evaluation-only canonical slot correspondence for symbol names."""
    if fit.status != "ok":
        return {}
    parameters = {
        name: truth[original]
        for name, original in names.items()
        if original in truth
    }
    relative_original = {}
    relative_magnitude = {}
    for name, p in fit.original.items():
        if name not in parameters:
            continue
        if p.status == "unique":
            relative_original[names[name]] = _relative(
                p.value, parameters[name]
            )
        elif p.status == "sign_ambiguous":
            relative_magnitude[names[name]] = _relative(
                p.magnitude, abs(parameters[name])
            )
    return {
        "unique": relative_original,
        "magnitude_only": relative_magnitude,
        "effective": {
            term.name: _relative(
                fit.effective[term.name], term.value_at(parameters)
            )
            for term in fit.equation.coefficients
            if all(name in parameters for name, _ in term.powers)
        },
    }


def _row(fit: GraphFit, graph_decoded: bool, exact: bool, novel: bool) -> dict:
    values = {
        name: getattr(fit, name)
        for name in (
            "status",
            "message",
            "rank",
            "columns",
            "condition",
            "modes",
            "cut",
            "effective",
            "effective_sd",
            "prefix_weak_nmse",
            "suffix_weak_nmse",
            "suffix_weak_status",
            "forward_status",
            "forward_message",
            "suffix_forward_nmse",
            "seconds",
            "forward_seconds",
        )
    }
    values["original"] = {name: asdict(p) for name, p in fit.original.items()}
    return {
        "decoded": graph_decoded,
        "exact": exact,
        "novel": novel,
        **values,
        "supported": fit.equation is not None
        and fit.status
        not in {
            "binding_error",
            "unsupported_observation",
        },
        "inactive_nodes": list(fit.equation.inactive_nodes)
        if fit.equation
        else [],
        "inactive_parameters": list(fit.equation.inactive_parameters)
        if fit.equation
        else [],
        "cancelled_parameters": list(fit.equation.cancelled_parameters)
        if fit.equation
        else [],
    }


def _summarize(rows):
    """Aggregate explicit stage coverage and conditional finite errors."""
    status = Counter(row["status"] for row in rows)
    pairs = defaultdict(list)
    for row in rows:
        for kind, errors in row.get("parameter_error", {}).items():
            pairs[kind].extend(errors.values())
    weak = [row["suffix_weak_nmse"] for row in rows]
    forward = [row["suffix_forward_nmse"] for row in rows]
    return {
        "records": len(rows),
        "decoded": sum(row["decoded"] for row in rows),
        "supported": sum(row["supported"] for row in rows),
        "identifiable_fit": status["ok"],
        "status": dict(status),
        "suffix_weak_status": dict(
            Counter(row["suffix_weak_status"] for row in rows)
        ),
        "forward_status": dict(Counter(row["forward_status"] for row in rows)),
        "weak_nmse": _stat(weak),
        "forward_nmse": _stat(forward),
        "weak_at_threshold": sum(
            x is not None and x <= WEAK_THRESHOLD for x in weak
        ),
        "forward_at_threshold": sum(
            x is not None and x <= FORWARD_THRESHOLD for x in forward
        ),
        "parameter_relative_error": {
            key: _stat(vals) for key, vals in pairs.items()
        },
        "dropped_unreachable": sum(bool(row["inactive_nodes"]) for row in rows),
        "total_seconds": sum(row["seconds"] for row in rows),
        "fit_ms": _stat(
            [
                1000 * (row["seconds"] - row["forward_seconds"])
                for row in rows
                if row["decoded"]
            ]
        ),
        "forward_ms": _stat(
            [
                1000 * row["forward_seconds"]
                for row in rows
                if row["forward_seconds"] > 0
            ]
        ),
    }


def _observations(dataset, groups):
    observations = {}
    truth = {}
    for group in sorted(groups):
        path = dataset / "trusted" / group
        observations.update(
            {
                row["id"]: Observation.from_dict(row)
                for row in json.loads((path / "public.json").read_text())[
                    "observations"
                ]
            }
        )
        truth.update(
            {
                row["observation_id"]: row
                for row in json.loads((path / "private.json").read_text())[
                    "truth"
                ]
            }
        )
    return observations, truth


def _legacy_rows(path):
    """Use archived truth indices only for the separate family-fit comparison."""
    rows = json.loads(path.read_text())["rows"]
    return {
        row["id"]: row["fits"][row["y"]]
        for row in rows
        if row["cohort"] == "scalar"
    }


def _compare_truth(rows):
    totals = {}
    for label, subset in rows.items():
        paired = [
            r
            for r in subset
            if r["suffix_forward_nmse"] is not None
            and r["legacy_success"]
            and r["legacy_forward_nmse"] is not None
        ]
        physical = _summarize(subset)
        totals[label] = physical | {
            "legacy_success": sum(r["legacy_success"] for r in subset),
            "legacy_identifiable": sum(
                r["legacy_success"]
                and r["legacy_rank"] == len(r["legacy_parameters"])
                for r in subset
            ),
            "legacy_forward_nmse": _stat(
                [
                    r["legacy_forward_nmse"]
                    for r in subset
                    if r["legacy_success"]
                ]
            ),
            "paired_graph_forward_nmse": _stat(
                [r["suffix_forward_nmse"] for r in paired]
            ),
            "paired_legacy_forward_nmse": _stat(
                [r["legacy_forward_nmse"] for r in paired]
            ),
            "legacy_parameter_relative_error": _stat(
                [
                    error
                    for r in subset
                    if r["legacy_success"]
                    for error in r["legacy_parameter_error"].values()
                ]
            ),
        }
    return totals


def run(dataset: Path, predictions: Path, baseline: Path, output: Path) -> None:
    """Fit each frozen prediction as supplied, joining private truth for scoring."""
    raw = json.loads(predictions.read_text())
    observations, truths = _observations(
        dataset,
        {
            row["group"]
            for methods in raw.values()
            for row in methods["pde_constrained"]
        },
    )
    truth_results = defaultdict(list)
    truth_by_id = {}
    forecast_rows = {}
    for part, methods in raw.items():
        legacy = _legacy_rows(baseline / f"{part}.json")
        for observation_id in [r["id"] for r in methods["pde_constrained"]]:
            truth = truths[observation_id]
            graph = ExpressionDAG.from_dict(truth["graph"])
            fit = fit_graph(
                observations[observation_id], graph, truth["field_bindings"]
            )
            cached = legacy[observation_id]
            structure = " + ".join(truth["parameters"])
            names = {name: name for name in graph.parameters}
            reference = _row(fit, True, True, False) | {
                "id": observation_id,
                "partition": part,
                "structure": structure,
                "truth_parameters": truth["parameters"],
                "parameter_error": _parameter_errors(
                    fit, names, truth["parameters"]
                ),
                "legacy_success": cached["success"],
                "legacy_rank": cached["rank"],
                "legacy_forward_nmse": cached["error"],
                "legacy_parameters": cached["parameters"],
                "legacy_parameter_error": {
                    name: _relative(value, truth["parameters"][name])
                    for name, value in cached["parameters"].items()
                },
            }
            truth_by_id[observation_id] = reference
            truth_results[structure].append(reference)

        forecast_rows[part] = {}
        for method in METHODS:
            forecast_rows[part][method] = outcomes = []
            ids = [r["id"] for r in methods[method]]
            if set(ids) != set(legacy) or len(ids) != len(legacy):
                raise ValueError(
                    f"Forecast and committed scalar records differ in {part}/{method}"
                )
            for row in methods[method]:
                observation_id = row["id"]
                decoded = row["graph"] is not None
                graph = (
                    ExpressionDAG.from_dict(row["graph"]) if decoded else None
                )
                fit = (
                    fit_graph(
                        observations[observation_id], graph, row["bindings"]
                    )
                    if decoded
                    else GraphFit("invalid_decode", row["error"])
                )
                outcome = _row(fit, decoded, row["exact"], row["novel"]) | {
                    "id": observation_id,
                    "group": row["group"],
                }
                if row["exact"] and fit.status == "ok":
                    truth = truths[observation_id]
                    actual = encode_graph(
                        ExpressionDAG.from_dict(truth["graph"])
                    )
                    predicted = encode_graph(graph)
                    names = {
                        predicted.symbol_names[i]: name
                        for i, name in actual.symbol_names.items()
                    }
                    outcome["parameter_error"] = _parameter_errors(
                        fit, names, truth["parameters"]
                    )
                outcomes.append(outcome)
            print(
                part,
                method,
                dict(Counter(r["status"] for r in outcomes)),
                flush=True,
            )

    pooled = {
        method: [r for data in forecast_rows.values() for r in data[method]]
        for method in METHODS
    }
    report = {
        "weak_nmse_threshold": WEAK_THRESHOLD,
        "forward_nmse_threshold": FORWARD_THRESHOLD,
        "true_dag_comparison": _compare_truth(truth_results),
        "partitions": {
            part: {method: _summarize(rows) for method, rows in data.items()}
            for part, data in forecast_rows.items()
        },
        "pooled": {
            method: {
                "all": _summarize(rows),
                "exact": _summarize([r for r in rows if r["exact"]]),
                "incorrect_valid": _summarize(
                    [r for r in rows if r["decoded"] and not r["exact"]]
                ),
                "novel": _summarize([r for r in rows if r["novel"]]),
            }
            for method, rows in pooled.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "records.json").write_text(
        json.dumps(
            {"forecasts": forecast_rows, "true_dags": truth_by_id},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.predictions, args.baseline, args.output)


if __name__ == "__main__":
    main()
