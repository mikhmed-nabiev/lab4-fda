"""Score saved primary forecasts before optional coefficient reduction."""

import json
from collections import defaultdict

from src.forecasting.physical.criterion_experiment import (
    VARIANTS,
    _intervention_pairs,
    _pair_summary,
    _score_method,
    _summarize,
)
from src.forecasting.physical.equation import compile_equation
from src.forecasting.physical.experiment import _observations, _stat
from src.forecasting.physical.scalar import fit_graph
from src.forecasting.pilot.data import PARTITIONS, graph_key
from src.forecasting.pilot.evaluation import direct_predictions
from src.forecasting.pilot.experiment import _save
from src.forecasting.pilot.model import load_direct_checkpoint
from src.forecasting.pilot.physical_training import MODES
from src.forecasting.structure import DecodedGraph
from src.graph import ExpressionDAG


def _historical(frozen, historical, pairs, truth_keys):
    """Read archived predictions and family-specific fits for comparison only."""
    previous_dags = json.loads((frozen / "predictions.json").read_text())
    previous_metrics = json.loads((frozen / "results.json").read_text())
    previous_fits = json.loads((historical / "predictions.json").read_text())
    graphs, exact, ids, physical = [], [], {}, []
    for part in PARTITIONS[2:]:
        fits = {
            r["id"]: r for r in previous_fits[f"pde_no_evidence/{part}/scalar"]
        }
        for row in previous_dags[part]["closed"]:
            ids[row["id"]] = len(graphs)
            graphs.append(ExpressionDAG.from_dict(row["graph"]))
            exact.append(row["exact"])
            fit = fits[row["id"]]
            if fit["fit_success"] and fit["nmse"] is not None:
                physical.append(fit["nmse"])
    return previous_metrics["pooled"]["closed"] | {
        "paired": _pair_summary(
            pairs, ids, {"before": ([], graphs, exact)}, truth_keys
        )["before"],
        "forward_nmse": _stat(physical),
        "forward_at_threshold": sum(error <= 0.1 for error in physical),
        "physical_scoring": "archived family-specific forward fits",
        "training": previous_metrics["baseline_training"],
        "timing": {
            part: previous_metrics["timing"][part]["closed"]
            for part in PARTITIONS[2:]
        },
    }


def _freeze_primary(splits, output):
    predictions, timing = {}, {}
    for part in PARTITIONS[2:]:
        data = splits[part]
        predictions[part], timing[part] = (
            {},
            {"shared_preprocessing": data.preprocessing_seconds},
        )
        for mode in MODES:
            model, _ = load_direct_checkpoint(output / f"{mode}.pt")
            direct, timing[part][mode] = direct_predictions(model, data)
            for decoder, outcomes in direct.items():
                predictions[part][f"{mode}_{decoder}"] = [
                    {
                        "id": id_,
                        "group": data.group_ids[i],
                        "decoder_error": error,
                        "graph": decoded.graph.to_dict() if decoded else None,
                        "bindings": decoded.field_bindings if decoded else None,
                    }
                    for i, (id_, (decoded, error)) in enumerate(
                        zip(data.ids, outcomes)
                    )
                ]
    # This artifact is produced before physical fitting or structural postprocessing.
    _save(output / "predictions.json", predictions)
    return predictions, timing


def evaluate_run(dataset, splits, frozen, historical, output):
    """Evaluate each primary output and its separate one-deletion variant."""
    predictions, timing = _freeze_primary(splits, output)
    observations, truth = _observations(
        dataset,
        {group for part in PARTITIONS[2:] for group in splits[part].group_ids},
    )
    truth_graphs, truth_keys = {}, {}
    for id_, row in truth.items():
        graph = ExpressionDAG.from_dict(row["graph"])
        truth_graphs[id_] = (
            DecodedGraph(graph, row["field_bindings"]),
            compile_equation(graph),
        )
        truth_keys[id_] = graph_key(graph)
    pairs = _intervention_pairs(
        dataset,
        {
            row["group"]
            for methods in predictions.values()
            for row in methods["structural_pde_constrained"]
        },
    )

    # Fit each distinct prediction once per observation. Timings are fit cost,
    # not an extra neural input or a candidate rescue when decoding fails.
    fitted = {}
    partitions, pooled, records = {}, {}, {}
    all_rows = defaultdict(list)
    all_internal = defaultdict(
        lambda: {variant: ([], [], []) for variant in VARIANTS}
    )
    for part, methods in predictions.items():
        partitions[part] = {}
        records[part] = {}
        for method, method_rows in methods.items():
            inputs, physical = [], {}
            fit_seconds = 0.0
            for row in method_rows:
                id_ = row["id"]
                if row["graph"] is None:
                    exact = False
                    physical[id_] = {
                        "status": "invalid_decode",
                        "forward_status": "not_attempted",
                        "effective": {},
                        "suffix_weak_nmse": None,
                        "suffix_forward_nmse": None,
                    }
                else:
                    graph = ExpressionDAG.from_dict(row["graph"])
                    exact = graph_key(graph) == truth_keys[id_]
                    key = (
                        id_,
                        json.dumps(row["graph"], sort_keys=True),
                        tuple(sorted(row["bindings"].items())),
                    )
                    if key not in fitted:
                        fit = fit_graph(
                            observations[id_],
                            graph,
                            row["bindings"],
                            allow_fixed=True,
                        )
                        fitted[key] = {
                            name: getattr(fit, name)
                            for name in (
                                "effective",
                                "status",
                                "forward_status",
                                "suffix_weak_nmse",
                                "suffix_forward_nmse",
                                "seconds",
                            )
                        }
                    physical[id_] = fitted[key]
                    fit_seconds += fitted[key]["seconds"]
                inputs.append(
                    row | {"exact": exact, "error": row["decoder_error"]}
                )
            rows, internal = _score_method(
                inputs, observations, truth_graphs, physical, truth_keys
            )
            ids = {row["id"]: i for i, row in enumerate(rows)}
            applicable_pairs = [pair for pair in pairs if pair[0] in ids]
            stats = _summarize(rows, internal)
            stats["pairs"] = _pair_summary(
                applicable_pairs, ids, internal, truth_keys
            )
            stats["primary_fit_seconds"] = fit_seconds
            partitions[part][method] = stats
            records[part][method] = rows
            all_rows[method].extend(rows)
            for name, values in internal.items():
                for acc, new in zip(all_internal[method][name], values):
                    acc.extend(new)
            print(
                part,
                method,
                stats["before"]["valid"],
                f"{stats['before']['exact']} → {stats['after']['exact']} exact",
                flush=True,
            )

    for method, rows in all_rows.items():
        internal = all_internal[method]
        ids = {row["id"]: i for i, row in enumerate(rows)}
        pooled[method] = _summarize(rows, internal)
        pooled[method]["pairs"] = _pair_summary(
            pairs, ids, internal, truth_keys
        )
        pooled[method]["primary_fit_seconds"] = sum(
            data[method]["primary_fit_seconds"] for data in partitions.values()
        )
    _save(
        output / "results.json",
        {
            "training": json.loads((output / "training.json").read_text()),
            "pooled": pooled,
            "partitions": partitions,
            "timing": timing,
            "historical": _historical(frozen, historical, pairs, truth_keys),
        },
    )
    _save(output / "assessment.json", records)
