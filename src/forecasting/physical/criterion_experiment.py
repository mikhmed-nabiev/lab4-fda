"""Score one optional Lab 2 deletion over the frozen direct scalar forecasts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.forecasting.physical.criterion import assess_graph
from src.forecasting.physical.equation import compile_equation
from src.forecasting.physical.experiment import METHODS, _observations, _stat
from src.forecasting.physical.scalar import fit_graph
from src.forecasting.pilot.data import graph_key
from src.forecasting.pilot.evaluation import _micro_quality, compare
from src.forecasting.pilot.model import public_context
from src.forecasting.structure import DecodedGraph
from src.graph import ExpressionDAG

FORWARD_THRESHOLD = 0.1
VARIANTS = ("before", "after")


def _direction(terms):
    """Normalize a derivative column independently of coefficient aliases."""
    first = terms[min(terms)]
    return tuple(
        (order, round(value / first, 12))
        for order, value in sorted(terms.items())
    )


def expected_decision(coefficient, predicted_equation, truth_equation):
    """Compare nested coefficient directions on matching fixed operators."""
    if _direction(predicted_equation.known) != _direction(truth_equation.known):
        return None
    if any(
        _direction(c.terms) == _direction(coefficient.terms)
        for c in truth_equation.coefficients
    ):
        return "retain"
    truth_orders = {
        order for term in truth_equation.coefficients for order in term.terms
    }
    return "remove" if truth_orders.isdisjoint(coefficient.terms) else None


def _assessment(observation, graph, bindings, truth_eq):
    value = assess_graph(observation, graph, bindings)
    full = value.original_fit
    equation = full.equation if full else None
    details = []
    for decision in value.decisions:
        reduced = decision.refit
        details.append(
            {
                "coefficient": decision.coefficient.name,
                "decision": decision.decision,
                "reason": decision.reason,
                "supported": decision.supported,
                "expected": expected_decision(
                    decision.coefficient, equation, truth_eq
                )
                if equation
                else None,
                "orders": [
                    [*order, factor]
                    for order, factor in decision.coefficient.terms.items()
                ],
                "estimate": decision.estimate,
                "sd": decision.sd,
                "z": decision.z,
                "reduced_error": decision.reduced_error,
                "delta": decision.delta,
                "refit_status": reduced.status if reduced else None,
                "reduced_parameters": reduced.effective if reduced else {},
                "reduced_nodes": len(decision.graph.nodes)
                if decision.graph
                else None,
            }
        )
    return value.graph, {
        "status": value.status,
        "message": value.message,
        "selected": value.selected,
        "outer_cut": value.outer_cut,
        "inner_cut": full.cut if full else None,
        "inner_full_forward_nmse": full.suffix_forward_nmse if full else None,
        "inner_full_parameters": full.effective if full else {},
        "inactive_parameters": list(equation.inactive_parameters)
        if equation
        else [],
        "decisions": details,
        "seconds": value.seconds,
        "inner_fit_calls": int(full is not None)
        + sum(d.refit is not None for d in value.decisions),
    }


def _decisions(rows):
    details = [d for row in rows for d in row["decisions"]]
    judgments = Counter(
        (d["expected"] or "unscorable", d["decision"]) for d in details
    )
    applied = [
        d
        for row in rows
        for d in row["decisions"]
        if d["coefficient"] == row["selected"]
    ]
    return {
        "assigned": len(rows),
        "with_candidates": sum(bool(row["decisions"]) for row in rows),
        "with_supported_restriction": sum(
            any(d["supported"] for d in row["decisions"]) for row in rows
        ),
        "with_decision": sum(
            any(d["decision"] != "uncertain" for d in row["decisions"])
            for row in rows
        ),
        "all_abstained": sum(
            bool(row["decisions"])
            and all(d["decision"] == "uncertain" for d in row["decisions"])
            for row in rows
        ),
        "changed": len(applied),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "candidates": len(details),
        "supported": sum(d["supported"] for d in details),
        "reasons": dict(Counter(d["reason"] for d in details)),
        "judgments": {
            expected: {
                decision: judgments[expected, decision]
                for decision in ("retain", "remove", "uncertain")
            }
            for expected in ("retain", "remove", "unscorable")
        },
        "applied_expected": dict(
            Counter(d["expected"] or "unscorable" for d in applied)
        ),
        "seconds": sum(row["seconds"] for row in rows),
        "ms": _stat(
            [
                1e3 * row["seconds"]
                for row in rows
                if row["status"] != "invalid_decode"
            ]
        ),
        "inner_fit_calls": sum(row["inner_fit_calls"] for row in rows),
    }


def _summarize(rows, internal):
    summary = {"assigned": len(rows), "criterion": _decisions(rows)}
    for variant in VARIANTS:
        comparisons, graphs, exact = internal[variant]
        valid = [g is not None for g in graphs]
        forward = [row[f"{variant}_forward_nmse"] for row in rows]
        summary[variant] = {
            "valid": sum(valid),
            "exact": sum(exact),
            "conditional_exact": sum(exact) / sum(valid)
            if any(valid)
            else None,
            "overall": _micro_quality(comparisons),
            "valid_only": _micro_quality(
                [item for item, ok in zip(comparisons, valid) if ok]
            ),
            "mean_nodes": float(
                np.mean([len(g.nodes) for g in graphs if g is not None])
            )
            if any(valid)
            else None,
            "mean_edges": float(
                np.mean([len(g.edges()) for g in graphs if g is not None])
            )
            if any(valid)
            else None,
            "fit_status": dict(
                Counter(row[f"{variant}_fit_status"] for row in rows)
            ),
            "forward_status": dict(
                Counter(row[f"{variant}_forward_status"] for row in rows)
            ),
            "weak_nmse": _stat(row[f"{variant}_weak_nmse"] for row in rows),
            "forward_nmse": _stat(forward),
            "forward_at_threshold": sum(
                x is not None and x <= FORWARD_THRESHOLD for x in forward
            ),
        }
    selected = [row for row in rows if row["selected"]]
    paired = [
        (row["before_forward_nmse"], row["after_forward_nmse"])
        for row in selected
        if row["before_forward_nmse"] is not None
        and row["after_forward_nmse"] is not None
    ]
    summary.update(
        exact_gained=sum(
            not row["before_exact"] and row["after_exact"] for row in rows
        ),
        exact_lost=sum(
            row["before_exact"] and not row["after_exact"] for row in rows
        ),
        selected_both_forward=len(paired),
        selected_forward_improved=sum(
            after < before for before, after in paired
        ),
        selected_forward_worsened=sum(
            after > before for before, after in paired
        ),
        final_refit_seconds=sum(row["final_refit_seconds"] for row in rows),
    )
    return summary


def _intervention_pairs(dataset, groups):
    pairs = []
    for group in sorted(groups):
        path = dataset / "trusted" / group
        public = json.loads((path / "public.json").read_text())["pairs"]
        trusted = {
            row["pair_id"]: row
            for row in json.loads((path / "private.json").read_text())[
                "interventions"
            ]
        }
        for pair in public:
            label = trusted[pair["id"]]
            pairs.append(
                (
                    pair["reference"],
                    pair["modified"],
                    label["category"],
                    label["mechanism"],
                )
            )
    return pairs


def _pair_summary(pairs, ids, internal, truths):
    results = {}
    for variant, (_comparison, graphs, exact) in internal.items():
        keys = [graph_key(g) if g else None for g in graphs]
        info = {}
        for a, b, category, mechanism in pairs:
            i, j = ids[a], ids[b]
            truth_changes = truths[a] != truths[b]
            bucket = (
                "structural"
                if category == "structural"
                else (
                    "shuffle"
                    if mechanism == "shuffle"
                    else "structure_preserving"
                )
            )
            for key in (bucket, f"{bucket}:{category}:{mechanism}"):
                item = info.setdefault(key, Counter())
                item["assigned"] += 1
                available = keys[i] is not None and keys[j] is not None
                item["both_valid"] += available
                item["changed"] += available and keys[i] != keys[j]
                item["matched_truth_change"] += available and (
                    (keys[i] != keys[j]) == truth_changes
                )
                item["both_exact"] += exact[i] and exact[j]
        results[variant] = {key: dict(value) for key, value in info.items()}
    return results


def _score_method(
    method_rows, observations, truth_graphs, baseline, truth_keys
):
    rows = []
    internal = {variant: ([], [], []) for variant in VARIANTS}
    for input_row in method_rows:
        id_ = input_row["id"]
        original = (
            ExpressionDAG.from_dict(input_row["graph"])
            if input_row["graph"]
            else None
        )
        bindings = input_row["bindings"]
        truth, truth_eq = truth_graphs[id_]
        observation = observations[id_]
        reference = baseline[id_]
        if original:
            graph, result = _assessment(
                observation, original, bindings, truth_eq
            )
        else:
            graph = None
            result = {
                "status": "invalid_decode",
                "message": input_row["error"],
                "selected": None,
                "decisions": [],
                "seconds": 0.0,
                "inner_fit_calls": 0,
            }
        row = {"id": id_, "group": input_row["group"], **result}
        context = public_context(observation)
        for variant, candidate in (("before", original), ("after", graph)):
            predicted = DecodedGraph(candidate, bindings) if candidate else None
            exact = (
                candidate is not None
                and graph_key(candidate) == truth_keys[id_]
            )
            internal[variant][0].append(compare(truth, predicted, context))
            internal[variant][1].append(candidate)
            internal[variant][2].append(exact)
            row[f"{variant}_exact"] = exact
        assert row["before_exact"] == input_row["exact"]

        final = (
            fit_graph(observation, graph, bindings, allow_fixed=True)
            if row["selected"]
            else None
        )
        row.update(
            after_graph=graph.to_dict() if row["selected"] else None,
            before_parameters=reference["effective"],
            after_parameters=final.effective
            if final
            else reference["effective"],
            before_weak_nmse=reference["suffix_weak_nmse"],
            after_weak_nmse=final.suffix_weak_nmse
            if final
            else reference["suffix_weak_nmse"],
            before_forward_nmse=reference["suffix_forward_nmse"],
            after_forward_nmse=final.suffix_forward_nmse
            if final
            else reference["suffix_forward_nmse"],
            before_fit_status=reference["status"],
            after_fit_status=final.status if final else reference["status"],
            before_forward_status=reference["forward_status"],
            after_forward_status=final.forward_status
            if final
            else reference["forward_status"],
            final_refit_seconds=final.seconds if final else 0.0,
        )
        rows.append(row)
    return rows, internal


def run(dataset: Path, predictions: Path, physical: Path, output: Path) -> None:
    """Replay the frozen scalar forecasts, then score the optional variant."""
    forecasts = json.loads(predictions.read_text())
    baseline = json.loads(physical.read_text())["forecasts"]
    groups = {
        row["group"]
        for methods in forecasts.values()
        for row in methods["pde_constrained"]
    }
    observations, truths = _observations(dataset, groups)
    truth_graphs = {}
    truth_keys = {}
    for id_, item in truths.items():
        graph = ExpressionDAG.from_dict(item["graph"])
        truth_graphs[id_] = (
            DecodedGraph(graph, item["field_bindings"]),
            compile_equation(graph),
        )
        truth_keys[id_] = graph_key(graph)
    pairs = _intervention_pairs(dataset, groups)
    partitions, pooled, records = {}, {}, {}
    for method in METHODS:
        all_rows = []
        all_internal = {variant: ([], [], []) for variant in VARIANTS}
        records[method] = {}
        for part, data in forecasts.items():
            cached = {r["id"]: r for r in baseline[part][method]}
            rows, internal = _score_method(
                data[method], observations, truth_graphs, cached, truth_keys
            )
            ids = {row["id"]: i for i, row in enumerate(rows)}
            part_pairs = [pair for pair in pairs if pair[0] in ids]
            partitions.setdefault(part, {})[method] = _summarize(rows, internal)
            partitions[part][method]["pairs"] = _pair_summary(
                part_pairs, ids, internal, truth_keys
            )
            all_rows.extend(rows)
            for name, values in internal.items():
                for acc, new in zip(all_internal[name], values):
                    acc.extend(new)
            records[method][part] = rows
        pooled[method] = _summarize(all_rows, all_internal)
        ids = {row["id"]: i for i, row in enumerate(all_rows)}
        pooled[method]["pairs"] = _pair_summary(
            pairs, ids, all_internal, truth_keys
        )
        s = pooled[method]
        print(
            method,
            "changes",
            s["criterion"]["changed"],
            "exact",
            s["before"]["exact"],
            s["after"]["exact"],
            flush=True,
        )

    truth_groups = defaultdict(list)
    for id_, (truth, eq) in truth_graphs.items():
        _, row = _assessment(
            observations[id_], truth.graph, truth.field_bindings, eq
        )
        label = " + ".join(truths[id_]["parameters"])
        truth_groups[label].append(row | {"id": id_})

    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "pooled": pooled,
        "partitions": partitions,
        "stored_truth_graphs": {
            label: _decisions(rows) for label, rows in truth_groups.items()
        },
    }
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (output / "records.json").write_text(
        json.dumps(
            {"forecasts": records, "stored_truth_graphs": truth_groups},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "predictions", "physical", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.predictions, args.physical, args.output)


if __name__ == "__main__":
    main()
