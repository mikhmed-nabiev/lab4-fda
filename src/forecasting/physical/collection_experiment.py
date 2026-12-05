"""Evaluate the saved Step 6 predictions with graph-checked physical fits."""

import json
from collections import Counter, defaultdict
from dataclasses import fields
from time import perf_counter

import numpy as np

from src.forecasting.full.fitting.elasticity import plate_forward_example
from src.forecasting.physical.collection import (
    STANDARD_ERRORS,
    assess_frozen_graph,
    closed_bindings,
    fit_frozen_graph,
    match_adapter,
)
from src.forecasting.physical.experiment import _relative, _stat
from src.forecasting.pilot.collection_evaluation import (
    DATA,
    compare,
    pair_counts,
    quality,
)
from src.forecasting.pilot.collection_evaluation import (
    OUTPUT as FROZEN,
)
from src.forecasting.pilot.data import graph_key
from src.forecasting.structure import (
    DecodedGraph,
    GraphContext,
    _topological_order,
)
from src.graph import ExpressionDAG
from src.observations import Observation

OUTPUT = FROZEN.parent / "collection_physical_v1"
METHODS = ("pde", "ode", "closed")
THRESHOLD = 0.1


def _ledger(fit):
    return {
        f.name: getattr(fit, f.name)
        for f in fields(fit)
        if f.name != "predictions"
    }


def _recover(row, truth, graph, bindings):
    target = ExpressionDAG.from_dict(truth["graph"])
    row["exact"] = graph is not None and graph_key(graph) == graph_key(target)
    row["exact_with_bindings"] = False
    row["parameter_error"] = {}
    if not row["exact"]:
        return
    names = {
        graph.nodes[i].name: target.nodes[j].name
        for i, j in zip(
            _topological_order(graph), _topological_order(target), strict=True
        )
        if graph.nodes[i].name
    }
    row["exact_with_bindings"] = {
        q: names[n] for q, n in bindings.items()
    } == truth["field_bindings"]
    if not row["exact_with_bindings"]:
        return
    fit = row["fit"]
    for name, value in fit["parameters"].items():
        status = fit["parameter_status"][name]
        if (
            status
            not in {"estimated", "unique", "sign_ambiguous", "profile_mean"}
            or value is None
        ):
            continue
        expected = truth["parameters"].get(
            names.get(name.removesuffix(" mean"))
        )
        if status == "profile_mean" and isinstance(expected, dict):
            expected = float(np.mean(expected["values"]))
        if type(expected) not in {int, float}:
            continue
        key = names[name.removesuffix(" mean")]
        if key == "phase":
            out = abs(
                np.arctan2(np.sin(value - expected), np.cos(value - expected))
            )
            row["parameter_error"][key + "_wrapped_radians"] = out
        else:
            suffix = {
                "sign_ambiguous": " magnitude",
                "profile_mean": " mean",
            }.get(status, "")
            row["parameter_error"][key + suffix] = _relative(value, expected)


def _records(saved, dest, *, methods=METHODS, structural=False):
    graphs = [ExpressionDAG.from_dict(g["graph"]) for g in saved["graphs"]]
    keys = {i: graph_key(g) for i, g in enumerate(graphs)}
    by_group = defaultdict(list)
    for row in saved["rows"]:
        by_group[row["group"]].append(row)
    rows, labels = [], {}
    for group, assigned in by_group.items():
        path = DATA / "trusted" / group
        public = json.loads((path / "public.json").read_text())
        observations = {
            o["id"]: Observation.from_dict(o) for o in public["observations"]
        }
        pending = []
        for row in assigned:
            o = observations[row["id"]]
            seen = {}
            for m in methods:
                i = row[m].get("index")
                g = graphs[i] if i is not None else None
                b = (
                    (
                        closed_bindings(o, g)
                        if m == "closed"
                        else saved["graphs"][i]["bindings"]
                    )
                    if g
                    else {}
                )
                if i not in seen:
                    f = fit_frozen_graph(o, g, b)
                    start = perf_counter()
                    criterion, reduced = assess_frozen_graph(o, g, b)
                    criterion_seconds = perf_counter() - start
                    after = fit_frozen_graph(o, reduced, b) if reduced else None
                    seen[i] = f, criterion, reduced, criterion_seconds, after
                f, criterion, reduced, seconds, after = seen[i]
                out = dict(
                    id=o.id,
                    cohort=row["cohort"],
                    method=m,
                    partition=row["partition"],
                    graph_index=i,
                    valid=g is not None,
                    error=row[m].get("error"),
                    bindings=b,
                    fit=_ledger(f),
                    criterion=criterion,
                    criterion_seconds=seconds,
                )
                if reduced:
                    out["reduced"] = dict(
                        graph=reduced.to_dict(), fit=_ledger(after)
                    )
                pending.append((out, g, b, reduced, row))
        # Truth is joined after this group's estimates and optional decisions.
        private = json.loads((path / "private.json").read_text())
        labels.update({t["pair_id"]: t for t in private["interventions"]})
        truth = {t["observation_id"]: t for t in private["truth"]}
        for out, g, b, reduced, forecast in pending:
            t = truth[out["id"]]
            _recover(out, t, g, b)
            if structural:
                context = GraphContext(
                    tuple(forecast["coordinates"]),
                    tuple(
                        (q, tuple(shape)) for q, shape in forecast["quantities"]
                    ),
                )
                target = DecodedGraph(
                    ExpressionDAG.from_dict(t["graph"]), t["field_bindings"]
                )
                out["structural_scores"] = quality(
                    compare(target, DecodedGraph(g, b) if g else None, context)
                )
                out["size"] = _graph_size(g) if g else None
                out["target_size"] = _graph_size(target.graph)
                times = forecast["seconds"]
                m = out["method"]
                out["forecast_seconds"] = (
                    times["features"]
                    + times[f"{m}_network"]
                    + times[f"{m}_decode"]
                )
            after = out.get("reduced")
            if after:
                _recover(after, t, reduced, b)
            rows.append(out)
        if len(rows) // 150 != (len(rows) - len(pending)) // 150:
            print(f"Evaluated {len(rows)} method-observation pairs", flush=True)
    pairs = []
    for p in saved["pairs"]:
        label = labels[p["id"]]
        kind = (
            "structural"
            if label["category"] == "structural"
            else "shuffle"
            if label["mechanism"] == "shuffle"
            else "preserving"
        )
        pairs.append((p["reference"], p["modified"], kind))
    dest.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    return rows, keys, pairs


def _graph_size(g):
    return dict(
        nodes=len(g.nodes), edges=len(g.edges()), equations=len(g.equations)
    )


def _good(fit):
    v = fit["reconstruction_nmse"]
    return v is not None and v <= THRESHOLD


def summarize(rows, keys, pairs):
    fits = [r["fit"] for r in rows]
    estimates = defaultdict(list)
    residuals = defaultdict(list)
    recon = defaultdict(list)
    restrictions = [d for r in rows for d in r["criterion"]["decisions"]]
    primary, after = {}, {}
    physical_pairs = defaultdict(Counter)
    for r in rows:
        key = keys.get(r["graph_index"])
        primary[r["id"]] = dict(
            valid=r["valid"], key=key, exact=r["exact"], good=_good(r["fit"])
        )
        variant = r.get("reduced")
        after[r["id"]] = (
            dict(
                valid=True,
                key=graph_key(ExpressionDAG.from_dict(variant["graph"])),
                exact=variant["exact"],
                good=_good(variant["fit"]),
            )
            if variant
            else primary[r["id"]]
        )
        for name, x in r["parameter_error"].items():
            estimates[name].append(x)
        f = r["fit"]
        if f["residual"] is not None:
            residuals[f["residual_kind"]].append(f["residual"])
        if f["reconstruction_nmse"] is not None:
            recon[f["reconstruction_kind"]].append(f["reconstruction_nmse"])
    for a, b, k in pairs:
        if a in primary:
            stats = physical_pairs[k]
            stats["assigned"] += 1
            stats["both_good_response"] += (
                primary[a]["good"] and primary[b]["good"]
            )
            stats["both_good_response_after"] += (
                after[a]["good"] and after[b]["good"]
            )
    reduction = [r for r in rows if r.get("reduced")]
    return dict(
        assigned=len(rows),
        valid=sum(r["valid"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        exact_after=sum(r["exact"] for r in after.values()),
        status=Counter(f["status"] for f in fits),
        with_estimates=sum(
            bool(f["parameters"] or f["effective"]) for f in fits
        ),
        parameter_status=Counter(
            s for f in fits for s in f["parameter_status"].values()
        ),
        parameter_error={k: _stat(v) for k, v in estimates.items()},
        residual={k: _stat(v) for k, v in residuals.items()},
        reconstruction={
            k: (_stat(v) | {"at_threshold": sum(x <= THRESHOLD for x in v)})
            for k, v in recon.items()
        },
        reconstruction_status=Counter(f["reconstruction_status"] for f in fits),
        all_good_response=sum(r["good"] for r in primary.values()),
        all_good_response_after=sum(r["good"] for r in after.values()),
        fitted_inexact=sum(
            bool(r["fit"]["parameters"] or r["fit"]["effective"])
            and not r["exact"]
            for r in rows
        ),
        criterion_status=Counter(r["criterion"]["status"] for r in rows),
        restrictions_supported=sum(d["supported"] for d in restrictions),
        decisions=Counter(d["decision"] for d in restrictions),
        reductions=len(reduction),
        reduction_paired_nmse=_stat(
            [
                r["reduced"]["fit"]["reconstruction_nmse"]
                - r["fit"]["reconstruction_nmse"]
                for r in reduction
                if r["fit"]["reconstruction_nmse"] is not None
                and r["reduced"]["fit"]["reconstruction_nmse"] is not None
            ]
        ),
        pairs=pair_counts(pairs, primary),
        pairs_after=pair_counts(pairs, after),
        physical_pairs=physical_pairs,
        fit_seconds=sum(f["seconds"] for f in fits),
        criterion_seconds=sum(r["criterion_seconds"] for r in rows),
        reduction_refit_seconds=sum(
            r["reduced"]["fit"]["seconds"] for r in reduction
        ),
    )


def _public_example(row):
    path = DATA / "trusted" / row["group"] / "public.json"
    public = json.loads(path.read_text())["observations"]
    return Observation.from_dict(
        next(x for x in public if x["id"] == row["id"])
    )


def _plate_fem(o, g, bindings, fit):
    adapter = match_adapter(o, g, bindings)
    start = perf_counter()
    try:
        result = plate_forward_example(
            o,
            adapter.options,
            {
                name: fit.parameters[alias]
                for name, alias in adapter.names.items()
            },
        )
        fields = {
            "q0": result.pop("displacement"),
            "q1": result.pop("reaction"),
        }
        return result | {
            "status": "ok",
            "seconds": perf_counter() - start,
        }, fields
    except STANDARD_ERRORS as exc:
        return {
            "status": "failed",
            "message": str(exc),
            "seconds": perf_counter() - start,
        }, {}


def examples(saved, rows, *, output=OUTPUT):
    """Save measured/estimated array slices and a bounded plate FEM diagnostic."""
    forecasts = {r["id"]: r for r in saved["rows"]}
    choices = {}
    display = {}
    for r in rows:
        c, m = r["cohort"], r["method"]
        if m == "closed" or (m == "ode" and c != "plate"):
            continue
        f = r["fit"]
        score = (
            f["reconstruction_nmse"] is not None or f["residual"] is not None,
            r["exact"],
            bool(r.get("reduced")),
            bool(r["criterion"]["decisions"]),
            len(
                {
                    t.get("index")
                    for t in forecasts[r["id"]]["trace"]
                    if "index" in t
                }
            ),
        )
        key = c if m == "pde" else "plate_ode"
        if key not in choices or score > choices[key]:
            choices[key], display[key] = score, r

    # One extra valid but unsupported PDE graph gives a different failure mode.
    unsupported = next(
        (
            r
            for r in rows
            if r["method"] == "pde"
            and r["fit"]["status"] == "unsupported_graph"
        ),
        None,
    )
    if unsupported is not None:
        display["unsupported"] = unsupported
    fem_results = {}
    candidates = [
        r
        for r in rows
        if r["method"] == "ode"
        and r["cohort"] == "plate"
        and r["fit"]["parameters"]
        and r["fit"]["residual"] is not None
    ]
    candidates.sort(
        key=lambda r: (
            r != display.get("plate_ode"),
            not r["exact"],
            r["fit"]["residual"],
        )
    )
    for r in candidates[:4]:
        src = forecasts[r["id"]]
        item = saved["graphs"][r["graph_index"]]
        o = _public_example(src)
        g = ExpressionDAG.from_dict(item["graph"])
        fit = fit_frozen_graph(o, g, r["bindings"])
        info, fields = _plate_fem(o, g, r["bindings"], fit)
        fem_results[r["id"]] = info, fields
        if fields:
            if r != display["plate_ode"]:
                display["plate_fem"] = r
            break
    arrays, metadata = {}, {}
    for tag, r in display.items():
        src = forecasts[r["id"]]
        o = _public_example(src)
        i = r["graph_index"]
        g = (
            ExpressionDAG.from_dict(saved["graphs"][i]["graph"])
            if i is not None
            else None
        )
        f = fit_frozen_graph(o, g, r["bindings"])
        item = dict(
            id=o.id,
            method=r["method"],
            cohort=r["cohort"],
            blocks=[],
            cut=f.cut,
        )
        if tag in {"plate_ode", "plate_fem"} and r["id"] in fem_results:
            item["fem"], fields = fem_results[r["id"]]
            f.predictions.update(fields)
        for b in o.blocks:
            if b.role != "response":
                continue
            x = o.supports[b.support].coordinates
            y = np.where(
                b.mask if b.mask is not None else True, b.values, np.nan
            )
            p = f.predictions.get(b.quantity_id)
            if r["cohort"] == "plate":
                axis = x[:, 0]
                if p is not None:
                    idx = axis == axis[-1]
                    axis, y = np.arange(idx.sum()), y[idx]
                elif b.value_shape:
                    idx = axis == axis[-1]
                    axis, y = np.arange(idx.sum()), y[idx]
            else:
                axis = x[0] if o.supports[b.support].kind == "grid" else x[:, 0]
            if y.ndim > 1:
                iy = np.unravel_index(
                    np.argmax(np.nansum(y**2, axis=0)), y.shape[1:]
                )
                y = y[(slice(None), *iy)]
                if p is not None:
                    p = p[(slice(None), *iy)]
            key = tag + "_" + b.quantity_id
            arrays[key + "_axis"], arrays[key + "_observed"] = axis, y
            if p is not None:
                arrays[key + "_predicted"] = p
            item["blocks"].append(
                dict(key=key, id=b.quantity_id, label=b.quantity, unit=b.unit)
            )
        metadata[tag] = item
    np.savez_compressed(output / "examples.npz", **arrays)
    return metadata, {i: info for i, (info, _) in fem_results.items()}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    saved = json.loads((FROZEN / "predictions.json").read_text())
    rows, keys, pairs = _records(saved, OUTPUT / "records.json")
    buckets = defaultdict(list)
    for r in rows:
        for scope in ("all", r["cohort"], r["partition"]):
            buckets[scope, r["method"]].append(r)
    metrics = defaultdict(dict)
    for (scope, method), subset in buckets.items():
        metrics[scope][method] = summarize(subset, keys, pairs)
    # Preserve the previously scored structural metrics and replay exact counts.
    frozen = json.loads((FROZEN / "results.json").read_text())["metrics"]
    for scope, methods in metrics.items():
        for m, result in methods.items():
            structure = frozen[scope][m]
            assert all(
                result[k] == structure[k]
                for k in ("assigned", "valid", "exact")
            )
            result["structural"] = {
                k: structure[k]
                for k in (
                    "scores",
                    "predicted_size_valid",
                    "target_size",
                    "seconds",
                )
            }
    report = dict(
        metrics=metrics,
        threshold=THRESHOLD,
        fitting_wall_seconds=perf_counter() - start,
    )
    report["examples"], report["plate_fem_attempts"] = examples(saved, rows)
    (OUTPUT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
