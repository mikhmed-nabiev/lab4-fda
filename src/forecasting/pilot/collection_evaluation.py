"""Freeze public forecasts, then join labels for the full structural comparison."""

import json
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import torch

from src.forecasting.observation_features import acquisition, features
from src.forecasting.pilot.collection_training import (
    ARCHIVED_RESULTS,
    DATA,
    MODES,
    OUTPUT,
    save,
)
from src.forecasting.pilot.data import PARTITIONS, graph_key
from src.forecasting.pilot.evaluation import DECODERS, compare
from src.forecasting.pilot.model import (
    collection_context,
    load_direct_checkpoint,
)
from src.forecasting.structure import DecodedGraph, GraphContext, encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation

BASE = ARCHIVED_RESULTS / "full_collection_v1"
METHODS = ("pde", "ode", "closed", "pde_raw", "ode_raw")


def groups(partitions):
    """Use the frozen manifest only for assignment and commit status."""
    for g in json.loads((DATA / "private_reservation.json").read_text())[
        "groups"
    ]:
        path = DATA / "trusted" / g["group"]
        if (
            g["partition"] in partitions
            and (path / "private_group.json").exists()
        ):
            yield g["partition"], path


def _decode(p, decoder, graphs):
    try:
        result = decoder(p)
    except ValueError as exc:
        return {"error": str(exc)}
    record = dict(graph=result.graph.to_dict(), bindings=result.field_bindings)
    key = json.dumps(record, sort_keys=True)
    return {"index": graphs.setdefault(key, len(graphs))}


def _closed(model, norm, c, x, mask):
    """Isolate the historical comparator. It has no learned binding output."""
    from src.forecasting.full.grammar import GRAPHS
    from src.forecasting.full.model import probabilities

    values = (x - norm[c + "_mean"]) / norm[c + "_sd"]
    logits, _, _ = model(torch.from_numpy(values), mask)
    index = int(probabilities(logits[:, -1], c).argmax())
    return index, GRAPHS[c][index]


def _direct(
    row,
    model,
    stats,
    cohort,
    x,
    mask,
    context,
    graphs,
    m,
    *,
    trace=False,
    include_raw=True,
):
    times = row["seconds"]
    c = cohort
    start = perf_counter()
    values = (torch.from_numpy(x) - stats[c]["mean"]) / stats[c]["sd"]
    logits, _ = model(values, mask)
    p = logits.probabilities(0, -1, context)
    times[m + "_network"] = perf_counter() - start
    for name in ("raw", "constrained") if include_raw else ("constrained",):
        decoder = DECODERS[name]
        key = m if name == "constrained" else m + "_raw"
        start = perf_counter()
        row[key] = _decode(p, decoder, graphs)
        times[key + "_decode"] = perf_counter() - start
    if trace:
        trace = []
        start = perf_counter()
        for step in range(model.steps):
            q = logits.probabilities(0, step, context)
            n = int(q.node_count.argmax()) + 1
            trace.append(
                dict(
                    **_decode(q, DECODERS["constrained"], graphs),
                    count=n,
                    count_p=float(q.node_count.max()),
                    type_p=float(q.nodes["type"][:n].max(-1).mean()),
                    rhs=int(q.roots[0, 1].argmax()),
                    rhs_p=float(q.roots[0, 1].max()),
                )
            )
        times["trace_extra"] = perf_counter() - start
        row["trace"] = trace


@torch.inference_mode()
def predict():
    """Only public observations enter either network. Save before joining truth."""
    from src.forecasting.full.forecast import load_forecaster

    closed, norm = load_forecaster(BASE)
    models = {m: load_direct_checkpoint(OUTPUT / f"{m}.pt") for m in MODES}
    rows, graphs, pairs = [], {}, []
    for part, path in groups(PARTITIONS[2:]):
        public = json.loads((path / "public.json").read_text())
        pairs.extend(public["pairs"])
        for item in public["observations"]:
            o = Observation.from_dict(item)
            start = perf_counter()
            c, context = acquisition(o), collection_context(o)
            x, mask = features(o, c)
            x, mask = x[None], torch.from_numpy(mask[None])
            times = dict(features=perf_counter() - start)
            row = dict(
                id=o.id,
                group=path.name,
                partition=part,
                cohort=c,
                quantities=context.quantities,
                coordinates=context.coordinates,
                seconds=times,
            )
            for m, (model, stats) in models.items():
                _direct(
                    row,
                    model,
                    stats,
                    c,
                    x,
                    mask,
                    context,
                    graphs,
                    m,
                    trace=m == "pde",
                )
            start = perf_counter()
            index, graph = _closed(closed, norm, c, x, mask)
            times["closed"] = perf_counter() - start
            key = json.dumps(
                dict(graph=graph.to_dict(), bindings=None), sort_keys=True
            )
            row["closed"] = dict(
                index=graphs.setdefault(key, len(graphs)), choice=index
            )
            rows.append(row)
    save(
        OUTPUT / "predictions.json",
        dict(
            rows=rows,
            graphs=list(map(json.loads, graphs)),
            pairs=pairs,
            closed_parameters=sum(p.numel() for p in closed.parameters()),
        ),
    )


def rooted_key(graph):
    """Compare the ordered root closure, ignoring unused nodes and symbol aliases."""
    target = encode_graph(graph)
    # Postorder puts every reachable slot before all unused declarations.
    n = int(target.roots.max()) + 1
    return (
        graph.coordinates,
        n,
        target.roots.tobytes(),
        *(v[:n].tobytes() for v in target.nodes.values()),
        target.z[:n, :n].tobytes(),
    )


def quality(counts):
    """Macro average aligned per-observation scores. A rejection scores zero."""
    result = {}
    for key in ("node", "edge"):
        tp, p, t = counts[key]
        result.update(
            {
                key + "_precision": tp / max(p, 1),
                key + "_recall": tp / max(t, 1),
                key + "_f1": 2 * tp / max(p + t, 1),
            }
        )
    for key in ("operator", "attribute", "root", "root_pair", "binding"):
        correct, total = counts[key]
        result[key] = correct / max(total, 1)
    return result


def pair_counts(pairs, rows):
    totals = defaultdict(Counter)
    for a, b, kind in pairs:
        if a not in rows:
            continue
        left, right = rows[a], rows[b]
        valid = left["valid"] and right["valid"]
        count = totals[kind]
        count["assigned"] += 1
        count["both_valid"] += valid
        count["equal"] += valid and left["key"] == right["key"]
        count["changed"] += valid and left["key"] != right["key"]
        count["both_exact"] += left["exact"] and right["exact"]
    return totals


def summarize(rows, pairs):
    valid = [r for r in rows.values() if r["valid"]]
    outside = [r for r in valid if r["novel"] != "stored"]

    def means(items, key):
        return (
            {
                k: float(np.mean([r[key][k] for r in items]))
                for k in items[0][key]
            }
            if items
            else None
        )

    return dict(
        assigned=len(rows),
        valid=len(valid),
        exact=sum(r["exact"] for r in rows.values()),
        exact_with_bindings=sum(r["joint"] for r in rows.values()),
        scores=means(list(rows.values()), "scores"),
        conditional_scores=means(valid, "scores"),
        predicted_size_valid=means(valid, "size"),
        target_size=means(list(rows.values()), "target_size"),
        pairs=pair_counts(pairs, rows),
        novel=Counter(r["novel"] for r in valid),
        novel_indices=Counter(r["index"] for r in outside),
        outside_distinct=len({r["key"] for r in outside}),
        outside_distinct_rooted=len({r["rooted"] for r in outside}),
        outside_with_unused=sum(r["unused"] for r in outside),
        outside_with_self_equality=sum(r["self_equality"] for r in outside),
        errors=Counter(r["error"] for r in rows.values() if not r["valid"]),
        seconds=sum(r["seconds"] for r in rows.values()),
    )


def size(g):
    return dict(
        nodes=len(g.nodes), edges=len(g.edges()), equations=len(g.equations)
    )


def score():
    saved = json.loads((OUTPUT / "predictions.json").read_text())
    archive = json.loads(
        (
            ARCHIVED_RESULTS / "forward_correction_v1/predictions.json"
        ).read_text()
    )
    choices = {
        r["id"]: r["prediction"]
        for k, rows in archive.items()
        if k.startswith("pde_no_evidence/")
        for r in rows
    }
    catalogue, roots, truth, labels = {}, set(), {}, {}
    for part, path in groups(("train", *PARTITIONS[2:])):
        private = json.loads((path / "private.json").read_text())
        if part == "train":
            for t in private["truth"]:
                g = ExpressionDAG.from_dict(t["graph"])
                key = graph_key(g)
                roots.add(rooted_key(g))
                if (
                    catalogue.setdefault(key, t["field_bindings"])
                    != t["field_bindings"]
                ):
                    raise ValueError("Ambiguous fixed baseline mapping")
        else:
            truth.update({t["observation_id"]: t for t in private["truth"]})
            labels.update({t["pair_id"]: t for t in private["interventions"]})
    ids = [r["id"] for r in saved["rows"]]
    if (
        len(catalogue) != 19
        or len(set(ids)) != len(ids)
        or set(ids) != truth.keys()
        or set(ids) != choices.keys()
    ):
        raise ValueError("Incomplete comparison")
    pairs = []
    if {p["id"] for p in saved["pairs"]} != labels.keys():
        raise ValueError("Incomplete intervention comparison")
    for pair in saved["pairs"]:
        label = labels[pair["id"]]
        kind = (
            "structural"
            if label["category"] == "structural"
            else "shuffle"
            if label["mechanism"] == "shuffle"
            else "preserving"
        )
        pairs.append((pair["reference"], pair["modified"], kind))
    graphs = []
    for item in saved["graphs"]:
        g = ExpressionDAG.from_dict(item["graph"])
        key = graph_key(g)
        # Baseline binding is a fixed training annotation for the selected template.
        bindings = (
            catalogue[key] if item["bindings"] is None else item["bindings"]
        )
        novelty = (
            "stored"
            if key in catalogue
            else "same_roots"
            if rooted_key(g) in roots
            else "different_root_dag"
        )
        graphs.append((DecodedGraph(g, bindings), key, novelty, rooted_key(g)))
    by_scope = defaultdict(lambda: defaultdict(dict))
    timing = defaultdict(Counter)
    for row in saved["rows"]:
        i = row["id"]
        if row["closed"]["choice"] != choices[i]:
            raise ValueError("Closed replay differs from archive")
        t = truth[i]
        target = DecodedGraph(
            ExpressionDAG.from_dict(t["graph"]), t["field_bindings"]
        )
        key = graph_key(target.graph)
        context = GraphContext(
            tuple(row["coordinates"]),
            tuple((q, tuple(shape)) for q, shape in row["quantities"]),
        )
        times = row["seconds"]
        scopes = ("all", row["cohort"], row["partition"])
        for scope in scopes:
            timing[scope].update(times)
        for m in METHODS:
            result = row[m]
            index = result.get("index")
            pred, k, novel, rooted = (
                graphs[index] if index is not None else (None, None, None, None)
            )
            scores = quality(compare(target, pred, context))
            cost = (
                times["closed"]
                if m == "closed"
                else times[m.split("_")[0] + "_network"] + times[m + "_decode"]
            )
            record = dict(
                valid=pred is not None,
                key=k,
                exact=k == key,
                joint=k == key and bool(scores["binding"] == 1),
                scores=scores,
                size=size(pred.graph) if pred else None,
                target_size=size(target.graph),
                index=index,
                novel=novel,
                rooted=rooted,
                unused=pred is not None and rooted[1] < len(pred.graph.nodes),
                self_equality=pred is not None
                and any(a == b for a, b in pred.graph.equations),
                error=result.get("error"),
                seconds=cost + times["features"],
            )
            for scope in scopes:
                by_scope[scope][m][i] = record
    metrics = {
        scope: {m: summarize(rows, pairs) for m, rows in methods.items()}
        for scope, methods in by_scope.items()
    }
    base = json.loads((BASE / "results.json").read_text())
    save(
        OUTPUT / "results.json",
        dict(
            metrics=metrics,
            seconds=timing,
            closed_replay=len(ids),
            closed_train_seconds=base["seconds"]["pde_no_evidence"],
            closed_parameters=saved["closed_parameters"],
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    predict()
    score()
