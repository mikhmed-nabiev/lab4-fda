"""Evaluate final typed graphs, including rejected forecasts, without fitting."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch

from src.forecasting.pilot.data import graph_key
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.structure import (
    DecodedGraph,
    decode_probabilities,
    encode_graph,
)
from src.graph import ExpressionDAG

DECODERS = {"raw": decode_probabilities, "constrained": decode_constrained}
BATCH_SIZE = 24


def _graph_parts(target):
    n = target.node_count
    heads = list(target.nodes)
    nodes = {
        (i, *(int(target.nodes[key][i]) for key in heads)) for i in range(n)
    }
    edges = {tuple(edge) for edge in np.argwhere(target.z).tolist()}
    return nodes, edges


def _overlap(truth, prediction):
    return np.array([len(truth & prediction), len(prediction), len(truth)])


def _accuracy(truth, prediction, relevant):
    correct = (
        relevant & (truth == prediction) if prediction is not None else False
    )
    return np.array([np.count_nonzero(correct), np.count_nonzero(relevant)])


def compare(
    truth: DecodedGraph, predicted: DecodedGraph | None, context
) -> dict:
    """Compare aligned canonical slots. Rejected predictions miss all targets."""
    t = encode_graph(truth.graph, truth.field_bindings, context=context)
    p = (
        encode_graph(predicted.graph, predicted.field_bindings, context=context)
        if predicted
        else None
    )
    nodes, edges = _graph_parts(t)
    p_nodes, p_edges = _graph_parts(p) if p else (set(), set())
    types = t.nodes["type"]
    return {
        "node": _overlap(nodes, p_nodes),
        "edge": _overlap(edges, p_edges),
        "operator": _accuracy(
            types, p.nodes["type"] if p else None, types >= 4
        ),
        "attribute": sum(
            _accuracy(values, p.nodes[key] if p else None, values >= 0)
            for key, values in t.nodes.items()
            if key != "type"
        ),
        "root": _accuracy(t.roots, p.roots if p else None, t.roots >= 0),
        "root_pair": np.array(
            [
                np.count_nonzero(
                    (t.roots == p.roots).all(axis=1)[: t.equation_count]
                )
                if p
                else 0,
                t.equation_count,
            ]
        ),
        "binding": _accuracy(
            t.bindings, p.bindings if p else None, t.bindings >= 0
        ),
    }


def _micro_quality(rows):
    def quotient(a, b):
        return float(a / b) if b else None

    def prf(key):
        tp, p, t = sum(row[key] for row in rows)
        return {
            "precision": quotient(tp, p),
            "recall": quotient(tp, t),
            "f1": quotient(2 * tp, p + t),
        }

    if not rows:
        return None
    return {
        "node": prf("node"),
        "edge": prf("edge"),
        **{
            key: quotient(*sum(row[key] for row in rows))
            for key in ("operator", "attribute", "root", "root_pair", "binding")
        },
    }


def evaluate(split_predictions, catalogue):
    """Aggregate exact, partial and paired metrics plus per-record diagnostics."""
    records, comparisons, keys, exact = [], [], [], []
    counts, pairs, groups = [], [], []
    for split, predictions in split_predictions:
        offset = len(records)
        pairs.extend((offset + a, offset + b) for a, b in split.pairs)
        groups.extend([offset + row for row in group] for group in split.groups)
        if len(predictions) != len(split.ids):
            raise ValueError("Expected exactly one prediction per record")
        for row, (predicted, error) in enumerate(predictions):
            truth = DecodedGraph(
                ExpressionDAG.from_dict(split.graph_records[row]),
                split.bindings[row],
            )
            key = graph_key(predicted.graph) if predicted else None
            hit = key == graph_key(truth.graph)
            novel = key is not None and key not in catalogue
            comparisons.append(compare(truth, predicted, split.contexts[row]))
            keys.append(key)
            exact.append(hit)
            if predicted:
                counts.append(
                    (len(predicted.graph.nodes), len(predicted.graph.edges()))
                )
            records.append(
                {
                    "id": split.ids[row],
                    "group": split.group_ids[row],
                    "exact": hit,
                    "novel": novel,
                    "error": error,
                    "graph": predicted.graph.to_dict() if predicted else None,
                    "bindings": predicted.field_bindings if predicted else None,
                }
            )

    valid = [key is not None for key in keys]
    both_valid = [(a, b) for a, b in pairs if valid[a] and valid[b]]
    equal = sum(keys[a] == keys[b] for a, b in both_valid)
    n = len(records)
    statistics = {
        "records": n,
        "valid": sum(valid),
        "valid_rate": sum(valid) / n,
        "exact": sum(exact),
        "exact_rate": sum(exact) / n,
        "conditional_exact": sum(exact) / sum(valid) if any(valid) else None,
        "group_exact": float(
            np.mean(
                [np.mean([exact[row] for row in indices]) for indices in groups]
            )
        ),
        "overall": _micro_quality(comparisons),
        "conditional": _micro_quality(
            [row for row, ok in zip(comparisons, valid) if ok]
        ),
        "mean_nodes": float(np.mean([x for x, _ in counts]))
        if counts
        else None,
        "mean_edges": float(np.mean([x for _, x in counts]))
        if counts
        else None,
        "pairs": {
            "eligible": len(pairs),
            "both_valid": len(both_valid),
            "equal": equal,
            "both_exact": sum(exact[a] and exact[b] for a, b in pairs),
        },
        "novel_records": sum(row["novel"] for row in records),
        "novel_structures": len(
            {key for key, row in zip(keys, records) if row["novel"]}
        ),
        "errors": dict(
            Counter(row["error"] for row in records if row["error"])
        ),
    }
    return statistics, records


@torch.inference_mode()
def direct_predictions(model, split):
    """Forecast the public tensors once and run both final-step decoders."""
    results = {name: [] for name in DECODERS}
    seconds = dict.fromkeys(("neural", "probability", *DECODERS), 0.0)
    for start in range(0, len(split.ids), BATCH_SIZE):
        end = min(len(split.ids), start + BATCH_SIZE)
        clock = perf_counter()
        logits, _ = model(split.x[start:end], split.mask[start:end])
        seconds["neural"] += perf_counter() - clock
        for i, row in enumerate(range(start, end)):
            clock = perf_counter()
            probabilities = logits.probabilities(i, -1, split.contexts[row])
            seconds["probability"] += perf_counter() - clock
            for name, decoder in DECODERS.items():
                clock = perf_counter()
                try:
                    result = decoder(probabilities), None
                except ValueError as exc:
                    result = None, str(exc)
                seconds[name] += perf_counter() - clock
                results[name].append(result)
    return results, seconds


@torch.inference_mode()
def baseline_predictions(model, normalization, split):
    """Measure the frozen, observation-only baseline through structural readout."""
    from src.forecasting.full.grammar import GRAPHS
    from src.forecasting.full.model import probabilities

    mean = torch.from_numpy(normalization["scalar_mean"])
    sd = torch.from_numpy(normalization["scalar_sd"])
    x = (split.raw_x - mean) / sd
    selected, graphs = [], []
    seconds = 0.0
    decode_seconds = 0.0
    for i in range(0, len(split.ids), BATCH_SIZE):
        clock = perf_counter()
        logits, _, _ = model(
            x[i : i + BATCH_SIZE], split.mask[i : i + BATCH_SIZE]
        )
        indices = probabilities(logits[:, -1], "scalar").argmax(-1).tolist()
        seconds += perf_counter() - clock
        selected.extend(indices)
        clock = perf_counter()
        for row, index in enumerate(indices, start=i):
            graph = GRAPHS["scalar"][index]
            fields = [node.name for node in graph.nodes if node.kind == "field"]
            ((quantity_id, _),) = split.contexts[row].quantities
            (field,) = fields
            graphs.append((DecodedGraph(graph, {quantity_id: field}), None))
        decode_seconds += perf_counter() - clock
    return graphs, selected, dict(neural=seconds, decode=decode_seconds)
