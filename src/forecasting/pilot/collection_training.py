"""Train one shared direct readout on mixed groups and native measurement grids."""

import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.forecasting.observation_features import COHORTS
from src.forecasting.pilot.data import graph_key, load_splits
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.model import DirectGraphPDE
from src.forecasting.pilot.training import (
    GROUPS_PER_BATCH,
    SEED,
    _batch_pairs,
    _optimizer,
    _score,
    objective,
)
from src.forecasting.structure import encode_graph
from src.graph import ExpressionDAG

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "dataset/primary_v1"
ARCHIVED_RESULTS = ROOT / ".archive/results"
OUTPUT = ARCHIVED_RESULTS / "collection_direct_v1"
CAPACITY = dict(slots=44, quantities=4, width=96)
MODES = {"pde": 0.2, "ode": 0.0}
EPOCHS = 80


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _update(model, optimizer, splits, groups, auxiliary=None):
    """Combine trajectories after spatial pooling and score all groups together."""
    batches = defaultdict(list)
    for cohort, rows in groups:
        batches[cohort].extend(rows)
    pooled, pairs, targets = [], [], defaultdict(list)
    offset = 0
    for cohort, rows in batches.items():
        split = splits[cohort]
        pooled.append(model.trajectory(split.x[rows], split.mask[rows])[0])
        pairs.extend(
            (a + offset, b + offset) for a, b in _batch_pairs(split, rows)
        )
        offset += len(rows)
        for key, values in split.targets.items():
            targets[key].append(values[rows])
    logits = model.readout(torch.cat(pooled))
    loss = objective(
        logits, {k: torch.cat(v) for k, v in targets.items()}, pairs
    )
    if auxiliary is not None:
        loss = loss + auxiliary(logits, batches)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.item()


def _model(d):
    torch.manual_seed(SEED)
    return DirectGraphPDE(d, **CAPACITY)


@torch.no_grad()
def _check(model, splits, examples):
    hits = []
    for cohort, (i,) in examples:
        s = splits[cohort]
        logits, _ = model(s.x[i : i + 1], s.mask[i : i + 1])
        try:
            pred = decode_constrained(
                logits.probabilities(0, -1, s.contexts[i])
            )
            encoded = encode_graph(
                pred.graph, pred.field_bindings, context=s.contexts[i]
            )
            truth = ExpressionDAG.from_dict(s.graph_records[i])
            expected = encode_graph(truth, s.bindings[i], context=s.contexts[i])
            hits.append(
                graph_key(pred.graph) == graph_key(truth)
                and np.array_equal(encoded.bindings, expected.bindings)
            )
        except ValueError:
            hits.append(False)
    return sum(hits)


def verify(splits, d):
    """Overfit one training row per distinct complete DAG, including bindings."""
    examples = {}
    for c, s in splits.items():
        for i, g in enumerate(s.graph_records):
            examples.setdefault(graph_key(ExpressionDAG.from_dict(g)), (c, [i]))
    if len(examples) != 19 or {c for c, _ in examples.values()} != set(COHORTS):
        raise ValueError("Incomplete training coverage")
    model = _model(d)
    optimizer = _optimizer(model)
    start = perf_counter()
    for step in range(1, 2001):
        loss = _update(model, optimizer, splits, examples.values())
        if step % 25 == 0:
            hits = _check(model, splits, examples.values())
            print("subset", d, step, hits, loss, flush=True)
            if hits == len(examples):
                return dict(
                    updates=step,
                    exact_with_bindings=hits,
                    seconds=perf_counter() - start,
                    ids=[splits[c].ids[i] for c, (i,) in examples.values()],
                )
    raise RuntimeError("Subset verification failed")


def train(training, validation, d, *, auxiliary=None):
    model = _model(d)
    optimizer = _optimizer(model)
    groups = [(c, g) for c, s in training.items() for g in s.groups]
    keys = {
        c: [graph_key(ExpressionDAG.from_dict(g)) for g in s.graph_records]
        for c, s in validation.items()
    }
    rng = np.random.default_rng(SEED)
    best, history = None, []
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(groups))
        losses = [
            _update(
                model,
                optimizer,
                training,
                [groups[i] for i in order[j : j + GROUPS_PER_BATCH]],
                auxiliary,
            )
            for j in range(0, len(order), GROUPS_PER_BATCH)
        ]
        if epoch % 5 and epoch != EPOCHS:
            continue
        group_hits, hits, valid, nll = [], [], [], []
        for c, s in validation.items():
            exact, ok, loss = _score(model, s, list(range(len(s.ids))), keys[c])
            group_hits.extend(np.mean([exact[i] for i in g]) for g in s.groups)
            hits.extend(exact)
            valid.extend(ok)
            nll.append(loss)
        rank = (float(np.mean(group_hits)), -float(np.mean(nll)))
        history.append(
            dict(
                epoch=epoch,
                group_exact=rank[0],
                exact=sum(hits),
                valid=sum(valid),
                nll=-rank[1],
                objective=float(np.mean(losses)),
            )
        )
        print(d, history[-1], round(perf_counter() - start, 1), flush=True)
        if best is None or rank > best[0]:
            best = rank, epoch, deepcopy(model.state_dict())
    return best[2], dict(
        epoch=best[1],
        history=history,
        seconds=perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    training, validation, norm = {}, {}, {}
    start = perf_counter()
    for c in COHORTS:
        splits, stats = load_splits(
            DATA,
            c,
            ("train", "validation"),
            slots=CAPACITY["slots"],
            quantities=CAPACITY["quantities"],
            collection=True,
        )
        training[c], validation[c] = splits["train"], splits["validation"]
        norm[c] = {k: torch.from_numpy(v) for k, v in stats.items()}
        print(c, len(training[c].ids), len(validation[c].ids), flush=True)
    report = dict(
        load_seconds=perf_counter() - start,
        seed=SEED,
        epochs=EPOCHS,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        capacity=CAPACITY,
        sizes={
            c: {
                k: [len(s.groups), len(s.ids), len(s.pairs)]
                for k, s in (
                    ("train", training[c]),
                    ("validation", validation[c]),
                )
            }
            for c in COHORTS
        },
    )
    report["subset"] = {m: verify(training, d) for m, d in MODES.items()}
    save(OUTPUT / "training.json", report)
    for m, d in MODES.items():
        weights, report[m] = train(training, validation, d)
        torch.save(
            dict(
                weights=weights,
                diffusivity=d,
                normalization=norm,
                capacity=CAPACITY,
            ),
            OUTPUT / f"{m}.pt",
        )
        save(OUTPUT / "training.json", report)


if __name__ == "__main__":
    main()
