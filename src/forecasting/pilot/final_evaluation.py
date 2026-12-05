"""Evaluate the final direct models and join the identically scored frozen controls."""

import argparse
import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from src.forecasting.observation_features import acquisition, features
from src.forecasting.physical.collection_experiment import (
    OUTPUT as CONTROLS,
)
from src.forecasting.physical.collection_experiment import (
    THRESHOLD,
    _records,
    examples,
    summarize,
)
from src.forecasting.pilot.collection_evaluation import _direct, groups
from src.forecasting.pilot.collection_training import MODES, save
from src.forecasting.pilot.data import PARTITIONS
from src.forecasting.pilot.final_training import ARCHIVED_FINAL, FROZEN, OUTPUT
from src.forecasting.pilot.model import (
    collection_context,
    load_direct_checkpoint,
)
from src.observations import Observation

NAMES = {
    "informed_pde": "Informed PDE",
    "informed_ode": "Informed ODE",
    "structural_pde": "Structural PDE",
    "structural_ode": "Structural ODE",
    "closed": "Closed-set PDE",
}


@torch.inference_mode()
def predict():
    """Save immutable graph choices from public features before physical evaluation."""
    reference = json.loads((FROZEN / "predictions.json").read_text())
    ids = {
        r["id"]: (r["group"], r["cohort"], r["partition"])
        for r in reference["rows"]
    }
    models = {}
    for method in MODES:
        checkpoint = OUTPUT / f"{method}.pt"
        if method == "ode" and not checkpoint.is_file():
            checkpoint = ARCHIVED_FINAL / checkpoint.name
        models[method] = load_direct_checkpoint(checkpoint)
    rows, graphs, pairs = [], {}, []
    for partition, path in groups(PARTITIONS[2:]):
        public = json.loads((path / "public.json").read_text())
        pairs.extend(public["pairs"])
        for raw in public["observations"]:
            o = Observation.from_dict(raw)
            start = perf_counter()
            c, context = acquisition(o), collection_context(o)
            x, mask = features(o, c)
            x, mask = x[None], torch.from_numpy(mask[None])
            row = dict(
                id=o.id,
                group=path.name,
                cohort=c,
                partition=partition,
                coordinates=context.coordinates,
                quantities=context.quantities,
                seconds={"features": perf_counter() - start},
            )
            if ids.pop(o.id) != (path.name, c, partition):
                raise ValueError(
                    "Held-out identity differs from the frozen comparison"
                )
            for m, (model, norm) in models.items():
                _direct(
                    row,
                    model,
                    norm,
                    c,
                    x,
                    mask,
                    context,
                    graphs,
                    m,
                    trace=m == "pde",
                    include_raw=False,
                )
            rows.append(row)
    if ids or sorted(p["id"] for p in pairs) != sorted(
        p["id"] for p in reference["pairs"]
    ):
        raise ValueError("Incomplete frozen held-out comparison")
    save(
        OUTPUT / "predictions.json",
        dict(rows=rows, graphs=list(map(json.loads, graphs)), pairs=pairs),
    )


def _means(rows, key):
    fields = [r[key] for r in rows if r[key] is not None]
    if fields:
        return {k: float(np.mean([v[k] for v in fields])) for k in fields[0]}
    return None


def evaluate():
    """Reuse the established homogeneous physical and intervention protocol."""
    start = perf_counter()
    saved = json.loads((OUTPUT / "predictions.json").read_text())
    rows, keys, pairs = _records(
        saved, OUTPUT / "records.json", methods=tuple(MODES), structural=True
    )
    buckets = defaultdict(list)
    for r in rows:
        for scope in ("all", r["cohort"], r["partition"]):
            buckets[scope, r["method"]].append(r)
    metrics = defaultdict(dict)
    for (scope, method), subset in buckets.items():
        summary = summarize(subset, keys, pairs)
        summary["structural"] = dict(
            scores=_means(subset, "structural_scores"),
            predicted_size_valid=_means(subset, "size"),
            target_size=_means(subset, "target_size"),
            seconds=sum(r["forecast_seconds"] for r in subset),
        )
        metrics[scope][f"informed_{method}"] = summary
    baseline = json.loads((CONTROLS / "results.json").read_text())
    for scope, methods in baseline["metrics"].items():
        for m, record in methods.items():
            name = m if m == "closed" else f"structural_{m}"
            assert (
                record["assigned"] == metrics[scope]["informed_pde"]["assigned"]
            )
            metrics[scope][name] = record
    wall = perf_counter() - start
    selection, fem = examples(saved, rows, output=OUTPUT)
    save(
        OUTPUT / "results.json",
        dict(
            metrics=metrics,
            threshold=THRESHOLD,
            evaluation_seconds=wall,
            examples=selection,
            plate_fem_attempts=fem,
            frozen_control_results=str(CONTROLS / "results.json"),
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--score-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if not args.score_only:
        predict()
    evaluate()


if __name__ == "__main__":
    main()
