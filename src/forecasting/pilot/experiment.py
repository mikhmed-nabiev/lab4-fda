"""Reproduce the direct scalar training and fit-free held-out evaluation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from src.forecasting.pilot.data import PARTITIONS, graph_key, load_scalar_splits
from src.forecasting.pilot.evaluation import (
    baseline_predictions,
    direct_predictions,
    evaluate,
)
from src.forecasting.pilot.model import load_direct_checkpoint
from src.forecasting.pilot.training import SEED, overfit, train
from src.graph import ExpressionDAG

MODES = {"pde": 0.2, "ode": 0.0}
EPOCHS = 80


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def train_models(splits, normalization, output, load_seconds):
    """Verify both models on the small subset before training either on all rows."""
    checks = {mode: overfit(splits["train"], d) for mode, d in MODES.items()}
    print("Overfit:", checks, flush=True)
    report = {}
    for mode, d in MODES.items():
        model, report[mode] = train(
            splits["train"], splits["validation"], d, EPOCHS
        )
        torch.save(
            {
                "weights": model.state_dict(),
                "diffusivity": d,
                "normalization": {
                    key: torch.from_numpy(value)
                    for key, value in normalization.items()
                },
            },
            output / f"{mode}.pt",
        )
    _save(
        output / "training.json",
        {
            "load_seconds": load_seconds,
            "overfit": checks,
            "training": report,
            "threads": torch.get_num_threads(),
            "version": str(torch.__version__),
            "epochs": EPOCHS,
            "seed": SEED,
        },
    )


def evaluate_models(splits, output, baseline):
    """Join evaluation graphs to forecasts after the fit-free model calls."""
    from src.forecasting.full.forecast import load_forecaster

    training = json.loads((output / "training.json").read_text())
    original = json.loads((baseline / "results.json").read_text())
    saved = json.loads((baseline / "predictions.json").read_text())
    closed, normalization = load_forecaster(baseline, "pde_no_evidence")
    models = {
        mode: load_direct_checkpoint(output / f"{mode}.pt")[0] for mode in MODES
    }
    catalogue = {
        graph_key(ExpressionDAG.from_dict(graph))
        for split in splits.values()
        for graph in split.graph_records
    }
    report = {
        "training": training,
        "baseline_training": original["training"]["pde_no_evidence"],
        "baseline_parameters": sum(p.numel() for p in closed.parameters()),
        "split_records": {
            part: len(split.ids) for part, split in splits.items()
        },
        "split_groups": {
            part: len(split.groups) for part, split in splits.items()
        },
        "catalogue_size": len(catalogue),
        "metrics": {},
        "timing": {},
    }
    records = {}
    pooled = defaultdict(list)
    for partition in PARTITIONS[2:]:
        split = splits[partition]
        methods = {}
        timings = {"shared_preprocessing": split.preprocessing_seconds}
        for mode, model in models.items():
            direct, timings[mode] = direct_predictions(model, split)
            methods.update(
                {f"{mode}_{name}": rows for name, rows in direct.items()}
            )

        methods["closed"], indices, timings["closed"] = baseline_predictions(
            closed, normalization, split
        )
        archived = {
            row["id"]: row["prediction"]
            for row in saved[f"pde_no_evidence/{partition}/scalar"]
        }
        if any(
            archived[id_] != index for id_, index in zip(split.ids, indices)
        ):
            raise RuntimeError(
                f"Closed-set checkpoint replay mismatch in {partition}"
            )
        report["metrics"][partition] = {}
        records[partition] = {}
        for method, predictions in methods.items():
            pooled[method].append((split, predictions))
            result, rows = evaluate([(split, predictions)], catalogue)
            if method == "closed":
                baseline_rows = saved[f"pde_no_evidence/{partition}/scalar"]
                assert result["exact"] == sum(
                    row["exact"] for row in baseline_rows
                )
            report["metrics"][partition][method] = result
            records[partition][method] = rows
            print(
                partition,
                method,
                f"{result['valid']} valid, {result['exact']} exact",
                flush=True,
            )
        report["timing"][partition] = timings
    report["pooled"] = {
        method: evaluate(rows, catalogue)[0] for method, rows in pooled.items()
    }
    _save(output / "results.json", report)
    _save(output / "predictions.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.evaluate_only:
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "pde.pt").exists() or (
            args.output / "ode.pt"
        ).exists():
            raise FileExistsError("Choose a new output directory for training")
    start = perf_counter()
    splits, normalization = load_scalar_splits(args.dataset)
    if not args.evaluate_only:
        train_models(splits, normalization, args.output, perf_counter() - start)
    evaluate_models(splits, args.output, args.baseline)


if __name__ == "__main__":
    main()
