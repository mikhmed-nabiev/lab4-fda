"""Reproduce the full-collection experiment (compatibility entry point)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.forecasting.full.cache import batch_groups as batch_groups
from src.forecasting.full.cache import load as load
from src.forecasting.full.criteria import evidence as evidence
from src.forecasting.full.criteria import score as score
from src.forecasting.full.data import build_cache
from src.forecasting.full.forecast import (
    forecast_trajectory as forecast_trajectory,
)
from src.forecasting.full.grammar import CHOICES, COHORTS, SLOTS
from src.forecasting.full.metrics import direct, evaluate, summary
from src.forecasting.full.metrics import (
    parameter_errors as parameter_errors,
)
from src.forecasting.full.model import OPS as OPS
from src.forecasting.full.model import SharedPDE as SharedPDE
from src.forecasting.full.model import laplace as laplace
from src.forecasting.full.model import (
    probabilities as probabilities,
)
from src.forecasting.full.training import MODES as MODES
from src.forecasting.full.training import predict, train
from src.forecasting.scalar.experiment import PARTITIONS


def run(
    root: str | Path, out: str | Path, epochs: int = 30, seed: int = 42
) -> None:
    """Reproduce training and evaluation in a separate results directory."""
    torch.set_num_threads(4)
    out = Path(out)
    training, norm = load(out, "train")
    valid, _ = load(out, "validation", norm)
    np.savez(
        out / "normalization.npz",
        **{
            f"{c}_{k}": x
            for c, (m, s) in norm.items()
            for k, x in [("mean", m), ("sd", s)]
        },
    )
    models = {}
    report = dict(epochs=epochs, seed=seed, training={}, metrics={}, seconds={})
    for name in MODES:
        t = perf_counter()
        model, hist, ep = train(training, valid, name, seed, epochs)
        torch.save(model.state_dict(), out / (name + ".pt"))
        models[name] = model
        report["training"][name] = dict(history=hist, checkpoint=ep)
        report["seconds"][name] = perf_counter() - t
    # Freeze all checkpoints before preparing evaluation records.
    build_cache(root, out, PARTITIONS[2:])
    datasets = {
        "train": training,
        "validation": valid,
        **{p: load(out, p, norm)[0] for p in PARTITIONS[2:]},
    }
    allrows = {}
    allpairs = {}
    traces = {}
    report["evidence_seconds"] = {}
    report["candidate_coverage"] = {}
    penalty = 1e-5
    for part, ds in datasets.items():
        report["evidence_seconds"][part] = {
            c: sum(r["seconds"] for r in d["rows"]) for c, d in ds.items()
        }
        report["candidate_coverage"][part] = {
            c: dict(
                total=sum(len(r["fits"]) for r in d["rows"]),
                reconstructed=sum(
                    f["success"] and f["error"] is not None
                    for r in d["rows"]
                    for f in r["fits"]
                ),
                fitted=sum(f["success"] for r in d["rows"] for f in r["fits"]),
            )
            for c, d in ds.items()
        }
        for c, d in ds.items():
            for name, model in models.items():
                t = perf_counter()
                p = predict(model, d, c)
                report["seconds"][name + ":forecast"] = (
                    report["seconds"].get(name + ":forecast", 0.0)
                    + perf_counter()
                    - t
                )
                k = f"{name}/{part}/{c}"
                allrows[k], allpairs[k] = evaluate(d, c, p[:, -1].argmax(-1))
                traces[k] = p.tolist()
            k = f"physical/{part}/{c}"
            t = perf_counter()
            pred = direct(d, c, penalty)
            report["seconds"]["physical:selection"] = (
                report["seconds"].get("physical:selection", 0.0)
                + perf_counter()
                - t
            )
            allrows[k], allpairs[k] = evaluate(d, c, pred)
    report["physical_penalty"] = penalty
    for name in (*MODES, "physical"):
        report["metrics"][name] = {}
        for part in (*PARTITIONS, "heldout"):
            ps = PARTITIONS[2:] if part == "heldout" else (part,)
            report["metrics"][name][part] = {}
            for c in (*COHORTS, "all", "competing"):
                cs = (
                    COHORTS
                    if c == "all"
                    else [x for x in COHORTS if len(CHOICES[x]) > 1]
                    if c == "competing"
                    else [c]
                )
                rr = [
                    r
                    for p in ps
                    for x in cs
                    for r in allrows[f"{name}/{p}/{x}"]
                ]
                pp = [
                    r
                    for p in ps
                    for x in cs
                    for r in allpairs[f"{name}/{p}/{x}"]
                ]
                report["metrics"][name][part][c] = summary(rr, pp)
        print(
            name,
            "heldout",
            report["metrics"][name]["heldout"]["all"]["exact"],
            flush=True,
        )
    # Matched group-level contrasts (no singleton inflation).
    report["paired"] = {}
    for name in (
        "ode_evidence",
        "pde_no_evidence",
        "direct_evidence",
        "physical",
    ):
        by = defaultdict(list)
        for p in PARTITIONS[2:]:
            for c in COHORTS:
                if not SLOTS[c]:
                    continue
                for a, b in zip(
                    allrows[f"pde_evidence/{p}/{c}"], allrows[f"{name}/{p}/{c}"]
                ):
                    assert a["id"] == b["id"]
                    by[p, c, a["group"]].append(
                        float(a["exact"]) - float(b["exact"])
                    )
        groups = np.array([np.mean(v) for v in by.values()])
        rng = np.random.default_rng(2026)
        boot = rng.choice(groups, (5000, len(groups)), replace=True).mean(1)
        report["paired"][name] = dict(
            groups=len(groups),
            difference=float(groups.mean()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    (out / "predictions.json").write_text(json.dumps(allrows, allow_nan=False))
    (out / "interventions.json").write_text(
        json.dumps(allpairs, allow_nan=False)
    )
    (out / "trajectories.json").write_text(json.dumps(traces, allow_nan=False))
    plate_demo(root, out)


def plate_demo(root: str | Path, out: str | Path) -> None:
    """Post-hoc, single independent FEM illustration; no benchmark retuning."""
    from types import SimpleNamespace

    from src.forecasting.full.fit import plate_forward_example
    from src.forecasting.scalar.forecast import get_observation

    out = Path(out)
    rows = json.loads((out / "predictions.json").read_text())[
        "pde_evidence/interpolation/plate"
    ]
    r = min(
        (r for r in rows if r["exact"] and r["fit_success"]),
        key=lambda x: x["residual"],
        default=None,
    )
    if r is None:
        (out / "plate_forward_example.json").write_text(
            json.dumps(
                {
                    "success": False,
                    "reason": "No correct fitted interpolation example",
                }
            )
        )
        return
    o = get_observation(root, SimpleNamespace(**r))
    bits = CHOICES["plate"][r["prediction"]]
    record = dict(id=r["id"], group=r["group"], bits=bits)
    start = perf_counter()
    try:
        z = plate_forward_example(o, bits, r["parameters"])
        np.savez_compressed(
            out / "plate_forward_example.npz",
            displacement=z.pop("displacement"),
            reaction=z.pop("reaction"),
        )
        record.update(z, success=True)
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as exc:
        record.update(success=False, reason=str(exc))
    record["seconds"] = perf_counter() - start
    (out / "plate_forward_example.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("output")
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    run(a.root, a.output, a.epochs)
