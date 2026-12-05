"""Train and evaluate the scalar neural PDE milestone on the frozen split."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.forecasting.scalar.fit import ModalData
from src.forecasting.scalar.forecast import (
    CHOICES,
    Forecaster,
    distribution,
    feature_maps,
    get_observation,
    load_partition,
    reconstruct_graph,
)

PARTITIONS = (
    "train",
    "validation",
    "interpolation",
    "parameter_extrapolation",
    "condition_extrapolation",
)
VARIANTS = {
    "neural_pde": (0.20, False, True),
    "neural_ode": (0.0, False, True),
    "without_lab2": (0.20, False, False),
    "direct": (0.0, True, True),
}
GRAPHS = [reconstruct_graph(*c) for c in CHOICES]


def costs(samples):
    accuracy, complexity, criterion = [], [], []
    for s in samples:
        accuracy.append(
            [
                np.log1p(min(f.error, 20.0)) if f.success else np.log(21.0)
                for f in s.fits
            ]
        )
        complexity.append([len(g.nodes) / 11 for g in GRAPHS])
        criterion.append(
            [
                float((d == "keep" and not loss) or (d == "remove" and loss))
                for d in s.decisions
                for loss in (False, True)
            ]
        )
    return tuple(
        torch.tensor(a, dtype=torch.float32)
        for a in (accuracy, complexity, criterion)
    )


def tensors(samples, mean, sd):
    return (
        torch.tensor((np.stack([s.x for s in samples]) - mean) / sd),
        torch.tensor([s.y for s in samples], dtype=torch.float32),
    )


def train(samples, pairs, validation, mean, sd, variant, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d, direct, criterion = VARIANTS[variant]
    model = Forecaster(diffusivity=d, direct=direct)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=1e-4
    )
    X, Y = tensors(samples, mean, sd)
    XV, YV = tensors(validation, mean, sd)
    ac, co, ci = costs(samples)
    idx = {s.id: i for i, s in enumerate(samples)}
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        groups[s.group].append(i)
    groups = list(groups.values())
    # Only structure-preserving interventions have an invariance target. Strong
    # shuffles are excluded from consistency because they destroy information.
    preserved = [
        (idx[a], idx[b])
        for a, b, category, mechanism in pairs
        if category != "structural" and mechanism != "shuffle"
    ]
    history = []
    for epoch in range(epochs):
        model.train()
        batch_losses = []
        order = rng.permutation(len(groups))
        for start in range(0, len(order), 5):
            ids = [i for g in order[start : start + 5] for i in groups[g]]
            logits = model(X[ids])
            final = logits[:, -1]
            # Final graph and intermediate structural supervision, not class CE.
            supervised = F.binary_cross_entropy_with_logits(final, Y[ids])
            intermediate = F.binary_cross_entropy_with_logits(
                logits, Y[ids, None, :].expand_as(logits)
            )
            probs = distribution(final)
            accuracy = (probs * ac[ids]).sum(1).mean()
            complexity = (probs * co[ids]).sum(1).mean()
            support = (probs * ci[ids]).sum(1).mean()
            loc = {v: k for k, v in enumerate(ids)}
            matched = [
                (loc[a], loc[b]) for a, b in preserved if a in loc and b in loc
            ]
            robustness = (
                (
                    (
                        final[[a for a, b in matched]].sigmoid()
                        - final[[b for a, b in matched]].sigmoid()
                    )
                    ** 2
                ).mean()
                if matched
                else final.new_zeros(())
            )
            loss = (
                supervised
                + 0.25 * intermediate
                + 0.30 * accuracy
                + 0.06 * complexity
                + 0.5 * robustness
            )
            if criterion:
                loss = loss + 0.25 * support
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_losses.append(
                [
                    v.item()
                    for v in (
                        loss,
                        supervised,
                        accuracy,
                        complexity,
                        support,
                        robustness,
                    )
                ]
            )
        model.eval()
        with torch.no_grad():
            pred = model(XV)[:, -1]
            val_acc = ((pred >= 0) == YV.bool()).all(1).float().mean().item()
            val_loss = F.binary_cross_entropy_with_logits(pred, YV).item()
        history.append(
            dict(
                epoch=epoch + 1,
                losses=np.mean(batch_losses, 0).tolist(),
                val_exact=val_acc,
                val_bce=val_loss,
            )
        )
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(
                variant,
                epoch + 1,
                "loss",
                round(history[-1]["losses"][0], 4),
                "validation",
                round(val_acc, 4),
                flush=True,
            )
    return model.eval(), history


def components(g):
    """Recursive signatures identify nodes and ordered edges across differently sized DAGs."""
    signatures = []
    edges = set()
    for i, n in enumerate(g.nodes):
        d = n.to_dict()
        d.pop("args", None)
        sig = (
            json.dumps(d, sort_keys=True),
            tuple(signatures[j] for j in n.args),
        )
        signatures.append(sig)
        edges.update((signatures[j], sig, k) for k, j in enumerate(n.args))
    return set(signatures), edges


PARTS = [components(g) for g in GRAPHS]


def f1(a, b):
    return 2 * len(a & b) / max(len(a) + len(b), 1)


def evaluate(model, samples, pairs, mean, sd):
    X, Y = tensors(samples, mean, sd)
    with torch.no_grad():
        raw = torch.cat([model(x)[:, -1] for x in X.split(32)])
        prob = raw.sigmoid().numpy()
        pred = (prob >= 0.5).astype(int)
    results = []
    for i, s in enumerate(samples):
        a, b = pred[i]
        target = 2 * s.y[0] + s.y[1]
        choice = 2 * a + b
        fit = s.fits[choice]
        results.append(
            dict(
                id=s.id,
                group=s.group,
                truth=list(s.y),
                prediction=pred[i].tolist(),
                probability=prob[i].tolist(),
                exact=bool(tuple(pred[i]) == s.y),
                order=bool(a == s.y[0]),
                mechanism=bool(b == s.y[1]),
                node_f1=f1(PARTS[choice][0], PARTS[target][0]),
                edge_f1=f1(PARTS[choice][1], PARTS[target][1]),
                nmse=fit.error,
                prefix_nmse=fit.prefix_error,
                complexity=len(GRAPHS[choice].nodes),
                fit_success=fit.success,
                weak=s.weak,
                decision=s.decisions[a],
                parameters=fit.parameters.tolist(),
                sd=[float(v) if np.isfinite(v) else None for v in fit.sd],
            )
        )
    byid = {r["id"]: r for r in results}
    interventions = defaultdict(list)
    for a, b, category, mechanism in pairs:
        u, v = byid[a], byid[b]
        correct_change = (u["prediction"] != v["prediction"]) == (
            u["truth"] != v["truth"]
        )
        interventions[category + ":" + mechanism].append(
            (float(correct_change), float(u["exact"] and v["exact"]))
        )

    def summarize(rows):
        if not rows:
            return None
        return dict(
            n=len(rows),
            **{
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "exact",
                    "order",
                    "mechanism",
                    "node_f1",
                    "edge_f1",
                    "nmse",
                    "prefix_nmse",
                    "complexity",
                    "fit_success",
                )
            },
            median_nmse=float(np.median([r["nmse"] for r in rows])),
            invalid_graph=0.0,
            non_executable=float(np.mean([not r["fit_success"] for r in rows])),
        )

    summary = summarize(results)
    summary["weak"] = summarize([r for r in results if r["weak"]])
    summary["identified"] = summarize([r for r in results if not r["weak"]])
    summary["interventions"] = {
        k: dict(
            n=len(v),
            correct_change=float(np.mean(v, 0)[0]),
            both_exact=float(np.mean(v, 0)[1]),
        )
        for k, v in interventions.items()
    }
    return summary, results


def run(root, output, epochs=60, seed=42):
    torch.set_num_threads(4)
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    partitions = {}
    pairs = {}
    # Fit only training and validation before training. Hold-out partitions
    # are loaded only after all models and learning settings are fixed.
    for part in PARTITIONS[:2]:
        partitions[part], pairs[part] = load_partition(root, part)
        print(
            "loaded",
            part,
            len(partitions[part]),
            "elapsed",
            round(perf_counter() - start, 1),
            flush=True,
        )
    tr = partitions["train"]
    X = np.stack([s.x for s in tr])
    mean = X.mean((0, 2, 3))[:, None, None]
    sd = X.std((0, 2, 3))[:, None, None].clip(0.01)
    np.savez(output / "normalization.npz", mean=mean, sd=sd)
    models = {}
    report = {
        "epochs": epochs,
        "seed": seed,
        "variants": {},
        "partition_sizes": {},
        "seconds": {},
    }
    for name in VARIANTS:
        tick = perf_counter()
        model, hist = train(
            tr,
            pairs["train"],
            partitions["validation"],
            mean,
            sd,
            name,
            epochs,
            seed,
        )
        models[name] = model
        torch.save(model.state_dict(), output / (name + ".pt"))
        report["variants"][name] = dict(history=hist, metrics={})
        report["seconds"][name] = perf_counter() - tick
    for part in PARTITIONS[2:]:
        partitions[part], pairs[part] = load_partition(root, part)
        print("loaded", part, len(partitions[part]), flush=True)
    all_rows = {}
    for part, ss in partitions.items():
        report["partition_sizes"][part] = dict(
            records=len(ss), groups=len({s.group for s in ss})
        )
        for name, model in models.items():
            summary, rows = evaluate(model, ss, pairs[part], mean, sd)
            report["variants"][name]["metrics"][part] = summary
            all_rows[name, part] = rows
            print(
                name,
                part,
                "exact",
                round(summary["exact"], 3),
                "median nmse",
                round(summary["median_nmse"], 4),
                flush=True,
            )
    report["wall_seconds"] = perf_counter() - start
    (output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    (output / "predictions.json").write_text(
        json.dumps(
            {f"{a}/{b}": r for (a, b), r in all_rows.items()}, allow_nan=False
        )
    )
    # Representative success/failure from the held-out partitions, only after training.
    examples = []
    for correct in (True, False):
        candidates = [
            (s, r)
            for part in PARTITIONS[2:]
            for s, r in zip(partitions[part], all_rows["neural_pde", part])
            if r["exact"] == correct
        ]
        if candidates:
            s, r = (
                min(candidates, key=lambda sr: sr[1]["nmse"])
                if correct
                else max(candidates, key=lambda sr: sr[1]["nmse"])
            )
            examples.append(
                dict(
                    id=s.id,
                    group=s.group,
                    partition=s.partition,
                    truth=list(s.y),
                    exact=correct,
                )
            )
    (output / "examples.json").write_text(json.dumps(examples, indent=2))
    trajectory_summary(root, output)
    return report


def trajectory_summary(root, output):
    """Post-training analysis of the full discrete graph trajectory on held-out rows."""
    from types import SimpleNamespace

    output = Path(output)
    norm = np.load(output / "normalization.npz")
    model = Forecaster()
    model.load_state_dict(
        torch.load(
            output / "neural_pde.pt", weights_only=True, map_location="cpu"
        )
    )
    model.eval()
    predictions = json.loads((output / "predictions.json").read_text())
    all_steps = []
    examples = json.loads((output / "examples.json").read_text())
    examples = [x for x in examples if not x.get("transition_example")]
    transition = None
    for part in PARTITIONS[2:]:
        for row in predictions["neural_pde/" + part]:
            obs = get_observation(root, SimpleNamespace(**row))
            x = (feature_maps(ModalData(obs)) - norm["mean"]) / norm["sd"]
            with torch.no_grad():
                p = model(torch.tensor(x)[None])[0].sigmoid().numpy()
            z = (p >= 0.5).astype(int)
            exact = (z == row["truth"]).all(1)
            changed = (z[1:] != z[:-1]).any(1)
            all_steps.append((exact, changed))
            if changed.any() and (
                transition is None or (exact[-1] and not exact[0])
            ):
                transition = dict(
                    id=row["id"],
                    group=row["group"],
                    partition=part,
                    truth=row["truth"],
                    exact=bool(exact[-1]),
                    transition_example=True,
                )
    e = np.stack([x[0] for x in all_steps])
    changes = np.stack([x[1] for x in all_steps])
    summary = dict(
        n=len(e),
        exact_by_step=e.mean(0).tolist(),
        changed_records=int(changes.any(1).sum()),
        corrected=int((~e[:, 0] & e[:, -1]).sum()),
        degraded=int((e[:, 0] & ~e[:, -1]).sum()),
    )
    if transition:
        examples.append(transition)
    (output / "examples.json").write_text(json.dumps(examples, indent=2))
    (output / "trajectory_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print("Trajectory analysis", summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run(args.root, args.output, args.epochs, args.seed)
