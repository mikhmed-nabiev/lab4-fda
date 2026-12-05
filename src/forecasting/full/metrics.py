"""Graph, reconstruction and grouped intervention metrics."""

from collections import defaultdict

import numpy as np

from src.forecasting.full.criteria import score
from src.forecasting.full.grammar import CHOICES, GRAPHS
from src.forecasting.scalar.experiment import components, f1

PARTS = {c: [components(g) for g in gs] for c, gs in GRAPHS.items()}


def direct(d: dict, c: str, penalty: float) -> np.ndarray:
    """Select the fitted candidate minimizing error plus normalized node cost."""
    return np.array(
        [
            min(
                range(len(CHOICES[c])),
                key=lambda k: (
                    score(r["fits"][k], c) is None,
                    (score(r["fits"][k], c) or 0)
                    + penalty * len(GRAPHS[c][k].nodes) / 43,
                    k,
                ),
            )
            for r in d["rows"]
        ]
    )


def parameter_errors(params: dict, truth: dict, c: str) -> dict:
    """Compute matched relative parameter error; phase uses wrapped radians."""
    out = {
        n: abs(v - truth[n]) / max(abs(truth[n]), 1e-12)
        for n, v in params.items()
        if n in truth and n != "phase" and (n != "c" or c == "scalar")
    }
    if "phase" in params and "phase" in truth:
        out["phase_abs_rad"] = abs(
            (params["phase"] - truth["phase"] + np.pi) % (2 * np.pi) - np.pi
        )
    return out


def evaluate(
    d: dict, c: str, pred: np.ndarray, trace=None
) -> tuple[list[dict], list[dict]]:
    """Score selected graphs and pair responses using trusted evaluation truth."""
    rows = []
    for r, k in zip(d["rows"], pred):
        k = int(k)
        y = r["y"]
        f = r["fits"][k]
        a = np.array(CHOICES[c][k])
        b = np.array(CHOICES[c][y])
        params = parameter_errors(f["parameters"], r["truth_parameters"], c)
        rows.append(
            dict(
                id=r["id"],
                cohort=c,
                group=r["group"],
                partition=r["partition"],
                truth=y,
                prediction=k,
                exact=k == y,
                node_f1=f1(PARTS[c][k][0], PARTS[c][y][0]),
                edge_f1=f1(PARTS[c][k][1], PARTS[c][y][1]),
                mechanisms=int(np.sum(a == b)),
                mechanism_count=len(a),
                tp=int(np.sum((a == 1) & (b == 1))),
                fp=int(np.sum((a == 1) & (b == 0))),
                fn=int(np.sum((a == 0) & (b == 1))),
                nmse=f["error"] if f["success"] else None,
                residual=f["residual"] if f["success"] else None,
                complexity=len(GRAPHS[c][k].nodes),
                fit_success=f["success"],
                parameters=f["parameters"],
                parameter_relative_errors=params
                if k == y and f["success"]
                else {},
                decisions=r["decisions"],
                note=f["note"],
            )
        )
    index = {r["id"]: r for r in rows}
    pairs = []
    for a, b, k, m in d["pairs"]:
        u, v = index[a], index[b]
        pairs.append(
            dict(
                group=u["group"],
                cohort=c,
                partition=u["partition"],
                category=k,
                mechanism=m,
                response=(u["prediction"] != v["prediction"])
                == (u["truth"] != v["truth"]),
                both_exact=u["exact"] and v["exact"],
            )
        )
    return rows, pairs


def summary(rows: list[dict], pairs: list[dict]) -> dict:
    """Aggregate record metrics and bootstrap independent experimental groups."""

    def mean(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    errors = [r["nmse"] for r in rows if r["nmse"] is not None]
    res = [
        r["residual"]
        for r in rows
        if r["cohort"] == "plate" and r["residual"] is not None
    ]
    n = len(rows)
    count = sum(r["mechanism_count"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["exact"])
    g = np.array([np.mean(v) for v in groups.values()])
    rng = np.random.default_rng(2026)
    ci = np.quantile(
        rng.choice(g, (2000, len(g)), replace=True).mean(1), [0.025, 0.975]
    ).tolist()
    out = dict(
        n=n,
        groups=len(g),
        exact=mean("exact"),
        group_exact=float(g.mean()),
        group_ci95=ci,
        node_f1=mean("node_f1"),
        edge_f1=mean("edge_f1"),
        mechanism=sum(r["mechanisms"] for r in rows) / count if count else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        mean_nmse=float(np.mean(errors)) if errors else None,
        median_nmse=float(np.median(errors)) if errors else None,
        reconstruction_coverage=len(errors) / n,
        plate_force_residual=float(np.median(res)) if res else None,
        fit_success=mean("fit_success"),
        invalid=0.0,
        non_executable=1 - len(errors) / n,
        complexity=mean("complexity"),
    )
    p = defaultdict(list)
    for r in rows:
        for k, v in r["parameter_relative_errors"].items():
            p[r["cohort"] + ":" + k].append(v)
    out["parameter_error"] = {
        k: dict(n=len(v), median=float(np.median(v))) for k, v in p.items()
    }
    out["interventions"] = {
        k: dict(
            n=len(v),
            response=float(np.mean([z["response"] for z in v])),
            both_exact=float(np.mean([z["both_exact"] for z in v])),
        )
        for k in sorted({r["category"] for r in pairs})
        if (v := [r for r in pairs if r["category"] == k])
    }
    return out
