"""Plots and compact tables for the observation-first experiment."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.forecasting.full.data import load_observation
from src.forecasting.full.forward import run_forecast
from src.forecasting.full.forward_experiment import (
    HELDOUT,
    METHODS,
    PRIMARY,
)
from src.forecasting.full.grammar import (
    COHORTS,
    GRAPHS,
    MECHANISMS,
    SLOTS,
)
from src.forecasting.full.visualization import (
    candidate_name,
    draw_graph,
    trace,
)

NAMES = {
    PRIMARY: "PDE · observations",
    "ode_observation": "ODE · observations",
    "direct_observation": "Direct · observations",
    "pde_sequential": "PDE · sequential",
    "pde_evidence": "PDE · exhaustive hybrid",
    "physical": "Exhaustive physical",
}


def comparison(report: dict) -> pd.DataFrame:
    """Plot held-out structure recovery and paired independent-group contrasts."""
    rows = []
    for method in METHODS:
        result = report["metrics"][method]["heldout"]
        comp = result["competing"]
        rows.append(
            {
                "Method": NAMES[method],
                "All exact": result["all"]["exact"],
                "Competing exact": comp["exact"],
                "Group exact": comp["group_exact"],
                "Node F1": comp["node_f1"],
                "Ordered edge F1": comp["edge_f1"],
                "Mechanism precision": comp["precision"],
                "Mechanism recall": comp["recall"],
            }
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(len(COHORTS))
    for i, method in enumerate(METHODS):
        metrics = report["metrics"][method]["heldout"]
        axes[0].bar(
            x + (i - 2.5) * 0.13,
            [metrics[c]["exact"] for c in COHORTS],
            0.13,
            label=NAMES[method],
        )
    axes[0].set(
        xticks=x,
        xticklabels=[c + ("*" if not SLOTS[c] else "") for c in COHORTS],
        ylabel="Exact graph recovery",
        ylim=(0, 1.05),
    )
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=7)
    for i, (method, item) in enumerate(report["paired"].items()):
        diff, (lo, hi) = item["difference"], item["ci95"]
        axes[1].errorbar(
            diff * 100,
            i,
            xerr=[[(diff - lo) * 100], [(hi - diff) * 100]],
            fmt="o",
            capsize=4,
        )
    axes[1].axvline(0, color="gray", linestyle="--")
    axes[1].set(
        yticks=range(len(report["paired"])),
        yticklabels=[NAMES[m] for m in report["paired"]],
        xlabel="Observation PDE minus comparator (percentage points)",
        title="Paired group bootstrap",
    )
    plt.show()
    return pd.DataFrame(rows).set_index("Method")


def physical_summary(report: dict) -> pd.DataFrame:
    """Separate observed-trajectory error from plate force-only coverage."""
    rows = []
    for method in METHODS:
        metrics = report["metrics"][method]["heldout"]["all"]
        rows.append(
            {
                "Method": NAMES[method],
                "Mean NMSE": metrics["mean_nmse"],
                "Median NMSE": metrics["median_nmse"],
                "Forward coverage": metrics["reconstruction_coverage"],
                "Fit success": metrics["fit_success"],
                "Mean nodes": metrics["complexity"],
                "Plate force residual (median)": metrics[
                    "plate_force_residual"
                ],
            }
        )
    return pd.DataFrame(rows).set_index("Method")


def cost_summary(report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count physical fit calls and separate their timing from network work."""
    rows = []
    for method in METHODS:
        costs = [
            report["cost"][f"{method}/{p}/{c}"]
            for p in HELDOUT
            for c in COHORTS
        ]

        def total(name):
            return sum(item[name] or 0 for item in costs)

        phases = {}
        for item in costs:
            for phase, n in item["fit_phases"].items():
                phases[phase] = phases.get(phase, 0) + n
        rows.append(
            {
                "Method": NAMES[method],
                "Fits": total("fits"),
                "Before initial forecast": phases.get(
                    "exhaustive_preforecast", 0
                ),
                "Checkpoint fits": phases.get("checkpoint_forecast", 0),
                "Reduced fits": sum(
                    n
                    for phase, n in phases.items()
                    if phase.endswith("_reduced")
                ),
                "Final forecast fits": phases.get("final_forecast", 0),
                "Preprocess s": total("preprocessing_seconds"),
                "Forecast/selection s": total("neural_seconds"),
                "Fit s": total("fit_seconds"),
                "Criterion s": total("criterion_seconds"),
                "Total s": total("seconds"),
            }
        )
    table = pd.DataFrame(rows).set_index("Method")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    table["Fits"].plot.barh(ax=axes[0], color="#387693")
    axes[0].set_xlabel("Attempted candidate fits")
    table[
        ["Preprocess s", "Forecast/selection s", "Fit s", "Criterion s"]
    ].plot.barh(stacked=True, ax=axes[1], legend=True)
    axes[1].set_xlabel("Cumulative seconds")
    axes[1].legend(fontsize=7)
    plt.show()
    return table.iloc[:, :5], table.iloc[:, 5:]


def example_row(
    predictions: dict,
    diagnostics: dict,
    method: str,
    cohort: str,
    *,
    exact: bool,
    damping: bool = False,
) -> dict:
    """Choose an explanatory example after evaluation, never tune on its label."""
    choices = []
    for part in HELDOUT:
        key = f"{method}/{part}/{cohort}"
        for row, detail in zip(predictions[key], diagnostics[key]):
            if row["exact"] != exact or not row["fit_success"]:
                continue
            if damping and row["prediction"] != 3:
                continue
            changes = len(set(np.argmax(detail["trajectory"], axis=-1)))
            changes += 10 * (
                method == "pde_sequential"
                and detail["checkpoints"].get("4", {}).get("index")
                != detail["index"]
            )
            if method == "pde_sequential":
                original = next(
                    item
                    for item in predictions[f"{PRIMARY}/{part}/{cohort}"]
                    if item["id"] == row["id"]
                )
                changes += 100 * (original["prediction"] != row["prediction"])
            choices.append((changes, row))
    if not choices:
        raise ValueError(f"No suitable example: {method}, {cohort}, {exact}")
    return max(choices, key=lambda item: item[0])[1]


def show_forward_trajectory(
    root: Path,
    model,
    normalization: dict,
    row: dict,
    *,
    sequential: bool = False,
) -> pd.DataFrame:
    """Replay an observation-only forecast and display its actual fitted checkpoints."""
    obs = load_observation(root, row["group"], row["id"])
    result = run_forecast(
        model, obs, normalization, sequential=sequential, retain_states=True
    )
    cohort, probs = result["cohort"], result["probabilities"]
    assert result["index"] == row["prediction"]
    steps = [1, 4, 8]
    print(
        f"True: {candidate_name(cohort, row['truth'])}; forecast: {candidate_name(cohort, result['index'])}."
    )
    print(
        f"{len(result['fit_calls'])} physical fits, including local reductions."
    )
    if sequential:
        from src.forecasting.full.forward import forecast_structure

        direct = forecast_structure(model, obs, normalization)["probabilities"]
        np.testing.assert_array_equal(probs[:4], direct[:4])
        print(
            f"Without feedback: {candidate_name(cohort, int(direct[-1].argmax()))}."
        )
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    vmax = max(
        float(result["states"][step - 1][0, 0].abs().max()) for step in steps
    )
    for ax, step in zip(axes[:3], steps):
        state = result["states"][step - 1][0, 0].numpy()
        if state.ndim == 3:
            state = state[..., state.shape[-1] // 2]
        if state.ndim == 1:
            ax.plot(state)
        else:
            ax.imshow(
                state.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax
            )
        ax.set_title(f"State, τ={step * model.dt:.1f}")
    for k in range(probs.shape[1]):
        axes[3].plot(
            model.dt * np.arange(1, len(probs) + 1),
            probs[:, k],
            "-o",
            ms=3,
            label=candidate_name(cohort, k),
        )
    if sequential:
        axes[3].axvline(4 * model.dt, color="gray", linestyle="--")
        axes[3].plot(
            model.dt * np.arange(1, len(probs) + 1),
            direct[:, result["index"]],
            "--",
            color="black",
            label="Final choice without feedback",
        )
    axes[3].set(xlabel="Artificial time τ", ylabel="Probability", ylim=(0, 1))
    axes[3].legend(fontsize=7)
    plt.show()
    graphs = [GRAPHS[cohort][int(probs[step - 1].argmax())] for step in steps]
    dense = any(len(graph.nodes) >= 20 for graph in graphs)
    fig, axes = (
        plt.subplots(3, 1, figsize=(10, 18), layout="constrained")
        if dense
        else plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    )
    for ax, step, graph in zip(axes, steps, graphs):
        draw_graph(ax, graph)
        status = "fitted" if step in result["checkpoints"] else "not fitted"
        ax.set_title(
            f"τ={step * model.dt:.1f}: {candidate_name(cohort, int(probs[step - 1].argmax()))} · {status}"
        )
    plt.show()
    if cohort != "plate":
        x, y, j = trace(obs)
        fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
        ax.plot(x, y, "k.", ms=3, label="Observed")
        for step, diagnosis in result["checkpoints"].items():
            fit = diagnosis["fit"]
            if fit.prediction is not None:
                ax.plot(
                    x,
                    fit.prediction[0].reshape(len(y), -1)[:, j],
                    label=f"τ={step * model.dt:.1f}, NMSE={fit.error:.3g}",
                )
        ax.set(xlabel="Physical time / stretch", ylabel="Response")
        ax.legend()
        plt.show()
    parameters, decisions = [], []
    for step, diagnosis in result["checkpoints"].items():
        fit = diagnosis["fit"]
        for name, value in fit.parameters.items():
            sd = fit.sd.get(name)
            parameters.append(
                {
                    "Parameter": name,
                    "τ": step * model.dt,
                    "Estimate ± SD": f"{value:.5g} ± {sd:.3g}"
                    if sd is not None
                    else f"{value:.5g} (—)",
                }
            )
        for slot, status in diagnosis["decisions"].items():
            details = diagnosis["details"].get(slot, {})
            sd = details.get("sd")
            estimate = details.get("estimate")
            decisions.append(
                {
                    "τ": step * model.dt,
                    "Mechanism": MECHANISMS[slot],
                    "Decision": status,
                    "z": estimate / sd
                    if estimate is not None and sd is not None and sd > 0
                    else None,
                    "Reduced − full score": details.get("delta"),
                    "Reliable": details.get("reliable"),
                }
            )
    if parameters:
        display(
            pd.DataFrame(parameters).pivot(
                index="Parameter", columns="τ", values="Estimate ± SD"
            )
        )
    if decisions:
        display(pd.DataFrame(decisions).round(6))
    calls = pd.DataFrame(
        [
            {
                "Graph": candidate_name(cohort, call["index"]),
                "Phase": call["phase"],
                "Fit s": call["seconds"],
                "Inherited": ", ".join(call["inherited"]) or "—",
            }
            for call in result["fit_calls"]
        ]
    ).round(4)
    display(calls)
    return calls
