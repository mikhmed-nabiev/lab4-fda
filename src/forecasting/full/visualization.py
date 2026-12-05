"""Educational plots for public observations and frozen experiment results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.forecasting.full.data import load_observation
from src.forecasting.full.forecast import forecast
from src.forecasting.full.grammar import (
    CHOICES,
    COHORTS,
    MECHANISMS,
    SLOTS,
)
from src.forecasting.full.interventions import iter_interventions
from src.forecasting.full.model import SharedPDE
from src.forecasting.scalar.experiment import PARTITIONS
from src.graph_visualization import draw_graph as draw_graph
from src.observations import Observation

METHODS = {
    "pde_evidence": "PDE + evidence",
    "ode_evidence": "ODE + evidence",
    "pde_no_evidence": "PDE without evidence",
    "direct_evidence": "Direct + evidence",
    "physical": "Physical selection",
}
SCALAR_NAMES = {
    (0, 0): "Heat",
    (0, 1): "Heat + loss",
    (1, 0): "Wave",
    (1, 1): "Wave + damping",
}


def candidate_name(cohort: str, index: int) -> str:
    """Human-readable mechanism combination, not a hidden model identifier."""
    bits = CHOICES[cohort][index]
    if cohort == "scalar":
        return SCALAR_NAMES[bits]
    names = [
        MECHANISMS[slot].replace("_", " ")
        for slot, bit in zip(SLOTS[cohort], bits)
        if bit
    ]
    return " + ".join(names) if names else "Base equation"


def trace(observation: Observation, index: int | None = None) -> tuple:
    """Return coordinate, measured high-energy response component, and index."""
    block = next(b for b in observation.blocks if b.role == "response")
    values = block.values.reshape(len(block.values), -1)
    index = (
        int(np.argmax(np.mean(values**2, axis=0))) if index is None else index
    )
    coordinate = observation.supports[block.support].coordinates
    x = coordinate[0] if isinstance(coordinate, tuple) else coordinate[:, 0]
    y = values[:, index].astype(float).copy()
    if block.mask is not None:
        y[~block.mask.reshape(values.shape)[:, index]] = np.nan
    return x, y, index


def intervention_gallery(root: Path) -> pd.DataFrame:
    """Plot actual stored scalar intervention pairs and return a compact legend."""
    selected = {}
    for pair in iter_interventions(root):
        key = (
            pair.mechanism if pair.category == "observation" else pair.category
        )
        # Prefer wave pairs; in the parameter case prefer an actual gamma change.
        names = {node.name for node in pair.reference_graph.nodes}
        if "gamma" not in names and key != "structural":
            continue
        if key == "structural" and pair.target != "gamma":
            continue
        if key == "parameter" and pair.target != "gamma":
            continue
        selected.setdefault(key, pair)
        if len(selected) == 6:
            break
    # No artificial examples if a particular parameter intervention is absent.
    if len(selected) < 6:
        for pair in iter_interventions(root):
            key = (
                pair.mechanism
                if pair.category == "observation"
                else pair.category
            )
            selected.setdefault(key, pair)
            if len(selected) == 6:
                break
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    details = []
    for ax, key in zip(
        axes.flat,
        (
            "add_noise",
            "mask",
            "shuffle",
            "parameter",
            "condition",
            "structural",
        ),
    ):
        pair = selected[key]
        x, y, index = trace(pair.reference)
        t, z, _ = trace(pair.modified, index)
        ax.plot(x, y, label="Reference", linewidth=2)
        ax.plot(
            t,
            z,
            ".-" if key == "mask" else "-",
            label="Modified",
            alpha=0.8,
            ms=2,
        )
        ax.set(
            title=key.replace("_", " ").title(),
            xlabel="Physical time",
            ylabel="Displacement / field",
        )
        ax.grid(alpha=0.15)
        same = pair.reference_graph.to_dict() == pair.modified_graph.to_dict()
        settings = pair.settings
        if key == "parameter":
            setting = "; ".join(
                f"{k}: {pair.reference_parameters[k]:.4g} → {pair.modified_parameters[k]:.4g}"
                for k in settings["changed_parameters"]
            )
        elif key == "condition":
            setting = (
                f"{pair.target}; recorded horizon {x[-1]:.3g} → {t[-1]:.3g}"
            )
        elif key == "add_noise":
            setting = f"Noise RMS factor {settings['sigma']:.3g}"
        elif key == "mask":
            setting = f"Missing fraction {settings['missing']:.3g}"
        elif key == "shuffle":
            setting = f"Window {settings['window']} snapshots"
        else:
            setting = "Damping term toggled"
        details.append(
            {
                "Intervention": key,
                "Recorded change": setting,
                "Graph": "Unchanged" if same else "Changed",
            }
        )
    axes.flat[0].legend()
    plt.show()
    pair = selected["structural"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, graph, title in zip(
        axes,
        (pair.reference_graph, pair.modified_graph),
        ("Reference structure", "Modified structure"),
    ):
        draw_graph(ax, graph)
        ax.set_title(title)
    plt.show()
    return pd.DataFrame(details)


def observation_gallery(root: Path, predictions: dict) -> None:
    """Representative measurements across the eight acquisition schemas."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for ax, cohort in zip(axes.flat, COHORTS):
        row = predictions[f"pde_evidence/train/{cohort}"][0]
        obs = load_observation(root, row["group"], row["id"])
        if cohort == "plate":
            xy = obs.supports["s0"].coordinates
            selected = xy[:, 0] == xy[-1, 0]
            magnitude = np.linalg.norm(obs.blocks[0].values[selected], axis=-1)
            ax.scatter(xy[selected, 1], xy[selected, 2], c=magnitude, s=3)
            ax.set(aspect="equal", xlabel="x", ylabel="y")
        else:
            x, y, _ = trace(obs)
            ax.plot(x, y)
            ax.set(
                xlabel="Stretch" if cohort == "yeoh" else "Physical time",
                ylabel="Response",
            )
        ax.set_title(f"{cohort} · {len(CHOICES[cohort])} graphs")
    plt.show()


def result_plots(report: dict) -> pd.DataFrame:
    """Compare methods on competing cohorts and show singleton distinction."""
    rows = []
    for method, title in METHODS.items():
        result = report["metrics"][method]["heldout"]["competing"]
        rows.append(
            {
                "Method": title,
                "Exact": result["exact"],
                "Group exact": result["group_exact"],
                "Node F1": result["node_f1"],
                "Edge F1": result["edge_f1"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "Mean NMSE": result["mean_nmse"],
                "Complexity": result["complexity"],
            }
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    x = np.arange(len(COHORTS))
    for i, (method, title) in enumerate(METHODS.items()):
        values = report["metrics"][method]["heldout"]
        axes[0].bar(
            x + (i - 2) * 0.16,
            [values[c]["exact"] for c in COHORTS],
            0.16,
            label=title,
        )
    axes[0].set(
        xticks=x,
        xticklabels=[c + ("*" if not SLOTS[c] else "") for c in COHORTS],
        ylabel="Exact recovery",
        ylim=(0, 1.05),
    )
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=7)
    for i, (method, item) in enumerate(report["paired"].items()):
        d, (lo, hi) = item["difference"], item["ci95"]
        axes[1].errorbar(
            100 * d,
            i,
            xerr=[[100 * (d - lo)], [100 * (hi - d)]],
            fmt="o",
            capsize=4,
        )
    axes[1].axvline(0, color="gray", linestyle="--")
    axes[1].set(
        yticks=range(len(report["paired"])),
        yticklabels=[METHODS[m] for m in report["paired"]],
        xlabel="PDE + evidence minus comparator (pp)",
        title="Paired group bootstrap",
    )
    plt.show()
    return pd.DataFrame(rows).set_index("Method")


def choose_example(
    predictions: dict, trajectories: dict, cohort: str, success: bool
) -> dict:
    """Choose a fitted example, preferring a changed graph over artificial time."""
    candidates = []
    for part in PARTITIONS[2:]:
        key = f"pde_evidence/{part}/{cohort}"
        for row, probs in zip(predictions[key], trajectories[key]):
            if row["exact"] == success and row["fit_success"]:
                candidates.append((len(set(np.argmax(probs, axis=-1))), row))
    return max(candidates, key=lambda item: item[0])[1]


def show_trajectory(
    root: Path, model: SharedPDE, normalization: dict, row: dict
) -> pd.DataFrame:
    """Explain an actual public-only forecast with state, graphs and refitted traces."""
    if not model.use_evidence:
        from src.forecasting.full.forward_visualization import (
            show_forward_trajectory,
        )

        return show_forward_trajectory(root, model, normalization, row)
    obs = load_observation(root, row["group"], row["id"])
    cohort, probs, states, records, fitting_seconds, neural_seconds = forecast(
        model, obs, normalization
    )
    print(
        f"{cohort}: truth = {candidate_name(cohort, row['truth'])}; "
        f"forecast = {candidate_name(cohort, records[-1]['index'])}. "
        f"Evidence {fitting_seconds:.2f}s; neural evolution {neural_seconds:.4f}s."
    )
    checkpoints = [0, len(records) // 2 - 1, len(records) - 1]
    state_max = max(float(states[i][0, 0].abs().max()) for i in checkpoints)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    for ax, step in zip(axes[:3], checkpoints):
        state = states[step][0, 0].numpy()
        if state.ndim == 3:
            state = state[..., state.shape[-1] // 2]
        if state.ndim == 1:
            ax.plot(state)
        else:
            ax.imshow(
                state.T,
                origin="lower",
                cmap="RdBu_r",
                vmin=-state_max,
                vmax=state_max,
            )
        ax.set_title(f"State channel 1, τ={model.dt * (step + 1):.1f}")
    for k in range(probs.shape[1]):
        axes[3].plot(
            model.dt * np.arange(1, len(probs) + 1),
            probs[:, k],
            "-o",
            ms=3,
            label=candidate_name(cohort, k),
        )
    axes[3].set(xlabel="Artificial time τ", ylabel="Probability", ylim=(0, 1))
    axes[3].legend(fontsize=6)
    plt.show()
    # Dense systems need more width than three small side-by-side panels.
    dense = any(len(records[k]["graph"].nodes) >= 20 for k in checkpoints)
    if dense:
        fig, axes = plt.subplots(3, 1, figsize=(10, 18), layout="constrained")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, step in zip(axes, checkpoints):
        draw_graph(ax, records[step]["graph"])
        ax.set_title(
            f"τ={model.dt * (step + 1):.1f}: {candidate_name(cohort, records[step]['index'])}"
        )
    plt.show()
    if cohort != "plate":
        x, y, index = trace(obs)
        fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
        ax.plot(x, y, "k.", ms=3, label="Observed")
        for step in sorted(set(checkpoints)):
            prediction = records[step]["fit"].prediction
            if prediction is not None:
                ax.plot(
                    x,
                    prediction[0].reshape(len(y), -1)[:, index],
                    label=f"τ={model.dt * (step + 1):.1f}",
                )
        ax.set(xlabel="Physical time / stretch", ylabel="Response")
        ax.legend()
        plt.show()
    rows, parameters = [], []
    for step in checkpoints:
        item = records[step]
        fit = item["fit"]
        rows.append(
            {
                "τ": model.dt * (step + 1),
                "Graph": candidate_name(cohort, item["index"]),
                "NMSE": fit.error,
                "Inherited": ", ".join(item["inherited"]) or "—",
            }
        )
        for name, value in fit.parameters.items():
            deviation = fit.sd.get(name)
            parameters.append(
                {
                    "Parameter": name,
                    "τ": round(model.dt * (step + 1), 1),
                    "Estimate ± SD": f"{value:.4g} ± {deviation:.2g}"
                    if deviation is not None
                    else f"{value:.4g} (—)",
                }
            )
    if parameters:
        display(
            pd.DataFrame(parameters)
            .pivot(index="Parameter", columns="τ", values="Estimate ± SD")
            .fillna("—")
        )
    print(
        "Fixed criterion decisions: "
        + "; ".join(
            f"{MECHANISMS[k].replace('_', ' ')}: {v}"
            for k, v in records[0]["decisions"].items()
        )
    )
    return pd.DataFrame(rows).set_index("τ")
