"""Figures for the final experiment using the saved graphs and fit ledger."""

import json
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np

from src.forecasting.pilot.final_evaluation import NAMES
from src.forecasting.pilot.final_training import ARCHIVED_FINAL, OUTPUT
from src.graph import ExpressionDAG
from src.graph_visualization import draw_graph


def schematic():
    """Draw the gradient paths and the separate discrete inference path."""
    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 5))
    ax.axis("off")
    colors = {"grad": "#dbeee4", "fixed": "#e2e9f6", "infer": "#f8e6cd"}

    def box(x, y, label, kind):
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=.55", fc=colors[kind], ec="none"),
        )

    def arrow(a, b, label="", dashed=False):
        ax.annotate(
            "",
            b,
            a,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#354557",
                "lw": 1.5,
                "linestyle": "dashed" if dashed else "solid",
            },
        )
        if label:
            ax.text(
                (a[0] + b[0]) / 2,
                (a[1] + b[1]) / 2 + 0.13,
                label,
                fontsize=8,
                ha="center",
                va="bottom",
                color="#354557",
            )

    ax.text(0.15, 4.78, "TRAINING", fontsize=11, fontweight="bold")
    box(1.4, 3.65, "Public training\nmeasurements", "grad")
    box(4.0, 3.65, "Shared neural PDE\nor matched ODE", "grad")
    box(6.65, 3.65, "Graph factor\nprobabilities", "grad")
    box(10.22, 3.65, "Structural loss and\nweighted candidate costs", "grad")
    for a, b in (
        ((2.24, 3.65), (3.1, 3.65)),
        ((4.95, 3.65), (5.85, 3.65)),
        ((7.5, 3.65), (8.95, 3.65)),
    ):
        arrow(a, b)
    ax.annotate(
        "Gradient updates network weights",
        (4.0, 4.0),
        (10.25, 4.27),
        va="center",
        ha="center",
        fontsize=9,
        arrowprops=dict(
            arrowstyle="-|>", color="#288052", connectionstyle="arc3,rad=.15"
        ),
    )
    box(2.15, 2.25, "Targets, frozen decodes\nand zero restrictions", "fixed")
    box(5.25, 2.25, "Numerical fits and\nLab 2 decisions", "fixed")
    box(8.02, 2.25, "Fixed eligible costs\nand graph targets", "fixed")
    arrow((3.42, 2.25), (4.28, 2.25), dashed=True)
    arrow((6.4, 2.25), (6.99, 2.25), dashed=True)
    arrow((9.15, 2.35), (10.02, 3.27), dashed=True)
    ax.text(9.35, 2.95, "fixed inputs", ha="center", fontsize=8)
    ax.text(
        5.2,
        1.68,
        "Fixed costs enter the loss without gradients through fitting or decoding",
        ha="center",
        fontsize=9,
        color="#354557",
    )
    ax.text(0.15, 1.31, "INFERENCE", fontsize=11, fontweight="bold")
    box(1.35, 0.62, "Public\nmeasurements", "infer")
    box(3.72, 0.62, "Network and\nprobabilities", "infer")
    box(6.22, 0.62, "Typed discrete\nDAG decoder", "infer")
    box(9.28, 0.62, "Primary graph → fit →\nresponse prediction", "infer")
    for a, b in (
        ((2.11, 0.62), (2.94, 0.62)),
        ((4.53, 0.62), (5.36, 0.62)),
        ((7.08, 0.62), (8.09, 0.62)),
    ):
        arrow(a, b)
    box(10.7, 1.32, "Optional Lab 2 reduction", "infer")
    arrow((7.01, 0.92), (9.48, 1.27), dashed=True)
    return fig


def _graph(record, *, parameter_symbol="theta"):
    raw = deepcopy(record)
    for n in raw["nodes"]:
        name = n.get("name", "")
        if name.startswith(("field_", "parameter_")):
            n["name"] = (
                "u_" if name.startswith("field_") else f"{parameter_symbol}_"
            ) + name.split("_")[-1]
    return ExpressionDAG.from_dict(raw)


class Examples:
    """Use the public example arrays and immutable held-out prediction records."""

    def __init__(
        self, root=OUTPUT, *, predictions_root=None, model_prefix="informed"
    ):
        self.model_prefix = model_prefix
        self.result = json.loads((root / "results.json").read_text())
        self.rows = {
            (r["id"], r["method"]): r
            for r in json.loads((root / "records.json").read_text())
        }
        saved = json.loads(
            ((predictions_root or root) / "predictions.json").read_text()
        )
        self.forecasts = {r["id"]: r for r in saved["rows"]}
        self.graphs = saved["graphs"]
        examples = root / "examples.npz"
        if root == OUTPUT and not examples.is_file():
            examples = ARCHIVED_FINAL / examples.name
        with np.load(examples) as arrays:
            self.arrays = dict(arrays)

    def show(self, tag):
        """Display the step trajectory, final equation graph and response fit."""
        import pandas as pd
        from IPython.display import display

        item = self.result["examples"][tag]
        row = self.rows[item["id"], item["method"]]
        forecast = self.forecasts[row["id"]]
        fit = row["fit"]
        print(
            NAMES[self.model_prefix + "_" + row["method"]],
            "·",
            row["id"],
            "·",
            row["partition"],
        )
        print(
            "Physical status",
            fit["status"],
            "·",
            fit["message"] or row["error"] or "",
        )
        print(
            "Physical diagnostic",
            fit["residual_kind"],
            fit["residual"],
            "· response",
            fit["reconstruction_kind"],
            fit["reconstruction_nmse"],
        )
        if item.get("fem"):
            print("Example FEM check", item["fem"])
        if fit["parameters"]:
            display(
                pd.DataFrame(
                    {
                        "estimate": fit["parameters"],
                        "sd": fit["sd"],
                        "status": fit["parameter_status"],
                    }
                )
            )
        if fit["effective"]:
            display(
                pd.DataFrame(
                    {
                        "effective estimate": fit["effective"],
                        "sd": fit["effective_sd"],
                    }
                )
            )
        c = row["criterion"]
        print(
            "Lab 2",
            c["status"],
            "· optional deletion",
            c.get("selected") or "none",
        )
        if c["decisions"]:
            display(pd.DataFrame(c["decisions"]))

        trace = forecast["trace"]
        names = {
            i: chr(65 + j)
            for j, i in enumerate(
                dict.fromkeys(t["index"] for t in trace if "index" in t)
            )
        }
        steps = np.arange(1, len(trace) + 1)
        fig, ax = plt.subplots(figsize=(8.5, 2.9), layout="constrained")
        for key, label in (
            ("count_p", "Node count"),
            ("type_p", "Mean node type"),
            ("rhs_p", "First right root"),
        ):
            ax.plot(steps, [t[key] for t in trace], marker="o", label=label)
        ax.set_xticks(
            steps,
            [
                f"{k}   {names.get(t.get('index'), '×')}"
                for k, t in enumerate(trace, 1)
            ],
        )
        ax.set(
            ylim=(-0.03, 1.05),
            ylabel="Winning probability",
            xlabel="PDE step and decoded output",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False
        )
        plt.show()
        rejected = {
            k: t["error"] for k, t in enumerate(trace, 1) if "error" in t
        }
        if rejected:
            print("Rejected steps", rejected)
        # Show early, middle and final outputs, plus the first valid graph.
        picks = dict.fromkeys(
            trace[k]["index"]
            for k in (0, 3, len(trace) - 1)
            if "index" in trace[k]
        )
        if names and not picks:
            picks[next(iter(names))] = None
        for index in picks:
            active = [
                str(k)
                for k, t in enumerate(trace, 1)
                if t.get("index") == index
            ]
            self._draw(
                self.graphs[index]["graph"],
                f"{names[index]} · PDE steps {', '.join(active)}"
                + (" · final" if trace[-1].get("index") == index else ""),
            )
        if row["method"] == "ode" and row["graph_index"] is not None:
            self._draw(
                self.graphs[row["graph_index"]]["graph"],
                "Final ODE graph used for fitting",
            )
        if row.get("reduced"):
            self._draw(row["reduced"]["graph"], "Optional Lab 2 reduction")

        blocks = item["blocks"]
        fig, axs = plt.subplots(
            len(blocks),
            1,
            squeeze=False,
            figsize=(9, 2.45 * len(blocks)),
            layout="constrained",
        )
        for ax, b in zip(axs[:, 0], blocks, strict=True):
            k = b["key"]
            x, y = self.arrays[k + "_axis"], self.arrays[k + "_observed"]
            ax.plot(
                x,
                y,
                color="#263c55",
                lw=1,
                label="Measured",
                marker="." if len(x) < 80 else None,
            )
            if k + "_predicted" in self.arrays:
                ax.plot(
                    x,
                    self.arrays[k + "_predicted"],
                    color="#b24b27",
                    ls="--",
                    lw=1.2,
                    label="Fitted model",
                )
            if row["cohort"] != "plate" and fit["cut"] is not None:
                cut = x[min(fit["cut"], len(x) - 1)]
                ax.axvspan(
                    cut,
                    x[-1],
                    color="#f7e7c9",
                    alpha=0.37,
                    label="Physical score region",
                )
            axis = {
                "plate": "Load or final-load sample index",
                "yeoh": "Stretch",
            }.get(row["cohort"], "Time")
            ax.set(
                xlabel=axis, ylabel=b["unit"], title=f"{b['id']} · {b['label']}"
            )
            ax.grid(alpha=0.13)
            ax.legend(loc="best", frameon=False)
        plt.show()

    @staticmethod
    def _draw(raw, title):
        g = _graph(raw)
        fig, ax = plt.subplots(figsize=(10, max(3.6, len(g.nodes) * 0.26)))
        draw_graph(ax, g)
        ax.set_title(title)
        plt.show()
