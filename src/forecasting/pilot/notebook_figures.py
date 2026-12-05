"""Compact figures for the Lab 4 notebook, built from the frozen experiment."""

import json
from collections import Counter
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.forecasting.observation_features import COHORTS
from src.forecasting.physical.collection import fit_frozen_graph
from src.forecasting.physical.equation import reachable_nodes
from src.forecasting.pilot.collection_evaluation import groups
from src.forecasting.pilot.collection_training import DATA
from src.forecasting.pilot.data import PARTITIONS, graph_key
from src.forecasting.pilot.final_training import OUTPUT
from src.forecasting.pilot.final_visualization import _graph
from src.graph import ExpressionDAG
from src.graph_visualization import draw_graph
from src.observations import Observation

INK = "#17283e"
MUTED = "#50647a"
TEAL = "#147d78"
BLUE = "#3e639d"
COPPER = "#b05535"
PALE = "#e6edf6"
GRID = "#e1e7ee"
COHORT_NAMES = dict(
    zip(
        COHORTS,
        (
            "Scalar",
            "Acoustics",
            "Euler",
            "Navier–Stokes",
            "Maxwell",
            "Plate",
            "Yeoh",
            "RLC",
        ),
        strict=True,
    )
)
METHODS = {
    "informed_pde": ("Informed PDE", TEAL),
    "structural_pde": ("Structural PDE", "#81b2a9"),
    "informed_ode": ("Informed ODE", BLUE),
    "structural_ode": ("Structural ODE", "#a0b4d5"),
    "closed": ("Closed-set PDE", "#75808c"),
}
WAVE = "x-71dba8f10657e0811621daa5"
YEOH = "x-4d058bc7979b95c9a713dc0e"
LINEAR_YEOH = "x-1ed375b78c6f386e7d21fbf7"
PLATE = "x-b86ed432d9200d7683148b94"
UNSUPPORTED = "x-b7ecc0bb953f9155b7c23142"


def _make(rows=1, cols=1, size=(11, 3.6)):
    return plt.subplots(
        rows, cols, figsize=size, squeeze=False, layout="constrained"
    )


def _title(ax, title, subtitle=None):
    ax.set_title(
        title,
        loc="left",
        color=INK,
        fontsize=12,
        fontweight="bold",
        pad=32 if subtitle else 9,
    )
    if subtitle:
        ax.text(
            0,
            1.018,
            subtitle,
            transform=ax.transAxes,
            color=MUTED,
            fontsize=9,
            ha="left",
            va="bottom",
        )


def _axis(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.grid(axis=grid, color=GRID, lw=0.75)
    ax.set_axisbelow(True)


def _box(ax, x, y, w, label, *, fc=PALE):
    rect = FancyBboxPatch(
        (x - w / 2, y - 0.32),
        w,
        0.64,
        boxstyle="round,pad=0.02,rounding_size=.10",
        linewidth=0,
        facecolor=fc,
    )
    ax.add_patch(rect)
    ax.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        linespacing=1.25,
    )


def _arrow(ax, start, end, *, color=MUTED, dashed=False):
    ax.annotate(
        "",
        end,
        start,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=1.45,
            color=color,
            linestyle="--" if dashed else "-",
        ),
    )


def _diagram(title, height, h):
    fig, axes = _make(size=(11, height))
    ax = axes[0, 0]
    ax.set(xlim=(0, 12), ylim=(0, h))
    ax.set_axis_off()
    _title(ax, title)
    return fig, ax


def pipeline():
    """Show the primary inference path and the optional structural restriction."""
    fig, ax = _diagram(
        "From measurements to equations and fitted responses", 3.0, 2.8
    )
    y = 1.93
    steps = [
        (1, 1.70, "Public\nobservation"),
        (3, 1.68, "Neural PDE\n8 steps"),
        (5, 1.66, "Graph\nprobabilities"),
        (7, 1.62, "Typed\ndecoding"),
        (9, 1.65, "Primary\ngraph"),
        (11, 1.68, "Parameter fit\nand response"),
    ]
    for x, w, text in steps:
        _box(ax, x, y, w, text, fc="#dbefea" if x >= 9 else PALE)
    for (x, w, _), (nx, nw, _) in zip(steps, steps[1:]):
        _arrow(ax, (x + w / 2 + 0.035, y), (nx - nw / 2 - 0.035, y))
    _arrow(ax, (9, 1.58), (9, 0.91), dashed=True)
    _box(ax, 9, 0.53, 1.65, "Lab 2 test", fc="#f7ebdb")
    _box(ax, 11, 0.53, 1.68, "Optional\nreduced graph", fc="#f7ebdb")
    _arrow(ax, (9.86, 0.53), (10.12, 0.53), dashed=True)
    ax.text(
        0.2, 2.49, "At inference", color=MUTED, fontsize=10, fontweight="bold"
    )
    ax.text(
        7.96,
        0.53,
        "Postprocessing",
        color=MUTED,
        fontsize=9,
        ha="right",
        va="center",
    )
    return fig


def training_path():
    """Mark the differentiated path and the offline costs."""
    fig, ax = _diagram("Training objective and gradient flow", 3.7, 3.7)
    y = 2.52
    for x, width, label in [
        (1.1, 2.0, "Training\nobservations"),
        (3.8, 2.1, "Neural PDE"),
        (
            6.6,
            2.45,
            r"Graph probabilities"
            "\n"
            r"$\boldsymbol{\Gamma}^1,\ldots,\boldsymbol{\Gamma}^8$",
        ),
        (10.45, 2.72, "Structural and\nauxiliary losses"),
    ]:
        _box(ax, x, y, width, label, fc="#dbefea")
    for start, stop in [(2.14, 2.71), (4.9, 5.33), (7.87, 9.04)]:
        _arrow(ax, (start, y), (stop, y), color=TEAL)
    ax.annotate(
        "",
        (3.8, 2.89),
        (10.45, 2.89),
        arrowprops=dict(
            arrowstyle="-|>", color=TEAL, lw=1.6, connectionstyle="arc3,rad=.15"
        ),
    )
    ax.text(
        7.1,
        3.45,
        "Gradient through the graph probabilities",
        color=TEAL,
        ha="center",
        fontsize=9,
    )

    _box(ax, 2.0, 0.63, 3.6, "Offline decoding, fitting,\nand Lab 2 assessment")
    _box(
        ax,
        6.15,
        0.63,
        3.2,
        "Candidate graphs and\nfixed physical and Lab 2 costs",
    )
    _box(ax, 10.25, 0.63, 3.05, "Target graph and bindings")
    _arrow(ax, (3.84, 0.63), (4.5, 0.63), dashed=True)
    _arrow(ax, (6.6, 0.99), (9.45, 2.15), dashed=True)
    _arrow(ax, (10.55, 0.99), (10.55, 2.15), dashed=True)
    ax.text(
        0.15,
        0.03,
        "Dashed arrows carry fixed training inputs.",
        color=MUTED,
        fontsize=9,
    )
    return fig


def graph_key_guide():
    """Draw a small heat equation and explain every graph mark."""
    g = ExpressionDAG(("t", "x"))
    u = g.symbol("u", depends_on=g.coordinates)
    alpha = g.symbol("alpha", "parameter")
    left = g.operation("differentiate", u, axis="t", order=1)
    right = g.operation("laplacian", u, axes=("x",))
    g.equation(left, g.operation("multiply", alpha, right))
    fig, axes = _make(1, 2, (11, 3.6))
    ax, key = axes[0]
    draw_graph(ax, g)
    _title(ax, r"Heat equation   $u_t=\alpha\,\Delta_x u$")
    key.axis("off")
    _title(key, "Graph notation")
    for i, (color, label) in enumerate(
        [
            ("#dae7f5", "Field, coordinate or constant"),
            ("#ffe7b8", "Unknown coefficient"),
            ("#daf0e5", "Mathematical operation"),
            (
                "#ffc88b",
                "Equality marker. The subscript is the equation number.",
            ),
        ]
    ):
        y = 0.90 - i * 0.123
        key.add_patch(
            FancyBboxPatch(
                (0.018, y - 0.028),
                0.06,
                0.057,
                boxstyle="round,pad=.009",
                fc=color,
                ec="none",
                transform=key.transAxes,
            )
        )
        key.text(
            0.103,
            y,
            label,
            transform=key.transAxes,
            va="center",
            fontsize=10,
            color=INK,
        )
    key.text(
        0.018,
        0.345,
        "Follow arrows from operand to operation.",
        transform=key.transAxes,
        color=INK,
        fontsize=10,
    )
    key.text(
        0.018,
        0.249,
        "1, 2, … mark operand ports. L and R mark the two roots.",
        transform=key.transAxes,
        color=INK,
        fontsize=9.5,
    )
    key.text(
        0.018,
        0.154,
        r"Binding $q_0\mapsto u$ means measurement $q_0$ observes $u$.",
        transform=key.transAxes,
        color=MUTED,
        fontsize=9.5,
    )
    key.text(
        0.018,
        0.048,
        "Faded: unreachable. Copper: newly reachable edges.",
        transform=key.transAxes,
        color=MUTED,
        fontsize=9.5,
    )
    return fig


@cache
def _saved():
    p = json.loads((OUTPUT / "predictions.json").read_text())
    rows = json.loads((OUTPUT / "records.json").read_text())
    return (
        {r["id"]: r for r in p["rows"]},
        {(r["id"], r["method"]): r for r in rows},
        p["graphs"],
        json.loads((OUTPUT / "results.json").read_text())["metrics"],
    )


@cache
def _case(id_, method="pde"):
    rows, records, graphs, _ = _saved()
    forecast = rows[id_]
    row = records[id_, method]
    path = DATA / "trusted" / forecast["group"]
    obs = next(
        r
        for r in json.loads((path / "public.json").read_text())["observations"]
        if r["id"] == id_
    )
    target = next(
        r
        for r in json.loads((path / "private.json").read_text())["truth"]
        if r["observation_id"] == id_
    )
    return forecast, row, Observation.from_dict(obs), target, graphs


def _bar(ax, labels, values, color=BLUE):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.55, zorder=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    _axis(ax, "x")
    ax.set_xlim(0, max(values) * 1.25)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([])
    for i, v in enumerate(values):
        ax.text(
            v + max(values) * 0.035,
            i,
            f"{v:,}",
            va="center",
            fontsize=9,
            color=INK,
        )


def dataset():
    """Count the committed split and the 19 distinct target DAGs."""
    counts, cohort_count, pairs, unique = Counter(), Counter(), Counter(), {}
    reservation = json.loads((DATA / "private_reservation.json").read_text())
    cohort_for_group = {r["group"]: r["cohort"] for r in reservation["groups"]}
    for partition, path in groups(PARTITIONS):
        private = json.loads((path / "private.json").read_text())
        rows = private["truth"]
        counts[partition] += len(rows)
        cohort_count[cohort_for_group[path.name]] += len(rows)
        pairs.update(
            (r["category"], r["mechanism"]) for r in private["interventions"]
        )
        for row in rows:
            raw = row["graph"]
            unique.setdefault(json.dumps(raw, sort_keys=True), raw)
    assert sum(counts.values()) == 2575 and len(unique) == 19
    nodes = [n for g in unique.values() for n in g["nodes"]]
    node_types = Counter(n["kind"] for n in nodes)
    ops = Counter(
        n["op"] for n in nodes if n["kind"] == "operation"
    ).most_common(6)
    fig, axes = _make(2, 3, (11, 6.7))
    a, b, c, d, e, f = axes.flat
    _title(a, "2,575 observations", "Group-linked rows share a partition")
    _bar(
        a,
        [
            "Training",
            "Validation",
            "Interpolation",
            "Parameter extra.",
            "Condition extra.",
        ],
        [counts[k] for k in PARTITIONS],
        [TEAL, BLUE, COPPER, COPPER, COPPER],
    )
    _title(b, "Eight cohorts", "Observation counts across all splits")
    _bar(
        b,
        [COHORT_NAMES[k] for k in COHORTS],
        [cohort_count[k] for k in COHORTS],
        TEAL,
    )
    _title(c, "Intervention pairs", "Counts across all splits")
    inter = [
        ("Noise", "observation", "add_noise"),
        ("Structural", "structural", "replace"),
        ("Parameter", "parameter", "scale"),
        ("Mask", "observation", "mask"),
        ("Shuffle control", "observation", "shuffle"),
        ("Condition", "condition", "replace"),
    ]
    _bar(
        c,
        [x for x, _, _ in inter],
        [pairs[a, b] for _, a, b in inter],
        [TEAL, COPPER, TEAL, TEAL, "#8794a2", TEAL],
    )
    _title(d, "Graph size", "Each of the 19 target structures counts once")
    d.hist(
        [len(g["nodes"]) for g in unique.values()],
        bins=[0, 10, 20, 30, 40, 50],
        color=BLUE,
        rwidth=0.78,
    )
    d.set(
        xlabel="Nodes per DAG",
        ylabel="Structures",
        xticks=[0, 10, 20, 30, 40, 50],
    )
    _axis(d)
    _title(e, "Node kinds", "Occurrences across the 19 targets")
    kinds = node_types.most_common()
    _bar(e, [k.title() for k, _ in kinds], [v for _, v in kinds], TEAL)
    _title(
        f, "Most used operations", "Six frequent operators in the target DAGs"
    )
    _bar(
        f,
        [k.replace("_", " ").title() for k, _ in ops],
        [v for _, v in ops],
        BLUE,
    )
    return fig


def raw_samples():
    """Show two public measurement supports alongside their true equations."""
    fig, axes = _make(2, 2, (11, 6.9))
    for i, id_ in enumerate((WAVE, LINEAR_YEOH)):
        _, _, obs, target, _ = _case(id_)
        b = obs.blocks[0]
        dom = obs.supports[b.support]
        if i == 0:
            t, x, y = dom.coordinates
            a = np.where(
                b.mask if b.mask is not None else True, b.values, np.nan
            )
            panel = a[:, :, len(y) // 2].T
            extent = (t[0], t[-1], x[0], x[-1])
            limit = np.nanmax(abs(panel))
            im = axes[i, 0].imshow(
                panel,
                aspect="auto",
                origin="lower",
                extent=extent,
                cmap="coolwarm",
                vmin=-limit,
                vmax=limit,
            )
            fig.colorbar(
                im, ax=axes[i, 0], pad=0.025, shrink=0.77, label="Field value"
            )
            axes[i, 0].set(xlabel="Time", ylabel="Position")
            _title(
                axes[i, 0], "Wave measurement", "One spatial slice of the field"
            )
        else:
            v = np.where(
                b.mask if b.mask is not None else True, b.values, np.nan
            )
            axes[i, 0].plot(
                dom.coordinates[:, 0],
                v,
                linestyle="none",
                marker="o",
                ms=4,
                color=TEAL,
            )
            axes[i, 0].set(xlabel="Stretch", ylabel="Nominal stress")
            _axis(axes[i, 0])
            _title(
                axes[i, 0],
                "Yeoh measurement",
                "One stress value at each stretch",
            )
        draw_graph(axes[i, 1], ExpressionDAG.from_dict(target["graph"]))
        _title(axes[i, 1], ["Wave target graph", "Linear Yeoh target graph"][i])
    return fig


def trajectory():
    """Show the three distinct graph readouts of one saved wave trajectory."""
    forecast, row, _, target, graphs = _case(WAVE)
    trace = forecast["trace"]
    indices = list(dict.fromkeys(t["index"] for t in trace))
    assert len(indices) == 3 and not row["exact"]
    fig = plt.figure(figsize=(12, 5.9), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[2.3, 1])
    names = dict(zip(indices, "ABC", strict=True))
    for j, (idx, title, subtitle) in enumerate(
        zip(
            indices,
            ["A  ·  Step 1", "B  ·  Steps 2–6", "C  ·  Steps 7–8"],
            [
                "Damping branch is outside the equation",
                "Four unused nodes drop out",
                "Right root attaches to subtraction",
            ],
            strict=True,
        )
    ):
        ax = fig.add_subplot(gs[0, j])
        g = _graph(graphs[idx]["graph"])
        unused = set(range(len(g.nodes))) - reachable_nodes(g)
        draw_graph(ax, g, muted_nodes=unused)
        _title(ax, title, subtitle)
    ax = fig.add_subplot(gs[1, :])
    steps = np.arange(1, 9)
    ax.plot(
        steps, [t["rhs_p"] for t in trace], color=BLUE, lw=2, marker="o", ms=4
    )
    for step, t in enumerate(trace, 1):
        root = graphs[t["index"]]["graph"]["equations"][0][1]
        ax.annotate(
            f"R → slot {root}",
            (step, t["rhs_p"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=MUTED,
        )
    ax.set(
        ylim=(0.39, 0.91),
        ylabel="Winning raw\nroot probability",
        xlabel="Neural step and decoded graph",
    )
    ax.set_xticks(
        steps, [f"{i} · {names[t['index']]}" for i, t in enumerate(trace, 1)]
    )
    _axis(ax)
    assert graph_key(_graph(graphs[indices[1]]["graph"])) == graph_key(
        ExpressionDAG.from_dict(target["graph"])
    )
    return fig


def physical_split():
    """Show where each stage may inspect measurements."""
    fig, ax = _diagram(
        "Observation intervals for inference and fitting", 2.8, 3.2
    )
    for x, w, text, color in [
        (2.48, 4.56, "Inner fit", PALE),
        (6.4, 2.95, "Inner validation\nLab 2 compares both graphs", "#f7ebdb"),
        (
            9.94,
            3.85,
            "Reserved response suffix\nFinal physical score",
            "#dbefea",
        ),
    ]:
        _box(ax, x, 1.54, w, text, fc=color)
    for x, end, y, text in [
        (0.2, 11.8, 2.62, "Graph forecast uses the full public observation"),
        (0.2, 7.87, 0.67, "Final coefficient fit uses the full prefix"),
    ]:
        ax.hlines(y, x, end, color=MUTED, lw=1.15)
        ax.vlines([x, end], y - 0.10, y + 0.10, color=MUTED, lw=1.15)
        ax.text(
            (x + end) / 2,
            y + 0.14,
            text,
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
        )
    ax.text(
        0.2,
        0.03,
        "The fitting prefix is about 65% of a trace, or the first three plate loads.",
        fontsize=9,
        color=MUTED,
    )
    return fig


def results():
    """Compare the five methods on the same assigned observations."""
    *_, metrics = _saved()
    fig, axes = _make(1, 3, (11, 3.45))
    entries = metrics["all"]
    keys = ("valid", "exact", "all_good_response")
    titles = ("Valid graphs", "Exact graphs", "Response NMSE ≤ 0.1")
    for j, (ax, k, title) in enumerate(zip(axes[0], keys, titles, strict=True)):
        labels, colors = zip(*METHODS.values())
        vals = [entries[m][k] for m in METHODS]
        _bar(ax, labels if j == 0 else [""] * len(vals), vals, colors)
        ax.set_xlim(0, 810)
        ax.axvline(727, color=GRID, lw=1)
        _title(ax, title, "Out of 727 observations")
    return fig


def _trace_plot(ax, obs, fit, reduced=None):
    b = obs.blocks[0]
    dom = obs.supports[b.support]
    y = np.where(b.mask if b.mask is not None else True, b.values, np.nan)
    p = fit.predictions[b.quantity_id]
    q = None if reduced is None else reduced.predictions[b.quantity_id]
    if dom.kind == "grid":
        x = dom.coordinates[0]
        i = np.unravel_index(np.argmax(np.nansum(y * y, axis=0)), y.shape[1:])
        at = (slice(None), *i)
        x_label = "Time"
        y, p = y[at], p[at]
        if q is not None:
            q = q[at]
    else:
        x = dom.coordinates[:, 0]
        x_label = "Stretch"
    ax.axvspan(
        x[fit.cut], x[-1], color="#f7ebdb", alpha=0.72, label="Score region"
    )
    ax.plot(x, p, color=COPPER, lw=1.9, label="Primary fit")
    if q is not None:
        ax.plot(x, q, color=TEAL, lw=1.15, ls="--", label="Reduced fit")
    ax.plot(x, y, color=INK, ls="none", marker="o", ms=3.2, label="Measured")
    ax.set(xlabel=x_label, ylabel="Measured response")
    ax.legend(loc="best", frameon=False, fontsize=8)
    _axis(ax)


def _scientific(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{float(mantissa):g}\times10^{{{int(exponent)}}}"


def prediction_examples():
    """Contrast physical accuracy, exact structure and a Lab 2 abstention."""
    fig, axes = _make(2, 2, (11, 6.8))
    ax, trace = axes[0]
    _, row, obs, _, g = _case(WAVE)
    pred = ExpressionDAG.from_dict(g[row["graph_index"]]["graph"])
    reduced = ExpressionDAG.from_dict(row["reduced"]["graph"])
    fit = fit_frozen_graph(obs, pred, row["bindings"])
    small = fit_frozen_graph(obs, reduced, row["bindings"])
    assert np.isclose(
        fit.reconstruction_nmse,
        row["fit"]["reconstruction_nmse"],
        rtol=1e-7,
        atol=1e-12,
    )
    assert np.isclose(
        small.reconstruction_nmse,
        row["reduced"]["fit"]["reconstruction_nmse"],
        rtol=1e-7,
        atol=1e-12,
    )
    ax.axis("off")
    _title(ax, "Wave  ·  structural error and response fit")
    a = row["criterion"]["decisions"][1]
    ax.text(
        0.02,
        0.87,
        r"Target and optional reduction    $u_{tt}=c^2\Delta u$",
        transform=ax.transAxes,
        color=TEAL,
        fontsize=12,
        va="top",
    )
    ax.text(
        0.02,
        0.71,
        r"Primary graph    $u_{tt}=c^2\Delta u-2\gamma u_t$",
        transform=ax.transAxes,
        color=COPPER,
        fontsize=12,
        va="top",
    )
    ax.text(
        0.02,
        0.55,
        rf"Fitted $|c|={fit.parameters['parameter_2']:.4f}$ and $\gamma={_scientific(fit.parameters['parameter_7'])}$",
        transform=ax.transAxes,
        color=INK,
        fontsize=11,
        va="top",
    )
    ax.text(
        0.02,
        0.39,
        rf"Lab 2  ·  damping $|z|={abs(a['z']):.2f}$ → remove",
        transform=ax.transAxes,
        color=TEAL,
        fontsize=11,
        va="top",
    )
    ax.text(
        0.02,
        0.19,
        "The reduction recovers the target structure.\nThe two fitted curves nearly coincide.",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
        va="top",
        linespacing=1.45,
    )
    _trace_plot(trace, obs, fit, small)
    _title(
        trace,
        "Measured and reconstructed wave",
        f"Suffix NMSE   primary {fit.reconstruction_nmse:.3g}   ·   reduced {small.reconstruction_nmse:.3g}",
    )

    ax, trace = axes[1]
    _, row, obs, truth, g = _case(YEOH)
    assert (
        row["exact_with_bindings"] and row["criterion"]["status"] == "abstained"
    )
    pred = ExpressionDAG.from_dict(g[row["graph_index"]]["graph"])
    fit = fit_frozen_graph(obs, pred, row["bindings"])
    assert np.isclose(
        fit.reconstruction_nmse,
        row["fit"]["reconstruction_nmse"],
        rtol=1e-7,
        atol=1e-12,
    )
    draw_graph(ax, ExpressionDAG.from_dict(truth["graph"]))
    _title(
        ax,
        "Yeoh  ·  exact graph recovery",
        "One drawing shows both graphs. The field bindings also match.",
    )
    _trace_plot(trace, obs, fit)
    _title(
        trace,
        "Measured and fitted nominal stress",
        f"Suffix NMSE {fit.reconstruction_nmse:.3g}  ·  Lab 2 abstained",
    )
    trace.text(
        0.04,
        0.94,
        rf"$C_{{10}}={fit.parameters['parameter_1']:.4f}$    $C_{{20}}={_scientific(fit.parameters['parameter_10'])}$",
        transform=trace.transAxes,
        va="top",
        fontsize=10,
        color=INK,
    )
    trace.text(
        0.04,
        0.79,
        "Quadratic coefficient\nnear its nonnegative bound",
        transform=trace.transAxes,
        va="top",
        fontsize=9,
        color=MUTED,
    )
    return fig


def failures():
    """Separate a typed decoder rejection from a valid equation outside the fitter."""
    fig, axes = _make(1, 2, (11, 3.0))
    left, right = axes[0]
    for ax in (left, right):
        ax.set(xlim=(0, 6), ylim=(0, 3))
        ax.axis("off")
    _, plate, _, _, _ = _case(PLATE)
    _, unknown, _, _, graphs = _case(UNSUPPORTED)
    assert "Node 24 (add)" in plate["error"] and not plate["valid"]
    assert unknown["valid"] and unknown["fit"]["status"] == "unsupported_graph"
    g = graphs[unknown["graph_index"]]["graph"]
    assert g["nodes"][2]["name"] == "t"
    _title(left, "Plate  ·  rejected during decoding")
    _box(left, 1.16, 1.95, 2.05, "Slot 17 · multiply\nScalar")
    _box(
        left,
        1.16,
        0.95,
        2.05,
        r"Slot 12 · matrix product" "\n" r"$3\times3$ matrix",
    )
    _box(left, 3.45, 1.45, 1.75, "Add  ·  slot 24", fc="#f8e4db")
    _arrow(left, (2.23, 1.95), (2.51, 1.62))
    _arrow(left, (2.23, 0.95), (2.51, 1.30))
    left.text(
        0.25,
        0.19,
        "The operands had different shapes.\nThe decoder rejected this proposal before fitting.",
        color=INK,
        fontsize=10,
        linespacing=1.55,
    )
    _title(right, "Scalar  ·  decoded, then unsupported")
    right.text(0.25, 1.64, r"$u_{tt}=t^2\Delta u$", fontsize=22, color=INK)
    right.text(
        0.25,
        0.69,
        "The coefficient depends on time. The scalar\nfitter supports constant coefficients.",
        color=MUTED,
        fontsize=10,
        linespacing=1.55,
    )
    right.text(
        0.25, 0.18, "No response score was assigned.", color=INK, fontsize=10
    )
    return fig


def wave_playback():
    """Embed a controllable replay of the actual count and right-root heads."""
    from tempfile import TemporaryDirectory

    from IPython.display import HTML, Video, display
    from matplotlib.animation import FFMpegWriter

    from src.forecasting.pilot.decoding import decode_constrained
    from src.forecasting.pilot.model import (
        forecast_observation,
        load_direct_checkpoint,
    )

    if not FFMpegWriter.isAvailable():
        display(
            HTML(
                "<p>Video export requires FFmpeg. The static trajectory above shows all eight steps.</p>"
            )
        )
        return

    forecast, _, obs, _, graphs = _case(WAVE)
    model, norm = load_direct_checkpoint(OUTPUT / "pde.pt")
    probabilities, _ = forecast_observation(model, norm, obs)
    writer = FFMpegWriter(
        fps=2, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
    )
    labels = {
        6: "Slot 6   ·   spatial product",
        10: "Slot 10   ·   subtraction",
    }
    with TemporaryDirectory(
        dir=DATA.parents[1] / ".agents", prefix="step9-video-"
    ) as folder:
        path = Path(folder) / "wave.mp4"
        fig = plt.figure(figsize=(10.6, 4.4))
        with writer.saving(fig, str(path), dpi=100):
            for step, (prediction, saved) in enumerate(
                zip(probabilities, forecast["trace"], strict=True), 1
            ):
                decoded = decode_constrained(prediction)
                stored = graphs[saved["index"]]
                assert decoded.graph.to_dict() == stored["graph"]
                assert decoded.field_bindings == stored["bindings"]
                n = len(decoded.graph.nodes)
                selected = decoded.graph.equations[0][1]
                assert selected in labels

                fig.clear()
                ax = fig.add_axes((0.08, 0.23, 0.39, 0.48))
                gax = fig.add_axes((0.54, 0.12, 0.43, 0.61))
                fig.text(
                    0.065,
                    0.945,
                    f"Step {step}/8   ·   {n} active nodes",
                    color=INK,
                    fontsize=16,
                    fontweight="bold",
                )
                _title(
                    ax, "Right-root head", "Raw probabilities before decoding"
                )
                values = prediction.roots[0, 1, [6, 10]]
                for j, (slot, value) in enumerate(
                    zip(labels, values, strict=True)
                ):
                    active = slot < n
                    color = (
                        TEAL
                        if slot == selected
                        else BLUE
                        if active
                        else "#a3adba"
                    )
                    ax.barh(
                        j,
                        value,
                        color=color,
                        height=0.45,
                        hatch="//" if not active else None,
                    )
                    ax.text(
                        value + 0.02,
                        j,
                        f"{value:.1%}",
                        va="center",
                        color=INK,
                        fontsize=10,
                    )
                    ax.text(
                        0.01,
                        j - 0.32,
                        labels[slot],
                        va="center",
                        color=MUTED,
                        fontsize=10,
                    )
                    if not active:
                        ax.text(
                            0.015,
                            j + 0.32,
                            "Slot outside active node count",
                            va="center",
                            color=MUTED,
                            fontsize=9,
                        )
                ax.set(
                    xlim=(0, 1),
                    ylim=(1.67, -0.58),
                    yticks=[],
                    xticks=[0, 0.25, 0.5, 0.75, 1],
                )
                ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
                _axis(ax, "x")
                ax.spines["left"].set_visible(False)
                _title(
                    gax,
                    "Decoded equation",
                    f"The right root points to slot {selected}",
                )
                g = _graph(stored["graph"])
                inactive = set(range(n)) - reachable_nodes(g)
                draw_graph(gax, g, muted_nodes=inactive)
                fig.text(
                    0.08,
                    0.085,
                    "Selected",
                    fontsize=9,
                    color=TEAL,
                    weight="bold",
                )
                fig.text(0.18, 0.085, "Other active", fontsize=9, color=BLUE)
                fig.text(
                    0.29,
                    0.085,
                    "Excluded by node count",
                    fontsize=9,
                    color=MUTED,
                )
                for _ in range(3):
                    writer.grab_frame()
        plt.close(fig)
        display(
            Video(
                data=path.read_bytes(),
                embed=True,
                mimetype="video/mp4",
                html_attributes='controls preload="metadata" style="max-width:100%"',
            )
        )
