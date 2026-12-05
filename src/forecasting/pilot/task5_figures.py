"""Read-only figures for the final Task 5 notebook."""

import json
from functools import cache
from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np

from src.forecasting.physical.collection import fit_frozen_graph
from src.forecasting.physical.equation import reachable_nodes
from src.forecasting.pilot.final_visualization import _graph as _rename_graph
from src.forecasting.pilot.notebook_figures import (
    BLUE,
    COHORT_NAMES,
    COPPER,
    DATA,
    INK,
    OUTPUT,
    PLATE,
    TEAL,
    UNSUPPORTED,
    WAVE,
    YEOH,
    _axis,
    _case,
    _make,
    _saved,
    _scientific,
    _title,
)
from src.graph import ExpressionDAG
from src.graph_labels import format_node_label
from src.graph_visualization import draw_graph
from src.observations import Observation


@cache
def saved_results():
    """Read the frozen evaluation ledger."""
    return json.loads((OUTPUT / "results.json").read_text())


def _graph(record):
    """Display physical coefficients using the original node-slot indices."""
    return _rename_graph(record, parameter_symbol="w")


def expressions(graph):
    """Expand the DAG into equations with auxiliary names for long expressions."""
    definitions = {}
    roots = {i for pair in graph.equations for i in pair}

    def term(i):
        if i in definitions:
            return rf"A_{{{i}}}"
        n = graph.nodes[i]
        label = format_node_label(n).splitlines()[0][1:-1]
        if not n.args:
            return label
        args = [term(j) for j in n.args]
        a = args[0]
        op = n.op

        def wrap(argument):
            return rf"\left({argument}\right)"

        joins = {
            "add": "+",
            "subtract": "-",
            "multiply": r"\,",
            "scale": r"\,",
            "matmul": r"\,",
            "dot": r"\cdot ",
            "outer": r"\otimes ",
        }
        if op in joins:
            if op not in {"add", "subtract"}:
                args = [
                    wrap(v)
                    if (
                        graph.nodes[j].op in {"add", "subtract", "negate"}
                        or (op == "matmul" and graph.nodes[j].op == "gradient")
                    )
                    and j not in definitions
                    else v
                    for v, j in zip(args, n.args)
                ]
            elif op == "subtract" and graph.nodes[n.args[1]].op in {
                "add",
                "subtract",
            }:
                args[1] = wrap(args[1])
            value = joins[op].join(args)
        elif op == "divide":
            value = rf"\frac{{{a}}}{{{args[1]}}}"
        elif op in {"power", "transpose"}:
            j = n.args[0]
            base = (
                wrap(a) if graph.nodes[j].args and j not in definitions else a
            )
            exponent = args[1] if op == "power" else r"\mathsf{T}"
            value = rf"{{{base}}}^{{{exponent}}}"
        elif op == "negate":
            value = "-" + (wrap(a) if graph.nodes[n.args[0]].args else a)
        elif op == "differentiate":
            axis, order = n.attrs["axis"], n.attrs["order"]
            if (
                not graph.nodes[n.args[0]].args
                and "_" not in a
                and len(axis) == 1
            ):
                value = rf"{{{a}}}_{{{axis * order}}}"
            else:
                value = label + wrap(a)
        elif op in {"gradient", "divergence", "laplacian", "curl"}:
            value = label + (
                wrap(a) if graph.nodes[n.args[0]].args else " " + a
            )
        elif op == "fractional_differentiate":
            value = label.replace(r"(\cdot)", args[1]) + " " + a
        elif op == "plane_strain":
            value = rf"\operatorname{{diag}}\left({a},1\right)"
        elif op == "constitutive_derivative":
            value = rf"\frac{{\partial {a}}}{{\partial {args[1]}}}"
        elif op == "matrix_block":
            value = label.replace(r"(\cdot)", wrap(a))
        elif op == "assemble":
            value = r"\left[" + ",".join(args) + r"\right]"
        else:
            value = label + wrap(a)
        if len(value) > (155 if i in roots else 88):
            definitions[i] = value
            return rf"A_{{{i}}}"
        return value

    equations = [
        f"{term(left)}={term(right)}" for left, right in graph.equations
    ]
    return equations + [
        rf"A_{{{i}}}={value}" for i, value in definitions.items()
    ]


def _math_lines(graph):
    return "\n".join("$" + line + "$" for line in expressions(graph))


def _display_names(graph):
    names = {n.name: format_node_label(n)[1:-1] for n in graph.nodes if n.name}
    for name, label in list(names.items()):
        if name.startswith("w_"):
            names[name.replace("w_", "parameter_", 1)] = label
        elif name.startswith("u_"):
            names[name.replace("u_", "field_", 1)] = label
    return names


def _bindings(graph, bindings):
    labels = _display_names(graph)
    return ", ".join(
        rf"$q_{{{key[1:]}}}\mapsto {labels[value]}$"
        for key, value in bindings.items()
        if value in labels
    )


def _draw(ax, graph, bindings, title, **kwargs):
    layout = draw_graph(
        ax,
        graph,
        muted_nodes=set(range(len(graph.nodes))) - reachable_nodes(graph),
        **kwargs,
    )
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.annotate(
        _math_lines(graph) + "\n" + _bindings(graph, bindings),
        (0.5, 0),
        xytext=(0, -5),
        textcoords="offset points",
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=10,
        linespacing=1.5,
        annotation_clip=False,
    )
    return layout


def _case_id(cohort):
    return saved_results()["examples"][cohort]["id"]


def _slice(block, domain, values, frame):
    """Take one measured component and a physical plane from a gridded block."""
    if block.value_shape:
        values = values[..., 0]
    if len(domain.axes) == 4:
        values = values[..., values.shape[-1] // 2]
    return values[frame].T


def _field(ax, domain, values, *, limits=None, cmap="viridis"):
    x, y = domain.coordinates[1:3]
    ax.set_aspect("equal")
    return ax.pcolormesh(
        x, y, values, shading="nearest", cmap=cmap, clim=limits
    )


def _axis_label(domain, index):
    name = {"t": "Time", "stretch": "Stretch"}.get(
        domain.axes[index], domain.axes[index]
    )
    unit = domain.units[index]
    return name if unit == "1" else f"{name} ({unit})"


def _observed(block):
    return np.where(
        block.mask if block.mask is not None else True, block.values, np.nan
    )


def _sample(ax, observation, quantity):
    """Use a panel suited to the first response block's measured support."""
    block = next(b for b in observation.blocks if b.role == "response")
    domain = observation.supports[block.support]
    values = _observed(block)
    if domain.kind == "mesh":
        last = domain.coordinates[:, 0] == domain.coordinates[:, 0].max()
        xy = domain.coordinates[:, 1:]
        cells = domain.connectivity[last[domain.connectivity].all(axis=1)]
        norm = np.linalg.norm(values, axis=-1)
        im = ax.tripcolor(
            *xy.T,
            cells,
            np.ma.masked_invalid(norm).filled(0),
            mask=~np.isfinite(norm[cells]).all(axis=1),
            shading="gouraud",
        )
        ax.set(
            xlabel=_axis_label(domain, 1),
            ylabel=_axis_label(domain, 2),
            aspect="equal",
        )
        ax.figure.colorbar(
            im, ax=ax, shrink=0.72, pad=0.03, label=f"{quantity} ({block.unit})"
        )
    elif domain.kind == "grid" and len(domain.axes) > 1:
        frame = len(values) // 2
        im = _field(ax, domain, _slice(block, domain, values, frame))
        ax.figure.colorbar(
            im, ax=ax, shrink=0.72, pad=0.03, label=f"{quantity} ({block.unit})"
        )
        ax.set(xlabel=_axis_label(domain, 1), ylabel=_axis_label(domain, 2))
    else:
        x = (
            domain.coordinates[0]
            if domain.kind == "grid"
            else domain.coordinates[:, 0]
        )
        ax.plot(x, values, color=TEAL, lw=1.4)
        ax.set(
            xlabel=_axis_label(domain, 0),
            ylabel=f"{quantity} ({block.unit})",
        )
        _axis(ax)


def samples(cohorts):
    """Draw a physical observation and its generating equations for each cohort."""
    fig = plt.figure(figsize=(13, 8.0), layout="constrained")
    outer = fig.add_gridspec(2, 2)
    quantities = {
        "scalar": "Temperature",
        "acoustics": "Pressure",
        "euler": "Density",
        "ns": "Velocity, x component",
        "maxwell": "Electric field, x component",
        "plate": "Displacement norm",
        "yeoh": "Nominal stress",
        "rlc": "Current",
    }
    for idx, cohort in enumerate(cohorts):
        _, _, observation, target, _ = _case(_case_id(cohort))
        tile = outer[idx // 2, idx % 2].subgridspec(1, 2, width_ratios=(1, 1.3))
        plot, label = (fig.add_subplot(tile[0, j]) for j in (0, 1))
        _title(plot, COHORT_NAMES[cohort])
        _sample(plot, observation, quantities[cohort])
        label.set_axis_off()
        label.text(
            0.02,
            0.5,
            _math_lines(ExpressionDAG.from_dict(target["graph"])),
            va="center",
            fontsize=10,
            linespacing=1.5,
            transform=label.transAxes,
        )
    return fig


def interventions():
    """Compare a held-out noise perturbation and matched equation replacement."""
    forecast, _, _, _, _ = _case(WAVE)
    shard = DATA / "trusted" / forecast["group"]
    public = json.loads((shard / "public.json").read_text())
    private = json.loads((shard / "private.json").read_text())
    noise = next(p for p in public["pairs"] if p["modified"] == WAVE)
    labels = {i["pair_id"]: i["category"] for i in private["interventions"]}
    change = next(
        p
        for p in public["pairs"]
        if p["reference"] == noise["reference"]
        and labels[p["id"]] == "structural"
    )
    fig, axes = _make(1, 3, (12, 3.4))
    observations = {
        o["id"]: Observation.from_dict(o) for o in public["observations"]
    }
    truth = {
        t["observation_id"]: ExpressionDAG.from_dict(t["graph"])
        for t in private["truth"]
    }
    ids = noise["reference"], WAVE, change["modified"]
    assert expressions(truth[ids[0]]) == expressions(truth[ids[1]])
    assert expressions(truth[ids[0]]) != expressions(truth[ids[2]])
    limit = max(
        np.nanmax(np.abs(_observed(observations[i].blocks[0]))) for i in ids
    )
    for ax, id_, title in zip(
        axes.flat,
        ids,
        ("Reference", "Preserving · noise", "Changing · damping"),
        strict=True,
    ):
        obs = observations[id_]
        domain = obs.supports["s0"]
        values = _observed(obs.blocks[0])[
            :, :, len(domain.coordinates[2]) // 2
        ].T
        t, x, _ = domain.coordinates
        im = ax.pcolormesh(
            t,
            x,
            values,
            shading="nearest",
            cmap="coolwarm",
            clim=(-limit, limit),
        )
        _title(ax, title, _math_lines(truth[id_]))
        ax.set(
            xlabel=_axis_label(domain, 0),
            ylabel=_axis_label(domain, 1) if id_ == ids[0] else "",
        )
    fig.colorbar(
        im, ax=list(axes.flat), shrink=0.8, label="Displacement (normalized)"
    )
    return fig


def _ranges(trace, key):
    """Group consecutive identical outcomes and retain their one-based indices."""
    start = 1
    for value, group in groupby(trace, key=key):
        end = start + sum(1 for _ in group) - 1
        yield str(start) if start == end else f"{start}–{end}", value
        start = end + 1


def _edges(graph):
    operand = {
        (i, j, r)
        for j, node in enumerate(graph.nodes)
        for r, i in enumerate(node.args, 1)
    }
    return operand | {
        (i, f"eq{k}", side)
        for k, roots in enumerate(graph.equations, 1)
        for i, side in zip(roots, ("L", "R"))
    }


def trajectory(case, changes, *, stable=False):
    """Draw actual saved stages and highlight newly reachable dependencies."""
    forecast, _, _, _, graphs = _case(case)
    stages = [
        (k, _graph(graphs[i]["graph"]), graphs[i]["bindings"])
        for k, i in _ranges(forecast["trace"], lambda t: t["index"])
    ]
    assert len(changes) == len(stages)
    fig, axes = _make(1, len(stages), (13, 4.6))
    new_edges, previous = [], set()
    for _, graph, _ in stages:
        reachable = reachable_nodes(graph)
        present = {
            edge
            for edge in _edges(graph)
            if edge[0] in reachable
            and (not isinstance(edge[1], int) or edge[1] in reachable)
        }
        new_edges.append(present - previous if previous else set())
        previous = present
    layout = None
    for j in reversed(range(len(stages))):
        k, graph, bindings = stages[j]
        axes[0, j].text(
            0,
            1.06,
            changes[j],
            transform=axes[0, j].transAxes,
            fontsize=9,
            color=INK,
            va="bottom",
            clip_on=False,
        )
        result = _draw(
            axes[0, j],
            graph,
            bindings,
            f"Step {k}" if "–" not in k else f"Steps {k}",
            layout=layout,
            highlighted_edges=new_edges[j],
        )
        if stable:
            layout = result
    return fig


def training_example():
    """Use comparable costs from one actual training observation."""
    observation = json.loads((OUTPUT / "train_candidates.json").read_text())[
        "observations"
    ]["x-e90bd088730c7b5f82839345"]
    candidates = [
        c for c in observation["candidates"] if c["physical_cost"] is not None
    ]
    lines = []
    for name, candidate in zip(("A", "B"), candidates, strict=True):
        equations = _math_lines(_graph(candidate["graph"])).replace("\n", ", ")
        lines.append(
            f"- **{name}** {equations}, inner NMSE {candidate['inner_score']:.3g}"
            f" and cost {candidate['physical_cost']:.3g}."
        )
    return "\n".join(lines)


def failure_panel():
    """Show the observed plate and stored decoder errors at all eight steps."""
    forecast, _, obs, target, _ = _case(PLATE)
    fig, axes = _make(1, 2, (12.5, 4.7))
    left, right = axes[0]
    _sample(left, obs, "Displacement norm")
    _title(left, "Plate · observed final load")
    left.annotate(
        _math_lines(ExpressionDAG.from_dict(target["graph"])),
        (0.5, -0.19),
        xycoords="axes fraction",
        ha="center",
        va="top",
        annotation_clip=False,
        fontsize=9,
        linespacing=1.4,
    )
    right.set_axis_off()
    _title(right, "Plate decoding failed at all eight steps")
    notes = {
        "add": r"Addition combines a scalar and a $3\times3$ matrix.",
        "constitutive_derivative": r"$\partial W/\partial\mathbf{F}$ received a matrix for energy $W$.",
        "matmul": r"Matrix multiplication receives a scalar and a $3\times3$ matrix.",
    }
    for y, (steps, error) in zip(
        (0.95, 0.73, 0.51, 0.29),
        _ranges(forecast["trace"], lambda t: t["error"]),
        strict=True,
    ):
        op = error.split("(")[1].split(")")[0]
        label = "Steps" if "–" in steps else "Step"
        detail = (
            r"$a+b$ is undefined for the unequal operand shapes."
            if op == "add" and steps == "1"
            else notes[op]
        )
        right.text(
            0,
            y,
            f"{label} {steps} · {error.split(' (')[0]}",
            fontweight="bold",
            fontsize=10,
        )
        right.text(0, y - 0.09, detail, fontsize=9)
    return fig


def unsupported():
    """Show a valid graph with a coefficient outside the fitter's class."""
    _, row, _, _, graphs = _case(UNSUPPORTED)
    assert row["fit"]["status"] == "unsupported_graph"
    graph = _graph(graphs[row["graph_index"]]["graph"])
    fig, axes = _make(size=(7.4, 3.1))
    _draw(
        axes[0, 0],
        graph,
        row["bindings"],
        "Time-dependent coefficient · valid graph",
    )
    return fig


def results():
    """Show cohort coverage and aggregate Lab 2 and intervention outcomes."""
    metrics = _saved()[3]
    fig, axes = _make(3, 2, (13, 11.5))
    for ax, series, title in [
        (
            axes[0, 0],
            {
                "Valid": "valid",
                "Exact": "exact",
                "Exact after Lab 2": "exact_after",
            },
            "Graph recovery",
        ),
        (
            axes[0, 1],
            {
                "Parameter estimates": "with_estimates",
                "Response NMSE ≤ 0.1": "all_good_response",
            },
            "Physical fitting and response",
        ),
    ]:
        y = np.arange(len(COHORT_NAMES))
        for j, (label, key) in enumerate(series.items()):
            values = [metrics[c]["informed_pde"][key] for c in COHORT_NAMES]
            ax.barh(
                y + 0.22 * j,
                values,
                height=0.2,
                label=label,
                color=(BLUE, TEAL, COPPER)[j],
            )
        assigned = [
            metrics[c]["informed_pde"]["assigned"] for c in COHORT_NAMES
        ]
        ax.scatter(
            assigned, y + 0.17, marker="|", color=INK, label="Assigned", s=85
        )
        ax.set(
            yticks=y + 0.17,
            yticklabels=COHORT_NAMES.values(),
            xlabel="Observations",
        )
        ax.invert_yaxis()
        _axis(ax, "x")
        _title(ax, title)
    for ax, fields, title, limit in (
        (
            axes[1, 0],
            ("node_f1", "edge_f1", "binding"),
            "Structural scores",
            (0, 1),
        ),
        (
            axes[1, 1],
            ("nodes", "edges"),
            "Mean graph size among valid forecasts",
            None,
        ),
    ):
        y = np.arange(len(COHORT_NAMES))
        for j, key in enumerate(fields):
            values = []
            for cohort in COHORT_NAMES:
                row = metrics[cohort]["informed_pde"]["structural"]
                summary = (
                    row["scores"] if limit else row["predicted_size_valid"]
                )
                values.append(summary[key] if summary else np.nan)
            ax.barh(
                y + j * 0.23,
                values,
                height=0.20,
                color=(BLUE, TEAL, COPPER)[j],
                label="Inconclusive"
                if key == "uncertain"
                else key.title().replace("_", " "),
            )
        ax.set(yticks=y + 0.13, yticklabels=COHORT_NAMES.values(), xlim=limit)
        ax.invert_yaxis()
        _axis(ax, "x")
        _title(ax, title)
        if limit is None:
            plate_index = list(COHORT_NAMES).index("plate")
            ax.text(
                0,
                plate_index + 0.13,
                "No valid forecasts",
                va="center",
                fontsize=8,
            )
    ax = axes[2, 0]
    y = np.arange(len(COHORT_NAMES))
    base = np.zeros(len(y))
    for key, color in zip(
        ("retain", "remove", "uncertain"), (TEAL, COPPER, BLUE), strict=True
    ):
        counts = [
            metrics[c]["informed_pde"]["decisions"].get(key, 0)
            for c in COHORT_NAMES
        ]
        ax.barh(
            y,
            counts,
            left=base,
            height=0.52,
            color=color,
            label="Inconclusive" if key == "uncertain" else key.title(),
        )
        base += counts
    ax.set(
        yticks=y,
        yticklabels=COHORT_NAMES.values(),
        xlabel="Coefficient decisions",
    )
    ax.invert_yaxis()
    _axis(ax, "x")
    _title(ax, "Recorded Lab 2 term outcomes")
    ax = axes[2, 1]
    for j, (kind, measure, color) in enumerate(
        (("preserving", "equal", TEAL), ("structural", "changed", COPPER))
    ):
        cohort_pairs = [
            metrics[c]["informed_pde"]["pairs"].get(kind) for c in COHORT_NAMES
        ]
        ratios = [
            p[measure] / p["assigned"] if p else np.nan for p in cohort_pairs
        ]
        ax.barh(
            y + j * 0.24,
            ratios,
            height=0.22,
            color=color,
            label=(
                "Preserving: same graph"
                if kind == "preserving"
                else "Changing: different graphs"
            ),
        )
        for i, p in enumerate(cohort_pairs):
            if p is None:
                ax.text(
                    0.01,
                    i + j * 0.24,
                    "No structure-changing pairs",
                    va="center",
                    fontsize=8,
                )
    ax.set(
        yticks=y + 0.12,
        yticklabels=COHORT_NAMES.values(),
        xlim=(0, 1),
        xlabel="Fraction of assigned pairs",
    )
    ax.invert_yaxis()
    _axis(ax, "x")
    _title(ax, "Intervention outcomes before reduction")
    for ax in axes.flat:
        ax.set_ylim(len(COHORT_NAMES) + 1.12, -0.65)
        ax.legend(frameon=False, fontsize=8, loc="lower left", ncols=2)
    return fig


def _parameter_notes(fit, graph):
    labels = _display_names(graph)
    notes = []
    for name, value in fit["parameters"].items():
        if np.isscalar(value):
            key = name.removesuffix(" mean")
            mark = (
                r"\mathrm{mean}(" + labels[key] + ")"
                if key != name
                else labels[key]
            )
            value_text = f"{value:.4g}"
            if "e" in value_text:
                value_text = _scientific(value)
            status = fit["parameter_status"].get(name)
            if status == "sign_ambiguous":
                mark = rf"|{mark}|"
            suffix = " (fixed)" if status == "fixed" else ""
            notes.append("$" + rf"{mark}={value_text}" + "$" + suffix)
    return ", ".join(notes)


def physical_example(cohort):
    """Link a frozen predicted graph to a physical estimate and its response."""
    chosen = {"scalar": WAVE, "yeoh": YEOH, "rlc": "x-82686ce6761ef33552478ece"}
    id_ = chosen.get(cohort, _case_id(cohort))
    _, row, obs, target, graphs = _case(id_)
    graph = _graph(graphs[row["graph_index"]]["graph"])
    truth = ExpressionDAG.from_dict(target["graph"])
    fit = row["fit"]
    block = next(b for b in obs.blocks if b.role == "response")
    domain = obs.supports[block.support]
    observed = _observed(block)
    raw = ExpressionDAG.from_dict(graphs[row["graph_index"]]["graph"])
    replay = fit_frozen_graph(obs, raw, row["bindings"])
    assert np.isclose(
        replay.reconstruction_nmse,
        fit["reconstruction_nmse"],
        rtol=1e-4,
        atol=1e-12,
    )
    predicted = replay.predictions[block.quantity_id]
    assert observed.shape == predicted.shape
    fig = plt.figure(
        figsize=(12.5, 7.6 if len(graph.nodes) > 16 else 6.4),
        layout="constrained",
    )
    outer = fig.add_gridspec(2, 1, height_ratios=(2.3, 1), hspace=0.22)
    top = outer[0].subgridspec(1, 2, width_ratios=(1.75, 1))
    _draw(
        fig.add_subplot(top[0]),
        graph,
        graphs[row["graph_index"]]["bindings"],
        f"{COHORT_NAMES[cohort]} · final forecast",
    )
    notes = fig.add_subplot(top[1])
    notes.set_axis_off()
    _title(
        notes, "Exact graph" if row["exact"] else "Structurally different graph"
    )
    decisions = row["criterion"]["decisions"]
    criterion = (
        ", ".join(
            dict.fromkeys(
                "inconclusive"
                if d["decision"] == "uncertain"
                else d["decision"]
                for d in decisions
            )
        )
        or "no supported restriction"
    )
    notes.text(
        0.02,
        0.98,
        "Target\n"
        + _math_lines(truth)
        + "\n\nPhysical coefficients\n"
        + _parameter_notes(fit, graph).replace(", ", "\n", 2)
        + f"\n\nSuffix NMSE {fit['reconstruction_nmse']:.3g}\nLab 2 · {criterion}",
        va="top",
        fontsize=10,
        linespacing=1.4,
        transform=notes.transAxes,
    )
    if domain.kind == "grid" and len(domain.axes) > 1:
        axes = outer[1].subgridspec(1, 3)
        frame = (fit["cut"] + len(observed) - 1) // 2
        measured = _slice(block, domain, observed, frame)
        model = _slice(block, domain, predicted, frame)
        delta = model - measured
        limits = (
            min(np.nanmin(measured), np.nanmin(model)),
            max(np.nanmax(measured), np.nanmax(model)),
        )
        d = max(float(np.nanmax(np.abs(delta))), 1e-12)
        plots = [fig.add_subplot(axes[j]) for j in range(3)]
        for p, (panel, title) in enumerate(
            zip(
                (measured, model, delta),
                ("Observed", "Reconstructed", "Reconstruction − observation"),
            )
        ):
            im = _field(
                plots[p],
                domain,
                panel,
                limits=limits if p < 2 else (-d, d),
                cmap="viridis" if p < 2 else "coolwarm",
            )
            _title(plots[p], title)
            plots[p].set(
                xlabel=_axis_label(domain, 1),
                ylabel=_axis_label(domain, 2) if p == 0 else "",
            )
            if p == 1:
                fig.colorbar(im, ax=plots[:2], shrink=0.82, label=block.unit)
            elif p == 2:
                fig.colorbar(im, ax=plots[p], shrink=0.82, label=block.unit)
        coordinate = domain.coordinates[0][frame]
        quantity = {
            "scalar": "Wave displacement",
            "acoustics": "Pressure",
            "euler": "Density",
            "ns": "Velocity, x component",
            "maxwell": "Electric field, x component",
        }[cohort]
        plane = " · central z plane" if len(domain.axes) == 4 else ""
        fig.suptitle(
            f"{quantity}{plane} · suffix time {coordinate:.3g} ({domain.units[0]})",
            fontsize=10,
        )
    else:
        ax = fig.add_subplot(outer[1])
        x = (
            domain.coordinates[0]
            if domain.kind == "grid"
            else domain.coordinates[:, 0]
        )
        ax.axvspan(
            x[fit["cut"]], x[-1], facecolor="#f7ebdb", label="Scored suffix"
        )
        if cohort == "rlc":
            ax.plot(x, observed, color=INK, lw=1, label="Measured")
        else:
            ax.plot(x, observed, "o", color=INK, ms=3, label="Measured")
        ax.plot(x, predicted, "--", color=TEAL, lw=1.4, label="Reconstructed")
        ax.set(
            xlabel=_axis_label(domain, 0),
            ylabel=f"{block.quantity} ({block.unit})",
        )
        ax.legend(frameon=False, fontsize=9, loc="best")
        _axis(ax)
    return fig


def wave_reduction():
    """Compare the original and optional reduced wave fits."""
    _, row, _, _, graphs = _case(WAVE)
    record = row["reduced"]
    primary = _graph(graphs[row["graph_index"]]["graph"])
    reduced = _graph(record["graph"])
    fig, axes = _make(1, 2, (11, 4.7))
    layout = None
    for ax, graph, fit, title in zip(
        axes.flat,
        (primary, reduced),
        (row["fit"], record["fit"]),
        (
            "Predicted graph · includes damping",
            "Reduced graph · damping removed",
        ),
        strict=True,
    ):
        layout = _draw(
            ax,
            graph,
            record.get("bindings", row["bindings"]),
            f"{title} · suffix NMSE {fit['reconstruction_nmse']:.3g}",
            layout=layout,
        )
    return fig
