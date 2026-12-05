"""Version-specific physical and probability figures for the Lab 4 notebook."""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.model import (
    forecast_observation,
    load_direct_checkpoint,
)
from src.forecasting.pilot.notebook_figures import (
    BLUE,
    COHORT_NAMES,
    COPPER,
    DATA,
    INK,
    OUTPUT,
    TEAL,
    WAVE,
    _axis,
    _case,
)
from src.forecasting.pilot.task5_figures import (
    _axis_label,
    _case_id,
    _field,
    _math_lines,
    _observed,
)
from src.graph import ExpressionDAG
from src.observations import Observation


@cache
def _group(case):
    """Read one saved experimental group for display."""
    row, _, _, _, _ = _case(case)
    shard = DATA / "trusted" / row["group"]
    public = json.loads((shard / "public.json").read_text())
    private = json.loads((shard / "private.json").read_text())
    observations = {
        r["id"]: Observation.from_dict(r) for r in public["observations"]
    }
    truth = {r["observation_id"]: r for r in private["truth"]}
    return observations, truth, public["pairs"], private["interventions"]


def _clean(case):
    """Follow the stored link to the original simulation when needed."""
    observations, truth, _, _ = _group(case)
    source = truth[case]["provenance"].get("reference", case)
    clean = observations[source]
    for block in clean.blocks:
        if block.role == "response":
            assert np.isfinite(block.values).all()
            assert block.mask is None or block.mask.all()
    return clean, ExpressionDAG.from_dict(truth[source]["graph"])


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK, fontweight="bold")


def _map(
    ax, domain, plane, title, *, vectors=None, limits=None, cmap="viridis"
):
    image = _field(ax, domain, plane.T, limits=limits, cmap=cmap)
    if vectors is not None:
        x, y = domain.coordinates[1:3]
        stride = max(1, len(x) // 7)
        indices = slice(None, None, stride)
        sampled = vectors[indices, indices, :2]
        # Fix the arrow length to show in-plane orientation independently of color.
        length = np.linalg.norm(sampled, axis=-1, keepdims=True)
        direction = sampled / np.maximum(length, 1e-12)
        ax.quiver(
            x[indices],
            y[indices],
            direction[..., 0].T,
            direction[..., 1].T,
            color="white",
            alpha=0.9,
            scale=18,
            width=0.006,
            pivot="mid",
        )
    ax.set(xlabel=_axis_label(domain, 1), ylabel=_axis_label(domain, 2))
    _title(ax, title)
    ax.figure.colorbar(image, ax=ax, shrink=0.74, pad=0.025)


def _space_time(ax, t, x, values, *, limits, cmap="coolwarm"):
    return ax.pcolormesh(
        t,
        x,
        values.T,
        shading="nearest",
        cmap=cmap,
        clim=limits,
        rasterized=True,
    )


def _signed_limit(values):
    return float(np.nanmax(np.abs(values))) or 1.0


def _tile(fig, grid, cohort, graph):
    """Add a target equation beneath a compact group of physical panels."""
    count = {"yeoh": 1, "plate": 2, "rlc": 2, "ns": 2, "acoustics": 2}.get(
        cohort, 3
    )
    tile = grid.subgridspec(2, count, height_ratios=(3.4, 1))
    equation = fig.add_subplot(tile[1, :])
    equation.set_axis_off()
    equation.text(
        0,
        0.95,
        _math_lines(graph),
        va="top",
        fontsize=9,
        linespacing=1.42,
        transform=equation.transAxes,
    )
    panels = [fig.add_subplot(tile[0, j]) for j in range(count)]
    equation.set_title(
        COHORT_NAMES[cohort], loc="left", fontsize=10, color=TEAL
    )
    return panels + [None] * (3 - count)


def _plate(ax, reaction_ax, obs):
    domain, reaction_domain = obs.supports["s0"], obs.supports["s1"]
    displacement, reaction = [
        b.values for b in obs.blocks if b.role == "response"
    ]
    load, xy = domain.coordinates[:, 0], domain.coordinates[:, 1:]
    last = np.flatnonzero(load == load.max())
    cells = domain.connectivity[np.isin(domain.connectivity, last).all(axis=1)]
    triangles = np.searchsorted(last, cells)
    original = xy[last]
    deformed = original + displacement[last]
    edges = np.sort(
        np.concatenate(
            (triangles[:, :2], triangles[:, 1:], triangles[:, [0, 2]])
        ),
        axis=1,
    )
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    ax.add_collection(
        LineCollection(
            original[unique[counts == 1]],
            colors=INK,
            linestyles="--",
            linewidths=1.0,
            zorder=5,
        )
    )
    image = ax.tripcolor(
        *deformed.T,
        triangles,
        np.linalg.norm(displacement[last], axis=-1),
        shading="gouraud",
    )
    ax.autoscale()
    ax.set(aspect="equal", xlabel="X (normalized)", ylabel="Y (normalized)")
    _title(ax, "Last load · undeformed outline dashed")
    ax.figure.colorbar(
        image, ax=ax, shrink=0.76, label="Displacement norm (normalized)"
    )
    phase, group = reaction_domain.coordinates.T
    for g in np.unique(group):
        where = group == g
        reaction_ax.plot(
            phase[where], reaction[where], "o-", ms=3, label=f"Group {int(g)}"
        )
    _title(reaction_ax, "Boundary reactions")
    reaction_ax.set(xlabel="Load index", ylabel="Force (normalized)")
    reaction_ax.legend(fontsize=7, frameon=False, ncols=2)
    _axis(reaction_ax)


def samples(cohorts):
    """Show complete simulated measurements and quantities derived from them."""
    fig = plt.figure(figsize=(16, 9.4), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    for index, cohort in enumerate(cohorts):
        obs, graph = _clean(WAVE if cohort == "scalar" else _case_id(cohort))
        a, b, c = _tile(fig, grid[index // 2, index % 2], cohort, graph)
        domain = obs.supports["s0"]
        response = [
            block.values for block in obs.blocks if block.role == "response"
        ]
        if cohort == "plate":
            _plate(a, b, obs)
        elif cohort == "yeoh":
            a.plot(
                domain.coordinates[:, 0], response[0], "o-", color=TEAL, ms=2.5
            )
            a.set(xlabel="Stretch", ylabel="Nominal stress (normalized)")
            _title(a, "Stress–stretch response")
            _axis(a)
        elif cohort == "rlc":
            time = 1e3 * domain.coordinates[0]
            voltage = next(
                block.values
                for block in obs.blocks
                if block.role == "excitation"
            )
            for ax, values, label, unit, color in (
                (a, voltage, "Prescribed voltage", "V", COPPER),
                (b, response[0], "Current response", "A", TEAL),
            ):
                ax.plot(time, values, color=color, lw=1.25)
                ax.set(xlabel="Time (ms)", ylabel=unit)
                _title(ax, label)
                _axis(ax)
            b.sharex(a)
        else:
            t, x, y = domain.coordinates[:3]
            frame = len(t) // 2
            if cohort == "scalar":
                u = response[0]
                lim = _signed_limit(u)
                for ax, i in ((a, 0), (b, frame)):
                    _map(
                        ax,
                        domain,
                        u[i],
                        f"Wave · t = {t[i]:.2g}",
                        limits=(-lim, lim),
                        cmap="coolwarm",
                    )
                im = _space_time(
                    c, t, x, u[:, :, len(y) // 2], limits=(-lim, lim)
                )
                c.set(
                    xlabel=_axis_label(domain, 0), ylabel=_axis_label(domain, 1)
                )
                fig.colorbar(im, ax=c, shrink=0.74, pad=0.025)
                _title(c, "Displacement at fixed y")
            elif cohort == "acoustics":
                pressure, velocity = response
                velocity = velocity[frame]
                _map(a, domain, pressure[frame], "Pressure")
                _map(
                    b,
                    domain,
                    np.linalg.norm(velocity, axis=-1),
                    "Velocity magnitude",
                    vectors=velocity,
                )
            elif cohort == "euler":
                density, momentum, energy = response
                velocity = momentum[frame] / density[frame, ..., None]
                _map(a, domain, density[frame], "Density")
                _map(
                    b,
                    domain,
                    np.linalg.norm(velocity, axis=-1),
                    "Speed (derived)",
                    vectors=velocity,
                )
                _map(c, domain, energy[frame], "Energy density")
            elif cohort == "ns":
                velocity = response[0][frame]
                _map(
                    a,
                    domain,
                    np.linalg.norm(velocity, axis=-1),
                    "Velocity magnitude",
                    vectors=velocity,
                )
                # Derive curl with periodic central differences on the sampled grid.
                du_dy = (
                    np.roll(velocity[..., 0], -1, axis=1)
                    - np.roll(velocity[..., 0], 1, axis=1)
                ) / (2 * (y[1] - y[0]))
                dv_dx = (
                    np.roll(velocity[..., 1], -1, axis=0)
                    - np.roll(velocity[..., 1], 1, axis=0)
                ) / (2 * (x[1] - x[0]))
                vorticity = dv_dx - du_dy
                lim = _signed_limit(vorticity)
                _map(
                    b,
                    domain,
                    vorticity,
                    "Vorticity (derived)",
                    limits=(-lim, lim),
                    cmap="coolwarm",
                )
            elif cohort == "maxwell":
                e, h = response
                z = len(domain.coordinates[3]) // 2
                for ax, field, label in (
                    (a, e, "Electric field"),
                    (b, h, "Magnetic field"),
                ):
                    plane = field[frame, :, :, z]
                    _map(
                        ax,
                        domain,
                        np.linalg.norm(plane, axis=-1),
                        label,
                        vectors=plane,
                    )
                flux = np.cross(
                    e[:, :, len(y) // 2, z], h[:, :, len(y) // 2, z]
                )[..., 0]
                lim = _signed_limit(flux)
                im = _space_time(c, t * 1e9, x, flux, limits=(-lim, lim))
                c.set(xlabel="Time (ns)", ylabel="x (m)")
                _title(c, r"$(\mathbf{e}\times\mathbf{h})_x$ (derived)")
                fig.colorbar(im, ax=c, shrink=0.74, pad=0.025)
    return fig


def measurement_mask():
    """Show the stored Euler density with and without the recorded mask."""
    case = _case_id("euler")
    clean, _ = _clean(case)
    _, _, masked, _, _ = _case(case)
    density = clean.blocks[0].values
    frame = len(density) // 2
    subset = density[frame]
    observed = _observed(masked.blocks[0])[frame]
    np.testing.assert_array_equal(
        subset[np.isfinite(observed)], observed[np.isfinite(observed)]
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained")
    limits = float(subset.min()), float(subset.max())
    for ax, plane, label in zip(
        axes,
        (subset, observed),
        ("Complete Euler density", "Recorded measurement mask"),
        strict=True,
    ):
        _map(ax, clean.supports["s0"], plane, label, limits=limits)
    return fig


def interventions():
    """Display the original paired fields and their signed differences."""
    obs, truth, pairs, labels = _group(WAVE)
    categories = {label["pair_id"]: label["category"] for label in labels}
    noise = next(pair for pair in pairs if pair["modified"] == WAVE)
    reference = noise["reference"]
    damping = next(
        pair["modified"]
        for pair in pairs
        if pair["reference"] == reference
        and categories[pair["id"]] == "structural"
    )
    ids = reference, WAVE, damping
    domain = obs[reference].supports["s0"]
    for key in ids:
        other = obs[key].supports["s0"]
        for x, y in zip(domain.coordinates, other.coordinates, strict=True):
            np.testing.assert_array_equal(x, y)

    fields = [_observed(obs[key].blocks[0]) for key in ids]
    t, x, y = domain.coordinates
    cut = len(y) // 2
    lim = _signed_limit(np.stack(fields))
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.5, 6.6),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for ax, field, key, title in zip(
        axes[0],
        fields,
        ids,
        ("Reference", "Noise intervention", "Damping intervention"),
        strict=True,
    ):
        im = _space_time(ax, t, x, field[:, :, cut], limits=(-lim, lim))
        _title(
            ax,
            title
            + "\n"
            + _math_lines(ExpressionDAG.from_dict(truth[key]["graph"])),
        )
    fig.colorbar(
        im,
        ax=axes[0, :].tolist(),
        shrink=0.82,
        label="Displacement (normalized)",
    )

    norm_ratios = []
    for ax, intervened, title in zip(
        axes[1, 1:],
        fields[1:],
        ("Noise minus reference", "Damping minus reference"),
        strict=True,
    ):
        available = np.isfinite(fields[0]) & np.isfinite(intervened)
        delta = intervened - fields[0]
        norm_ratios.append(
            np.linalg.norm(delta[available])
            / np.linalg.norm(fields[0][available])
        )
        lim_delta = _signed_limit(delta[:, :, cut])
        im = _space_time(
            ax, t, x, delta[:, :, cut], limits=(-lim_delta, lim_delta)
        )
        _title(ax, title)
        ax.set_xlabel(_axis_label(domain, 0))
        fig.colorbar(im, ax=ax, shrink=0.82, label="Signed difference")
    axes[0, 0].set_ylabel(_axis_label(domain, 1))
    axes[1, 1].set_ylabel(_axis_label(domain, 1))
    axes[1, 1].tick_params(labelleft=True)
    axes[1, 0].set_axis_off()
    _title(axes[1, 0], "Relative change on the full grid")
    axes[1, 0].text(
        0.03,
        0.55,
        f"Noise       {norm_ratios[0]:.2%}\nDamping  {norm_ratios[1]:.2%}",
        fontsize=12,
        transform=axes[1, 0].transAxes,
        linespacing=1.8,
    )
    return fig


@cache
def _wave_probabilities():
    """Replay all eight steps and verify the corresponding saved decodes."""
    forecast, _, observation, _, saved_graphs = _case(WAVE)
    model, normalization = load_direct_checkpoint(OUTPUT / "pde.pt")
    probabilities, _ = forecast_observation(model, normalization, observation)
    decoded = []
    for prediction, step in zip(probabilities, forecast["trace"], strict=True):
        graph = decode_constrained(prediction)
        saved = saved_graphs[step["index"]]
        assert graph.graph.to_dict() == saved["graph"]
        assert graph.field_bindings == saved["bindings"]
        decoded.append(graph.graph)
    edge = np.stack(
        [prediction.gamma[:44, :44, :8] for prediction in probabilities]
    )
    roots = np.stack(
        [prediction.roots[0, 1, :44] for prediction in probabilities]
    )
    return edge, roots, tuple(decoded)


def adjacency_overview(*, differences=False):
    """Stack operand-position matrices across integration steps."""
    edge, _, _ = _wave_probabilities()
    matrices = np.diff(edge, axis=0) if differences else edge
    bound = _signed_limit(matrices) if differences else 1.0
    low = -bound if differences else 0.0
    cmap = "coolwarm" if differences else "viridis"
    fig, axes = plt.subplots(
        8, len(matrices), figsize=(11.8, 10.0), layout="constrained"
    )
    for r, row in enumerate(axes):
        for col, ax in enumerate(row):
            im = ax.imshow(
                matrices[col, :, :, r],
                origin="lower",
                cmap=cmap,
                vmin=low,
                vmax=bound,
                interpolation="nearest",
            )
            ax.set_xticks([0, 21, 43] if r == 7 else [])
            ax.set_yticks([0, 43] if col == 0 else [])
            ax.tick_params(labelsize=7, length=2)
            if col == 0:
                ax.set_ylabel(f"Port {r + 1}", fontsize=9)
            if r == 0:
                _title(ax, f"Step {col + 2 if differences else col + 1}")
    fig.supxlabel("Consumer slot j (columns)")
    fig.supylabel("Source slot i (rows within each layer)")
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.77,
        label="Signed probability change from prior step"
        if differences
        else "Ordered-edge probability",
    )
    return fig


def _edges(graph):
    return {
        (source, consumer, port)
        for consumer, node in enumerate(graph.nodes)
        for port, source in enumerate(node.args)
    }


def adjacency_detail():
    """Show the wave transition in a fixed crop and its right-root choices."""
    edge, roots, decoded = _wave_probabilities()
    fig = plt.figure(figsize=(11.6, 7.8), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=(1, 1, 1, 1.25))
    change = _signed_limit(edge[6, :11, :11, :3] - edge[5, :11, :11, :3])
    probabilities, differences = [], []
    for r in range(3):
        for j, (matrix, title) in enumerate(
            (
                (edge[5], "Step 6"),
                (edge[6], "Step 7"),
                (edge[6] - edge[5], "Step 7 − step 6"),
            )
        ):
            ax = fig.add_subplot(grid[r, j])
            delta = j == 2
            im = ax.imshow(
                matrix[:11, :11, r],
                origin="lower",
                vmin=-change if delta else 0,
                vmax=change if delta else 1,
                cmap="coolwarm" if delta else "viridis",
                interpolation="nearest",
            )
            if j == 0:
                ax.axvline(6.5, color="white", linestyle=":", linewidth=1)
                ax.axhline(6.5, color="white", linestyle=":", linewidth=1)
            (differences if delta else probabilities).append((ax, im))
            ax.set_xticks([0, 5, 10] if r == 2 else [])
            ax.set_yticks([0, 5, 10] if j == 0 else [])
            if r == 0:
                _title(ax, title)
            if j == 0:
                ax.set_ylabel(f"Port {r + 1}\nSource i")
            if r == 2:
                ax.set_xlabel("Consumer j")
    for panels, label in (
        (probabilities, "Probability"),
        (differences, "Signed change (detail scale)"),
    ):
        fig.colorbar(
            panels[0][1], ax=[ax for ax, _ in panels], shrink=0.8, label=label
        )

    ax = fig.add_subplot(grid[3, :])
    steps = np.arange(1, 9)
    right = [graph.equations[0][1] for graph in decoded]
    for slot, color in ((6, BLUE), (10, COPPER)):
        ax.plot(
            steps,
            roots[:, slot],
            color=color,
            marker="o",
            ms=3.3,
            label=f"Slot {slot}",
        )
        selected = np.asarray(right) == slot
        ax.scatter(
            steps[selected],
            roots[selected, slot],
            s=70,
            facecolor="none",
            edgecolors=color,
        )
    counts = [len(g.nodes) for g in decoded]
    ax.set(
        xticks=steps,
        xticklabels=[f"{step}\n{n} nodes" for step, n in zip(steps, counts)],
        ylim=(0, 1),
        xlabel="Computational step and decoded node count",
        ylabel="Raw root probability",
    )
    _title(
        ax, "Right-hand root before decoding · rings mark the decoded choice"
    )
    ax.legend(frameon=False, loc="lower left", ncols=2)
    _axis(ax)
    before, after = _edges(decoded[5]), _edges(decoded[6])
    ax.text(
        0.99,
        0.9,
        f"6 → 7: {len(after - before)} added and {len(before - after)} removed\n"
        "ordered edges in the decoded graph",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    return fig
