"""Interactive tensor view and compact diagnostics for the v3 notebook."""

from base64 import b64encode
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from plotly.offline import get_plotlyjs

from src.forecasting.pilot.notebook_figures import BLUE, COPPER, _axis
from src.forecasting.pilot.task5_figures_v2 import _wave_probabilities


def adjacency_animation():
    """Embed the real edge probabilities and offline Plotly controls."""
    edge, _, _ = _wave_probabilities()
    assert edge.shape == (8, 44, 44, 8)
    payload = b64encode(edge.astype("<f4", copy=False).tobytes()).decode(
        "ascii"
    )
    script = Path(__file__).with_name("task5_tensor_v3.js").read_text()
    return HTML(
        """
<div id="lab4-tensor-wave-v3" style="font: 14px system-ui, sans-serif; color: #17283e">
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px">
    <label>Quantity
      <select class="quantity">
        <option value="probability">Probability</option>
        <option value="change">Signed difference</option>
      </select>
    </label>
    <label>Tensor view
      <select class="scope">
        <option value="focus">Focus · slots 0–10, ports 1–3</option>
        <option value="full">Full · slots 0–43, ports 1–8</option>
      </select>
    </label>
    <button type="button" class="play">Play</button>
    <button type="button" class="pause">Pause</button>
    <label>Step <input class="step" type="range" min="1" max="8" value="1"></label>
    <output class="counter" aria-live="polite">Step 1 / 8</output>
    <button type="button" class="zoom-in">Zoom in</button>
    <button type="button" class="zoom-out">Zoom out</button>
    <button type="button" class="reset-view">Reset view</button>
  </div>
  <div class="plot" style="width:100%;height:610px;overflow:hidden"></div>
</div>
<script>"""
        + get_plotlyjs()
        + "</script>\n<script>"
        + script.replace("__LAB4_EDGE_DATA__", payload)
        + "</script>"
    )


def adjacency_diagnostics():
    """Plot the full-tensor step changes and the two competing wave roots."""
    edge, roots, decoded = _wave_probabilities()
    steps = np.arange(1, 9)
    change = np.diff(edge, axis=0).reshape(7, -1)
    fig, (delta, root) = plt.subplots(
        1,
        2,
        figsize=(11, 3.35),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.5]},
    )
    delta.plot(
        steps[1:], np.linalg.norm(change, axis=1), "o-", color=BLUE, ms=3.5
    )
    delta.set(
        title="Change across all ordered edges",
        ylabel=r"$\|\Delta\boldsymbol{\Gamma}_{\mathrm{edge}}^k\|_F$",
        xlabel="Computational step",
        xticks=steps[1:],
    )
    selected = np.array([g.equations[0][1] for g in decoded])
    for slot, color in ((6, BLUE), (10, COPPER)):
        root.plot(
            steps,
            roots[:, slot],
            color=color,
            marker="o",
            ms=3.5,
            label=f"Slot {slot}",
        )
        used = selected == slot
        root.scatter(
            steps[used],
            roots[used, slot],
            s=62,
            facecolors="none",
            edgecolors=color,
        )
    root.set(
        title="Right-root probability · rings mark the decoded choice",
        ylabel="Raw probability",
        ylim=(0, 1),
        xlabel="Computational step",
        xticks=steps,
    )
    root.legend(frameon=False, loc="upper right", ncols=2)
    for ax in (delta, root):
        _axis(ax)
    return fig
