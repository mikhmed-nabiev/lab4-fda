"""Render typed mathematical graphs with ordered operand and root links."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.graph import ExpressionDAG
from src.graph_labels import format_node_label


def _node_sizes(labels: dict, font_size: float) -> dict:
    """Measure math labels in points, with room for superscripts and padding."""
    parser = MathTextParser("path")
    font = FontProperties(size=font_size, math_fontfamily="stix")
    sizes = {}
    for node, label in labels.items():
        lines = [
            parser.parse(line, dpi=72, prop=font) for line in label.splitlines()
        ]
        width = max(line.width for line in lines)
        height = sum(line.height for line in lines) + 2 * (len(lines) - 1)
        sizes[node] = (max(23, width + 12), max(23, height + 9))
    return sizes


def _layered_positions(
    network: nx.MultiDiGraph, sizes: dict, width: float, height: float
) -> tuple[dict, float, float]:
    """Lay out complete DAGs with leaf-first levels and space for each label."""
    layers = {}
    for node, depth in network.nodes(data="depth"):
        layers.setdefault(depth, []).append(node)
    levels = sorted(layers)
    max_count = max(map(len, layers.values()))
    # A barycentric sweep reduces crossings without changing argument ports.
    for _ in range(2):
        for order, adjacent in (
            (levels[1:-1], network.predecessors),
            (list(reversed(levels[:-1])), network.successors),
        ):
            ranks = {
                node: (i + 0.5) / len(layer)
                for layer in layers.values()
                for i, node in enumerate(layer)
            }
            for level in order:
                layers[level].sort(
                    key=lambda node: np.mean(
                        [ranks[neighbor] for neighbor in adjacent(node)]
                        or [ranks[node]]
                    )
                )
    heights = [max(sizes[node][1] for node in layers[d]) for d in levels]
    width = max(
        width,
        max(
            sum(sizes[node][0] + 10 for node in layer)
            for layer in layers.values()
        )
        + 20,
    )
    height = max(height, sum(heights) + 14 * (len(levels) - 1) + 20)
    gap = (height - 20 - sum(heights)) / max(1, len(levels) - 1)
    positions = {}
    bottom = 10.0
    for level, layer_height in zip(levels, heights):
        layer = layers[level]
        required = sum(sizes[node][0] for node in layer)
        span = max(
            required + 10 * (len(layer) - 1),
            (width - 30) * np.sqrt(len(layer) / max_count),
        )
        span = min(width - 20, span)
        horizontal_gap = (span - required) / max(1, len(layer) - 1)
        left = (width - span) / 2
        for node in layer:
            node_width = sizes[node][0]
            x = width / 2 if len(layer) == 1 else left + node_width / 2
            positions[node] = np.array([x, bottom + layer_height / 2])
            left += node_width + horizontal_gap
        bottom += layer_height + gap
    return positions, width, height


def _port_position(
    start: np.ndarray, end: np.ndarray, radius: float, occupied: list
) -> np.ndarray:
    """Place a port number on its curved edge, avoiding nearby labels."""
    delta = end - start
    normal = np.array([delta[1], -delta[0]])
    control = (start + end) / 2 + radius * normal
    normal /= max(np.linalg.norm(normal), 1)
    candidates = []
    for fraction in (0.62, 0.48, 0.73, 0.35, 0.82, 0.24):
        point = (
            (1 - fraction) ** 2 * start
            + 2 * fraction * (1 - fraction) * control
            + fraction**2 * end
        )
        for offset in (0, 6, -6, 11, -11):
            q = point + offset * normal
            overlaps = sum(
                abs(q[0] - center[0]) < width / 2 + 5
                and abs(q[1] - center[1]) < height / 2 + 5
                for center, width, height in occupied
            )
            if not overlaps:
                return q
            candidates.append((overlaps, q))
    return min(candidates, key=lambda item: item[0])[1]


def _edge_radius(
    start: np.ndarray,
    end: np.ndarray,
    base_radius: float,
    obstacles: list,
    extent: tuple[float, float],
    used_radii: list[float],
) -> float:
    """Curve skip-level edges around intervening node labels when possible."""
    delta = end - start
    normal = np.array([delta[1], -delta[0]])
    fractions = np.linspace(0.04, 0.96, 48)[:, None]
    straight = start + fractions * delta
    bend = 2 * fractions * (1 - fractions) * normal
    width, height = extent
    best = None
    for offset in (0, 0.16, -0.16, 0.32, -0.32, 0.5, -0.5, 0.7, -0.7):
        radius = base_radius + offset
        if any(abs(radius - used) < 0.03 for used in used_radii):
            continue
        points = straight + radius * bend
        collisions = sum(
            np.any(
                (np.abs(points[:, 0] - center[0]) < node_width / 2 + 3)
                & (np.abs(points[:, 1] - center[1]) < node_height / 2 + 3)
            )
            for center, node_width, node_height in obstacles
        )
        outside = np.any(
            (points[:, 0] < 3)
            | (points[:, 0] > width - 3)
            | (points[:, 1] < 3)
            | (points[:, 1] > height - 3)
        )
        score = (bool(outside), collisions, abs(offset))
        if best is None or score < best[0]:
            best = (score, radius)
        if not outside and not collisions:
            return radius
    return best[1] if best is not None else base_radius


def draw_graph(
    ax: plt.Axes,
    graph: ExpressionDAG,
    *,
    muted_nodes=(),
    layout=None,
    highlighted_edges=(),
) -> tuple:
    """Draw operands beneath operators, argument ports and ordered equation roots.

    Multiplicity is preserved: multiple edges between the same nodes have
    separate curved paths. Shared subexpressions are represented by one node.
    Pass node indices in muted_nodes to de-emphasize them without hiding them.
    Reuse the returned layout for graphs whose slot IDs retain their meaning.
    Highlight edges by (operand, consumer, port) with the displayed port labels.
    """
    muted = set(muted_nodes)
    network = nx.MultiDiGraph()
    depths, labels, colors = {}, {}, {}
    for index, node in enumerate(graph.nodes):
        depths[index] = 1 + max((depths[j] for j in node.args), default=-1)
        network.add_node(index, depth=depths[index])
        labels[index] = format_node_label(node)
        if node.kind == "operation":
            colors[index] = "#daf0e5"
        else:
            colors[index] = "#dae7f5" if node.kind != "parameter" else "#ffe7b8"
        for port, operand in enumerate(node.args):
            network.add_edge(operand, index, port=port + 1)
    top = max(depths.values())
    for number, (left, right) in enumerate(graph.equations, 1):
        root = f"eq{number}"
        network.add_node(root, depth=top + 1)
        labels[root], colors[root] = rf"$=_{{{number}}}$", "#ffc88b"
        network.add_edge(left, root, port="L")
        network.add_edge(right, root, port="R")
    nodes = list(network)
    font_size = 12 if len(network) < 20 else 10
    sizes = _node_sizes(labels, font_size)
    extent = ax.get_window_extent()
    points_per_pixel = 72 / ax.figure.dpi
    if layout is None:
        layout = _layered_positions(
            network,
            sizes,
            extent.width * points_per_pixel,
            extent.height * points_per_pixel,
        )
    positions, width, height = layout
    highlighted = set(highlighted_edges)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    patches = {}
    occupied = []
    for node in nodes:
        x, y = positions[node]
        node_width, node_height = sizes[node]
        patch = FancyBboxPatch(
            (x - node_width / 2, y - node_height / 2),
            node_width,
            node_height,
            boxstyle="round,pad=0,rounding_size=5",
            facecolor=colors[node],
            alpha=0.34 if node in muted else 1,
            edgecolor="none",
            zorder=2,
        )
        ax.add_patch(patch)
        patches[node] = patch
        occupied.append((positions[node], node_width, node_height))
    used_radii = {}
    for a, b, key, data in network.edges(keys=True, data=True):
        base_radius = 0.25 * (key - (network.number_of_edges(a, b) - 1) / 2)
        start, end = positions[a], positions[b]
        obstacles = [
            (positions[node], *sizes[node])
            for node in nodes
            if node not in (a, b)
        ]
        parallel = used_radii.setdefault((a, b), [])
        radius = _edge_radius(
            start, end, base_radius, obstacles, (width, height), parallel
        )
        parallel.append(radius)
        arrow = FancyArrowPatch(
            start,
            end,
            patchA=patches[a],
            patchB=patches[b],
            connectionstyle=f"arc3,rad={radius}",
            arrowstyle="-|>",
            mutation_scale=9,
            shrinkA=1.5,
            shrinkB=1.5,
            linewidth=0.85,
            color="#b05535"
            if (a, b, data["port"]) in highlighted
            else "#52616b",
            alpha=0.26 if a in muted or b in muted else 0.85,
            zorder=1,
        )
        ax.add_patch(arrow)
        point = _port_position(start, end, radius, occupied)
        occupied.append((point, 9, 9))
        ax.text(
            *point,
            rf"${data['port']}$",
            fontsize=8,
            color="#8592a2" if a in muted or b in muted else "#304459",
            ha="center",
            va="center",
            math_fontfamily="stix",
            bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.9},
            zorder=3,
        )
    for node in nodes:
        ax.text(
            *positions[node],
            labels[node],
            color="#7b8795" if node in muted else None,
            fontsize=font_size,
            ha="center",
            va="center",
            math_fontfamily="stix",
            zorder=4,
        )
    ax.set_axis_off()
    return layout
