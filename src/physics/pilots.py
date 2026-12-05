"""Small reproducible integration test using existing physical generators."""

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import ExpressionDAG, require
from src.observations import Domain, Observation, ObservationBlock
from src.physics.dependencies import resolve_project_root

SOURCE_ROOT = resolve_project_root()
AXES = ("t", "x", "y")
MODES = ((1, 1), (2, 1), (1, 2))


def _load_file(path, name):
    """Load a standalone reference module without changing its checkout."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def generators():
    """All source-specific imports live here, outside the record types."""
    membrane = SOURCE_ROOT / "Membrane-and-temperature-dissipation"
    wave = SOURCE_ROOT / "WavePropagation"
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        modal = _load_file(membrane / "src/models.py", "_lab4_modal_reference")
        sensor_shuffle = _load_file(
            membrane / "lab2-heat/src/heatlab2/intervention.py",
            "_lab4_shuffle_reference",
        ).local_shuffle
        sys.path.insert(0, str(wave))
        try:
            snapshot_shuffle = importlib.import_module(
                "lab3.wave_data"
            ).window_shuffle
        finally:
            sys.path.remove(str(wave))
    finally:
        sys.dont_write_bytecode = previous
    return modal, sensor_shuffle, snapshot_shuffle


def pilot_graph(model_id, reduced=False):
    """Exact active equations; zero loss terms are omitted, not padded."""
    g = ExpressionDAG(AXES)
    if model_id in {"M01", "M02"}:
        u = g.symbol("u", depends_on=AXES)
        c = g.symbol("c", "parameter")
        two = g.constant(2)
        lap = g.operation("laplacian", u, axes=("x", "y"))
        rhs = g.operation("multiply", g.operation("power", c, two), lap)
        if model_id == "M02":
            gamma = g.symbol("gamma", "parameter")
            ut = g.operation("differentiate", u, axis="t", order=1)
            rhs = g.operation(
                "subtract", rhs, g.operation("multiply", two, gamma, ut)
            )
        g.equation(g.operation("differentiate", u, axis="t", order=2), rhs)
    elif model_id == "M03":
        u = g.symbol("T", depends_on=AXES)
        alpha = g.symbol("alpha", "parameter")
        rhs = g.operation(
            "multiply", alpha, g.operation("laplacian", u, axes=("x", "y"))
        )
        if not reduced:
            beta = g.symbol("beta", "parameter")
            rhs = g.operation("subtract", rhs, g.operation("multiply", beta, u))
        g.equation(g.operation("differentiate", u, axis="t", order=1), rhs)
    else:
        raise ValueError(f"Not a pilot model: {model_id}")
    return g


def _difference(values, axis, step, order):
    """Fourth-order centered stencil. Only the interior is scored."""

    def shifted(k):
        return np.roll(values, -k, axis=axis)

    if order == 1:
        return (shifted(-2) - 8 * shifted(-1) + 8 * shifted(1) - shifted(2)) / (
            12 * step
        )
    if order == 2:
        return (
            -shifted(-2)
            + 16 * shifted(-1)
            - 30 * values
            + 16 * shifted(1)
            - shifted(2)
        ) / (12 * step**2)
    raise ValueError("Pilot stencils only support orders one and two")


def equation_residual(graph, field, parameters, axes):
    """Evaluate the reconstructed graph on observations, independently of the solver."""
    values = []
    for node in graph.nodes:
        if node.kind == "field":
            v = field
        elif node.kind == "parameter":
            v = parameters[node.name]
        elif node.kind == "constant":
            v = node.value
        else:
            args = [values[j] for j in node.args]
            op = node.op
            if op in {"differentiate", "laplacian"}:
                names = (
                    [node.attrs["axis"]]
                    if op == "differentiate"
                    else node.attrs["axes"]
                )
                order = node.attrs.get("order", 2)
                v = sum(
                    _difference(
                        args[0],
                        AXES.index(name),
                        axes[AXES.index(name)][1] - axes[AXES.index(name)][0],
                        order,
                    )
                    for name in names
                )
            elif op == "multiply":
                v = args[0]
                for a in args[1:]:
                    v = v * a
            elif op == "power":
                v = args[0] ** args[1]
            elif op == "subtract":
                v = args[0] - args[1]
            else:
                raise ValueError(f"Unsupported pilot operator {op}")
        values.append(v)
    left, right = graph.equations[0]
    interior = (slice(2, -2),) * 3
    a, b = values[left][interior], values[right][interior]
    return float(
        np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-15)
    )


def _clean_field(modal, model_id, modes, initial, coordinates, parameters):
    t, x, y = coordinates
    pts = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    if model_id in {"M01", "M02"}:
        c, gamma = parameters["c"], parameters.get("gamma", 0.0)
        amplitudes, _ = modal.solve_membrane(
            t, modes, initial, c=c, gamma=gamma
        )
        omega = np.sqrt(c * c * modes.eigenvalues - gamma * gamma)
        exact = (
            initial
            * np.exp(-gamma * t[:, None])
            * (
                np.cos(t[:, None] * omega)
                + gamma / omega * np.sin(t[:, None] * omega)
            )
        )
    else:
        alpha, beta = parameters["alpha"], parameters.get("beta", 0.0)
        amplitudes = modal.solve_heat(t, modes, initial, alpha=alpha, beta=beta)
        exact = initial * np.exp(
            -t[:, None] * (alpha * modes.eigenvalues + beta)
        )
    shape = (len(t), len(x), len(y))
    field = modal.reconstruct(amplitudes, modes, pts).reshape(shape)
    reference = modal.reconstruct(exact, modes, pts).reshape(shape)
    analytical_error = float(
        np.linalg.norm(field - reference) / np.linalg.norm(reference)
    )
    return field, analytical_error


def build_pilots():
    """Two matched realizations per primary model, with only a few controls."""
    modal, sensor_shuffle, snapshot_shuffle = generators()
    rng = np.random.default_rng(20261201)
    ids = np.random.default_rng(491)
    coordinates = (
        np.linspace(0, 1, 101),
        np.linspace(0, 1, 13),
        np.linspace(0, 1, 13),
    )
    domain = Domain("grid", AXES, ("normalized",) * 3, coordinates)
    modes = modal.RectModes(modes=MODES)
    dataset = Dataset([], [], [], [])
    checks = []

    def opaque(prefix):
        return f"{prefix}-{ids.bytes(8).hex()}"

    def record(field, model_id, graph, parameters, provenance):
        oid = opaque("o")
        # All three models deliberately share the acquisition schema.
        obs = Observation(
            oid,
            {"s0": domain},
            [
                ObservationBlock(
                    "q0",
                    "scalar field",
                    "normalized",
                    "response",
                    "s0",
                    (),
                    field,
                )
            ],
        )
        truth = GroundTruth(
            oid,
            model_id,
            graph,
            dict(parameters),
            provenance,
            {"q0": "T" if model_id == "M03" else "u"},
        )
        dataset.observations.append(obs)
        dataset.truth.append(truth)
        return obs, truth

    def pair(before, after, category, target, mechanism, settings, pairing):
        pid = opaque("p")
        dataset.pairs.append(Pair(pid, before.id, after.id))
        dataset.interventions.append(
            Intervention(pid, category, target, mechanism, settings, pairing)
        )

    for realization in range(2):
        initial = np.array([1.0, 0.32, -0.23]) + rng.uniform(-0.08, 0.08, 3)
        c, gamma = 0.85 + realization * 0.12, 0.18 + realization * 0.11
        alpha, beta = 0.035 + realization * 0.018, 0.12 + realization * 0.15
        provenance = dict(
            realization=realization,
            modes=[list(k) for k in MODES],
            initial_amplitudes=initial.tolist(),
            boundary="zero Dirichlet",
            source="Membrane-and-temperature-dissipation/src/models.py",
            initial_velocity="zero for wave equations",
        )

        def clean(mid, params, reduced=False):
            graph = pilot_graph(mid, reduced)
            field, exact_error = _clean_field(
                modal, mid, modes, initial, coordinates, params
            )
            residual = equation_residual(graph, field, params, coordinates)
            require(
                exact_error < 2e-8 and residual < 0.003,
                "Pilot fails governing equation check",
            )
            rec = record(
                field, mid, graph, params, {**provenance, "kind": "generated"}
            )
            checks.append(
                dict(
                    observation_id=rec[0].id,
                    model=mid,
                    reduced=reduced,
                    analytical_relative_l2=exact_error,
                    finite_difference_relative_residual=residual,
                )
            )
            return rec

        wave = clean("M01", {"c": c})
        membrane = clean("M02", {"c": c, "gamma": gamma})
        heat = clean("M03", {"alpha": alpha, "beta": beta})
        pure_heat = clean("M03", {"alpha": alpha}, reduced=True)
        matched = dict(
            same_initial_field=True,
            same_boundary=True,
            same_coordinates=True,
            noise="none",
        )
        pair(
            membrane[0],
            wave[0],
            "structural",
            "gamma",
            "set",
            {"value": 0.0},
            matched,
        )
        pair(
            heat[0],
            pure_heat[0],
            "structural",
            "beta",
            "set",
            {"value": 0.0},
            matched,
        )
        if realization == 0:
            faster = clean("M01", {"c": 1.15})
            pair(
                wave[0],
                faster[0],
                "parameter",
                "c",
                "set",
                {"value": 1.15},
                matched,
            )

        for obs, truth in (wave, membrane, heat):
            field = obs.blocks[0].values
            seed = int(rng.integers(2**31))
            prng = np.random.default_rng(seed)
            if realization == 0:
                if truth.model_id == "M03":
                    perturbed = sensor_shuffle(
                        field.reshape(len(coordinates[0]), -1), 5, prng
                    )
                    perturbed = perturbed.reshape(field.shape)
                    policy = (
                        "independent temporal permutation per spatial sample"
                    )
                else:
                    perturbed = snapshot_shuffle(field, 5, prng)
                    policy = "whole spatial snapshots"
                mechanism, settings = (
                    "shuffle",
                    {"window": 5, "policy": policy, "seed": seed},
                )
            else:
                sigma = 0.01 * float(np.max(np.abs(field)))
                perturbed = field + prng.normal(0, sigma, field.shape)
                mechanism, settings = (
                    "add_noise",
                    {"sigma": sigma, "seed": seed},
                )
            modified, _ = record(
                perturbed,
                truth.model_id,
                truth.graph,
                truth.parameters,
                {
                    **provenance,
                    "kind": "measurement_perturbation",
                    "reference": obs.id,
                    "mechanism": mechanism,
                },
            )
            pair(
                obs,
                modified,
                "observation",
                "q0",
                mechanism,
                settings,
                {
                    **matched,
                    "noise": "measurement transform of reference",
                    "same_physical_trajectory": True,
                },
            )

    # No model grouping or class-bearing filenames in the public archive.
    rng.shuffle(dataset.observations)
    rng.shuffle(dataset.pairs)
    dataset.validate()
    return dataset, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset, checks = build_pilots()
    dataset.save(args.output)
    report = dict(
        observations=len(dataset.observations),
        pairs=len(dataset.pairs),
        clean_equations_checked=len(checks),
        checks=checks,
    )
    with (args.output / "private_validation.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(
        f"Saved {len(dataset.observations)} observations, {len(dataset.pairs)} pairs"
    )
    print(
        f"Maximum analytical relative L2: {max(c['analytical_relative_l2'] for c in checks):.3e}"
    )
    print(
        f"Maximum finite-difference equation residual: "
        f"{max(c['finite_difference_relative_residual'] for c in checks):.3e}"
    )


if __name__ == "__main__":
    main()
