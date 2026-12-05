"""Small coupled-system fixtures, not a training dataset."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import ExpressionDAG, require
from src.observations import Domain, Observation, ObservationBlock
from src.physics.dependencies import local_solver_root
from src.physics.pilots import (
    AXES,
    SOURCE_ROOT,
    _difference,
    _load_file,
    generators,
)

SPATIAL = AXES[1:]


def coupled_graph(model):
    g = ExpressionDAG(AXES)
    op = g.operation

    def field(name, shape=()):
        return g.symbol(name, shape=shape, depends_on=AXES)

    def param(name, deps=()):
        return g.symbol(name, "parameter", depends_on=deps)

    def dt(a):
        return op("differentiate", a, axis="t", order=1)

    def div(a):
        return op("divergence", a, axes=SPATIAL)

    def grad(a):
        return op("gradient", a, axes=SPATIAL)

    def neg(a):
        return op("negate", a)

    if model in {"M04", "M05"}:
        p, v = field("p"), field("v", (2,))
        rho, K = param("rho", SPATIAL), param("K", SPATIAL)
        if model == "M05":
            t = g.symbol("t", "variable")
            eps, f, phase = (
                param(name) for name in ("epsilon", "frequency", "phase")
            )
            one, two, pi = (g.constant(x) for x in (1, 2, "pi"))
            angle = op("add", op("multiply", two, pi, f, t), phase)
            b = op("add", one, op("multiply", eps, op("sin", angle)))
            # Keep b shared between the material and pressure-source branches.
            rhs = op(
                "subtract",
                neg(op("multiply", op("divide", K, b), div(v))),
                op("multiply", op("divide", dt(b), b), p),
            )
        else:
            rhs = neg(op("multiply", K, div(v)))
        g.equation(dt(p), rhs)
        g.equation(dt(v), neg(op("divide", grad(p), rho)))
    elif model in {"M06", "M15"}:
        rho, m, E = field("rho"), field("m", (2,)), field("E")
        gamma = param("gamma")
        v = op("divide", m, rho)
        internal = E
        if model == "M06":
            internal = op(
                "subtract",
                E,
                op(
                    "divide",
                    op("dot", m, m),
                    op("multiply", g.constant(2), rho),
                ),
            )
        p = op("multiply", op("subtract", gamma, g.constant(1)), internal)
        stress = op(
            "add",
            op("outer", m, v),
            op("scale", p, op("identity", dimension=2)),
        )
        energy_flux = op("scale", op("add", E, p), v)
        for a, flux in ((rho, m), (m, stress), (E, energy_flux)):
            g.equation(dt(a), neg(div(flux)))
    else:
        raise ValueError(model)
    return g


def reference_modules():
    root = local_solver_root(SOURCE_ROOT)
    old = sys.modules.get("solver")
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        sys.modules["solver"] = _load_file(
            root / "lab1/solver.py", "_lab4_acoustics"
        )
        modulation = _load_file(
            root / "lab1/compressibility.py", "_lab4_modulation"
        )
        euler = _load_file(
            root / "euler-quadrants-lab/src/euler_lab/solver.py", "_lab4_euler"
        )
        control = _load_file(
            root / "euler-quadrants-lab/src/graph_lab/control_solver.py",
            "_lab4_euler_control",
        )
    finally:
        sys.dont_write_bytecode = bytecode
        if old is None:
            sys.modules.pop("solver", None)
        else:
            sys.modules["solver"] = old
    return modulation, euler, control


def coordinates(n=32):
    x = (np.arange(n) + 0.5) / n
    return np.linspace(0, 0.12, 25), x, x.copy()


def spatial_parameter(value, axes):
    support = Domain(
        "grid", SPATIAL, ("normalized",) * 2, axes[1:], location="cell_center"
    )
    return {"support": support.to_dict(), "values": value.tolist()}


def acoustics(model, axes, material_scale=1.0, epsilon=0.18, uniform=False):
    """Reference PyClaw when installed; explicit periodic fallback otherwise."""
    modulation, _, _ = reference_modules()
    t, x, y = axes
    X, Y = np.meshgrid(2 * np.pi * x, 2 * np.pi * y, indexing="ij")
    rho = 1.0 + 0.15 * np.cos(X) * np.sin(Y)
    K = material_scale * (1.0 + 0.12 * np.sin(X + Y))
    p0 = 0.7 + 0.2 * np.cos(X) + 0.12 * np.sin(Y)
    v0 = np.stack((0.08 * np.sin(Y), 0.06 * np.cos(X + Y)), axis=-1)
    if uniform:
        p0, v0 = np.ones_like(p0), np.zeros_like(v0)
    eps = epsilon if model == "M05" else 0.0
    f, phase = 1.3, 0.2
    solver = modulation.ModulatedCompressibilitySolver(
        grid=p0.shape,
        bounds=(0.0, 1.0, 0.0, 1.0),
        boundary_conditions=((2, 2), (2, 2)),
        amplitude=eps,
        frequency=f,
        phase=phase,
    )
    if importlib.util.find_spec("clawpack") is not None:
        result = solver.solve(
            p0,
            v0[..., 0],
            v0[..., 1],
            rho,
            K,
            t_range=(t[0], t[-1]),
            save_times=t,
        )
        p, v = result["p"], np.stack((result["u"], result["v"]), axis=-1)
        backend = "original PyClaw"
    else:

        def derivative(a, axis):
            grid = axes[axis + 1]
            k = 2 * np.pi * np.fft.fftfreq(len(grid), d=grid[1] - grid[0])
            shape = [1] * a.ndim
            shape[axis] = k.size
            return np.fft.ifft(
                1j * k.reshape(shape) * np.fft.fft(a, axis=axis), axis=axis
            ).real

        def rhs(time, flat):
            p, u, v = flat.reshape(3, *p0.shape)
            b, rate = solver.modulation(time), solver.modulation_rate(time)
            return np.stack(
                (
                    -K / b * (derivative(u, 0) + derivative(v, 1))
                    - rate / b * p,
                    -derivative(p, 0) / rho,
                    -derivative(p, 1) / rho,
                )
            ).ravel()

        result = solve_ivp(
            rhs,
            (t[0], t[-1]),
            np.stack((p0, v0[..., 0], v0[..., 1])).ravel(),
            t_eval=t,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
        )
        require(result.success, result.message)
        q = result.y.T.reshape(len(t), 3, *p0.shape)
        p, v = q[:, 0], np.moveaxis(q[:, 1:], 1, -1)
        backend = (
            "SciPy spectral periodic fallback; original modulation functions"
        )
    params = {
        "rho": spatial_parameter(rho, axes),
        "K": spatial_parameter(K, axes),
    }
    if model == "M05":
        params.update(epsilon=eps, frequency=f, phase=phase)
    return {"p": p, "v": v}, params, backend


def euler_fields(model, axes, gamma=1.4):
    _, euler, control = reference_modules()
    t, x, y = axes
    X, Y = np.meshgrid(2 * np.pi * x, 2 * np.pi * y, indexing="ij")
    # Smooth planar state, nonzero kinetic energy, matched primitive ICs.
    initial = np.stack(
        (
            1 + 0.10 * np.sin(X) * np.cos(Y),
            0.22 + 0.06 * np.sin(Y),
            0.14 + 0.04 * np.cos(X),
            np.zeros_like(X),
            1 + 0.12 * np.cos(X + Y),
        ),
        axis=-1,
    )[:, :, None, :]
    spacing = (x[1] - x[0], y[1] - y[0], 1.0)
    if model == "M06":
        primitive = euler.EulerSolver(gamma=gamma).solve(initial, t, spacing)
        state = euler.primitive_to_conservative(primitive, gamma)
        backend = "original EulerSolver"
    else:
        state = control.solve_pressure_control(initial, t, spacing, gamma)
        backend = "original solve_pressure_control"
    require(np.max(np.abs(state[..., 3])) < 1e-14, "Nonplanar momentum")
    q = state[:, :, :, 0, :]
    return (
        {"rho": q[..., 0], "m": q[..., 1:3], "E": q[..., 4]},
        {"gamma": gamma},
        backend,
    )


def grid_values(graph, fields, parameters, axes):
    """Independent sampling of mathematical DAG; fourth-order differences."""
    names = graph.coordinates
    shape = tuple(map(len, axes))
    values = []

    def diff(a, axis, order=1):
        j = names.index(axis)
        return _difference(a, j, axes[j][1] - axes[j][0], order)

    def lift(a, rank):
        return a[(...,) + (None,) * rank]

    for node in graph.nodes:
        if node.kind == "field":
            v = fields[node.name]
        elif node.kind == "parameter":
            p = parameters[node.name]
            if isinstance(p, dict):
                support = Domain.from_dict(p["support"])
                require(
                    all(
                        np.array_equal(a, axes[names.index(name)])
                        for name, a in zip(support.axes, support.coordinates)
                    ),
                    "Parameter support differs from evaluation grid",
                )
                v = np.asarray(p["values"]).reshape(
                    tuple(
                        shape[i] if a in node.depends_on else 1
                        for i, a in enumerate(names)
                    )
                    + node.shape
                )
            else:
                v = p
        elif node.kind == "constant":
            v = np.pi if node.value == "pi" else node.value
        elif node.kind == "variable":
            j = names.index(node.name)
            v = axes[j].reshape(
                tuple(shape[i] if i == j else 1 for i in range(len(names)))
            )
        else:
            a = [values[j] for j in node.args]
            op = node.op
            if op == "differentiate":
                v = diff(a[0], node.attrs["axis"], node.attrs["order"])
            elif op == "gradient":
                v = np.stack(
                    [diff(a[0], x) for x in node.attrs["axes"]], axis=-1
                )
            elif op == "laplacian":
                v = sum(diff(a[0], x, 2) for x in node.attrs["axes"])
            elif op == "curl":
                spatial = node.attrs["axes"]
                v = np.stack(
                    [
                        diff(a[0][..., (i + 2) % 3], spatial[(i + 1) % 3])
                        - diff(a[0][..., (i + 1) % 3], spatial[(i + 2) % 3])
                        for i in range(3)
                    ],
                    axis=-1,
                )
            elif op == "divergence":
                v = sum(
                    diff(a[0][..., j], x)
                    for j, x in enumerate(node.attrs["axes"])
                )
            elif op == "multiply":
                v = a[0]
                for term in a[1:]:
                    v = v * term
            elif op == "add":
                v = sum(a[1:], a[0])
            elif op == "subtract":
                v = a[0] - a[1]
            elif op == "divide":
                v = a[0] / lift(a[1], len(node.shape))
            elif op == "scale":
                v = lift(a[0], len(node.shape)) * a[1]
            elif op == "negate":
                v = -a[0]
            elif op == "sin":
                v = np.sin(a[0])
            elif op == "dot":
                v = np.sum(a[0] * a[1], axis=-1)
            elif op == "outer":
                v = a[0][..., :, None] * a[1][..., None, :]
            elif op == "matmul":
                v = (
                    np.einsum("...ij,...j->...i", *a)
                    if len(node.shape) == 1
                    else np.matmul(*a)
                )
            elif op == "identity":
                v = np.eye(node.attrs["dimension"])
            else:
                raise ValueError(op)
        values.append(np.broadcast_to(v, shape + node.shape))
    return values


def residuals(graph, fields, params, axes):
    values = grid_values(graph, fields, params, axes)
    # Exclude outflow boundary and temporal stencil margins.
    interior = (slice(2, -2), slice(4, -4), slice(4, -4))
    result = []
    for left, right in graph.equations:
        a, b = values[left][interior], values[right][interior]
        result.append(
            float(
                np.linalg.norm(a - b)
                / max(np.linalg.norm(a), np.linalg.norm(b), 1e-15)
            )
        )
    return result


def euler_step_error(model, gamma=1.4):
    """One independent finite-volume update using fluxes reconstructed from the DAG."""
    axes = (np.array([0.0, 1e-4]), *coordinates()[1:])
    fields, params, _ = euler_fields(model, axes, gamma)
    g = coupled_graph(model)
    values = grid_values(g, fields, params, axes)
    fluxes = []
    for _, rhs in g.equations:
        divergence = g.nodes[rhs].args[0]
        fluxes.append(values[g.nodes[divergence].args[0]][0])
    state = np.concatenate(
        (fields["rho"][..., None], fields["m"], fields["E"][..., None]), axis=-1
    )
    q = state[0]
    rho, m, E = q[..., 0], q[..., 1:3], q[..., 3]
    p = (gamma - 1) * (
        E - 0.5 * np.sum(m * m, axis=-1) / rho if model == "M06" else E
    )
    require(np.min(p) > 0 and np.min(rho) > 0, "Nonphysical initial state")
    change = np.zeros_like(q)
    for axis in range(2):
        f = np.concatenate(
            (
                fluxes[0][..., axis, None],
                fluxes[1][..., axis],
                fluxes[2][..., axis, None],
            ),
            axis=-1,
        )
        u = m[..., axis] / rho
        speed = (
            np.abs(u) + np.sqrt(gamma * p / rho)
            if model == "M06"
            else (gamma + 1) / 2 * np.abs(u)
            + np.sqrt(((gamma - 1) * u / 2) ** 2 + gamma * p / rho)
        )

        def faces(a):
            padded = np.concatenate(
                (np.take(a, [0], axis=axis), a, np.take(a, [-1], axis=axis)),
                axis=axis,
            )
            return (
                np.take(padded, np.arange(q.shape[axis] + 1), axis=axis),
                np.take(padded, np.arange(1, q.shape[axis] + 2), axis=axis),
            )

        left_state, r = faces(q)
        fl, fr = faces(f)
        sl, sr = faces(speed)
        flux = (fl + fr - np.maximum(sl, sr)[..., None] * (r - left_state)) / 2
        change -= np.diff(flux, axis=axis) / (
            axes[axis + 1][1] - axes[axis + 1][0]
        )
    expected = axes[0][1] * change
    actual = state[1] - state[0]
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def numerical_checks():
    """Refinement, source-only exact solution, and conservative one-step oracle."""
    convergence = {}
    for model in ("M04", "M05", "M06", "M15"):
        generate = acoustics if model in {"M04", "M05"} else euler_fields
        errors = []
        for n in (24, 48):
            axes = coordinates(n)
            fields, params, backend = generate(model, axes)
            errors.append(residuals(coupled_graph(model), fields, params, axes))
        require(
            np.all(np.asarray(errors[1]) < 0.8 * np.asarray(errors[0])),
            f"Residuals do not improve on refinement ({model})",
        )
        convergence[model] = dict(
            coarse=errors[0], fine=errors[1], grids=[24, 48]
        )
    axes = coordinates()
    fields, params, backend = acoustics("M05", axes, uniform=True)
    b = 1 + params["epsilon"] * np.sin(
        2 * np.pi * params["frequency"] * axes[0] + params["phase"]
    )
    exact = b[0] / b[:, None, None]
    uniform_error = float(np.max(np.abs(fields["p"] - exact)))
    require(
        uniform_error < 1e-7 and np.max(np.abs(fields["v"])) < 1e-10,
        "Modulated uniform-pressure oracle failed",
    )
    ordinary, _, _ = acoustics("M04", axes)
    zero, _, _ = acoustics("M05", axes, epsilon=0.0)
    zero_error = max(
        float(np.max(np.abs(ordinary[k] - zero[k]))) for k in ordinary
    )
    require(
        zero_error < 1e-12, "Zero modulation differs from ordinary acoustics"
    )
    steps = {model: euler_step_error(model) for model in ("M06", "M15")}
    require(
        max(steps.values()) < 1e-8,
        "Euler finite-volume update disagrees with graph fluxes",
    )
    return dict(
        refinement=convergence,
        uniform_pressure_max_error=uniform_error,
        zero_modulation_max_error=zero_error,
        euler_one_step_relative_error=steps,
    )


def build_coupled():
    axes = coordinates()
    domain = Domain(
        "grid", AXES, ("normalized",) * 3, axes, location="cell_center"
    )
    dataset = Dataset([], [], [], [])
    rng = np.random.default_rng(41226)
    _, _, shuffle = generators()
    checks = []

    def opaque(prefix):
        return f"{prefix}-{rng.bytes(8).hex()}"

    def record(model, fields, params, provenance):
        oid = opaque("o")
        blocks, bindings = [], {}
        for i, (name, values) in enumerate(fields.items()):
            qid = f"q{i}"
            shape = values.shape[3:]
            blocks.append(
                ObservationBlock(
                    qid,
                    "vector field" if shape else "scalar field",
                    "normalized",
                    "response",
                    "s0",
                    shape,
                    values,
                )
            )
            bindings[qid] = name
        obs = Observation(oid, {"s0": domain}, blocks)
        truth = GroundTruth(
            oid, model, coupled_graph(model), params, provenance, bindings
        )
        dataset.observations.append(obs)
        dataset.truth.append(truth)
        return obs, truth

    def clean(model, **kwargs):
        generate = acoustics if model in {"M04", "M05"} else euler_fields
        fields, params, backend = generate(model, axes, **kwargs)
        obs, truth = record(
            model,
            fields,
            params,
            dict(
                backend=backend,
                settings=kwargs,
                boundary="periodic" if generate is acoustics else "outflow",
                initial="analytic smooth fixture in coupled.py",
                kind="generated",
            ),
        )
        error = residuals(truth.graph, fields, params, axes)
        limit = 0.003 if "fallback" in backend else 0.45
        require(
            max(error) < limit, f"Excessive equation residual: {model} {error}"
        )
        checks.append(
            dict(
                observation_id=obs.id,
                model=model,
                backend=backend,
                relative_residuals=error,
            )
        )
        return obs, truth

    def pair(base, changed, category, target, mechanism, settings, **matching):
        pid = opaque("p")
        dataset.pairs.append(Pair(pid, base[0].id, changed[0].id))
        dataset.interventions.append(
            Intervention(
                pid,
                category,
                target,
                mechanism,
                settings,
                dict(same_coordinates=True, same_boundary=True, **matching),
            )
        )

    ordinary, modulated = clean("M04"), clean("M05")
    pair(
        modulated,
        ordinary,
        "structural",
        "epsilon",
        "set",
        {"value": 0.0},
        same_initial_fields=True,
    )
    pair(
        ordinary,
        clean("M04", material_scale=1.2),
        "parameter",
        "K",
        "scale",
        {"factor": 1.2},
        same_initial_fields=True,
    )
    pair(
        modulated,
        clean("M05", epsilon=0.30),
        "parameter",
        "epsilon",
        "set",
        {"value": 0.30},
        same_initial_fields=True,
    )
    standard, control = clean("M06"), clean("M15")
    pair(
        standard,
        control,
        "structural",
        "pressure_closure",
        "replace",
        {"closure": "(gamma-1)*E"},
        same_initial_primitive=True,
        same_initial_conservative_energy=False,
    )
    pair(
        standard,
        clean("M06", gamma=1.55),
        "parameter",
        "gamma",
        "set",
        {"value": 1.55},
        same_initial_primitive=True,
        same_initial_conservative_energy=False,
    )
    pair(
        control,
        clean("M15", gamma=1.55),
        "parameter",
        "gamma",
        "set",
        {"value": 1.55},
        same_initial_primitive=True,
        same_initial_conservative_energy=False,
    )
    for base in (ordinary, modulated, standard, control):
        obs, truth = base
        for mechanism in ("add_noise", "shuffle"):
            seed = int(rng.integers(2**31))
            prng = np.random.default_rng(seed)
            fields = {
                truth.field_bindings[b.quantity_id]: b.values
                for b in obs.blocks
            }
            if mechanism == "shuffle":
                order = shuffle(np.arange(len(axes[0])), 5, prng)
                modified = {name: a[order] for name, a in fields.items()}
                settings = {
                    "window": 5,
                    "seed": seed,
                    "policy": "joint snapshot permutation",
                }
            else:
                modified = {
                    name: a
                    + prng.normal(0, 0.01 * np.sqrt(np.mean(a * a)), a.shape)
                    for name, a in fields.items()
                }
                settings = {
                    "relative_rms": 0.01,
                    "seed": seed,
                    "policy": "per-block Gaussian",
                }
            changed = record(
                truth.model_id,
                modified,
                truth.parameters,
                {
                    **truth.provenance,
                    "kind": "measurement_perturbation",
                    "reference": obs.id,
                },
            )
            pair(
                base,
                changed,
                "observation",
                "all_observed",
                mechanism,
                settings,
                same_physical_trajectory=True,
            )
    rng.shuffle(dataset.observations)
    rng.shuffle(dataset.pairs)
    dataset.validate()
    return dataset, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, checks = build_coupled()
    numerical = numerical_checks()
    data.save(args.output)
    loaded = Dataset.load(args.output)
    require(
        loaded.public_dict() == data.public_dict()
        and loaded.private_dict() == data.private_dict(),
        "Round trip changed records",
    )
    report = dict(
        observations=len(data.observations),
        pairs=len(data.pairs),
        checks=checks,
        numerical=numerical,
        roundtrip="exact",
    )
    with (args.output / "private_validation.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
