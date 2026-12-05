"""Small constrained PDE fixtures: unforced planar Navier–Stokes and Maxwell."""

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import ExpressionDAG, require
from src.observations import Domain, Observation, ObservationBlock
from src.physics.coupled import grid_values
from src.physics.dependencies import local_solver_root
from src.physics.pilots import (
    SOURCE_ROOT,
    _difference,
    _load_file,
    generators,
)

NS_SOURCE = local_solver_root(SOURCE_ROOT) / "NavieStocks_project"
EM_SOURCE = local_solver_root(SOURCE_ROOT) / "maxwell/analytic_benchmark.py"


def constrained_graph(model):
    axes = ("t", "x", "y") if model == "M07" else ("t", "x", "y", "z")
    g = ExpressionDAG(axes)
    op = g.operation
    spatial = axes[1:]

    def dt(a):
        return op("differentiate", a, axis="t", order=1)

    def div(a):
        return op("divergence", a, axes=spatial)

    if model == "M07":
        u = g.symbol("u", shape=(2,), depends_on=axes)
        p = g.symbol("p", depends_on=axes)
        nu = g.symbol("nu", "parameter")
        convection = op("matmul", op("gradient", u, axes=spatial), u)
        pressure = op("gradient", p, axes=spatial)
        diffusion = op("scale", nu, op("laplacian", u, axes=spatial))
        g.equation(
            dt(u),
            op("subtract", op("subtract", diffusion, convection), pressure),
        )
        g.equation(div(u), g.constant(0))
    elif model == "M08":
        e, h = (
            g.symbol(name, shape=(3,), depends_on=axes) for name in ("e", "h")
        )
        c, eps, mu = (
            g.symbol(name, "parameter") for name in ("c", "epsilon_r", "mu_r")
        )

        def curl(a):
            return op("curl", a, axes=spatial)

        g.equation(dt(e), op("scale", op("divide", c, eps), curl(h)))
        g.equation(
            dt(h), op("negate", op("scale", op("divide", c, mu), curl(e)))
        )
        zero = g.constant(0)
        g.equation(div(e), zero)
        g.equation(div(h), zero)
    else:
        raise ValueError(model)
    return g


def ns_coordinates(n=40, nt=21):
    space = np.arange(n) * 2 * np.pi / n
    return np.linspace(0.0, 0.5, nt), space, space.copy()


def ns_fields(axes, nu=0.08, case="multimode"):
    """Reuse the original analytical or spectral unforced generator."""
    t, x, y = axes
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if case == "taylor_green":
            data = _load_file(NS_SOURCE / "data_PDEload.py", "_lab4_ns_data")
            result = data.load_taylor_green(
                n_points=len(x),
                n_time=len(t),
                T=t[-1],
                nu=nu,
                n_observations=0,
                noise_level=0.0,
            )
            # The loader stores (t,y,x); its reported omega has opposite sign.
            u = np.stack(
                [result[k].transpose(0, 2, 1) for k in ("u", "v")], axis=-1
            )
            source = "NavieStocks_project/data_PDEload.py:load_taylor_green"
        elif case == "multimode":
            solver = _load_file(
                NS_SOURCE / "all_solvers.py", "_lab4_ns_spectral"
            )
            X, Y = np.meshgrid(x, y, indexing="ij")
            # The solver's omega argument is Laplacian(psi) = minus physical curl.
            # Different Fourier radii permit genuinely nonlinear transport.
            omega0 = (
                -2 * 0.65 * np.cos(X) * np.cos(Y)
                - 5 * 0.20 * np.sin(2 * X + Y)
                - 5 * 0.18 * np.cos(X - 2 * Y)
            )
            result = solver.solve_scipy(x, y, t, omega0, nu)
            u = np.stack([result[k] for k in ("u", "v")], axis=-1)
            source = "NavieStocks_project/all_solvers.py:solve_scipy"
        else:
            raise ValueError(case)
    finally:
        sys.dont_write_bytecode = previous
    require(
        u.shape == (*map(len, axes), 2) and np.isfinite(u).all(),
        "Invalid Navier–Stokes trajectory",
    )
    return {"u": u}, {"nu": nu}, source


def ns_pressure(u, axes):
    """Reconstruct zero-mean kinematic pressure independently from div momentum.

    Delta p = -partial_i partial_j (u_i u_j), periodic spatial boundaries.
    This is a private diagnostic field, not a measurement or a graph parameter.
    """
    k = [2 * np.pi * np.fft.fftfreq(len(a), d=a[1] - a[0]) for a in axes[1:]]
    kx, ky = np.meshgrid(*k, indexing="ij")
    k2 = kx * kx + ky * ky
    k2[0, 0] = 1.0
    p_hat = sum(
        a * b * np.fft.fft2(u[..., i] * u[..., j], axes=(1, 2))
        for i, a in enumerate((kx, ky))
        for j, b in enumerate((kx, ky))
    )
    p_hat = -p_hat / k2
    p_hat[:, 0, 0] = 0.0
    return np.fft.ifft2(p_hat, axes=(1, 2)).real


def maxwell_reference():
    """Load the original dependency-free analytic function, not the FDTD runner.

    The source module imports optional fdtd at top level, although plane_waves
    does not use it. Select only its three self-contained declarations.
    """
    tree = ast.parse(EM_SOURCE.read_text(), filename=str(EM_SOURCE))
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"C", "MODES"}
        )
        or (isinstance(node, ast.FunctionDef) and node.name == "plane_waves")
    ]
    require(len(nodes) == 3, "Analytical reference declarations changed")
    namespace = {"np": np}
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), str(EM_SOURCE), "exec"
        ),
        namespace,
    )
    return namespace["plane_waves"], namespace["C"]


def em_coordinates(n=12, nt=13):
    _, c = maxwell_reference()
    length = 0.03
    x = np.arange(n) * length / n
    return np.linspace(0.0, 0.30 * length / c, nt), x, x.copy(), x.copy()


def maxwell_fields(axes, epsilon=4.0, initial_epsilon=4.0):
    """Counterpropagating superposition of the original analytical modes.

    Hold both initial electric and magnetic fields fixed under epsilon changes.
    Both waves solve the target medium; reversing time also reverses h.
    """
    waves, c = maxwell_reference()
    t, *space = axes
    points = np.stack(np.meshgrid(*space, indexing="ij"), axis=-1)
    length = len(space[0]) * (space[0][1] - space[0][0])
    ratio = np.sqrt(initial_epsilon / epsilon)
    a, b = (1 + ratio) / 2, (1 - ratio) / 2
    electric, magnetic = [], []
    for time in t:
        e1, h1 = waves(points, time, epsilon, length)
        e2, h2 = waves(points, -time, epsilon, length)
        electric.append(a * e1 + b * e2)
        magnetic.append(a * h1 - b * h2)
    return (
        {"e": np.asarray(electric), "h": np.asarray(magnetic)},
        {"c": c, "epsilon_r": epsilon, "mu_r": 1.0},
        "maxwell/analytic_benchmark.py:plane_waves",
    )


def rms(a):
    return float(np.sqrt(np.mean(a * a)))


def relative(a, b):
    return rms(a - b) / max(rms(a), rms(b), 1e-30)


def diagnostics(model, fields, params, axes):
    """Independent finite differences, with scale-aware constraint residuals."""
    g = constrained_graph(model)
    fields = dict(fields)
    if model == "M07":
        fields["p"] = ns_pressure(fields["u"], axes)
    values = grid_values(g, fields, params, axes)
    # Spatial grids are periodic, so only temporal derivative edges are removed.
    inside = slice(2, -2)
    evolution = 1 if model == "M07" else 2
    errors = [
        relative(values[left][inside], values[r][inside])
        for left, r in g.equations[:evolution]
    ]
    constraints = []
    for left, r in g.equations[evolution:]:
        field = values[g.nodes[left].args[0]]
        gradient = np.stack(
            [
                _difference(field, i, axes[i][1] - axes[i][0], 1)
                for i in range(1, len(axes))
            ],
            axis=-1,
        )
        constraints.append(
            rms(values[left] - values[r]) / max(rms(gradient), 1e-30)
        )
    result = dict(
        evolution_relative_residuals=errors,
        divergence_relative_residuals=constraints,
    )
    if model == "M07":
        u = fields["u"]

        def d(a, j, order=1):
            return _difference(a, j, axes[j][1] - axes[j][0], order)

        omega = d(u[..., 1], 1) - d(u[..., 0], 2)
        transport = u[..., 0] * d(omega, 1) + u[..., 1] * d(omega, 2)
        diffusion = params["nu"] * (d(omega, 1, 2) + d(omega, 2, 2))
        # Pressure-free check guards against hiding errors in pressure recovery.
        result["vorticity_relative_residual"] = relative(
            d(omega, 0)[inside], (diffusion - transport)[inside]
        )
        result["vorticity_transport_rms"] = rms(transport)
        result["pressure_gradient_rms"] = rms(
            np.stack((d(fields["p"], 1), d(fields["p"], 2)), axis=-1)
        )
    else:
        energy = np.mean(
            params["epsilon_r"] * np.sum(fields["e"] ** 2, axis=-1)
            + params["mu_r"] * np.sum(fields["h"] ** 2, axis=-1),
            axis=(1, 2, 3),
        )
        result["relative_energy_drift"] = float(
            np.max(np.abs(energy / energy[0] - 1))
        )
    return result


def build_constrained():
    data = Dataset([], [], [], [])
    rng = np.random.default_rng(7408)
    _, _, shuffle = generators()
    checks = []

    def opaque(prefix):
        return f"{prefix}-{rng.bytes(8).hex()}"

    def record(model, fields, params, axes, provenance):
        g = constrained_graph(model)
        units = (
            ("normalized",) * len(axes)
            if model == "M07"
            else ("s", "m", "m", "m")
        )
        domain = Domain("grid", g.coordinates, units, axes)
        blocks, bindings = [], {}
        for i, (name, value) in enumerate(fields.items()):
            qid = f"q{i}"
            blocks.append(
                ObservationBlock(
                    qid,
                    "vector field",
                    "normalized",
                    "response",
                    "s0",
                    (value.shape[-1],),
                    value,
                )
            )
            bindings[qid] = name
        obs = Observation(opaque("o"), {"s0": domain}, blocks)
        truth = GroundTruth(obs.id, model, g, params, provenance, bindings)
        data.observations.append(obs)
        data.truth.append(truth)
        return obs, truth

    def clean(model, **kwargs):
        axes = ns_coordinates() if model == "M07" else em_coordinates()
        fields, params, source = (
            ns_fields if model == "M07" else maxwell_fields
        )(axes, **kwargs)
        provenance = dict(
            kind="generated",
            source=source,
            settings=kwargs,
            boundary="periodic",
            sampling="collocated point samples",
        )
        if model == "M07":
            provenance.update(
                pressure="unobserved; kinematic, zero mean; reconstructed by ns_pressure",
                forcing="none",
            )
        else:
            provenance.update(
                normalization="e=sqrt(epsilon0)*E; h=sqrt(mu0)*H",
                sources="none",
                medium="homogeneous lossless",
                permeability=1.0,
            )
        result = record(model, fields, params, axes, provenance)
        metrics = diagnostics(model, fields, params, axes)
        require(
            max(metrics["evolution_relative_residuals"]) < 0.02
            and max(metrics["divergence_relative_residuals"]) < 0.005,
            f"Equation or constraint check failed: {model} {metrics}",
        )
        checks.append(dict(observation_id=result[0].id, model=model, **metrics))
        return result

    def pair(base, changed, category, target, mechanism, settings, **matching):
        pid = opaque("p")
        data.pairs.append(Pair(pid, base[0].id, changed[0].id))
        data.interventions.append(
            Intervention(
                pid,
                category,
                target,
                mechanism,
                settings,
                dict(same_coordinates=True, same_boundary=True, **matching),
            )
        )

    bases = []
    for case in ("taylor_green", "multimode"):
        base = clean("M07", case=case, nu=0.08)
        changed = clean("M07", case=case, nu=0.13)
        pair(
            base,
            changed,
            "parameter",
            "nu",
            "set",
            {"value": 0.13},
            same_initial_fields=True,
        )
        bases.append(base)
    base = clean("M08", epsilon=4.0)
    changed = clean("M08", epsilon=6.0)
    pair(
        base,
        changed,
        "parameter",
        "epsilon_r",
        "set",
        {"value": 6.0},
        same_initial_fields=True,
        same_initial_electric=True,
        same_initial_magnetic=True,
    )
    bases.append(base)
    for obs, truth in bases:
        axes = obs.supports["s0"].coordinates
        fields = {
            truth.field_bindings[b.quantity_id]: b.values for b in obs.blocks
        }
        for mechanism in ("add_noise", "shuffle"):
            seed = int(rng.integers(2**31))
            prng = np.random.default_rng(seed)
            if mechanism == "shuffle":
                order = shuffle(np.arange(len(axes[0])), 5, prng)
                modified = {name: a[order] for name, a in fields.items()}
                settings = dict(
                    window=5, seed=seed, policy="joint snapshot permutation"
                )
            else:
                modified = {
                    name: a + prng.normal(0, 0.01 * rms(a), a.shape)
                    for name, a in fields.items()
                }
                settings = dict(
                    relative_rms=0.01, seed=seed, policy="per-block Gaussian"
                )
            changed = record(
                truth.model_id,
                modified,
                truth.parameters,
                axes,
                {
                    **truth.provenance,
                    "kind": "measurement_perturbation",
                    "reference": obs.id,
                },
            )
            pair(
                (obs, truth),
                changed,
                "observation",
                "all_observed",
                mechanism,
                settings,
                same_physical_trajectory=True,
            )
    rng.shuffle(data.observations)
    rng.shuffle(data.pairs)
    data.validate()
    return data, checks


def numerical_checks():
    results = {}
    for model, case in (
        ("M07", "taylor_green"),
        ("M07", "multimode"),
        ("M08", "plane_waves"),
    ):
        entries = []
        for n in (24, 48) if model == "M07" else (12, 24):
            axes = (
                ns_coordinates(n, 25)
                if model == "M07"
                else em_coordinates(n, 25)
            )
            fields, params, _ = (
                ns_fields(axes, case=case)
                if model == "M07"
                else maxwell_fields(axes)
            )
            entries.append(
                dict(n=n, **diagnostics(model, fields, params, axes))
            )
        coarse, fine = entries
        require(
            max(fine["evolution_relative_residuals"])
            < 0.8 * max(coarse["evolution_relative_residuals"]),
            f"Residual does not improve under refinement: {case}",
        )
        results[case] = entries
    t, x, y = ns_coordinates()
    exact = (
        0.25
        * (np.cos(2 * x[:, None]) + np.cos(2 * y[None, :]))
        * np.exp(-4 * 0.08 * t[:, None, None])
    )
    fields, _, _ = ns_fields((t, x, y), case="taylor_green")
    pressure_error = relative(ns_pressure(fields["u"], (t, x, y)), exact)
    require(pressure_error < 1e-12, "Taylor–Green pressure identity failed")
    require(
        results["multimode"][1]["vorticity_transport_rms"] > 0.05
        and results["taylor_green"][1]["vorticity_transport_rms"] < 1e-10,
        "Expected nonlinear transport contrast",
    )
    return dict(
        refinement=results, taylor_green_pressure_relative_error=pressure_error
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, checks = build_constrained()
    numerical = numerical_checks()
    data.save(args.output)
    loaded = Dataset.load(args.output)
    require(
        data.public_dict() == loaded.public_dict()
        and data.private_dict() == loaded.private_dict(),
        "Serialization changed records",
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
