"""Small plane-strain FEM and homogeneous constitutive validation fixtures."""

import argparse
import functools
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import sympy as sp

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import ExpressionDAG, require
from src.observations import Domain, Observation, ObservationBlock
from src.physics.pilots import SOURCE_ROOT, generators

ELASTICITY = SOURCE_ROOT / "stress-tensors-and-elasticity-equations"
LOADS = (10, 20, 30, 40)
PLANE_MODELS = ("M09", "M17", "M18")


def references():
    """Import the unchanged source package and its existing local dependency."""
    path = str(ELASTICITY / "src")
    local_packages = str(ELASTICITY / ".venv/lib/python3.12/site-packages")
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, path)
    use_local = importlib.util.find_spec("zss") is None
    if use_local:
        sys.path.append(local_packages)
    try:
        from hyperfit import data, kinematics, mechanics, models, scenarios
    finally:
        sys.path.remove(path)
        if use_local:
            sys.path.remove(local_packages)
        sys.dont_write_bytecode = old
    return data, kinematics, mechanics, models, scenarios


def constitutive_graph(model, quadratic=True):
    if model == "M10":
        g = ExpressionDAG(("stretch",))
        op, c = g.operation, g.constant
        stretch = g.symbol("stretch", "variable")
        I1 = op("add", op("power", stretch, c(2)), op("divide", c(2), stretch))
        s = op("subtract", I1, c(3))
        W = op("multiply", g.symbol("C10", "parameter"), s)
        if quadratic:
            W = op(
                "add",
                W,
                op(
                    "multiply",
                    g.symbol("C20", "parameter"),
                    op("power", s, c(2)),
                ),
            )
        stress = g.symbol("nominal_stress", depends_on=g.coordinates)
        g.equation(stress, op("differentiate", W, axis="stretch", order=1))
        return g
    require(model in PLANE_MODELS, "Unknown constitutive model")
    g = ExpressionDAG(("load", "X", "Y"))
    op, c = g.operation, g.constant
    spatial = ("X", "Y")
    u = g.symbol("u", shape=(2,), depends_on=g.coordinates)
    F = g.symbol("F", shape=(3, 3), depends_on=g.coordinates)
    P = g.symbol("P", shape=(3, 3), depends_on=g.coordinates)
    g.equation(
        F,
        op(
            "plane_strain",
            op(
                "add",
                op("identity", dimension=2),
                op("gradient", u, axes=spatial),
            ),
        ),
    )
    J = op("determinant", F)
    C = op("matmul", op("transpose", F), F)
    I1 = op("trace", C)
    s = op("subtract", op("multiply", op("power", J, c("-2/3")), I1), c(3))
    volume = op(
        "multiply",
        g.symbol("D1", "parameter"),
        op("power", op("subtract", J, c(1)), c(2)),
    )
    if model == "M18":
        mu, limit = (g.symbol(name, "parameter") for name in ("mu", "J_m"))
        argument = op("subtract", c(1), op("divide", s, limit))
        deviatoric = op("multiply", c("-1/2"), mu, limit, op("log", argument))
    else:
        deviatoric = op("multiply", g.symbol("C10", "parameter"), s)
        if model == "M17":
            I2 = op(
                "multiply",
                c("1/2"),
                op(
                    "subtract",
                    op("power", I1, c(2)),
                    op("trace", op("matmul", C, C)),
                ),
            )
            s2 = op(
                "subtract", op("multiply", op("power", J, c("-4/3")), I2), c(3)
            )
            deviatoric = op(
                "add",
                deviatoric,
                op("multiply", g.symbol("C01", "parameter"), s2),
            )
    W = op("add", deviatoric, volume)
    g.equation(P, op("constitutive_derivative", W, F))
    g.equation(
        op("divergence", op("matrix_block", P, rows=2, cols=2), axes=spatial),
        op("assemble", c(0), c(0)),
    )
    return g


def material(model, c10=0.5, d1=1.5):
    *_, scenarios = references()
    if model == "M09":
        return scenarios.neo_hookean(c10, d1)
    if model == "M17":
        return scenarios.mooney_rivlin(0.5, shear_modulus=2 * c10, d1=d1)
    if model == "M18":
        return scenarios.gent(20.0, shear_modulus=2 * c10, d1=d1)
    raise ValueError(model)


def plane_fields(model, c10=0.5, d1=1.5, x_scale=1.0):
    data, *_, scenarios = references()
    true = material(model, c10, d1)
    templates = data.read_field_steps(
        ELASTICITY / "data/raw/euclid_plate_hole", LOADS
    )
    steps = scenarios.simulate(true, templates, x_scale=x_scale, cache_dir=None)
    return steps, dict(zip(true.parameter_names, true.values))


def yeoh_fields(c10=0.2, c20=0.02, upper=3.0):
    data, kin, mech, models, _ = references()
    stretch = np.linspace(1.0, upper, 30)
    variant = models.yeoh_variant(2 if c20 else 1)
    params = {"C10": c10}
    if c20:
        params["C20"] = c20
    stress = (
        mech.nominal_stress(
            variant,
            data.UNIAXIAL,
            kin.as_tensor(stretch),
            kin.as_tensor(list(params.values())),
        )
        .detach()
        .numpy()
    )
    return stretch, stress, params


def mesh_geometry(coordinates, connectivity):
    """Independent linear-triangle geometry, without generator gradients."""
    xyz = coordinates[connectivity]
    matrix = np.concatenate((np.ones((*xyz.shape[:2], 1)), xyz), axis=-1)
    grad = np.linalg.inv(matrix)[:, 1:, :].transpose(0, 2, 1)
    area = 0.5 * np.abs(np.linalg.det(matrix))
    require(np.min(area) > 0.0, "Degenerate triangle")
    return grad, area


@functools.lru_cache(None)
def symbolic_stress(model):
    g = constitutive_graph(model)
    equations = g.to_sympy()
    equation = equations[1]
    F = equations[0].lhs
    params = [sp.Symbol(name) for name in g.parameters]
    return g.parameters, sp.lambdify(
        [*F, *params], list(equation.rhs), "numpy", cse=True
    )


def stress_from_graph(model, F, params):
    names, fn = symbolic_stress(model)
    components = fn(
        *np.moveaxis(F.reshape(-1, 9), -1, 0), *(params[name] for name in names)
    )
    return np.stack(
        [np.broadcast_to(a, (len(F),)) for a in components], axis=-1
    ).reshape(F.shape)


def analytic_stress(model, F, params):
    """Independent closed-form Piola stress, differentiated before plane strain."""
    J = np.linalg.det(F)
    require(np.min(J) > 0.0, "Inverted element")
    invT = np.linalg.inv(F).transpose(0, 2, 1)
    C = F.transpose(0, 2, 1) @ F
    I1 = np.trace(C, axis1=1, axis2=2)
    I1b = J ** (-2 / 3) * I1
    grad1 = J[:, None, None] ** (-2 / 3) * (
        2 * F - (2 / 3) * I1[:, None, None] * invT
    )
    margin = None
    if model == "M18":
        margin = 1 - (I1b - 3) / params["J_m"]
        require(np.min(margin) > 1e-12, "Gent clamp is active")
        P = (0.5 * params["mu"] / margin)[:, None, None] * grad1
    else:
        P = params["C10"] * grad1
        if model == "M17":
            I2 = 0.5 * (I1**2 - np.trace(C @ C, axis1=1, axis2=2))
            grad2 = J[:, None, None] ** (-4 / 3) * (
                2 * (I1[:, None, None] * F - F @ C)
                - (4 / 3) * I2[:, None, None] * invT
            )
            P += params["C01"] * grad2
    P += (2 * params["D1"] * (J - 1) * J)[:, None, None] * invT
    return P, J, margin


def plane_diagnostics(
    model, coordinates, connectivity, u, codes, reactions, params
):
    grad, area = mesh_geometry(coordinates, connectivity)
    F = np.broadcast_to(np.eye(3), (len(connectivity), 3, 3)).copy()
    F[:, :2, :2] += np.einsum("eai,eaj->eij", u[connectivity], grad)
    P, J, margin = analytic_stress(model, F, params)
    graph_P = stress_from_graph(model, F, params)
    # Integrate P : grad(delta u) on each triangle and assemble the nodal forces.
    element_forces = area[:, None, None] * np.einsum(
        "eij,eaj->eai", P[:, :2, :2], grad
    )
    forces = np.zeros_like(u)
    np.add.at(forces, connectivity.ravel(), element_forces.reshape(-1, 2))
    predicted = np.array([forces[codes == i].sum() for i in range(1, 5)])
    free = forces[codes == 0]
    result = dict(
        minimum_J=float(J.min()),
        graph_stress_max_error=float(np.max(np.abs(graph_P - P))),
        free_force_max=float(np.max(np.abs(free))),
        free_force_relative_l2=float(
            np.linalg.norm(free) / max(np.linalg.norm(forces), 1e-30)
        ),
        reaction_max_error=float(np.max(np.abs(predicted - reactions))),
    )
    if margin is not None:
        result["minimum_gent_margin"] = float(margin.min())
    return result, F, P, forces


def yeoh_diagnostics(stretch, stress, params):
    s = stretch**2 + 2 / stretch - 3
    expected = (params["C10"] + 2 * params.get("C20", 0.0) * s) * (
        2 * stretch - 2 / stretch**2
    )
    graph = constitutive_graph("M10", "C20" in params)
    expr = graph.to_sympy()[0].rhs
    fn = sp.lambdify(sp.Symbol("stretch"), expr.subs(params), "numpy")
    return dict(
        analytic_max_error=float(np.max(np.abs(stress - expected))),
        symbolic_max_error=float(np.max(np.abs(stress - fn(stretch)))),
    )


def plane_observation(oid, steps):
    """A disjoint copy of the mesh per load, and a separate group-force support."""
    n = len(steps[0].coordinates)
    coords = np.concatenate(
        [
            np.column_stack((np.full(n, s.load_step), s.coordinates))
            for s in steps
        ]
    )
    conn = np.concatenate([s.connectivity + i * n for i, s in enumerate(steps)])
    reactions = np.array([(s.load_step, k) for s in steps for k in range(1, 5)])
    supports = {
        "s0": Domain(
            "mesh",
            ("load", "X", "Y"),
            ("index", "normalized", "normalized"),
            coords,
            conn,
        ),
        "s1": Domain(
            "points", ("load", "group"), ("index", "index"), reactions
        ),
    }
    u = np.concatenate([s.displacement for s in steps])
    codes = np.concatenate([s.dirichlet_codes for s in steps])
    blocks = [
        ObservationBlock(
            "q0", "displacement", "normalized", "response", "s0", (2,), u
        ),
        ObservationBlock(
            "q1",
            "reaction force",
            "normalized",
            "response",
            "s1",
            (),
            np.concatenate([s.reactions for s in steps]),
        ),
        ObservationBlock(
            "q2", "boundary group code", "index", "known", "s0", (2,), codes
        ),
        ObservationBlock(
            "q3",
            "prescribed displacement",
            "normalized",
            "excitation",
            "s0",
            (2,),
            np.where(codes != 0, u, 0.0),
            codes != 0,
        ),
    ]
    return Observation(oid, supports, blocks)


def perturb(obs, mechanism, seed, shuffle):
    """Perturb all responses, never prescribed loading metadata."""
    rng = np.random.default_rng(seed)
    if mechanism == "shuffle":
        count = len(np.unique(obs.supports["s0"].coordinates[:, 0]))
        order = shuffle(np.arange(count), 5, rng)
        settings = dict(
            window=5, seed=seed, policy="joint ordered-sample permutation"
        )
    else:
        settings = dict(
            relative_rms=0.01, seed=seed, policy="per-block Gaussian"
        )
    blocks = []
    for block in obs.blocks:
        if block.role != "response":
            blocks.append(block)
            continue
        a = block.values
        if mechanism == "shuffle":
            b = a.reshape((count, -1) + block.value_shape)[order].reshape(
                a.shape
            )
        else:
            b = a + rng.normal(0, 0.01 * np.sqrt(np.mean(a * a)), a.shape)
        blocks.append(replace(block, values=b))
    return blocks, settings


def build_constitutive():
    dataset = Dataset([], [], [], [])
    rng = np.random.default_rng(91017)
    _, _, shuffle = generators()
    checks = []

    def opaque(prefix):
        return f"{prefix}-{rng.bytes(8).hex()}"

    def record(obs, model, graph, params, provenance, bindings):
        truth = GroundTruth(obs.id, model, graph, params, provenance, bindings)
        dataset.observations.append(obs)
        dataset.truth.append(truth)
        return obs, truth

    def plane(model, **kwargs):
        steps, params = plane_fields(model, **kwargs)
        obs = plane_observation(opaque("o"), steps)
        rec = record(
            obs,
            model,
            constitutive_graph(model),
            params,
            dict(
                kind="generated",
                source="hyperfit/scenarios.py:simulate",
                geometry="EUCLID plane strain plate with hole",
                settings=kwargs,
                load_steps=list(LOADS),
                reaction_binding="sum of boundary-group nodal reactions",
                units="consistent normalized source units",
            ),
            {"q0": "u"},
        )
        for step in steps:
            m, F, P, forces = plane_diagnostics(
                model,
                step.coordinates,
                step.connectivity,
                step.displacement,
                step.dirichlet_codes,
                step.reactions,
                params,
            )
            m.update(
                source_gradient_max_error=float(
                    np.max(
                        np.abs(
                            F[:, :2, :2] - step.reference_deformation_gradient
                        )
                    )
                ),
                source_stress_max_error=float(
                    np.max(np.abs(P[:, :2, :2] - step.reference_stress))
                ),
                source_force_max_error=float(
                    np.max(np.abs(forces - step.reference_internal_forces))
                ),
            )
            require(
                m["free_force_max"] < 1e-5
                and m["reaction_max_error"] < 1e-9
                and m["graph_stress_max_error"] < 1e-9
                and max(
                    m[k]
                    for k in (
                        "source_gradient_max_error",
                        "source_stress_max_error",
                        "source_force_max_error",
                    )
                )
                < 1e-9,
                f"FEM validation failed: {m}",
            )
            checks.append(
                dict(
                    observation_id=obs.id,
                    model=model,
                    load_step=step.load_step,
                    **m,
                )
            )
        return rec

    def yeoh(**kwargs):
        stretch, stress, params = yeoh_fields(**kwargs)
        obs = Observation(
            opaque("o"),
            {"s0": Domain("points", ("stretch",), ("1",), stretch[:, None])},
            [
                ObservationBlock(
                    "q0",
                    "nominal stress",
                    "normalized",
                    "response",
                    "s0",
                    (),
                    stress,
                )
            ],
        )
        rec = record(
            obs,
            "M10",
            constitutive_graph("M10", "C20" in params),
            params,
            dict(
                kind="generated",
                source="hyperfit/mechanics.py:nominal_stress",
                mode="uniaxial incompressible",
                settings=kwargs,
            ),
            {"q0": "nominal_stress"},
        )
        m = yeoh_diagnostics(stretch, stress, params)
        require(max(m.values()) < 1e-10, f"Stress validation failed: {m}")
        checks.append(dict(observation_id=obs.id, model="M10", **m))
        return rec

    def pair(base, changed, category, target, mechanism, settings, **matching):
        pid = opaque("p")
        dataset.pairs.append(Pair(pid, base[0].id, changed[0].id))
        dataset.interventions.append(
            Intervention(pid, category, target, mechanism, settings, matching)
        )

    nh = plane("M09")
    pair(
        nh,
        plane("M09", c10=0.65),
        "parameter",
        "C10",
        "set",
        {"value": 0.65},
        same_mesh=True,
        same_boundary=True,
        same_load_steps=True,
    )
    pair(
        nh,
        plane("M09", x_scale=0.75),
        "condition",
        "right_edge_pull",
        "scale",
        {"factor": 0.75},
        same_mesh=True,
        same_load_steps=True,
        same_material=True,
    )
    mr, gent = plane("M17"), plane("M18")
    for control, target in (
        (mr, "second_invariant"),
        (gent, "finite_stretch_limit"),
    ):
        pair(
            nh,
            control,
            "structural",
            target,
            "replace",
            {"law": control[1].model_id},
            same_mesh=True,
            same_boundary=True,
            same_load_steps=True,
            same_small_strain_shear=True,
        )
    quad, linear = yeoh(), yeoh(c20=0.0)
    pair(
        quad,
        linear,
        "structural",
        "C20",
        "set",
        {"value": 0.0},
        same_stretch=True,
        same_C10=True,
    )
    pair(
        quad,
        yeoh(c20=0.04),
        "parameter",
        "C20",
        "set",
        {"value": 0.04},
        same_stretch=True,
    )
    narrow, narrow_linear = yeoh(upper=1.2), yeoh(c20=0.0, upper=1.2)
    pair(
        quad,
        narrow,
        "condition",
        "stretch_range",
        "set",
        {"upper": 1.2},
        same_material=True,
    )
    pair(
        narrow,
        narrow_linear,
        "structural",
        "C20",
        "set",
        {"value": 0.0},
        same_stretch=True,
        same_C10=True,
    )
    for obs, truth in (nh, mr, gent, quad, linear):
        for mechanism in ("add_noise", "shuffle"):
            seed = int(rng.integers(2**31))
            blocks, settings = perturb(obs, mechanism, seed, shuffle)
            changed = record(
                Observation(opaque("o"), obs.supports, blocks),
                truth.model_id,
                truth.graph,
                truth.parameters,
                {
                    **truth.provenance,
                    "kind": "measurement_perturbation",
                    "reference": obs.id,
                },
                truth.field_bindings,
            )
            pair(
                (obs, truth),
                changed,
                "observation",
                "all_observed",
                mechanism,
                settings,
                same_physical_state=True,
                same_supports=True,
                excitation_unchanged=True,
            )
    dataset.observations.sort(key=lambda o: o.id)
    dataset.pairs.sort(key=lambda p: p.id)
    dataset.validate()
    return dataset, checks


def identifiability():
    result = {}
    for upper in (1.2, 3.0):
        x, quad, _ = yeoh_fields(upper=upper)
        _, linear, _ = yeoh_fields(c20=0.0, upper=upper)
        s = x * x + 2 / x - 3
        d = 2 * x - 2 / x**2
        design = np.column_stack((d, 2 * s * d))
        result[str(upper)] = dict(
            relative_quadratic_effect=float(
                np.linalg.norm(quad - linear) / np.linalg.norm(quad)
            ),
            stress_design_condition=float(np.linalg.cond(design)),
            quadratic_to_linear_sensitivity=float(
                np.linalg.norm(design[:, 1]) / np.linalg.norm(design[:, 0])
            ),
            normalized_column_correlation=float(
                np.dot(design[:, 0], design[:, 1])
                / (np.linalg.norm(design[:, 0]) * np.linalg.norm(design[:, 1]))
            ),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, checks = build_constitutive()
    data.save(args.output)
    restored = Dataset.load(args.output)
    require(
        restored.public_dict() == data.public_dict()
        and restored.private_dict() == data.private_dict(),
        "Serialization changed records",
    )
    report = dict(
        observations=len(data.observations),
        pairs=len(data.pairs),
        checks=checks,
        identifiability=identifiability(),
        roundtrip="exact",
    )
    with (args.output / "private_validation.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
