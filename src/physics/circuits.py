"""Matched zero-history time-domain and complex-impedance RLC fixtures."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import cumulative_simpson
from scipy.special import binom, gamma

from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.graph import ExpressionDAG, require
from src.observations import Domain, Observation, ObservationBlock
from src.physics.dependencies import local_solver_root
from src.physics.pilots import SOURCE_ROOT, _difference, generators

RLC = local_solver_root(SOURCE_ROOT) / "RLC.lab"
REFERENCE_OMEGA = float(1 / np.sqrt(1e-3 * 1e-6))
END_TIME = 0.0006
MEMORY = dict(
    axis="t", family="grunwald_letnikov", lower_terminal=0.0, history="zero"
)


def references():
    path = str(RLC)
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, path)
    try:
        from rlcfreq import models, timedomain
    finally:
        sys.path.remove(path)
        sys.dont_write_bytecode = old
    return models, timedomain


def parameters(model, R=10.0, alpha=0.85, beta=0.8):
    """Match classical reactance magnitudes at a common reference frequency."""
    if model == "M11":
        return dict(R=R, L=1e-3, C=1e-6)
    require(model == "M12", "Unknown circuit")
    return dict(
        R=R,
        Lf=1e-3 * REFERENCE_OMEGA ** (1 - beta),
        Q=1e-6 * REFERENCE_OMEGA ** (1 - alpha),
        alpha=alpha,
        beta=beta,
    )


def circuit_graph(model, domain="time", resistor=True):
    require(
        model in {"M11", "M12"} and domain in {"time", "impedance"},
        "Unknown circuit or representation",
    )
    g = ExpressionDAG(("t",) if domain == "time" else ("omega",))
    op, c = g.operation, g.constant

    def param(name):
        return g.symbol(name, "parameter")

    fractional = model == "M12"
    if domain == "time":
        i = g.symbol("current", depends_on=g.coordinates)
        v = g.symbol("voltage", depends_on=g.coordinates)
        if fractional:
            L, Q, alpha, beta = (param(x) for x in ("Lf", "Q", "alpha", "beta"))
            d = op("fractional_differentiate", i, beta, **MEMORY)
            q = op("fractional_differentiate", i, op("negate", alpha), **MEMORY)
        else:
            L, Q = param("L"), param("C")
            q = g.symbol("charge", depends_on=g.coordinates)
            g.equation(op("differentiate", q, axis="t", order=1), i)
            d = op("differentiate", i, axis="t", order=1)
        terms = [op("multiply", L, d), op("divide", q, Q)]
        if resistor:
            terms.insert(0, op("multiply", param("R"), i))
        g.equation(v, op("add", *terms))
    else:
        w = g.symbol("omega", "variable")
        s = op("multiply", c("i"), w)
        if fractional:
            L, Q, alpha, beta = (param(x) for x in ("Lf", "Q", "alpha", "beta"))
            inductive, capacitive = op("power", s, beta), op("power", s, alpha)
        else:
            L, Q = param("L"), param("C")
            inductive = capacitive = s
        terms = [
            op("multiply", L, inductive),
            op("divide", c(1), op("multiply", Q, capacitive)),
        ]
        if resistor:
            terms.insert(0, param("R"))
        g.equation(
            g.symbol("impedance", depends_on=g.coordinates), op("add", *terms)
        )
    return g


def excitation(t, protocol):
    if protocol == "step":
        return np.where(np.asarray(t) > 0, 1.0, 0.0)
    if protocol == "multisine":
        return 0.7 * np.sin(0.6 * REFERENCE_OMEGA * t) + 0.3 * np.sin(
            1.8 * REFERENCE_OMEGA * t
        )
    raise ValueError(protocol)


def time_fields(model, t, params, protocol):
    _, td = references()
    R = params.get("R", 0.0)
    v = excitation(t, protocol)
    if model == "M11":
        sol = td.ode_series_rlc(
            R,
            params["L"],
            params["C"],
            lambda x: float(excitation(x, protocol)),
            t,
            method="DOP853",
            rtol=1e-10,
            atol=1e-13,
        )
        require(sol.success, sol.message)
        return {"voltage": v, "current": sol.y[1]}, sol.y[0]
    result = td.gl_series_rlc(
        R,
        params["Lf"],
        params["Q"],
        v,
        t,
        alpha=params["alpha"],
        beta=params["beta"],
    )
    return {"voltage": v, "current": result["i"]}, None


def impedance_fields(model, omega, params):
    models, _ = references()
    ref = models.series_rlc("T" if model == "M11" else "J")
    values = {name + "0": value for name, value in params.items()}
    values.setdefault("R0", 0.0)
    return ref.predict(ref.vector(values), omega)


def independent_gl(values, h, order):
    """Full causal convolution using binomial coefficients, not source recurrence."""
    j = np.arange(len(values))
    weights = (-1.0) ** j * binom(order, j)
    return h ** (-order) * np.convolve(weights, values)[: len(values)]


def evaluate_time_graph(graph, fields, params, t):
    """Evaluate the serialized DAG on a complete uniform zero-history record."""
    h = t[1] - t[0]
    require(
        graph.coordinates == ("t",)
        and t[0] == 0.0
        and h > 0
        and np.allclose(np.diff(t), h, rtol=1e-9, atol=0),
        "Expected complete uniform history starting at zero",
    )
    values = []
    for node in graph.nodes:
        if node.kind == "field":
            v = fields[node.name]
        elif node.kind == "parameter":
            v = params[node.name]
        elif node.kind == "constant":
            v = node.value
        else:
            a = [values[i] for i in node.args]
            if node.op == "differentiate":
                v = _difference(a[0], 0, h, node.attrs["order"])
            elif node.op == "fractional_differentiate":
                require(
                    node.attrs == MEMORY and np.ndim(a[1]) == 0,
                    "This evaluator supports scalar signed GL order and zero prehistory",
                )
                v = independent_gl(a[0], h, a[1])
            elif node.op == "multiply":
                v = a[0] * a[1]
            elif node.op == "divide":
                v = a[0] / a[1]
            elif node.op == "negate":
                v = -a[0]
            elif node.op == "add":
                v = sum(a)
            else:
                raise ValueError(node.op)
        values.append(v)
    return [(values[left], values[r]) for left, r in graph.equations]


def relative(a, b):
    return float(
        np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-30)
    )


def time_diagnostics(graph, fields, params, t, private_charge=None):
    fields = dict(fields)
    require(fields["current"][0] == 0.0, "Expected zero initial current")
    fractional = any(n.op == "fractional_differentiate" for n in graph.nodes)
    if fractional:
        # The sample at zero is set by the history, not solved by the recurrence.
        interior = slice(1, None)
    else:
        fields["charge"] = cumulative_simpson(
            fields["current"], x=t, initial=0.0
        )
        interior = slice(2, -2)
    eqs = evaluate_time_graph(graph, fields, params, t)
    result = dict(
        relative_residuals=[relative(a[interior], b[interior]) for a, b in eqs],
        max_voltage_residual=float(
            np.max(np.abs(eqs[-1][0][interior] - eqs[-1][1][interior]))
        ),
    )
    if private_charge is not None:
        result["charge_reconstruction_error"] = relative(
            fields["charge"], private_charge
        )
    return result


def impedance_diagnostics(graph, omega, Z, params):
    expression = graph.to_sympy()[0].rhs.subs(params)
    predicted = sp.lambdify(sp.Symbol("omega"), expression, "numpy")(omega)
    s = 1j * omega
    if "alpha" in params:
        exact = (
            params.get("R", 0.0)
            + params["Lf"] * s ** params["beta"]
            + 1 / (params["Q"] * s ** params["alpha"])
        )
    else:
        exact = params.get("R", 0.0) + params["L"] * s + 1 / (params["C"] * s)
    return dict(
        symbolic_relative_error=relative(Z, predicted),
        analytic_relative_error=relative(Z, exact),
    )


def lockin_checks():
    """Compare late-time sinusoidal Z against the separate frequency graph."""
    _, td = references()
    w = 0.8 * REFERENCE_OMEGA
    results = {}
    for model in ("M11", "M12"):
        p = parameters(model)
        exact = impedance_fields(model, np.array([w]), p)[0]
        errors = []
        for samples in (100, 200, 400):
            t = np.linspace(0, 20 * 2 * np.pi / w, 20 * samples + 1)
            v = np.sin(w * t)
            if model == "M11":
                sol = td.ode_series_rlc(
                    p["R"],
                    p["L"],
                    p["C"],
                    lambda x: np.sin(w * x),
                    t,
                    method="DOP853",
                    rtol=1e-10,
                    atol=1e-13,
                )
                require(sol.success, sol.message)
                i = sol.y[1]
            else:
                i = td.gl_series_rlc(
                    p["R"],
                    p["Lf"],
                    p["Q"],
                    v,
                    t,
                    alpha=p["alpha"],
                    beta=p["beta"],
                )["i"]
            z = td.lockin_impedance(t, v, i, w, n_periods=5)
            errors.append(float(abs(z - exact) / abs(exact)))
        results[model] = errors
    require(
        max(results["M11"]) < 1e-6
        and results["M12"][-1] < 0.02
        and results["M12"][-1] < 0.4 * results["M12"][0],
        "Lock-in check failed",
    )
    return dict(omega=w, samples_per_period=[100, 200, 400], errors=results)


def laplace_current(t, params, protocol, dps=45):
    """Independent continuum solution via numerical inversion, not GL weights."""
    _, td = references()
    with mp.workdps(dps):
        R, L, Q, a, b = map(
            mp.mpf,
            (
                params.get("R", 0.0),
                params["Lf"],
                params["Q"],
                params["alpha"],
                params["beta"],
            ),
        )
        w1, w2 = mp.mpf(0.6 * REFERENCE_OMEGA), mp.mpf(1.8 * REFERENCE_OMEGA)

        def transform(s):
            V = (
                1 / s
                if protocol == "step"
                else mp.mpf(".7") * w1 / (s * s + w1 * w1)
                + mp.mpf(".3") * w2 / (s * s + w2 * w2)
            )
            return V / (R + L * s**b + 1 / (Q * s**a))

        return td.talbot(transform, t, dps=dps)


def convergence_checks():
    """Analytical power laws, continuum Laplace inversion, and integer limit."""
    _, td = references()
    params = parameters("M12")
    power_errors, integer_errors, operator_agreement = [], [], []
    grids = (400, 800, 1600)
    times = np.linspace(0, END_TIME, 21)[1:]
    fractional, inversion_precision = {}, {}
    for protocol in ("step", "multisine"):
        exact = laplace_current(times, params, protocol)
        high_precision = laplace_current(
            times[[0, 9, 19]], params, protocol, dps=60
        )
        inversion_precision[protocol] = relative(
            exact[[0, 9, 19]], high_precision
        )
        require(
            inversion_precision[protocol] < 1e-8,
            "Inverse Laplace precision check failed",
        )
        errors = []
        for n in grids:
            t = np.linspace(0, END_TIME, n + 1)
            f, _ = time_fields("M12", t, params, protocol)
            errors.append(relative(f["current"][n // 20 :: n // 20], exact))
        require(
            errors[-1] < 0.4 * errors[0],
            "Fractional continuum convergence failed",
        )
        fractional[protocol] = errors
    for n in grids:
        t = np.linspace(0, 1.0, n + 1)
        f = t**2
        power_errors.append(
            [
                relative(
                    independent_gl(f, 1 / n, order),
                    gamma(3) / gamma(3 - order) * t ** (2 - order),
                )
                for order in (0.8, -0.85)
            ]
        )
        operator_agreement.append(
            [
                relative(
                    independent_gl(f, 1 / n, order),
                    td.gl_derivative(f, 1 / n, order),
                )
                for order in (0.8, -0.85)
            ]
        )
        t = np.linspace(0, END_TIME, n + 1)
        p = parameters("M12", alpha=1.0, beta=1.0)
        f, _ = time_fields("M12", t, p, "step")
        exact = td.analytic_series_rlc_step(p["R"], p["Lf"], p["Q"], 1.0, t)
        integer_errors.append(relative(f["current"], exact))
    require(
        np.all(np.asarray(power_errors[-1]) < 0.4 * np.asarray(power_errors[0]))
        and integer_errors[-1] < 0.4 * integer_errors[0],
        "GL refinement failed",
    )
    require(
        np.max(operator_agreement) < 1e-9,
        "Independent GL disagrees with source",
    )
    t = np.linspace(0, END_TIME, 1601)
    integer = parameters("M12", alpha=1.0, beta=1.0)
    integer_current = time_fields("M12", t, integer, "step")[0]["current"]
    classical = parameters("M11")
    ode = time_fields("M11", t, classical, "step")[0]["current"]
    ode_error = relative(
        ode,
        td.analytic_series_rlc_step(
            classical["R"], classical["L"], classical["C"], 1.0, t
        ),
    )
    require(ode_error < 1e-8, "Classical ODE differs from step solution")
    order_limit = {}
    for order in (0.9, 0.99, 0.999, 1.0):
        p = parameters("M12", alpha=order, beta=order)
        current = time_fields("M12", t, p, "step")[0]["current"]
        order_limit[str(order)] = relative(current, integer_current)
    require(
        order_limit["0.999"] < 0.02 * order_limit["0.9"]
        and order_limit["1.0"] == 0.0,
        "Fractional orders do not approach classical discretization",
    )
    omega = np.geomspace(100.0, 1e6, 61)
    integer_Z = impedance_fields(
        "M12", omega, parameters("M12", alpha=1.0, beta=1.0)
    )
    ordinary_Z = impedance_fields("M11", omega, parameters("M11"))
    integer_Z_error = relative(integer_Z, ordinary_Z)
    require(integer_Z_error < 1e-12, "Integer-order impedance differs")
    return dict(
        steps=grids,
        power_law_errors=power_errors,
        fractional_vs_laplace=fractional,
        independent_gl_vs_source=operator_agreement,
        order_limit=order_limit,
        inversion_precision=inversion_precision,
        ode_vs_analytic=ode_error,
        integer_gl_vs_analytic=integer_errors,
        integer_impedance_error=integer_Z_error,
        lockin=lockin_checks(),
    )


def identifiability():
    """Local response sensitivities, no fitting and no graph-search criterion."""
    t = np.linspace(0, END_TIME, 801)
    result = {}
    for model in ("M11", "M12"):
        base = parameters(model)
        names = tuple(base)
        entry = {}
        for protocol in ("step", "multisine"):
            y = time_fields(model, t, base, protocol)[0]["current"]
            cols = []
            for name in names:
                # Dimensionless physical scaling for exponents: hold impedance
                # magnitude at omega_ref fixed when perturbing the order.
                eps = 1e-4
                plus, minus = dict(base), dict(base)
                if name in {"alpha", "beta"}:
                    coefficient = "Q" if name == "alpha" else "Lf"
                    plus[name] += eps
                    minus[name] -= eps
                    plus[coefficient] *= REFERENCE_OMEGA ** (-eps)
                    minus[coefficient] *= REFERENCE_OMEGA**eps
                else:
                    plus[name] *= np.exp(eps)
                    minus[name] *= np.exp(-eps)
                a = time_fields(model, t, plus, protocol)[0]["current"]
                b = time_fields(model, t, minus, protocol)[0]["current"]
                cols.append((a - b) / (2 * eps * np.linalg.norm(y)))
            singular = np.linalg.svd(np.column_stack(cols), compute_uv=False)
            entry[protocol] = dict(
                singular_values=singular.tolist(),
                condition=float(singular[0] / singular[-1]),
            )
        result[model] = entry
    # One steady-state complex measurement supplies at most two real equations.
    models, _ = references()
    for model in ("M11", "M12"):
        ref = models.series_rlc("T" if model == "M11" else "J")
        p = parameters(model)
        theta = ref.vector({k + "0": v for k, v in p.items()})
        for name, omega in (
            ("single_frequency", np.array([REFERENCE_OMEGA])),
            ("broad_frequency", np.geomspace(100.0, 1e6, 61)),
        ):
            J = ref.jacobian(theta, omega)
            J = J * np.where(
                [k.startswith(("alpha", "beta")) for k in ref.names], 1.0, theta
            )
            matrix = np.concatenate((J.real, J.imag), axis=0)
            result[model][name] = dict(
                rank=int(np.linalg.matrix_rank(matrix)), n_parameters=len(theta)
            )
    result["matched_structural_difference"] = {}
    for protocol in ("step", "multisine"):
        a = time_fields("M11", t, parameters("M11"), protocol)[0]["current"]
        b = time_fields("M12", t, parameters("M12"), protocol)[0]["current"]
        result["matched_structural_difference"][protocol] = relative(a, b)
    return result


def perturb_response(a, mechanism, seed, shuffle):
    rng = np.random.default_rng(seed)
    if mechanism == "shuffle":
        return shuffle(a, 5, rng), dict(
            window=5, seed=seed, policy="ordered-sample permutation"
        )
    sigma = 0.01 * np.sqrt(np.mean(np.abs(a) ** 2))
    noise = rng.normal(size=a.shape)
    if np.iscomplexobj(a):
        noise = (noise + 1j * rng.normal(size=a.shape)) / np.sqrt(2)
    return a + sigma * noise, dict(
        relative_rms=0.01, seed=seed, policy="per-block Gaussian"
    )


def build_circuits():
    data = Dataset([], [], [], [])
    rng = np.random.default_rng(11112)
    _, _, shuffle = generators()
    checks = []
    t = np.linspace(0, END_TIME, 1601)
    omega = np.geomspace(100.0, 1e6, 61)

    def opaque(prefix):
        return f"{prefix}-{rng.bytes(8).hex()}"

    def record(obs, model, graph, params, provenance, bindings):
        truth = GroundTruth(obs.id, model, graph, params, provenance, bindings)
        data.observations.append(obs)
        data.truth.append(truth)
        return obs, truth

    def clean(model, domain, protocol="step", params=None):
        params = parameters(model) if params is None else params
        graph = circuit_graph(model, domain, "R" in params)
        if domain == "time":
            fields, q = time_fields(model, t, params, protocol)
            obs = Observation(
                opaque("o"),
                {"s0": Domain("grid", ("t",), ("s",), (t,))},
                [
                    ObservationBlock(
                        "q0",
                        "applied voltage",
                        "V",
                        "excitation",
                        "s0",
                        (),
                        fields["voltage"],
                    ),
                    ObservationBlock(
                        "q1",
                        "current",
                        "A",
                        "response",
                        "s0",
                        (),
                        fields["current"],
                    ),
                ],
            )
            provenance = dict(
                kind="generated",
                representation="time",
                protocol=protocol,
                source="rlcfreq/timedomain.py",
                initial_conditions=(
                    {"current": 0.0, "charge": 0.0}
                    if model == "M11"
                    else {"current": 0.0}
                ),
                prehistory="zero current before t=0; no stored component history",
                reference_omega=float(REFERENCE_OMEGA),
            )
            bindings = {"q0": "voltage", "q1": "current"}
            metrics = time_diagnostics(graph, fields, params, t, q)
            limit = 1e-6 if model == "M11" else 1e-9
            require(
                max(metrics["relative_residuals"]) < limit,
                f"Time equation residual: {metrics}",
            )
        else:
            Z = impedance_fields(model, omega, params)
            obs = Observation(
                opaque("o"),
                {
                    "s0": Domain(
                        "points", ("omega",), ("rad/s",), omega[:, None]
                    )
                },
                [
                    ObservationBlock(
                        "q0",
                        "complex impedance",
                        "ohm",
                        "response",
                        "s0",
                        (),
                        Z,
                    )
                ],
            )
            provenance = dict(
                kind="generated",
                representation="impedance",
                source="rlcfreq/models.py:series_rlc",
                protocol="linear steady-state transfer function",
                phasor="exp(+i omega t)",
                reference_omega=float(REFERENCE_OMEGA),
            )
            bindings = {"q0": "impedance"}
            metrics = impedance_diagnostics(graph, omega, Z, params)
            require(
                max(metrics.values()) < 1e-12, f"Impedance mismatch: {metrics}"
            )
        rec = record(obs, model, graph, params, provenance, bindings)
        checks.append(
            dict(
                observation_id=obs.id,
                model=model,
                representation=domain,
                **metrics,
            )
        )
        return rec

    def pair(base, changed, category, target, mechanism, settings, **matching):
        pid = opaque("p")
        data.pairs.append(Pair(pid, base[0].id, changed[0].id))
        data.interventions.append(
            Intervention(pid, category, target, mechanism, settings, matching)
        )

    bases = []
    step_bases = {}
    for protocol in ("step", "multisine"):
        integer, frac = (
            clean("M11", "time", protocol),
            clean("M12", "time", protocol),
        )
        pair(
            frac,
            integer,
            "structural",
            "fractional_orders",
            "replace",
            {
                "alpha": 1.0,
                "beta": 1.0,
                "coefficient_matching": "equal reactance at reference omega",
            },
            same_excitation=True,
            same_coordinates=True,
            same_zero_history=True,
        )
        bases.extend((integer, frac))
        if protocol == "step":
            step_bases = {"M11": integer, "M12": frac}
        else:
            for base in (integer, frac):
                pair(
                    step_bases[base[1].model_id],
                    base,
                    "condition",
                    "applied_voltage",
                    "replace",
                    {"protocol": "multisine"},
                    same_coordinates=True,
                    same_zero_history=True,
                    same_material=True,
                )
        if protocol == "step":
            for base in (integer, frac):
                p, mid = base[1].parameters, base[1].model_id
                pair(
                    base,
                    clean(mid, "time", protocol, {**p, "R": 15.0}),
                    "parameter",
                    "R",
                    "set",
                    {"value": 15.0},
                    same_excitation=True,
                    same_zero_history=True,
                )
                pair(
                    base,
                    clean(
                        mid,
                        "time",
                        protocol,
                        {k: v for k, v in p.items() if k != "R"},
                    ),
                    "structural",
                    "R",
                    "set",
                    {"value": 0.0},
                    same_excitation=True,
                    same_zero_history=True,
                )
            p = dict(frac[1].parameters)
            p["alpha"] = 0.95
            p["Q"] = 1e-6 * REFERENCE_OMEGA ** (1 - p["alpha"])
            pair(
                frac,
                clean("M12", "time", protocol, p),
                "parameter",
                "alpha",
                "set",
                {
                    "value": 0.95,
                    "Q": p["Q"],
                    "matching": "constant reactance magnitude at reference omega",
                },
                same_excitation=True,
                same_zero_history=True,
            )
    integer, frac = clean("M11", "impedance"), clean("M12", "impedance")
    pair(
        frac,
        integer,
        "structural",
        "fractional_orders",
        "replace",
        {
            "alpha": 1.0,
            "beta": 1.0,
            "coefficient_matching": "equal reactance at reference omega",
        },
        same_frequency_grid=True,
    )
    bases.extend((integer, frac))
    for obs, truth in bases:
        for mechanism in ("add_noise", "shuffle"):
            seed = int(rng.integers(2**31))
            blocks = []
            for b in obs.blocks:
                if b.role == "response":
                    values, settings = perturb_response(
                        b.values, mechanism, seed, shuffle
                    )
                    blocks.append(replace(b, values=values))
                else:
                    blocks.append(b)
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
    rng.shuffle(data.observations)
    rng.shuffle(data.pairs)
    data.validate()
    return data, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, checks = build_circuits()
    numerical = convergence_checks()
    report = dict(
        observations=len(data.observations),
        pairs=len(data.pairs),
        checks=checks,
        numerical=numerical,
        identifiability=identifiability(),
        roundtrip="exact",
    )
    data.save(args.output)
    restored = Dataset.load(args.output)
    require(
        data.public_dict() == restored.public_dict()
        and data.private_dict() == restored.private_dict(),
        "Serialization changed records",
    )
    with (args.output / "private_validation.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
