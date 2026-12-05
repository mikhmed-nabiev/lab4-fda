"""Fit a frozen expression DAG through verified public observation adapters."""

from dataclasses import dataclass, field, replace
from functools import cache
from time import perf_counter

import numpy as np

from src.forecasting.full.fit import FITTERS
from src.forecasting.full.fitting.common import error, responses
from src.forecasting.full.grammar import CHOICES, GRAPHS
from src.forecasting.observation_features import acquisition
from src.forecasting.physical.criterion import (
    CONDITION_MAX,
    FORWARD_VETO,
    NULL_THRESHOLD,
    _lab2,
    _zero_substitute,
    assess_graph,
)
from src.forecasting.physical.equation import FitProblem, reachable_nodes
from src.forecasting.physical.scalar import fit_graph, fitting_cut
from src.forecasting.pilot.collection_evaluation import rooted_key
from src.forecasting.structure import _topological_order
from src.observations import Observation
from src.physics.dependencies import configure_dependencies

# Adapter argument order and public measurement roles, independent of labels.
FIELDS = {
    "acoustics": ("p", "v"),
    "euler": ("rho", "m", "E"),
    "ns": ("u",),
    "maxwell": ("e", "h"),
    "plate": ("u", None, None, None),
    "yeoh": ("nominal_stress",),
    "rlc": ("voltage", "current"),
}
STANDARD_ERRORS = (
    ValueError,
    FloatingPointError,
    RuntimeError,
    np.linalg.LinAlgError,
    OverflowError,
    ZeroDivisionError,
)


@dataclass(frozen=True)
class Adapter:
    """The one solver contract proved to match an equation-reachable DAG."""

    cohort: str
    options: tuple
    names: dict[str, str]
    fixed: tuple[str, ...]


@cache
def _contracts(cohort):
    return {
        rooted_key(g): (bits, g)
        for bits, g in zip(CHOICES[cohort], GRAPHS[cohort], strict=True)
    }


def _rooted_nodes(graph):
    active = reachable_nodes(graph)
    return [graph.nodes[i] for i in _topological_order(graph) if i in active]


def match_adapter(observation, graph, bindings):
    """Require rooted typed equivalence, ordered bindings and the public grid."""
    cohort = acquisition(observation)
    entry = _contracts(cohort).get(rooted_key(graph))
    if entry is None:
        raise FitProblem(
            "unsupported_graph",
            "No adapter matches the rooted equations and attributes",
        )
    bits, reference = entry
    old = _rooted_nodes(reference)
    new = _rooted_nodes(graph)
    aliases = {
        a.name: b.name
        for a, b in zip(old, new, strict=True)
        if a.kind in {"field", "parameter"}
    }
    names = (
        (next(n.name for n in old if n.kind == "field"),)
        if cohort == "scalar"
        else FIELDS[cohort]
    )
    expected = {
        b.quantity_id: aliases[name]
        for b, name in zip(observation.blocks, names, strict=True)
        if name is not None
    }
    if bindings != expected:
        raise FitProblem(
            "binding_error",
            "Predicted bindings do not match the solver's measurement arguments",
        )
    shapes = {n.name: n.shape for n in new if n.kind == "field"}
    if any(
        b.value_shape != shapes[bindings[b.quantity_id]]
        for b in observation.blocks
        if b.quantity_id in bindings
    ):
        raise FitProblem(
            "binding_error",
            "Measured field shape differs from the argument shape",
        )
    domain = observation.supports["s0"]
    roles = tuple(b.role for b in observation.blocks)
    expected_roles = {
        "rlc": ("excitation", "response"),
        "plate": ("response", "response", "known", "excitation"),
    }.get(cohort, ("response",) * len(names))
    expected_supports = (
        ("s0", "s1", "s0", "s0") if cohort == "plate" else ("s0",) * len(names)
    )
    if (
        graph.coordinates != domain.axes
        or roles != expected_roles
        or tuple(b.support for b in observation.blocks) != expected_supports
        or (cohort == "euler" and domain.location != "cell_center")
        or (cohort == "maxwell" and domain.units != ("s", "m", "m", "m"))
        or (
            cohort == "rlc"
            and (
                domain.units != ("s",)
                or tuple(b.unit for b in observation.blocks) != ("V", "A")
            )
        )
    ):
        raise FitProblem(
            "unsupported_observation",
            "Public acquisition layout differs from the solver contract",
        )
    if domain.kind == "grid" and any(
        len(x) < 2
        or x[1] <= x[0]
        or not np.allclose(np.diff(x), x[1] - x[0], rtol=1e-5, atol=0)
        for x in domain.coordinates
    ):
        raise FitProblem(
            "unsupported_observation",
            "Expected uniformly spaced increasing grid coordinates",
        )
    return Adapter(
        cohort,
        bits,
        {k: aliases[k] for k in reference.parameters},
        ("c",) if cohort == "maxwell" else (),
    )


def closed_bindings(observation, graph):
    """Fixed public measurement-to-field map of the frozen closed baseline."""
    cohort = acquisition(observation)
    fields = (
        FIELDS[cohort]
        if cohort != "scalar"
        else (next(n.name for n in graph.nodes if n.kind == "field"),)
    )
    return {
        b.quantity_id: name
        for b, name in zip(observation.blocks, fields, strict=True)
        if name is not None
    }


def prefix_length(observation, cohort):
    domain = observation.supports["s0"]
    if cohort == "plate":
        return len(np.unique(domain.coordinates[:, 0])) - 1
    n = domain.sample_shape[0]
    if cohort == "scalar":
        return fitting_cut(n)
    if cohort == "yeoh":
        return max(5, int(0.65 * n))
    return int(0.65 * n)


def response_prefix(observation, stop):
    """Hide suffix responses while retaining public evaluation axes and inputs."""
    blocks = []
    for b in observation.blocks:
        if b.role != "response":
            blocks.append(b)
            continue
        m = np.ones(b.values.shape, bool) if b.mask is None else b.mask.copy()
        m[stop:] = False
        if not m.any():
            raise FitProblem(
                "insufficient_data",
                f"No prefix measurements for {b.quantity_id}",
            )
        values = b.values.copy()
        values[stop:] = 0
        blocks.append(replace(b, values=values, mask=m))
    return replace(observation, blocks=blocks)


def _selection(observation, cohort, stop):
    """Truncate at the outer fitting cut before applying an inner split."""
    supports = {}
    for name, d in observation.supports.items():
        if d.kind == "grid":
            supports[name] = replace(
                d, coordinates=(d.coordinates[0][:stop], *d.coordinates[1:])
            )
        elif cohort == "plate":
            loads = np.unique(d.coordinates[:, 0])[:stop]
            count = np.count_nonzero(np.isin(d.coordinates[:, 0], loads))
            conn = (
                None
                if d.connectivity is None
                else d.connectivity[(d.connectivity < count).all(1)]
            )
            supports[name] = replace(
                d, coordinates=d.coordinates[:count], connectivity=conn
            )
        else:
            supports[name] = replace(d, coordinates=d.coordinates[:stop])
    blocks = []
    for b in observation.blocks:
        n = supports[b.support].sample_shape[0]
        blocks.append(
            replace(
                b,
                values=b.values[:n],
                mask=None if b.mask is None else b.mask[:n],
            )
        )
    return Observation(observation.id, supports, blocks)


@dataclass
class CollectionFit:
    """Keep parameter evidence, residuals and independently predicted fields."""

    status: str
    message: str = ""
    method: str | None = None
    parameters: dict = field(default_factory=dict)
    sd: dict = field(default_factory=dict)
    parameter_status: dict = field(default_factory=dict)
    effective: dict = field(default_factory=dict)
    effective_sd: dict = field(default_factory=dict)
    rank: int | None = None
    columns: int = 0
    condition: float | None = None
    cut: int | None = None
    residual_kind: str | None = None
    residual: float | None = None
    reconstruction_kind: str | None = None
    reconstruction_nmse: float | None = None
    reconstruction_status: str = "not_attempted"
    predictions: dict = field(default_factory=dict, repr=False)
    seconds: float = 0.0


def _specialized(observation, adapter):
    c, bits = adapter.cohort, adapter.options
    cut = prefix_length(observation, c)
    if cut < (2 if c == "plate" else 4):
        raise FitProblem(
            "insufficient_data", "Too little data for the adapter split"
        )
    configure_dependencies()
    controlled = (
        observation if c == "plate" else response_prefix(observation, cut)
    )
    options = {"isolate_suffix": True} if c == "plate" else {}
    f = FITTERS[c](controlled, bits, **options)
    if not f.success or not all(np.isfinite(v) for v in f.parameters.values()):
        raise FitProblem("numerical_failure", f.note)
    columns = len(adapter.names) - len(adapter.fixed)
    # Map means are profiled over space; the rank covers modulation only.
    rank_columns = (
        (3 if bits[0] else 0)
        if c == "acoustics"
        else columns - int(c == "plate" and bits[1])
    )
    rank_deficient = f.rank < rank_columns
    partial = c == "acoustics" or (c == "plate" and bits[1])
    kinds = {}
    for name in f.parameters:
        kinds[name] = (
            "fixed"
            if name in adapter.fixed
            else "profile_mean"
            if name.endswith("_mean")
            else "rank_unverified"
            if name == "J_m" and partial
            else "rank_deficient"
            if rank_deficient
            else "estimated"
        )
    status = (
        "rank_deficient"
        if rank_deficient
        else "partial_identifiability"
        if partial
        else "ok"
    )
    named = {}
    for name in f.parameters:
        base = name.removesuffix("_mean")
        named[name] = adapter.names[base] + (" mean" if name != base else "")
    params = {named[name]: value for name, value in f.parameters.items()}
    blocks = responses(observation)
    pred = {}
    nmse = None
    kind = "constitutive_curve" if c == "yeoh" else "dynamic_forward"
    recon_status = "not_available"
    if f.prediction is not None:
        if len(f.prediction) != len(blocks) or any(
            np.shape(v) != b.values.shape or not np.isfinite(v).all()
            for b, v in zip(blocks, f.prediction, strict=True)
        ):
            recon_status = "invalid_output"
        else:
            pred = {
                b.quantity_id: v
                for b, v in zip(blocks, f.prediction, strict=True)
            }
            available = [
                (b, v)
                for b, v in zip(blocks, f.prediction, strict=True)
                if b.mask is None or b.mask[cut:].any()
            ]
            if available:
                bs, vs = zip(*available)
                nmse = error(bs, vs, slice(cut, None))
            recon_status = (
                "ok"
                if nmse is not None and np.isfinite(nmse)
                else "no_finite_score"
            )
    label = {
        "plate": "heldout_force_balance",
        "yeoh": "prefix_constitutive_fit",
        "rlc": "prefix_current_fit",
        "ns": "prefix_vorticity_equation",
        "euler": "prefix_flux_equation",
        "maxwell": "prefix_curl_equations",
        "acoustics": "prefix_pressure_equation",
    }[c]
    return CollectionFit(
        status,
        f.note,
        f"specialized_{c}",
        params,
        {named[k]: f.sd.get(k) for k in named},
        {named[k]: v for k, v in kinds.items()},
        rank=f.rank,
        columns=rank_columns,
        condition=f.condition,
        cut=cut,
        residual_kind=label,
        residual=f.residual
        if f.residual is not None and np.isfinite(f.residual)
        else None,
        reconstruction_kind=kind if pred else None,
        reconstruction_nmse=nmse if recon_status == "ok" else None,
        reconstruction_status=recon_status,
        predictions=pred,
    )


def fit_frozen_graph(observation, graph, bindings, *, allow_fixed=False):
    """Run only a compatible fit after graph selection."""
    start = perf_counter()
    if graph is None:
        return CollectionFit("invalid_decode")
    try:
        if acquisition(observation) == "scalar":
            fit = fit_graph(
                observation, graph, bindings, allow_fixed=allow_fixed
            )
            pred = {}
            if fit.prediction is not None:
                pred = {
                    next(
                        q
                        for q, n in bindings.items()
                        if n == fit.equation.field
                    ): fit.prediction
                }
            result = CollectionFit(
                fit.status,
                fit.message,
                "generic_scalar",
                {
                    k: p.value if p.value is not None else p.magnitude
                    for k, p in fit.original.items()
                },
                parameter_status={k: p.status for k, p in fit.original.items()},
                effective=fit.effective,
                effective_sd=fit.effective_sd,
                rank=fit.rank,
                columns=fit.columns,
                condition=fit.condition,
                cut=fit.cut,
                residual_kind="suffix_weak_equation",
                residual=fit.suffix_weak_nmse,
                reconstruction_kind="dynamic_forward" if pred else None,
                reconstruction_nmse=fit.suffix_forward_nmse,
                reconstruction_status=fit.forward_status,
                predictions=pred,
            )
        else:
            adapter = match_adapter(observation, graph, bindings)
            result = _specialized(observation, adapter)
    except FitProblem as exc:
        result = CollectionFit(exc.status, str(exc))
    except STANDARD_ERRORS as exc:
        result = CollectionFit("numerical_failure", str(exc))
    result.seconds = perf_counter() - start
    return result


def assess_frozen_graph(observation, graph, bindings, *, restrictions=None):
    """Return a prefix-only Lab 2 ledger and an optional zero restriction."""
    if graph is None:
        return {"status": "invalid_decode", "decisions": []}, None
    cohort = acquisition(observation)
    if cohort == "scalar":
        result = assess_graph(observation, graph, bindings)
        if restrictions is not None:
            restrictions.extend(
                (d.coefficient.name, d.decision, d.graph)
                for d in result.decisions
                if d.supported and d.graph is not None
            )
        return {
            "status": result.status,
            "message": result.message,
            "selected": result.selected,
            "decisions": [
                dict(
                    parameter=d.coefficient.name,
                    decision=d.decision,
                    reason=d.reason,
                    supported=d.supported,
                    estimate=d.estimate,
                    sd=d.sd,
                    z=d.z,
                    delta=d.delta,
                )
                for d in result.decisions
            ],
        }, result.graph if result.selected else None
    try:
        adapter = match_adapter(observation, graph, bindings)
    except FitProblem as exc:
        return {
            "status": exc.status,
            "message": str(exc),
            "decisions": [],
        }, None

    candidate = {
        "yeoh": "C20",
        "plate": "C01",
        "rlc": "R",
        "acoustics": "epsilon",
    }.get(cohort)
    if candidate not in adapter.names:
        return {"status": "no_supported_restriction", "decisions": []}, None
    name = adapter.names[candidate]
    decision = dict(parameter=name, decision="uncertain", supported=False)
    report = dict(status="abstained", decisions=[decision], selected=None)

    def finish():
        if restrictions is not None and decision["supported"]:
            restrictions.append((name, decision["decision"], reduced))
        return report, None

    if candidate == "epsilon":
        decision["reason"] = (
            "frequency and phase are unidentified under zero modulation"
        )
        return report, None

    try:
        reduced = _zero_substitute(graph, name)
        restricted = match_adapter(observation, reduced, bindings)
        if restricted.cohort != cohort or restricted.names != {
            k: v for k, v in adapter.names.items() if k != candidate
        }:
            raise FitProblem(
                "unsupported_restriction",
                "Zero restriction changes other parameters",
            )
        selection = _selection(
            observation, cohort, prefix_length(observation, cohort)
        )
        decision["supported"] = True
        full, small = [
            _specialized(selection, x) for x in (adapter, restricted)
        ]
        e1, e0 = (
            (full.residual, small.residual)
            if cohort == "plate"
            else (full.reconstruction_nmse, small.reconstruction_nmse)
        )
        estimate, sd = full.parameters[name], full.sd.get(name)
        decision.update(
            estimate=estimate,
            sd=sd,
            delta=e0 - e1 if e0 is not None and e1 is not None else None,
            comparison="inner_force_balance"
            if cohort == "plate"
            else "inner_response_nmse",
        )
        if (
            full.status != "ok"
            or small.status != "ok"
            or full.condition is None
            or full.condition >= CONDITION_MAX
            or sd is None
            or sd <= 0
            or not np.isfinite(sd)
            or decision["delta"] is None
            or not np.isfinite(decision["delta"])
        ):
            decision["reason"] = "unreliable uncertainty or inner comparison"
            return finish()
        z = _lab2()["z_score"](estimate, sd**2)
        if not np.isfinite(z) or (
            cohort == "rlc" and estimate <= 0.001 * (1 + 1e-5)
        ):
            decision["reason"] = "unreliable uncertainty at the parameter bound"
            return finish()
        decision["z"] = z
        if _lab2()["keep_element"](z, threshold=NULL_THRESHOLD):
            decision.update(decision="retain", reason="lab2_null_distance")
            report["status"] = "ok"
        else:
            # The fitted coefficients are nonnegative and the Gaussian null is on a boundary.
            decision["reason"] = "near nonnegative boundary"
            if decision["delta"] > FORWARD_VETO:
                decision.update(
                    decision="retain", reason="inner_approximation_veto"
                )
                report["status"] = "ok"
        return finish()
    except (FitProblem, *STANDARD_ERRORS) as exc:
        decision["reason"] = str(exc)
        return finish()
