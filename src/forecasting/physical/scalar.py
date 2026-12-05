"""Weak modal least squares and independent forward prediction for scalar DAGs."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from scipy.fft import dstn
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.optimize import lsq_linear

from src.forecasting.full.fitting.common import error, uncertainty
from src.forecasting.physical.equation import (
    Equation,
    FitProblem,
    compile_equation,
)
from src.graph import ExpressionDAG
from src.observations import Observation

MAX_MODES = 8
MODE_POWER_FLOOR = 0.012
RANK_RTOL = 1e-6
QUAD_POINTS, QUAD_WEIGHTS = np.polynomial.legendre.leggauss(5)


@dataclass(frozen=True)
class OriginalParameter:
    """Interpretation of a fitted effective coefficient in the original graph."""

    status: str
    value: float | None = None
    magnitude: float | None = None


@dataclass
class GraphFit:
    """Separate regression, parameter recovery and forward outcomes."""

    status: str
    message: str = ""
    equation: Equation | None = None
    effective: dict[str, float] = field(default_factory=dict)
    effective_sd: dict[str, float | None] = field(default_factory=dict)
    original: dict[str, OriginalParameter] = field(default_factory=dict)
    rank: int | None = None
    columns: int = 0
    condition: float | None = None
    modes: int = 0
    cut: int | None = None
    prefix_weak_nmse: float | None = None
    suffix_weak_nmse: float | None = None
    suffix_weak_status: str = "not_attempted"
    forward_status: str = "not_attempted"
    forward_message: str = ""
    suffix_forward_nmse: float | None = None
    prediction: np.ndarray | None = field(default=None, repr=False)
    seconds: float = 0.0
    forward_seconds: float = 0.0


@dataclass(frozen=True)
class Modes:
    """Selected Dirichlet sine products and their spatial frequencies."""

    basis: np.ndarray
    eigenvalues: np.ndarray

    @classmethod
    def from_prefix(cls, space, values, availability):
        """Select sine products using measured prefix energy only."""
        a = values[:, 1:-1, 1:-1]
        m = availability[:, 1:-1, 1:-1]
        if not m.any():
            raise FitProblem(
                "insufficient_data", "No measured interior samples in prefix"
            )
        power = np.mean(
            dstn(np.where(m, a, 0), type=1, axes=(1, 2), norm="ortho") ** 2,
            axis=0,
        )
        if power.max() <= 1e-24:
            raise FitProblem(
                "degenerate_data", "No excited spatial modes in prefix"
            )
        flat = np.argsort(-power.ravel(), kind="stable")[:MAX_MODES]
        flat = flat[power.ravel()[flat] >= MODE_POWER_FLOOR * power.max()]
        x, y = space
        i, j = np.array(np.unravel_index(flat, power.shape)) + 1

        def sine(axis, indices):
            length = axis[-1] - axis[0]
            k = np.pi * indices / length
            return np.sqrt(2 / (len(axis) - 1)) * np.sin(
                (axis[1:-1, None] - axis[0]) * k
            ), -(k**2)

        bx, lx = sine(x, i)
        by, ly = sine(y, j)
        return cls(bx[:, None] * by[None, :], np.stack((lx, ly)))

    def project(self, values, mask):
        """Project each measured frame with least squares on its observed pixels."""
        a = values[:, 1:-1, 1:-1].reshape(len(values), -1)
        m = mask[:, 1:-1, 1:-1].reshape(len(values), -1)
        basis = self.basis.reshape(a.shape[1], -1)
        coefficients = a @ basis
        for row in np.flatnonzero(~m.all(axis=1)):
            subset = m[row]
            fit, _, rank, _ = np.linalg.lstsq(
                basis[subset], a[row, subset], rcond=RANK_RTOL
            )
            coefficients[row] = fit if rank == basis.shape[1] else np.nan
        return coefficients

    def spatial(self, order):
        """Return the modal multiplier for zero or second derivatives per axis."""
        return self.eigenvalues[0] ** (order[1] // 2) * self.eigenvalues[1] ** (
            order[2] // 2
        )


def _weak_features(time, amplitudes):
    """Integrate each mode against a compact bump and its first two derivatives.

    The fitted cubic interpolant uses only samples from this split. Gaussian
    quadrature integrates the polynomial products on each time interval.
    """
    width = min(8, len(time) - 1)
    if width < 4:
        raise FitProblem(
            "insufficient_data", "Need at least five usable time frames"
        )
    midpoints = (time[:-1] + time[1:]) / 2
    half_intervals = np.diff(time) / 2
    quadrature = midpoints[:, None] + half_intervals[:, None] * QUAD_POINTS
    weights = half_intervals[:, None] * QUAD_WEIGHTS
    finite = np.isfinite(amplitudes).all(axis=1)
    if finite.sum() < 5:
        raise FitProblem("insufficient_data", "Too few full-rank modal frames")
    interpolated = CubicSpline(
        time[finite], amplitudes[finite], extrapolate=False
    )(quadrature)
    features = []
    for start in range(0, len(time) - width, 2):
        end = start + width
        if not finite[start : end + 1].all():
            continue
        halfwidth = (time[end] - time[start]) / 2
        s = (quadrature[start:end] - time[start]) / halfwidth - 1
        bump = 1 - s**2
        test = np.stack(
            (
                bump**3,
                6 * s * bump**2 / halfwidth,
                (-6 + 36 * s**2 - 30 * s**4) / halfwidth**2,
            )
        )
        features.append(
            np.einsum(
                "dij,ij,ijk->dk",
                test,
                weights[start:end] / halfwidth,
                interpolated[start:end],
            )
        )
    if not features:
        raise FitProblem("insufficient_data", "No complete integration window")
    return np.stack(features, axis=1)


def _system(equation, modes, weak):
    def column(terms):
        return sum(
            coefficient * weak[order[0]] * modes.spatial(order)
            for order, coefficient in terms.items()
        ).ravel()

    y = column(equation.known)
    design = (
        np.column_stack([column(term.terms) for term in equation.coefficients])
        if equation.coefficients
        else np.empty((len(y), 0))
    )
    if not np.isfinite(y).all() or not np.isfinite(design).all():
        raise FitProblem(
            "numerical_failure", "Nonfinite weak regression system"
        )
    return y, design


def _original(equation, weights):
    result = {
        name: OriginalParameter("cancelled")
        for name in equation.cancelled_parameters
    }
    occurrences = {}
    for term, w in zip(equation.coefficients, weights):
        for name, order in term.powers:
            occurrences.setdefault(name, []).append((term, order, w))
    for name, entries in occurrences.items():
        if len(entries) != 1 or len(entries[0][0].powers) != 1:
            result[name] = OriginalParameter("coupled_parameterization")
            continue
        term, order, w = entries[0]
        normalized = w / term.scale
        magnitude = float(abs(normalized) ** (1 / order))
        if order % 2 == 0 and normalized > 0:
            result[name] = OriginalParameter(
                "sign_ambiguous", magnitude=magnitude
            )
        else:
            value = float(np.copysign(magnitude, normalized))
            result[name] = OriginalParameter(
                "unique", value=value, magnitude=magnitude
            )
    return result


def _forward(equation, modes, weights, time, prefix):
    """Solve the modal companion systems using fixed coefficients and prefix ICs."""
    terms = dict(equation.known)
    declared_orders = set(terms)
    for term, weight in zip(equation.coefficients, weights):
        declared_orders.update(term.terms)
        for order, factor in term.terms.items():
            terms[order] = terms.get(order, 0.0) - weight * factor
    degree = max(order[0] for order in declared_orders)
    if not degree:
        raise FitProblem(
            "forward_unsupported", "Equation has no temporal evolution operator"
        )
    k = prefix.shape[1]
    polynomial = np.zeros((k, degree + 1))
    for order, factor in terms.items():
        polynomial[:, order[0]] += factor * modes.spatial(order)
    leading = polynomial[:, -1]
    if np.any(np.abs(leading) <= 1e-12 * np.max(np.abs(polynomial), axis=1)):
        raise FitProblem(
            "forward_degenerate",
            "Leading time coefficient vanishes at a retained mode",
        )
    generator = np.zeros((k, degree, degree))
    if degree == 2:
        generator[:, 0, 1] = 1
    generator[:, -1, :] = -polynomial[:, :-1] / leading[:, None]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        design = expm((time - time[0])[:, None, None, None] * generator)[
            :, :, 0, :
        ]
    valid = np.isfinite(prefix).all(axis=1)
    initial = []
    for mode in range(k):
        amplitude, _, rank, _ = np.linalg.lstsq(
            design[: len(prefix), mode][valid],
            prefix[valid, mode],
            rcond=RANK_RTOL,
        )
        if rank != degree:
            raise FitProblem(
                "forward_degenerate", "Modal initial state is unidentifiable"
            )
        initial.append(amplitude)
    prediction = np.einsum(
        "tkp,kp,ijk->tij", design, np.array(initial), modes.basis
    )
    if not np.isfinite(prediction).all():
        raise FitProblem(
            "forward_numerical_failure", "Nonfinite forward prediction"
        )
    return np.pad(prediction, ((0, 0), (1, 1), (1, 1)))


def _measurement(observation, equation, field_bindings):
    try:
        observation.validate()
    except (TypeError, ValueError, KeyError) as exc:
        raise FitProblem("unsupported_observation", str(exc)) from exc
    matches = [
        block
        for block in observation.blocks
        if field_bindings.get(block.quantity_id) == equation.field
    ]
    if len(matches) != 1:
        raise FitProblem(
            "binding_error",
            "Expected exactly one public quantity bound to the reachable field",
        )
    block = matches[0]
    domain = observation.supports[block.support]
    if (
        domain.kind != "grid"
        or domain.location != "vertex"
        or domain.axes != equation.coordinates
        or block.value_shape
        or block.role != "response"
        or np.iscomplexobj(block.values)
    ):
        raise FitProblem(
            "unsupported_observation",
            "Expected real scalar response on a matching vertex grid",
        )
    time, *space = domain.coordinates
    if np.any(np.diff(time) <= 0) or any(
        len(axis) < 3
        or axis[-1] <= axis[0]
        or not np.allclose(np.diff(axis), np.diff(axis)[0], rtol=1e-6, atol=0)
        for axis in space
    ):
        raise FitProblem(
            "unsupported_observation",
            "Need increasing time and uniform increasing spatial axes",
        )
    mask = (
        np.ones_like(block.values, dtype=bool)
        if block.mask is None
        else block.mask
    )
    return block, time, space, mask


def fitting_cut(frame_count: int) -> int:
    """Return the historical boundary between fitting and evaluation."""
    return max(8, int(0.65 * frame_count))


def fit_graph(
    observation: Observation,
    graph: ExpressionDAG,
    field_bindings: dict[str, str],
    *,
    allow_fixed: bool = False,
) -> GraphFit:
    """Estimate coefficients using the legacy fitting prefix and score the suffix.

    Args:
        observation: Public scalar field measurements on a rectangular grid.
        graph: The supplied expression DAG, kept intact.
        field_bindings: Public quantity IDs mapped to predicted field names.
        allow_fixed: Evaluate a parameter-free restriction by estimating its
            modal initial conditions and scoring the resulting forward field.

    Returns:
        Fit status, effective and original parameter interpretations, weak
        residuals, and independent forward predictions where executable.
    """
    start = perf_counter()
    result = GraphFit("not_attempted")
    try:
        equation = result.equation = compile_equation(
            graph, allow_fixed=allow_fixed
        )
        names = [term.name for term in equation.coefficients]
        result.columns = len(names)
        block, time, space, mask = _measurement(
            observation, equation, field_bindings
        )
        cut = result.cut = fitting_cut(len(time))
        prefix_values, prefix_mask = block.values[:cut], mask[:cut]
        modes = Modes.from_prefix(space, prefix_values, prefix_mask)
        prefix = modes.project(prefix_values, prefix_mask)
        result.modes = prefix.shape[1]
        if not names:
            result.rank = 0
            result.suffix_weak_status = "fixed_equation"
            weights = np.empty(0)
        else:
            weights = _regress(
                result, equation, modes, time[:cut], prefix, names
            )
        result.status = "ok"
    except FitProblem as exc:
        return replace(
            result,
            status=exc.status,
            message=str(exc),
            seconds=perf_counter() - start,
        )
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        return replace(
            result,
            status="numerical_failure",
            message=str(exc),
            seconds=perf_counter() - start,
        )

    if names:
        _suffix_weak(
            result,
            equation,
            modes,
            time[cut:],
            block.values[cut:],
            mask[cut:],
            weights,
        )

    forward_start = perf_counter()
    # A coupled monomial fit can be inconsistent with any single original
    # parameter vector. Keep its effective residual and skip propagation.
    if any(
        p.status == "coupled_parameterization" for p in result.original.values()
    ):
        result.forward_status = "forward_unsupported"
        result.forward_message = "Coupled effective weights lack a verified original parameter realization"
    else:
        try:
            result.prediction = _forward(equation, modes, weights, time, prefix)
            result.forward_status = "ok"
            if mask[cut:].any():
                with np.errstate(over="raise", invalid="raise"):
                    result.suffix_forward_nmse = error(
                        [block], [result.prediction], slice(cut, None)
                    )
        except FitProblem as exc:
            result.forward_status, result.forward_message = exc.status, str(exc)
        except (
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            result.forward_status, result.forward_message = (
                "forward_numerical_failure",
                str(exc),
            )
    result.forward_seconds = perf_counter() - forward_start
    result.seconds = perf_counter() - start
    return result


def _regress(result, equation, modes, time, prefix, names):
    y, design = _system(equation, modes, _weak_features(time, prefix))
    norm = np.linalg.norm(y)
    if norm <= 1e-12:
        raise FitProblem(
            "degenerate_data",
            "Fixed side has negligible measured weak energy",
        )
    scale = np.linalg.norm(design, axis=0).clip(min=1e-20)
    scores = np.linalg.svd(design / scale, compute_uv=False)
    result.rank = int(
        np.count_nonzero(scores > max(scores[0] * RANK_RTOL, 1e-12))
    )
    if result.rank != len(names):
        raise FitProblem(
            "rank_deficient",
            "Effective coefficients are not independently identifiable",
        )
    result.condition = float(scores[0] / scores[-1])
    lower = np.array(
        [0 if term.nonnegative else -np.inf for term in equation.coefficients]
    )
    fitted = lsq_linear(
        design / scale, y, bounds=(lower, np.inf), method="bvls"
    )
    weights = fitted.x / scale
    if not fitted.success or not np.isfinite(weights).all():
        raise FitProblem(
            "numerical_failure",
            "Least squares failed to produce finite coefficients",
        )
    residual = design @ weights - y
    result.effective = dict(zip(names, weights.tolist()))
    result.effective_sd, _, _ = uncertainty(design, residual, names)
    result.original = _original(equation, weights)
    result.prefix_weak_nmse = float(np.linalg.norm(residual) ** 2 / norm**2)
    return weights


def _suffix_weak(result, equation, modes, time, values, mask, weights):
    try:
        suffix = modes.project(values, mask)
        ys, xs = _system(equation, modes, _weak_features(time, suffix))
        norm = np.linalg.norm(ys)
        if norm <= 1e-12:
            raise FitProblem(
                "degenerate_data",
                "Fixed side has negligible suffix weak energy",
            )
        result.suffix_weak_nmse = float(
            np.linalg.norm(xs @ weights - ys) ** 2 / norm**2
        )
        result.suffix_weak_status = "ok"
    except FitProblem as exc:
        result.suffix_weak_status = exc.status
    except (FloatingPointError, OverflowError, np.linalg.LinAlgError):
        result.suffix_weak_status = "numerical_failure"
