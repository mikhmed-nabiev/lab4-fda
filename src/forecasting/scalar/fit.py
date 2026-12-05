"""Observation-only modal fitting for the scalar grammar (homogeneous Dirichlet BC).

The modal basis is inferred from public coordinates and the fitting prefix,
never from the generating modal configuration. All errors use available samples.
"""

import sys
from dataclasses import dataclass

import numpy as np
from scipy.fft import dstn
from scipy.optimize import least_squares

from src.physics.pilots import SOURCE_ROOT, _load_file


def reference(path, name):
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return _load_file(
            SOURCE_ROOT / "Membrane-and-temperature-dissipation" / path, name
        )
    finally:
        sys.dont_write_bytecode = previous


@dataclass
class ScalarFit:
    order: int
    loss: bool
    parameters: np.ndarray
    sd: np.ndarray
    rank: int
    condition: float
    prediction: np.ndarray
    error: float
    prefix_error: float
    success: bool
    modes: int

    @property
    def z(self):
        if not self.loss or not np.isfinite(self.sd[-1]) or self.sd[-1] <= 0:
            return np.nan
        return self.parameters[-1] / self.sd[-1]


class ModalData:
    def __init__(self, observation):
        block = observation.blocks[0]
        self.t, x, y = observation.supports[block.support].coordinates
        self.t = self.t - self.t[0]
        self.values = np.asarray(block.values, dtype=float)
        self.mask = (
            np.ones_like(self.values, dtype=bool)
            if block.mask is None
            else block.mask
        )
        self.cut = max(8, int(0.65 * len(self.t)))
        # Estimate excited modes using only the fitting prefix, including masked samples.
        a = self.values[:, 1:-1, 1:-1]
        m = self.mask[:, 1:-1, 1:-1]
        coeff = dstn(np.where(m, a, 0.0), type=1, axes=(1, 2), norm="ortho")
        power = np.mean(coeff[: self.cut] ** 2, axis=0)
        index = np.argsort(power.ravel())[::-1][:8]
        index = index[power.ravel()[index] >= max(power.max() * 0.012, 1e-24)]
        if not len(index):
            index = np.array([0])
        k, mode_y = np.unravel_index(index, power.shape)
        k, mode_y = k + 1, mode_y + 1
        lx, ly = x[-1] - x[0], y[-1] - y[0]
        modes = reference("src/models.py", "_lab4_modal_reference").RectModes(
            tuple(zip(k, mode_y)), lx, ly
        )
        points = np.stack(np.meshgrid(x - x[0], y - y[0], indexing="ij"), -1)
        self.basis = modes.basis(points.reshape(-1, 2)).reshape(
            len(x), len(y), len(k)
        )
        self.eig = modes.eigenvalues
        A = self.basis.reshape(-1, len(k))
        # Fit modal amplitudes at each time with the actual availability mask.
        self.a = np.stack(
            [
                np.linalg.lstsq(
                    A[mask.ravel()], frame.ravel()[mask.ravel()], rcond=1e-8
                )[0]
                for frame, mask in zip(self.values, self.mask)
            ]
        )
        self.scale = max(np.linalg.norm(self.a[: self.cut]), 1e-12)

    def design(self, order, parameters, t):
        transport = parameters[0]
        loss = parameters[1] if len(parameters) == 2 else 0.0
        t = t[:, None]
        if order == 1:
            return np.exp(-t * (transport * self.eig + loss))[..., None]
        w = np.sqrt(transport**2 * self.eig - loss**2 + 0j)
        # sin(w*t)/w has a continuous critical-damping limit.
        s = t * np.sinc(t * w / np.pi)
        return np.stack(
            (np.exp(-loss * t) * np.cos(t * w), np.exp(-loss * t) * s), -1
        ).real

    def fit(self, order, loss, warm=None, multistart=True):
        cut = self.cut

        def profile(p, full=False):
            design = self.design(order, p, self.t[:cut])
            a = self.a[:cut]
            amplitudes = np.einsum(
                "kpt,tk->kp", np.linalg.pinv(design.transpose(1, 0, 2)), a
            )
            if full:
                design = self.design(order, p, self.t)
            return np.einsum("tkp,kp->tk", design, amplitudes)

        def residual(p):
            return ((profile(p) - self.a[:cut]) / self.scale).ravel()

        starts = (
            ([0.025, 0.065, 0.12] if order == 1 else [0.7, 1.0, 1.4])
            if multistart
            else ([0.065] if order == 1 else [1.0])
        )
        low, high = ([0.001], [0.35]) if order == 1 else ([0.15], [2.5])
        if loss:
            low += [0.0]
            high += [2.5]
        starts = [np.array([s, 0.15] if loss else [s]) for s in starts]
        if warm is not None:
            starts.insert(0, np.clip(warm, low, high))
        fits = [
            least_squares(
                residual,
                p,
                bounds=(low, high),
                max_nfev=60,
                ftol=1e-7,
                xtol=1e-7,
                gtol=1e-7,
            )
            for p in starts
        ]
        result = min(fits, key=lambda f: np.dot(f.fun, f.fun))
        p = result.x
        prediction = np.einsum("tk,ijk->tij", profile(p, full=True), self.basis)
        # Profiled Jacobian accounts for fitted modal initial conditions. Cluster
        # by time windows, with an iid floor, as in Lab 3's uncertainty estimate.
        J = result.jac
        scales = np.maximum(np.linalg.norm(J, axis=0), 1e-14)
        U, s, V = np.linalg.svd(J / scales, full_matrices=False)
        good = s > max(s[0] * 1e-6, 1e-12)
        rank = int(good.sum())
        condition = float(s[0] / s[-1]) if rank == len(p) else np.inf
        sd = np.full(len(p), np.nan)
        dof = result.fun.size - len(p) - len(self.eig) * order
        if rank == len(p) and dof > 0 and condition < 1e4:
            pinv = np.linalg.pinv(J, rcond=1e-8)
            contributions = (pinv * result.fun).reshape(len(p), cut, -1).sum(2)
            cluster = np.stack(
                [contributions[:, i : i + 4].sum(1) for i in range(0, cut, 4)],
                1,
            )
            variance = np.maximum(
                np.sum(cluster**2, 1)
                * cluster.shape[1]
                / max(1, cluster.shape[1] - 1),
                np.sum(pinv**2, 1) * np.dot(result.fun, result.fun) / dof,
            )
            sd = np.maximum(np.sqrt(variance), 1e-8)

        def error(sl):
            y, m = self.values[sl], self.mask[sl]
            return float(
                np.sum((prediction[sl][m] - y[m]) ** 2)
                / max(np.sum(y[m] ** 2), 1e-12)
            )

        return ScalarFit(
            order,
            loss,
            p,
            sd,
            rank,
            condition,
            prediction,
            error(slice(cut, None)),
            error(slice(None, cut)),
            bool(result.success and np.isfinite(prediction).all()),
            len(self.eig),
        )


def retention(full, reduced, tolerance=0.01):
    """Lab 2 null-distance plus held-out refit veto; abstain on unreliable fits."""
    if not full.success or not reduced.success:
        return "uncertain"
    # A reconstruction veto is meaningful even when the full covariance is singular.
    if reduced.error - full.error > tolerance:
        return "keep"
    if not np.isfinite(full.z) or full.rank != len(full.parameters):
        return "uncertain"
    keep = reference(
        "lab2-heat/src/heatlab2/decision.py", "_lab4_heat_decision"
    ).keep_element
    return "keep" if keep(full.z) else "remove"
