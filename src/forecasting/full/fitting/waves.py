"""Public-observation heat, wave, electromagnetic and acoustic fitting."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import resample

from src.forecasting.full.fitting.common import (
    Fit,
    error,
    filled,
    linfit,
    responses,
    uncertainty,
)
from src.forecasting.scalar.fit import ModalData
from src.observations import Observation
from src.physics import constrained


def scalar(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Fit a heat or wave equation using the existing modal procedure."""
    d = ModalData(o)
    order = bits[0] + 1
    loss = bool(bits[1])
    names = ["alpha" if order == 1 else "c"] + (
        ["beta" if order == 1 else "gamma"] if loss else []
    )
    initial = (
        None
        if not warm or names[0] not in warm
        else [warm.get(k, 0.15) for k in names]
    )
    f = d.fit(order, loss, warm=initial)
    return Fit(
        dict(zip(names, f.parameters.tolist())),
        {k: float(v) if np.isfinite(v) else None for k, v in zip(names, f.sd)},
        f.error,
        f.prefix_error,
        f.rank,
        f.condition if np.isfinite(f.condition) else None,
        f.success,
        [f.prediction],
        "Lab 1 modal fit",
    )


def spectral(a: np.ndarray, axes, axis: int, order: int = 1) -> np.ndarray:
    """Compute a periodic spectral derivative along the requested axis."""
    k = (
        2
        * np.pi
        * np.fft.fftfreq(a.shape[axis], d=axes[axis][1] - axes[axis][0])
    )
    shape = [1] * a.ndim
    shape[axis] = len(k)
    return np.fft.ifft(
        np.fft.fft(a, axis=axis) * (1j * k.reshape(shape)) ** order, axis=axis
    ).real


def maxwell(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Estimate electromagnetic coefficients and propagate measured fields."""
    axes = o.supports["s0"].coordinates
    t, *space = axes
    blocks = responses(o)
    E, H = map(filled, blocks)
    cut = int(0.65 * len(t))
    _, light = constrained.maxwell_reference()

    def curl(a):
        return np.stack(
            [
                spectral(a[..., (i + 2) % 3], axes, (i + 1) % 3 + 1)
                - spectral(a[..., (i + 1) % 3], axes, (i + 2) % 3 + 1)
                for i in range(3)
            ],
            -1,
        )

    s = slice(1, cut - 1)
    k1, sd1, r1, _, e1 = linfit(
        curl(H)[s][..., None],
        np.gradient(E, t, axis=0)[s] / light,
        ["a"],
        (0.01, 2.0),
    )
    k2, sd2, r2, _, e2 = linfit(
        -curl(E)[s][..., None],
        np.gradient(H, t, axis=0)[s] / light,
        ["b"],
        (0.01, 3.0),
    )
    a, b = k1["a"], k2["b"]
    eps, mu = 1 / a, 1 / b
    k = np.stack(
        np.meshgrid(
            *[2 * np.pi * np.fft.fftfreq(len(x), d=x[1] - x[0]) for x in space],
            indexing="ij",
        ),
        -1,
    )
    km = np.linalg.norm(k, axis=-1)
    omega = light * np.sqrt(a * b) * km
    eh = np.fft.fftn(E[0], axes=(0, 1, 2))
    hh = np.fft.fftn(H[0], axes=(0, 1, 2))
    kh = k / np.maximum(km[..., None], 1e-30)
    el = (eh * kh).sum(-1)[..., None] * kh
    hl = (hh * kh).sum(-1)[..., None] * kh
    wt = t[:, None, None, None] * omega
    cs = np.cos(wt)[..., None]
    sn = (t[:, None, None, None] * np.sinc(wt / np.pi))[..., None]
    pe = np.fft.ifftn(
        el + cs * (eh - el) + sn * light * a * 1j * np.cross(k, hh),
        axes=(1, 2, 3),
    ).real
    ph = np.fft.ifftn(
        hl + cs * (hh - hl) - sn * light * b * 1j * np.cross(k, eh),
        axes=(1, 2, 3),
    ).real
    return Fit(
        {"c": light, "epsilon_r": eps, "mu_r": mu},
        {
            "epsilon_r": None if sd1["a"] is None else sd1["a"] / a**2,
            "mu_r": None if sd2["b"] is None else sd2["b"] / b**2,
        },
        error(blocks, [pe, ph], slice(cut, None)),
        (e1 + e2) / 2,
        r1 + r2,
        1.0,
        True,
        [pe, ph],
        "public Fourier initial fields and exact modal Maxwell evolution; c fixed by SI units",
    )


def acoustics(
    o: Observation, bits: tuple[int, ...], warm: dict | None = None
) -> Fit:
    """Profile acoustic material parameters and reconstruct field responses."""
    axes = o.supports["s0"].coordinates
    t, x, y = axes
    blocks = responses(o)
    P, V = map(filled, blocks)
    cut = int(0.65 * len(t))
    p = P[:cut]
    v = V[:cut]
    ts = t[:cut]
    pt = np.gradient(p, ts, axis=0)
    vt = np.gradient(v, ts, axis=0)
    grad = np.stack([spectral(p, axes, j) for j in (1, 2)], -1)
    div = spectral(v[..., 0], axes, 1) + spectral(v[..., 1], axes, 2)
    invrho = np.clip(
        -np.sum(vt * grad, axis=(0, 3))
        / np.maximum(np.sum(grad**2, axis=(0, 3)), 1e-10),
        0.15,
        4.0,
    )
    rho = 1 / gaussian_filter(invrho, 0.7, mode="wrap")

    def profile(z):
        amp, freq, phase = z
        angle = 2 * np.pi * freq * ts + phase
        b = 1 + amp * np.sin(angle)
        bt = amp * 2 * np.pi * freq * np.cos(angle)
        Y = -b[:, None, None] * pt - bt[:, None, None] * p
        K = np.clip(
            np.sum(Y * div, axis=0) / np.maximum(np.sum(div**2, axis=0), 1e-10),
            0.15,
            4.0,
        )
        K = gaussian_filter(K, 0.7, mode="wrap")
        return K, (K * div - Y) / max(np.linalg.norm(pt), 1e-10)

    if bits[0]:
        z0 = (
            [0.1, 1.5, 0.0]
            if not warm
            else [
                warm.get("epsilon", 0.1),
                warm.get("frequency", 1.5),
                warm.get("phase", 0.0),
            ]
        )
        fit = least_squares(
            lambda z: profile(z)[1].ravel(),
            np.clip(z0, [0, 0.3, -7], [0.6, 4.0, 7]),
            bounds=([0, 0.3, -7], [0.6, 4.0, 7]),
            max_nfev=18,
        )
        z = fit.x
        sd, r, c = uncertainty(
            fit.jac, fit.fun, ["epsilon", "frequency", "phase"]
        )
    else:
        z = np.array([0.0, 1.0, 0.0])
        sd = {}
        r = 0
        c = None
    K, residual = profile(z)
    amp, freq, phase = z
    n = min(16, len(x))
    xx = np.arange(n) * (x[1] - x[0]) * len(x) / n
    yy = np.arange(n) * (y[1] - y[0]) * len(y) / n

    def resize(a):
        return resample(resample(a, n, axis=0), n, axis=1)

    rh = np.maximum(resize(rho), 0.15)
    kk = np.maximum(resize(K), 0.15)
    p0 = resize(P[0])
    v0 = resize(V[0])
    ax = (xx, yy)

    def rhs(time, f):
        p, u, v = f.reshape(3, n, n)
        ang = 2 * np.pi * freq * time + phase
        b = 1 + amp * np.sin(ang)
        bt = amp * 2 * np.pi * freq * np.cos(ang)
        return np.stack(
            (
                -kk / b * (spectral(u, ax, 0) + spectral(v, ax, 1))
                - bt / b * p,
                -spectral(p, ax, 0) / rh,
                -spectral(p, ax, 1) / rh,
            )
        ).ravel()

    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        np.stack((p0, v0[..., 0], v0[..., 1])).ravel(),
        t_eval=t,
        rtol=1e-5,
        atol=1e-7,
        method="DOP853",
    )
    q = sol.y.T.reshape(len(sol.t), 3, n, n)
    if len(sol.t) != len(t):
        raise ValueError("short acoustic rollout")
    q = resample(resample(q, len(x), axis=2), len(y), axis=3)
    pred = [q[:, 0], np.moveaxis(q[:, 1:], 1, -1)]
    params = {"rho_mean": float(rho.mean()), "K_mean": float(K.mean())}
    if bits[0]:
        params.update(zip(("epsilon", "frequency", "phase"), z.tolist()))
    return Fit(
        params,
        sd,
        error(blocks, pred, slice(cut, None)),
        float(np.sum(residual**2)),
        r,
        c,
        True,
        pred,
        "profiled spatial material maps; reduced-grid spectral rollout; map means only reported",
    )
