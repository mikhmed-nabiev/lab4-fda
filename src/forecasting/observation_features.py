"""Shared public observation features for the original forecasting grid."""

import numpy as np
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree

from src.forecasting.full.fitting.common import filled
from src.observations import Observation

COHORTS = (
    "scalar",
    "acoustics",
    "euler",
    "ns",
    "maxwell",
    "plate",
    "yeoh",
    "rlc",
)


def acquisition(obs: Observation) -> str:
    """Identify the public measurement schema, not the generating structure."""
    domain = obs.supports["s0"]
    shapes = [b.value_shape for b in obs.blocks if b.role == "response"]
    if domain.kind == "mesh":
        return "plate"
    if domain.axes == ("stretch",):
        return "yeoh"
    if domain.axes == ("t",):
        return "rlc"
    if len(domain.axes) == 4:
        return "maxwell"
    return {
        ((),): "scalar",
        ((), (2,)): "acoustics",
        ((), (2,), ()): "euler",
        ((2,),): "ns",
    }[tuple(shapes)]


def features(o: Observation, cohort: str) -> tuple[np.ndarray, np.ndarray]:
    """Encode local traces on the rescaled measurement domain.

    Returns:
        Float32 features of shape (54, *grid_shape) and an occupancy mask
        of shape grid_shape. Invalid mesh cells are zeroed.
    """
    d = o.supports["s0"]
    channels = []
    mask = None
    if d.kind == "mesh":
        coord = d.coordinates
        loads = np.unique(coord[:, 0])
        n = len(coord) // len(loads)
        xy = coord[:n, 1:]
        tri = d.connectivity[: len(d.connectivity) // len(loads)]
        grid = np.stack(
            np.meshgrid(
                *[
                    np.linspace(xy[:, i].min(), xy[:, i].max(), 12)
                    for i in range(2)
                ],
                indexing="ij",
            ),
            -1,
        )
        mask = (
            Triangulation(*xy.T, triangles=tri).get_trifinder()(
                grid[..., 0], grid[..., 1]
            )
            >= 0
        )
        idx = cKDTree(xy).query(grid.reshape(-1, 2))[1]
        shape = mask.shape
        traces = []
        for b in o.blocks:
            if b.support == "s0":
                a = filled(b).reshape(len(loads), n, -1)
                traces.extend(
                    np.moveaxis(
                        a[:, idx].reshape(len(loads), *shape, -1), -1, 0
                    )
                )
            else:
                a = filled(b).reshape(len(loads), -1)
                traces.append(
                    np.broadcast_to(
                        a.mean(1)[:, None, None], (len(loads), *shape)
                    )
                )
    elif cohort in ("yeoh", "rlc"):
        shape = (64,)
        mask = np.ones(shape, bool)
        traces = []
        for b in o.blocks:
            a = filled(b)
            i = np.linspace(0, len(a) - 1, 64).round().astype(int)
            traces.append(a[i][None])
    else:
        dims = len(d.axes) - 1
        shape = (6,) * 3 if dims == 3 else (12,) * 2
        mask = np.ones(shape, bool)
        traces = []
        for b in o.blocks:
            a = filled(b).reshape(
                len(d.coordinates[0]), *map(len, d.coordinates[1:]), -1
            )
            for j, m in enumerate(shape, 1):
                a = np.take(
                    a,
                    np.linspace(0, a.shape[j] - 1, m).round().astype(int),
                    axis=j,
                )
            traces.extend(np.moveaxis(a, -1, 0))
    # Six statistics per component, max seven components (plate). For 1D
    # curves the local value and measurement-coordinate differences are retained.
    for a in traces[:7]:
        scale = max(np.sqrt(np.mean(a * a)), 1e-12)
        v = a / scale
        change = np.diff(v, axis=0) if len(v) > 1 else np.gradient(v, axis=1)
        local = np.sqrt(np.mean(v * v, axis=0))
        channels.extend(
            [
                v.mean(0),
                v[0],
                v[-1],
                local,
                np.sqrt(np.mean(change * change, axis=0)),
                np.full(shape, np.log1p(scale)),
            ]
        )
    channels.extend([np.zeros(shape)] * (42 - len(channels)))
    for i in range(3):
        if i < len(shape):
            v = np.linspace(-1, 1, shape[i])
            s = [1] * len(shape)
            s[i] = len(v)
            channels.append(np.broadcast_to(v.reshape(s), shape))
        else:
            channels.append(np.zeros(shape))
    if d.kind == "grid":
        duration = d.coordinates[0][-1] - d.coordinates[0][0]
    else:
        duration = np.ptp(d.coordinates[:, 0])
    channels.append(np.full(shape, np.log(max(float(duration), 1e-12))))
    channels.extend(np.full(shape, float(cohort == c)) for c in COHORTS)
    x = np.stack(channels).astype(np.float32)
    x[:, ~mask] = 0
    return x, mask.astype(np.float32)
