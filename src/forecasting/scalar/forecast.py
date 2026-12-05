"""Scalar typed-DAG forecasting by reaction–diffusion of structural logits."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.forecasting.scalar.fit import ModalData, retention
from src.graph import ExpressionDAG
from src.observations import Observation

CHOICES = ((1, False), (1, True), (2, False), (2, True))
AXES = ("t", "x", "y")


def reconstruct_graph(order, loss):
    """A derivative-order choice and optional loss mechanism, not a model ID."""
    g = ExpressionDAG(AXES)
    u = g.symbol("T" if order == 1 else "u", depends_on=AXES)
    transport = g.symbol("alpha" if order == 1 else "c", "parameter")
    lap = g.operation("laplacian", u, axes=["x", "y"])
    if order == 2:
        two = g.constant(2)
        transport = g.operation("power", transport, two)
    rhs = g.operation("multiply", transport, lap)
    if loss:
        coef = g.symbol("beta" if order == 1 else "gamma", "parameter")
        term = (
            g.operation(
                "multiply",
                two,
                coef,
                g.operation("differentiate", u, axis="t", order=1),
            )
            if order == 2
            else g.operation("multiply", coef, u)
        )
        rhs = g.operation("subtract", rhs, term)
    g.equation(g.operation("differentiate", u, axis="t", order=order), rhs)
    g.validate()
    return g


def canonical(graph):
    """Rooted ordered expression signatures, invariant to numeric node IDs."""
    signatures = []
    for node in graph.nodes:
        d = node.to_dict()
        d.pop("args", None)
        signatures.append(
            (
                json.dumps(d, sort_keys=True),
                tuple(signatures[j] for j in node.args),
            )
        )
    return tuple((signatures[a], signatures[b]) for a, b in graph.equations)


def target(graph):
    left, right = graph.equations[0]
    order = graph.nodes[left].attrs["order"]
    loss = graph.nodes[right].op == "subtract"
    assert canonical(graph) == canonical(reconstruct_graph(order, loss))
    return order - 1, int(loss)


def feature_maps(modal, size=12):
    """Local public time traces and derivative evidence on a coarse spatial grid."""
    u = np.einsum("tk,ijk->tij", modal.a, modal.basis)
    scale = max(np.sqrt(np.mean(u**2)), 1e-8)
    u /= scale
    dt = modal.t[1] - modal.t[0]
    ut = np.gradient(u, dt, axis=0)
    utt = np.gradient(ut, dt, axis=0)
    lap = np.einsum("tk,ijk->tij", -modal.a * modal.eig / scale, modal.basis)
    # Signed correlations and relative temporal/spatial magnitudes contain
    # local equation evidence without revealing fitted coefficients or labels.
    fields = (u, ut, utt, lap)
    rms = [np.sqrt(np.mean(f**2, axis=0)) for f in fields]
    features = [np.log1p(r) for r in rms]
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (1, 2)):
        features.append(
            np.mean(fields[i] * fields[j], axis=0) / (rms[i] * rms[j] + 1e-5)
        )
    time = np.linspace(0, len(u) - 1, 12).round().astype(int)
    features.extend(np.abs(u[time]))
    features += [modal.mask.mean(axis=0), np.full(u.shape[1:], modal.t[-1])]
    ix = np.linspace(0, u.shape[1] - 1, size).round().astype(int)
    iy = np.linspace(0, u.shape[2] - 1, size).round().astype(int)
    return np.asarray(features, dtype=np.float32)[:, ix][:, :, iy]


def laplace_neumann(h):
    """Cell-centered finite-volume Laplacian; unit cell spacing."""
    p = torch.nn.functional.pad(h, (1, 1, 1, 1), mode="replicate")
    return (
        p[:, :, 1:-1, :-2]
        + p[:, :, 1:-1, 2:]
        + p[:, :, :-2, 1:-1]
        + p[:, :, 2:, 1:-1]
        - 4 * h
    )


class Forecaster(nn.Module):
    def __init__(self, inputs=24, diffusivity=0.20, steps=8, direct=False):
        super().__init__()
        self.diffusivity, self.steps, self.direct = diffusivity, steps, direct
        self.dt = 0.5
        assert self.dt * diffusivity <= 0.25
        self.encoder = nn.Sequential(nn.Conv2d(inputs, 16, 1), nn.Tanh())
        self.reaction = nn.Sequential(
            nn.Conv2d(24, 24, 1), nn.Tanh(), nn.Conv2d(24, 8, 1)
        )
        self.readout = nn.Conv2d(8, 2, 1)

    def forward(self, x, return_states=False):
        e = self.encoder(x)
        h = x.new_zeros((len(x), 8, *x.shape[2:]))
        states, outputs = [], []
        for _ in range(1 if self.direct else self.steps):
            f = self.reaction(torch.cat((h, e), 1))
            h = (
                f
                if self.direct
                else h + self.dt * (self.diffusivity * laplace_neumann(h) + f)
            )
            outputs.append(self.readout(h).mean((2, 3)))
            if return_states:
                states.append(h)
        logits = torch.stack(outputs, 1)
        return (logits, torch.stack(states, 1)) if return_states else logits


def distribution(logits):
    """Joint probability induced by two structural Bernoulli decisions."""
    a, b = logits.sigmoid().unbind(-1)
    return torch.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), -1)


@dataclass
class Sample:
    id: str
    group: str
    partition: str
    x: np.ndarray
    y: tuple
    fits: list
    decisions: list
    weak: bool


def load_partition(root, partition):
    """Public data and private supervision stay on separate sides of the loader."""
    root = Path(root)
    slots = json.loads((root / "private_reservation.json").read_text())[
        "groups"
    ]
    samples, pairs = [], []
    for slot in slots:
        if slot["cohort"] != "scalar" or slot["partition"] != partition:
            continue
        p = root / "trusted" / slot["group"]
        if not (p / "private_group.json").is_file():
            continue
        public = json.loads((p / "public.json").read_text())
        private = json.loads((p / "private.json").read_text())
        truth = {t["observation_id"]: t for t in private["truth"]}
        for row in public["observations"]:
            observation = Observation.from_dict(row)
            modal = ModalData(observation)
            fits = [modal.fit(order, loss) for order, loss in CHOICES]
            decisions = [retention(fits[i + 1], fits[i]) for i in (0, 2)]
            # Only the target graph and bindings are used; no parameters/configs.
            label = target(ExpressionDAG.from_dict(truth[row["id"]]["graph"]))
            full = fits[2 * label[0] + 1]
            weak = (
                full.rank < 2
                or full.condition > 100
                or not np.isfinite(full.z)
                or (label[1] and full.z < 2)
            )
            # Drop large predictions from the training/evaluation cache.
            for f in fits:
                f.prediction = None
            samples.append(
                Sample(
                    row["id"],
                    slot["group"],
                    partition,
                    feature_maps(modal),
                    label,
                    fits,
                    decisions,
                    bool(weak),
                )
            )
        iv = {x["pair_id"]: x for x in private["interventions"]}
        for pair in public["pairs"]:
            info = iv[pair["id"]]
            pairs.append(
                (
                    pair["reference"],
                    pair["modified"],
                    info["category"],
                    info["mechanism"],
                )
            )
    return samples, pairs


def get_observation(root, sample):
    p = Path(root) / "trusted" / sample.group / "public.json"
    return Observation.from_dict(
        next(
            o
            for o in json.loads(p.read_text())["observations"]
            if o["id"] == sample.id
        )
    )


def forecast_trajectory(model, observation, mean, sd):
    """Complete candidate fits at recorded checkpoints, inheriting matched roles."""
    modal = ModalData(observation)
    x = torch.tensor((feature_maps(modal) - mean) / sd)[None]
    with torch.no_grad():
        logits, states = model(x, return_states=True)
    records, previous = [], None
    for step, step_logits in enumerate(logits[0]):
        order, loss = int(step_logits[0] >= 0) + 1, bool(step_logits[1] >= 0)
        warm = None
        if previous is not None and previous.order == order:
            warm = (
                previous.parameters[:1]
                if not loss
                else np.r_[
                    previous.parameters[:1],
                    previous.parameters[1] if previous.loss else 0.15,
                ]
            )
        fit = modal.fit(order, loss, warm=warm)
        full = (
            fit
            if loss
            else modal.fit(order, True, warm=np.r_[fit.parameters, 0.15])
        )
        reduced = (
            modal.fit(order, False, warm=fit.parameters[:1]) if loss else fit
        )
        decision = retention(full, reduced)
        # The criterion affects train-time probabilities, not a hidden hard
        # test-time override. Report the candidate and its reduced alternative.
        records.append(
            dict(
                step=step + 1,
                probabilities=step_logits.sigmoid().numpy(),
                graph=reconstruct_graph(order, loss),
                fit=fit,
                decision=decision,
                full=full,
                reduced=reduced,
            )
        )
        previous = fit
    return records, states[0].numpy(), modal
