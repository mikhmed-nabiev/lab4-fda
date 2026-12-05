"""Direct graph readout over the existing masked neural PDE state."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.forecasting.dynamics import (
    DEFAULT_DIFFUSIVITY,
    STATE_CHANNELS,
    ObservationDynamics,
)
from src.forecasting.observation_features import acquisition, features
from src.forecasting.structure import (
    MAX_EQUATIONS,
    MAX_NODES,
    MAX_OPERANDS,
    GraphContext,
    GraphProbabilities,
)
from src.observations import Observation

# Bound quadratic pointer scoring on CPU. The codec vocabulary is unchanged.
SLOTS = 16
WIDTH = 32
KEY_WIDTH = 16
QUANTITIES = 1  # The public scalar schema contains one measurement block.


def collection_context(observation):
    """Use every public block, including quantities that can be unbound."""
    return GraphContext(
        observation.supports["s0"].axes,
        tuple((b.quantity_id, b.value_shape) for b in observation.blocks),
    )


def public_context(observation: Observation) -> GraphContext:
    """Build the context from the public scalar acquisition schema."""
    domain = observation.supports["s0"]
    if (
        domain.kind != "grid"
        or len(domain.axes) != 3
        or len(observation.blocks) != QUANTITIES
        or observation.blocks[0].value_shape != ()
        or observation.blocks[0].role != "response"
        or observation.blocks[0].support != "s0"
    ):
        raise ValueError("Expected a single scalar grid response")
    return GraphContext(
        domain.axes,
        tuple(
            (block.quantity_id, block.value_shape)
            for block in observation.blocks
        ),
    )


@dataclass
class GraphLogits:
    """Batched logits with batch and integration-step axes first."""

    node_count: torch.Tensor
    equation_count: torch.Tensor
    nodes: dict[str, torch.Tensor]
    operands: torch.Tensor
    roots: torch.Tensor
    bindings: torch.Tensor

    def probabilities(
        self, row: int, step: int, context: GraphContext
    ) -> GraphProbabilities:
        """Expand one prediction to the public Step 1 codec dimensions."""

        def p(x):
            return x[row, step].detach().softmax(-1).cpu().numpy()

        slots = self.node_count.shape[-1]
        if len(context.quantities) > self.bindings.shape[-2]:
            raise ValueError("Too many observation bindings")
        operands = p(self.operands)
        gamma = np.zeros((MAX_NODES, MAX_NODES, MAX_OPERANDS))
        gamma[:slots, :slots] = operands[:, :, :slots].transpose(2, 0, 1)

        bindings = np.zeros((len(context.quantities), MAX_NODES + 1))
        pointer = p(self.bindings)[: len(context.quantities)]
        bindings[:, :slots], bindings[:, MAX_NODES] = (
            pointer[:, :slots],
            pointer[:, -1],
        )
        roots = np.zeros((MAX_EQUATIONS, 2, MAX_NODES))
        roots[..., :slots] = p(self.roots)
        return GraphProbabilities(
            context,
            np.pad(p(self.node_count), (0, MAX_NODES - slots)),
            p(self.equation_count),
            {
                key: np.pad(p(logits), ((0, MAX_NODES - slots), (0, 0)))
                for key, logits in self.nodes.items()
            },
            gamma,
            roots,
            bindings,
        )


class DirectGraphPDE(ObservationDynamics):
    """Predict graph factors at every integration step from the pooled state."""

    def __init__(
        self,
        d: float = DEFAULT_DIFFUSIVITY,
        *,
        slots=SLOTS,
        quantities=QUANTITIES,
        width=WIDTH,
    ):
        super().__init__(d)
        if not 1 <= slots <= MAX_NODES:
            raise ValueError("Invalid slot capacity")
        self.project = nn.Linear(STATE_CHANNELS, width)
        self.slots = nn.Embedding(slots, width)
        self.slot_mix = nn.Sequential(nn.Linear(width, width), nn.Tanh())
        self.node_count = nn.Linear(width, slots)
        self.equation_count = nn.Linear(width, MAX_EQUATIONS)
        vocabularies = GraphContext(()).vocabularies
        self.attribute_keys = tuple(vocabularies)
        self.attributes = nn.ModuleList(
            nn.Linear(width, len(vocab)) for vocab in vocabularies.values()
        )
        self.keys = nn.Linear(width, KEY_WIDTH)
        self.operand_query = nn.Linear(width, MAX_OPERANDS * KEY_WIDTH)
        self.no_operand = nn.Linear(width, MAX_OPERANDS)
        self.root_query = nn.Linear(width, MAX_EQUATIONS * 2 * KEY_WIDTH)
        self.binding_query = nn.Linear(width, quantities * KEY_WIDTH)
        self.no_binding = nn.Linear(width, quantities)
        self.register_buffer(
            "forbidden",
            torch.ones(slots, slots, dtype=torch.bool).triu(),
            persistent=False,
        )

    def forward(self, x, mask, *, retain_states=False):
        """Return graph logits and optionally the hidden grid trajectory."""
        pooled, states = self.trajectory(x, mask, retain_states=retain_states)
        return self.readout(pooled), states

    def trajectory(self, x, mask, *, retain_states=False):
        """Pool on the native grid before combining different domain sizes."""
        encoded, h, cell_mask = self.encode(x, mask)
        pooled, states = [], []
        for _ in range(self.steps):
            h = self.advance(h, encoded, cell_mask)
            pooled.append(self.pool(h, cell_mask))
            if retain_states:
                states.append(h)

        return torch.stack(pooled, dim=1), states

    def readout(self, pooled):
        """Apply the same factor heads to every observation and step."""
        n = self.slots.num_embeddings
        observation = self.project(pooled).tanh()
        slots = self.slot_mix(
            (observation[:, :, None] + self.slots.weight).tanh()
        )
        keys = self.keys(slots).transpose(-1, -2)
        batch, steps = observation.shape[:2]

        def scores(queries):
            return (
                queries.reshape(batch, steps, -1, KEY_WIDTH) @ keys
            ) / KEY_WIDTH**0.5

        operands = scores(self.operand_query(slots)).reshape(
            batch, steps, n, MAX_OPERANDS, n
        )
        operands = operands.masked_fill(self.forbidden[:, None], -1e4)
        operands = torch.cat(
            (operands, self.no_operand(slots)[..., None]), dim=-1
        )
        bindings = torch.cat(
            (
                scores(self.binding_query(observation)),
                self.no_binding(observation)[..., None],
            ),
            dim=-1,
        )
        return GraphLogits(
            self.node_count(observation),
            self.equation_count(observation),
            {
                key: head(slots)
                for key, head in zip(self.attribute_keys, self.attributes)
            },
            operands,
            scores(self.root_query(observation)).reshape(
                batch, steps, MAX_EQUATIONS, 2, n
            ),
            bindings,
        )


def load_direct_checkpoint(path):
    """Restore a fit-free pilot checkpoint and its training normalization."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DirectGraphPDE(
        checkpoint["diffusivity"], **checkpoint.get("capacity", {})
    )
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["normalization"]


@torch.inference_mode()
def forecast_observation(
    model, normalization, observation, *, retain_states=False
):
    """Forecast each integration step using public measurements alone."""
    if "mean" in normalization:
        schema = "scalar"
        context = public_context(observation)
    else:
        schema = acquisition(observation)
        context = collection_context(observation)
        normalization = normalization[schema]
    values, mask = features(observation, schema)
    x = (
        torch.from_numpy(values[None]) - normalization["mean"]
    ) / normalization["sd"]
    logits, states = model(
        x, torch.from_numpy(mask[None]), retain_states=retain_states
    )
    return [
        logits.probabilities(0, step, context) for step in range(model.steps)
    ], states
