"""Separate public measurements from private generating graphs and interventions."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.graph import ExpressionDAG, keys, require
from src.observations import Domain, Observation


@dataclass(frozen=True)
class Pair:
    """Public pairing information; no target equation or intervention kind."""

    id: str
    reference: str
    modified: str

    def __post_init__(self):
        require(
            all(
                isinstance(x, str) and x
                for x in (self.id, self.reference, self.modified)
            ),
            "Invalid pair ID",
        )

    @classmethod
    def from_dict(cls, data):
        keys(data, {"id", "reference", "modified"})
        return cls(**data)


@dataclass
class GroundTruth:
    observation_id: str
    model_id: str
    graph: ExpressionDAG
    parameters: dict
    provenance: dict
    field_bindings: dict

    def validate(self):
        self.graph.validate()
        require(
            set(self.parameters) == set(self.graph.parameters),
            "Parameter values must match the active graph leaves",
        )
        for node in self.graph.nodes:
            if node.kind != "parameter":
                continue
            value = self.parameters[node.name]
            if node.depends_on or node.shape:
                keys(value, {"support", "values"})
                support = Domain.from_dict(value["support"])
                samples = np.asarray(value["values"])
                require(
                    support.axes == node.depends_on
                    and samples.shape == support.sample_shape + node.shape
                    and samples.dtype.kind in "iuf"
                    and np.isfinite(samples).all(),
                    "Parameter samples must match dependencies and component shape",
                )
            else:
                require(
                    type(value) in (int, float) and math.isfinite(value),
                    "Expected finite scalar parameter value",
                )
        require(
            isinstance(self.provenance, dict)
            and isinstance(self.model_id, str)
            and self.model_id
            and isinstance(self.field_bindings, dict),
            "Missing generator provenance or field bindings",
        )
        field_names = {n.name for n in self.graph.nodes if n.kind == "field"}
        require(
            set(self.field_bindings.values()) <= field_names,
            "Unknown field binding",
        )

    def to_dict(self):
        self.validate()
        return dict(
            observation_id=self.observation_id,
            model_id=self.model_id,
            graph=self.graph.to_dict(),
            parameters=self.parameters,
            provenance=self.provenance,
            field_bindings=self.field_bindings,
        )

    @classmethod
    def from_dict(cls, data):
        keys(
            data,
            {
                "observation_id",
                "model_id",
                "graph",
                "parameters",
                "provenance",
                "field_bindings",
            },
        )
        truth = cls(**{**data, "graph": ExpressionDAG.from_dict(data["graph"])})
        truth.validate()
        return truth


@dataclass(frozen=True)
class Intervention:
    """Private description of a paired generation or measurement operation."""

    pair_id: str
    category: str
    target: str
    mechanism: str
    settings: dict
    pairing: dict

    def validate(self):
        require(
            self.category
            in {
                "physical",
                "parameter",
                "condition",
                "structural",
                "observation",
            },
            "Unsupported intervention category",
        )
        require(
            isinstance(self.target, str)
            and self.target
            and self.mechanism
            in {
                "set",
                "scale",
                "replace",
                "add_noise",
                "shuffle",
                "mask",
                "remove_branch",
            },
            "Invalid intervention",
        )
        require(
            isinstance(self.settings, dict) and isinstance(self.pairing, dict),
            "Intervention settings and pairing provenance are required",
        )

    @classmethod
    def from_dict(cls, data):
        keys(
            data,
            {
                "pair_id",
                "category",
                "target",
                "mechanism",
                "settings",
                "pairing",
            },
        )
        result = cls(**data)
        result.validate()
        return result


@dataclass
class Dataset:
    observations: list
    pairs: list
    truth: list
    interventions: list

    def validate(self):
        obs = {x.id: x for x in self.observations}
        truth = {x.observation_id: x for x in self.truth}
        pairs = {x.id: x for x in self.pairs}
        interventions = {x.pair_id: x for x in self.interventions}
        require(
            bool(obs)
            and len(obs) == len(self.observations)
            and len(truth) == len(self.truth)
            and set(obs) == set(truth),
            "Exactly one private truth record is required per observation",
        )
        require(
            len(pairs) == len(self.pairs)
            and len(interventions) == len(self.interventions)
            and set(pairs) == set(interventions),
            "Pair/intervention IDs must be unique and match",
        )
        for item in self.observations:
            item.validate()
            record = truth[item.id]
            record.validate()
            blocks = {b.quantity_id: b for b in item.blocks}
            require(
                set(record.field_bindings) <= set(blocks),
                "Binding refers to an unknown quantity",
            )
            fields = {
                n.name: n for n in record.graph.nodes if n.kind == "field"
            }
            for qid, field in record.field_bindings.items():
                require(
                    blocks[qid].value_shape == fields[field].shape,
                    "Field binding shape mismatch",
                )
        for pair in self.pairs:
            require(
                pair.id
                and pair.reference in obs
                and pair.modified in obs
                and pair.reference != pair.modified,
                "Invalid observation pair",
            )
            iv = interventions[pair.id]
            iv.validate()
            base, changed = truth[pair.reference], truth[pair.modified]
            same_graph = base.graph.to_dict() == changed.graph.to_dict()
            require(
                same_graph == (iv.category != "structural"),
                "Intervention category disagrees with active graph change",
            )
            if iv.category != "structural":
                require(
                    base.model_id == changed.model_id,
                    "Same-structure model ID changed",
                )
            if iv.category == "observation":
                require(
                    base.parameters == changed.parameters,
                    "Observation perturbation changed physics",
                )
                require(
                    all(
                        base.field_bindings.get(q) == field
                        for q, field in changed.field_bindings.items()
                    ),
                    "Observation changed field meanings",
                )
                require(
                    iv.target == "all_observed"
                    or iv.target
                    in {b.quantity_id for b in obs[pair.reference].blocks},
                    "Observation intervention must refer to a measured quantity",
                )
                if iv.target == "all_observed":
                    require(
                        base.field_bindings == changed.field_bindings
                        and {b.quantity_id for b in obs[pair.reference].blocks}
                        == {b.quantity_id for b in obs[pair.modified].blocks},
                        "Joint observation perturbation must preserve quantity identities",
                    )
            if iv.category == "parameter":
                require(
                    iv.target in base.parameters
                    and base.parameters[iv.target]
                    != changed.parameters[iv.target],
                    "Parameter intervention must change its declared parameter",
                )

    def public_dict(self):
        return dict(
            schema="lab4-public-v1",
            observations=[o.to_dict() for o in self.observations],
            pairs=[asdict(p) for p in self.pairs],
        )

    def private_dict(self):
        return dict(
            schema="lab4-private-v1",
            truth=[t.to_dict() for t in self.truth],
            interventions=[asdict(i) for i in self.interventions],
        )

    @staticmethod
    def read_public(path):
        """Load inference records without opening the private file."""
        data = json.loads(Path(path).read_text())
        keys(data, {"schema", "observations", "pairs"})
        require(data["schema"] == "lab4-public-v1", "Unknown public schema")
        observations = [Observation.from_dict(o) for o in data["observations"]]
        pairs = [Pair.from_dict(p) for p in data["pairs"]]
        ids = {o.id for o in observations}
        require(
            len(ids) == len(observations)
            and len({p.id for p in pairs}) == len(pairs),
            "Duplicate public IDs",
        )
        require(
            all(
                p.reference in ids
                and p.modified in ids
                and p.reference != p.modified
                for p in pairs
            ),
            "Invalid public pair reference",
        )
        return observations, pairs

    def save(self, directory):
        self.validate()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        public, private = directory / "public.json", directory / "private.json"
        require(
            not public.exists() and not private.exists(),
            "Refusing to overwrite dataset",
        )
        files = [
            (
                path,
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
            )
            for path, data in [
                (public, self.public_dict()),
                (private, self.private_dict()),
            ]
        ]
        for path, contents in files:
            with path.open("x") as stream:
                stream.write(contents)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        observations, pairs = cls.read_public(directory / "public.json")
        data = json.loads((directory / "private.json").read_text())
        keys(data, {"schema", "truth", "interventions"})
        require(data["schema"] == "lab4-private-v1", "Unknown private schema")
        result = cls(
            observations,
            pairs,
            [GroundTruth.from_dict(g) for g in data["truth"]],
            [Intervention.from_dict(i) for i in data["interventions"]],
        )
        result.validate()
        return result
