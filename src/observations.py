"""Coordinate-aware public measurements, with no arbitrary metadata fields."""

from dataclasses import dataclass

import numpy as np

from src.graph import keys, require, shape_tuple


@dataclass
class Domain:
    """Grid axes or explicit coordinates; mesh topology is optional."""

    kind: str
    axes: tuple
    units: tuple
    coordinates: object
    connectivity: object = None
    location: str = "vertex"

    def __post_init__(self):
        self.axes, self.units = tuple(self.axes), tuple(self.units)
        require(self.kind in {"grid", "points", "mesh"}, "Unknown domain kind")
        require(
            len(self.axes) > 0
            and len(set(self.axes)) == len(self.axes)
            and len(self.axes) == len(self.units)
            and all(
                isinstance(x, str) and x for x in (*self.axes, *self.units)
            ),
            "Invalid axis names or units",
        )
        if self.kind == "grid":
            self.coordinates = tuple(
                np.asarray(x, dtype=float) for x in self.coordinates
            )
            require(
                len(self.coordinates) == len(self.axes),
                "Grid axis count mismatch",
            )
            for x in self.coordinates:
                require(
                    x.ndim == 1 and x.size > 0 and np.isfinite(x).all(),
                    "Grid coordinates must be finite nonempty vectors",
                )
                dx = np.diff(x)
                require(
                    np.all(dx > 0) or np.all(dx < 0),
                    "Grid axes must be strictly monotone",
                )
        else:
            self.coordinates = np.asarray(self.coordinates, dtype=float)
            require(
                self.coordinates.ndim == 2
                and self.coordinates.shape[0] > 0
                and self.coordinates.shape[1] == len(self.axes)
                and np.isfinite(self.coordinates).all(),
                "Invalid point coordinates",
            )
        if self.kind == "mesh":
            self.connectivity = np.asarray(self.connectivity)
            c = self.connectivity
            require(
                c.ndim == 2
                and c.shape[0] > 0
                and c.shape[1] >= 2
                and c.dtype.kind in "iu"
                and np.all(c >= 0)
                and np.all(c < len(self.coordinates)),
                "Invalid mesh connectivity",
            )
            require(
                self.location in {"vertex", "element"},
                "Invalid mesh value location",
            )
        else:
            allowed = (
                {"vertex", "cell_center"} if self.kind == "grid" else {"vertex"}
            )
            require(
                self.connectivity is None and self.location in allowed,
                "Invalid sampling location or connectivity",
            )

    @property
    def sample_shape(self):
        if self.kind == "grid":
            return tuple(len(x) for x in self.coordinates)
        if self.kind == "mesh" and self.location == "element":
            return (len(self.connectivity),)
        return (len(self.coordinates),)

    def to_dict(self):
        coords = (
            [x.tolist() for x in self.coordinates]
            if self.kind == "grid"
            else self.coordinates.tolist()
        )
        return dict(
            kind=self.kind,
            axes=list(self.axes),
            units=list(self.units),
            coordinates=coords,
            connectivity=None
            if self.connectivity is None
            else self.connectivity.tolist(),
            location=self.location,
        )

    @classmethod
    def from_dict(cls, value):
        keys(
            value,
            {
                "kind",
                "axes",
                "units",
                "coordinates",
                "connectivity",
                "location",
            },
        )
        return cls(**value)


@dataclass
class ObservationBlock:
    quantity_id: str
    quantity: str
    unit: str
    role: str
    support: str
    value_shape: tuple
    values: np.ndarray
    mask: np.ndarray | None = None

    def __post_init__(self):
        self.value_shape = shape_tuple(self.value_shape)
        require(
            all(
                isinstance(x, str) and x
                for x in (
                    self.quantity_id,
                    self.quantity,
                    self.unit,
                    self.support,
                )
            ),
            "Invalid quantity",
        )
        require(
            self.role in {"response", "excitation", "known"},
            "Invalid observation role",
        )
        self.values = np.asarray(self.values)
        require(
            self.values.dtype.kind in "iufc", "Observations must be numeric"
        )
        if self.mask is not None:
            self.mask = np.asarray(self.mask)
            require(
                self.mask.dtype == np.bool_, "Availability mask must be boolean"
            )

    def validate(self, domain):
        shape = domain.sample_shape + self.value_shape
        require(
            self.values.shape == shape,
            f"Expected value shape {shape}, got {self.values.shape}",
        )
        if self.mask is not None:
            require(
                self.mask.shape == shape, "Mask must cover each value/component"
            )
        require(
            np.isfinite(self.values).all(),
            "Use finite placeholders with masks for missing values",
        )

    def to_dict(self):
        complex_values = np.iscomplexobj(self.values)
        values = (
            dict(real=self.values.real.tolist(), imag=self.values.imag.tolist())
            if complex_values
            else self.values.tolist()
        )
        return dict(
            quantity_id=self.quantity_id,
            quantity=self.quantity,
            unit=self.unit,
            role=self.role,
            support=self.support,
            value_shape=list(self.value_shape),
            dtype=self.values.dtype.name,
            values=values,
            mask=None if self.mask is None else self.mask.tolist(),
        )

    @classmethod
    def from_dict(cls, record):
        keys(
            record,
            {
                "quantity_id",
                "quantity",
                "unit",
                "role",
                "support",
                "value_shape",
                "dtype",
                "values",
                "mask",
            },
        )
        data = dict(record)
        dtype = np.dtype(data.pop("dtype"))
        require(dtype.kind in "iufc", "Invalid numeric dtype")
        if dtype.kind == "c":
            pair = data["values"]
            keys(pair, {"real", "imag"})
            real, imag = np.asarray(pair["real"]), np.asarray(pair["imag"])
            require(
                real.shape == imag.shape, "Complex component shape mismatch"
            )
            data["values"] = (real + 1j * imag).astype(dtype)
        else:
            data["values"] = np.asarray(data["values"], dtype=dtype)
        return cls(**data)


@dataclass
class Observation:
    """Only the information exposed to a forecaster."""

    id: str
    supports: dict
    blocks: list

    def validate(self):
        require(
            isinstance(self.id, str)
            and self.id
            and self.supports
            and self.blocks,
            "Observation needs an ID, support and values",
        )
        require(
            all(isinstance(k, str) and k for k in self.supports),
            "Invalid support ID",
        )
        for domain in self.supports.values():
            domain.__post_init__()
        seen = set()
        for block in self.blocks:
            require(
                block.quantity_id not in seen
                and block.support in self.supports,
                "Duplicate quantity or unknown support",
            )
            seen.add(block.quantity_id)
            block.validate(self.supports[block.support])

    def to_dict(self):
        self.validate()
        return dict(
            id=self.id,
            supports={k: v.to_dict() for k, v in self.supports.items()},
            blocks=[b.to_dict() for b in self.blocks],
        )

    @classmethod
    def from_dict(cls, data):
        keys(data, {"id", "supports", "blocks"})
        obs = cls(
            data["id"],
            {k: Domain.from_dict(v) for k, v in data["supports"].items()},
            [ObservationBlock.from_dict(b) for b in data["blocks"]],
        )
        obs.validate()
        return obs
