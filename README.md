# Lab 4 · Neural PDE graph forecasting

Task 5 uses a shared neural PDE to forecast a typed mathematical equation graph from physical measurements. The network emits a complete graph proposal at each of eight computational steps. The final proposal is decoded before physical parameters are fitted. The Lab 2 criterion can then evaluate an optional coefficient-zero restriction.

The frozen synthetic collection contains 2,575 observations in 456 groups, with 19 equation structures across eight acquisition schemas. On 727 held-out observations, the Neural PDE decoded 562 valid graphs and recovered 325 exact graphs. Optional Lab 2 reduction increased exact recovery to 343. Both variants had 406 observations with response NMSE at most 0.1.

## Notebooks

1. [Data generation](notebooks/Lab4_Data_Generation.ipynb) summarizes the collection and replays a committed observation and its measurement intervention.
2. [Neural PDE training](notebooks/Lab4_Neural_PDE_Training.ipynb) shows the saved learning history and validation checkpoint selection. An opt-in training cell writes a separate run under `.agents/`.
3. [Final experiment](notebooks/Lab4_Neural_PDE_Final.ipynb) shows successive graph proposals, parameter fits, reconstructed responses, and held-out results by cohort.

The notebooks include their executed outputs. The [presentation notes](docs/lab4_final_talk.md) follow the final notebook.

## Setup and replay

Use Python 3.12. Run these commands from `lab4/`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-forecast.txt
jupyter lab notebooks
```

Re-execution uses `dataset/primary_v1/` and the [final results](results/collection_final_v1/). Data generation and physical reconstruction also use the original solver checkouts in `.projects/`. Set `LAB4_SOURCE_ROOT` if those checkouts live elsewhere. The optional `LAB4_ELASTICITY_SITE_PACKAGES` points to a compatible directory containing dependencies for the plate solver.

To execute the final notebook or run the regression suite from a shell:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Lab4_Neural_PDE_Final.ipynb
python -m unittest discover -s tests
```

The final notebook reads the frozen predictions and recomputes fitted responses for selected cases. The training notebook opens with training disabled. The regression suite also uses the saved inputs and original reference snapshots under [the archive](.archive/README.md).

## Forecast one observation

This example loads the public wave observation illustrated in the final notebook. The decoder can reject an incompatible graph. A decoded graph receives a separate fitting status, since some valid graphs have no supported solver or identifiable parameters.

```python
from pathlib import Path

from src.forecasting.full.data import load_observation
from src.forecasting.physical.collection import fit_frozen_graph
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.model import forecast_observation, load_direct_checkpoint

observation = load_observation(
    "dataset/primary_v1",
    "x-a1cfdf1160ef9359f95cf231",
    "x-71dba8f10657e0811621daa5",
)
checkpoint = Path("results/collection_final_v1/pde.pt")
model, normalization = load_direct_checkpoint(checkpoint)
steps, _ = forecast_observation(model, normalization, observation)
decoded = decode_constrained(steps[-1])
fit = fit_frozen_graph(observation, decoded.graph, decoded.field_bindings)

print(fit.status, fit.parameters, fit.reconstruction_nmse)
```

The graph uses the full public observation. Coefficients are fitted on a prefix, and the reserved suffix measures response accuracy conditional on that graph. An equation residual evaluated with measured fields is reported separately from forward reconstruction.

## Code and saved artifacts

| Location | Role |
|---|---|
| [`src/data/`](src/data/) and [`src/physics/`](src/physics/) | Synthetic group design, physical solvers, validation gates, and public and private records |
| [`src/forecasting/observation_features.py`](src/forecasting/observation_features.py) and [`dynamics.py`](src/forecasting/dynamics.py) | Public feature grid and masked reaction–diffusion update |
| [`src/forecasting/structure.py`](src/forecasting/structure.py), [`pilot/model.py`](src/forecasting/pilot/model.py), and [`pilot/decoding.py`](src/forecasting/pilot/decoding.py) | Typed graph codec, shared neural readout, and constrained decoder |
| [`src/forecasting/physical/`](src/forecasting/physical/) | Graph-dependent parameter fitting, forward reconstruction, and Lab 2 assessment |
| [`results/collection_final_v1/`](results/collection_final_v1/) | Neural PDE checkpoint, training log and candidate cache, predictions, fit records, and evaluation summary |

See the [forecasting interfaces](docs/full_collection_interfaces.md) for entry points and failure states. The [historical comparison report](docs/final_lab4_experiment.md) and [archive](.archive/README.md) document earlier runs and benchmark comparisons. The [assignment audit](docs/final_notebook_revision.md) maps the current notebooks to Task 5.
