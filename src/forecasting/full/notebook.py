"""Build the observation-first Lab 4 report from frozen experimental artifacts."""

import argparse
from pathlib import Path

import nbformat as nb

from src.forecasting.notebook_tools import execute_notebook


def build(
    path: str | Path, results: str = ".archive/results/forward_correction_v1"
) -> None:
    """Execute the educational narrative without retraining or generation."""
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    cells = [
        md(r"""# Forecasting mathematical models with a neural PDE

*Lab 4, task 5 · Observation-first, full collection*

Imagine a vibrating membrane. From measurements alone, can we tell whether it obeys

$$u_{tt}=c^2\Delta u \quad\text{or}\quad u_{tt}=c^2\Delta u-2\gamma u_t?$$

Here $u(t,\mathbf x)$ is displacement at physical time $t$ and position $\mathbf x$; $c$ is wave speed, $\Delta$ is the spatial Laplacian, and $\gamma\geq0$ is damping. A damping term changes the **structure** of the equation. Its coefficient is a separate numerical parameter.

Our task is to predict an equation from experimental observations $\mathcal O$, including available values, coordinates, masks and known inputs. The primary method forecasts its graph before fitting any candidate. Only afterwards do we estimate coefficients and evaluate whether mechanisms are supported.

The original evidence-conditioned experiment is preserved. This correction uses the same data, graph grammar, architecture and learned observation-only PDE; two matched observation-only controls were trained once. No new physical data were generated."""),
        code(f"""import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

base = Path(os.environ.get("LAB4_PROJECT_ROOT", Path.cwd())).resolve()
base = next(p for p in (base, *base.parents) if (p / "src/graph.py").exists())
if str(base) not in sys.path:
    sys.path.insert(0, str(base))
torch.set_num_threads(1)

from src.physics.dependencies import configure_dependencies
from src.forecasting.full.data import load_observation
from src.forecasting.full.grammar import COHORTS, CHOICES, GRAPHS, SLOTS, MECHANISMS
from src.forecasting.full.forecast import load_forecaster
from src.forecasting.full.forward import forecast_structure, run_forecast
from src.forecasting.full.forward_visualization import (
    NAMES, comparison, physical_summary, cost_summary, example_row, show_forward_trajectory,
)
from src.forecasting.full.visualization import (
    draw_graph, observation_gallery, intervention_gallery, trace,
)

configure_dependencies()
root = Path(os.environ.get("LAB4_DATA_ROOT", base / "dataset/primary_v1"))
previous = base / ".archive/results/full_collection_v1"
out = Path(os.environ.get("LAB4_RESULTS_ROOT", base / {results!r}))
report = json.loads((out / "results.json").read_text())
predictions = json.loads((out / "predictions.json").read_text())
diagnostics = json.loads((out / "diagnostics.json").read_text())
historical = json.loads((previous / "predictions.json").read_text())
old_report = json.loads((previous / "results.json").read_text())
model, normalization = load_forecaster(out)
print(f"Observation-only PDE: {{sum(p.numel() for p in model.parameters()):,}} parameters; reused checkpoint")"""),
        md(r"""## 1 · Mathematical model graphs

A directed acyclic graph (DAG) stores fields, parameters, constants and operations. The numbered argument edges point from operands to operations. A shared field $u$ can feed several derivatives, and an equation root has left ($L$) and right ($R$) operands.

The green operator nodes use compact mathematical notation, including $\partial_t^2$ and $\Delta_{x,y}$. A dot in parentheses is a placeholder supplied by an incoming argument. Orange indexed equality signs are equation roots; blue nodes are fields, variables or constants; yellow nodes are parameters. Bold symbols denote vector or matrix fields."""),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax, index, title in zip(axes, (2, 3), ("Undamped wave", "Damped wave")):
    draw_graph(ax, GRAPHS["scalar"][index])
    ax.set_title(title)
plt.show()"""),
        md("""The damping graph adds a complete term and its derivative. Arbitrarily deleting an argument edge could make an equation invalid. We forecast complete legal graphs by predicting reusable mathematical decisions.

## 2 · How the dataset was generated

The dataset consists of **synthetic physical experiments**, built using the equations and numerical solvers from the earlier laboratories. Each record pairs sampled measurements with the exact mathematical graph that generated them.

For example, to create a membrane experiment, we choose its size, wave speed and initial displacement, solve its wave equation, and record the displacement at a grid of positions and times. Typical training wave speeds are drawn from $[0.65,1.35]$ in normalized units; the parameter-extrapolation split uses $[1.5,1.8]$. With the same experimental design, we repeat the simulation using a damped wave equation. The two records have different target graphs.

Each independent experimental group is generated as follows:

1. Draw physical coefficients, initial conditions and measurement settings from predefined ranges.
2. Solve every structural variant of that family using a shared experimental design.
3. Check the solutions numerically (e.g. equation residuals, grid refinement or equilibrium).
4. Save sampled fields, coordinates and known inputs; add measurement perturbations and, in selected groups, parameter or condition variants.

The generating coefficients, initial modal configurations and equation graphs are stored separately for supervision and evaluation, not supplied to the predictor. A group is committed only when all its physical simulations pass their checks. The current experiment uses the existing 456 committed groups; the unfinished production reservation and earlier calibration data are not included."""),
        md(r"""### Equations and their numerical data

**1. Scalar wave and heat (4 structures).** On a rectangular membrane with zero displacement or temperature at its boundary:

$$u_{tt}=c^2\Delta u-2\gamma u_t,\qquad T_t=\alpha\Delta T-\beta T.$$

Here $T$ is temperature, $\alpha$ is thermal diffusivity and $\beta$ is heat loss. Each equation has a loss-free variant ($\gamma=0$ or $\beta=0$, with the corresponding term omitted). Initial fields are sums of sine modes; their amplitudes, wave initial velocities, rectangle dimensions and coefficients vary across groups. Analytical modal solutions give displacement or temperature on a 2D grid at successive times.

**2. Acoustics (2 structures).** Pressure $p$ and particle velocity $\mathbf v$ in a heterogeneous periodic medium satisfy

$$p_t=-\frac{K}{b}\nabla\cdot\mathbf v-\frac{b_t}{b}p,\qquad
\mathbf v_t=-\frac{\nabla p}{\rho},\qquad
b(t)=1+\varepsilon\sin(2\pi f t+\phi).$$

$K(\mathbf x)$ is bulk modulus, $\rho(\mathbf x)$ density, and $\varepsilon,f,\phi$ describe temporal modulation. The unmodulated graph has $b=1$. Random smooth material maps and initial pressure/velocity fields are evolved by a Fourier spatial discretization and an ODE integrator. Only pressure and both velocity components are recorded, not the hidden material maps.

**3. Compressible Euler flow (2 structures).** Density $\rho$, momentum $\mathbf m=\rho\mathbf v$ and total energy density $E$ obey the conservation laws

$$\rho_t=-\nabla\cdot\mathbf m,\quad
\mathbf m_t=-\nabla\cdot(\mathbf m\otimes\mathbf v+p\mathbf I),\quad
E_t=-\nabla\cdot[(E+p)\mathbf v].$$

The standard pressure law is $p=(\gamma-1)(E-\|\mathbf m\|^2/(2\rho))$; the structural control omits the kinetic-energy subtraction. Here $\gamma$ is the adiabatic index and $\mathbf I$ the identity matrix. Smooth randomized initial density, pressure and velocity are evolved by a finite-volume solver with outflow boundaries. Fine-grid solutions are averaged into public cells; pressure is not directly observed.

**4. Incompressible Navier–Stokes (1 structure).**

$$\mathbf u_t=\nu\Delta\mathbf u-(\mathbf u\cdot\nabla)\mathbf u-\nabla p,
\qquad \nabla\cdot\mathbf u=0.$$

Here $\mathbf u$ is flow velocity, $\nu$ viscosity and $p$ scaled pressure. Random Fourier modes define an incompressible initial flow on a periodic square. A spectral vorticity solver generates its evolution; only the two velocity components are recorded. Viscosity varies, but the equation structure is fixed."""),
        md(r"""**5. Source-free Maxwell equations (1 structure).**

$$\mathbf e_t=\frac{c}{\varepsilon_r}\nabla\times\mathbf h,
\qquad \mathbf h_t=-\frac{c}{\mu_r}\nabla\times\mathbf e,
\qquad \nabla\cdot\mathbf e=\nabla\cdot\mathbf h=0.$$

$\mathbf e,\mathbf h$ are normalized electric and magnetic fields, $c$ is the speed of light, and $\varepsilon_r,\mu_r$ are relative material coefficients ($\mu_r=1$ in generation). Superpositions of analytical transverse plane waves with varying phases, amplitudes, polarizations and permittivity are sampled in a 3D periodic cube. Both three-component fields are observed.

**6. Elastic plate (3 structures).** A plate with a hole is pulled at its boundaries at four load steps. In plane strain, the deformation gradient $\mathbf F$ is the 3D extension of $\mathbf I+\nabla\mathbf u$, where $\mathbf u$ is the in-plane displacement. The stress $\mathbf P$ derives from the strain energy $W$ and satisfies in-plane force balance:

$$\mathbf P=\frac{\partial W}{\partial\mathbf F},\qquad
\nabla_{X,Y}\cdot\mathbf P_{1:2,1:2}=\mathbf0.$$

Write $J=\det\mathbf F$, $\mathbf C=\mathbf F^\top\mathbf F$,
$s_1=J^{-2/3}\operatorname{tr}\mathbf C-3$ and
$s_2=\tfrac12J^{-4/3}[(\operatorname{tr}\mathbf C)^2-\operatorname{tr}(\mathbf C^2)]-3$.
The three material laws have different deformation energies, all with the same volumetric term:

$$
\begin{aligned}
W_{\mathrm{Neo\text{-}Hookean}}&=C_{10}s_1+D_1(J-1)^2,\\
W_{\mathrm{Mooney\text{-}Rivlin}}&=C_{10}s_1+C_{01}s_2+D_1(J-1)^2,\\
W_{\mathrm{Gent}}&=-\frac{\mu J_m}{2}\log(1-s_1/J_m)+D_1(J-1)^2.
\end{aligned}
$$

The $C$ coefficients and $\mu$ control stiffness, $D_1$ controls volume change, and $J_m$ limits deformation in the Gent law. A finite-element equilibrium solver uses the existing plate mesh, varying stiffness and pull ratios. Nodal displacement and reaction forces are recorded together with the mesh and prescribed boundary displacement.

**7. Uniaxial Yeoh stress (2 structures).** For stretch $\lambda$ (current length divided by original length), define $s=\lambda^2+2/\lambda-3$. The nominal stress is

$$\sigma_{\mathrm{nom}}=\frac{d}{d\lambda}(C_{10}s+C_{20}s^2).$$

The linear-energy variant omits $C_{20}s^2$. We vary stiffness and the stretch interval, evaluate the stress law directly, and record a stress–stretch curve. There is no time integration in this family.

**8. Electrical RLC circuits (4 structures).** Applied voltage $V(t)$ drives current $i(t)$. In a classical circuit,

$$V=Ri+L\frac{di}{dt}+\frac{q}{C},\qquad \frac{dq}{dt}=i,$$

where $R,L,C$ are resistance, inductance and capacitance, and $q$ is charge. In a fractional circuit the inductive/capacitive terms become

$$V=Ri+L_f\,{}_0D_{t,\mathrm{GL}}^{\beta}i
+\frac{1}{Q}\,{}_0D_{t,\mathrm{GL}}^{-\alpha}i.$$

The Grünwald–Letnikov operator represents differentiation (positive order) or integration (negative order) with memory from time zero. The classical limit is $\alpha=\beta=1$; both circuit types also have a resistance-free graph. Step, multisine, pulse and broadband voltages excite circuits initially at rest. A refined discrete GL solver generates the current, which is checked against an ODE or inverse-Laplace reference. The known voltage and measured current are saved; charge and physical coefficients are hidden."""),
        md("""### What one record contains

The public sampling resolution is independent of the equation variant. Vector components are stored separately along the final array axis; the plate instead uses mesh nodes and connectivity.

| Family | Public measurement | Sampling |
|---|---|---|
| Wave / heat | One scalar field | 33 × 24² or 49 × 32² time–space samples |
| Acoustics | Pressure + 2D velocity | Same 2D time–space grids |
| Euler | Density + 2D momentum + energy | 33 × 32² cell-centered samples |
| Navier–Stokes | 2D velocity | Same grids as wave / heat |
| Maxwell | Electric + magnetic 3D fields | 17 × 12³ or 25 × 16³ |
| Plate | 2D nodal displacement + reaction forces | Four loads on a fixed triangular mesh |
| Yeoh | Nominal stress | 30 or 60 stretch values |
| RLC | Known voltage + current | 1,601 or 3,201 time samples |

Each base experiment also has one measurement-perturbed copy (noise at 0.5–3% of signal RMS, 5–20% missing samples, or locally shuffled snapshots). Structural alternatives and selected parameter/condition variants remain in the same group, preventing closely related samples from crossing the train/test boundary.

The graph vocabulary therefore contains 19 legal structures across eight measurement schemas. Navier–Stokes and Maxwell have just one structure each, so their within-schema graph recovery is trivial. The table and gallery below show the committed collection and examples of its actual recorded observations.

Implementation references: [experiment design and grouping](../src/data/calibration/build.py), [production generator](../src/data/production.py), [physical simulators](../src/physics/fit_adapters.py)."""),
        code("""display(pd.DataFrame([
    {"Acquisition": c, "Legal graphs": len(CHOICES[c]),
     "Records": sum(old_report["metrics"]["pde_no_evidence"][p][c]["n"]
                    for p in ("train", "validation", "heldout")),
     "Decisions": ", ".join(MECHANISMS[j].replace("_", " ") for j in SLOTS[c]) or "Singleton"}
    for c in COHORTS
]).set_index("Acquisition"))
observation_gallery(root, historical)
display(pd.DataFrame([
    {"Partition": part, "Observations": values["all"]["n"], "Independent groups": values["all"]["groups"]}
    for part, values in old_report["metrics"]["pde_no_evidence"].items() if part != "heldout"
]).set_index("Partition"))"""),
        md(r"""## 3 · Primary method: forecast from observations

We first encode local measurement traces into 54 features (statistics, coordinates, duration and the public acquisition schema). A learned pointwise encoder $\mathbf e_\theta(\mathcal O,\boldsymbol\xi)$ maps these to 16 channels at rescaled measurement coordinate $\boldsymbol\xi$. This uses measured arrays only, not parameter fits or model comparisons.

The neural PDE evolves an eight-channel **structural state** $\mathbf h(\tau,\boldsymbol\xi)$ over artificial forecasting time $\tau$, unrelated to physical time $t$:

$$\partial_\tau\mathbf h=D\Delta_{\boldsymbol\xi}\mathbf h+
F_\theta(\mathbf h,\mathbf e_\theta(\mathcal O,\boldsymbol\xi)),
\qquad \mathbf h(0,\boldsymbol\xi)=\mathbf0.$$

Here $F_\theta$ is the shared learnable reaction network, $D=0.2$ is diffusivity, and the Laplacian exchanges state between neighboring measurement cells. Domains are 1D signals/stretch, 2D fields, a masked plate raster, or 3D fields. Zero flux is imposed at domain boundaries and holes. With unit computational spacing, eight explicit Euler steps of size $\Delta\tau=0.4$ satisfy the diffusion bound $D\Delta\tau=0.08\leq1/6$ in three dimensions. This does not guarantee arbitrary reaction stability.

At each step $k$, the active-cell mean of $\mathbf h^k$ is mapped to nine shared logits $\boldsymbol\ell^k$. For the schema's legal binary decision vectors $\mathcal B$, let $\boldsymbol\ell^k_c$ denote the corresponding active logits. The probability of graph $G(\mathbf b)$ is

$$p_k(\mathbf b\mid\mathcal O)=\frac{\exp(\mathbf b^\top\boldsymbol\ell^k_c)}{\sum_{\mathbf a\in\mathcal B}\exp(\mathbf a^\top\boldsymbol\ell^k_c)}.$$

Decode the most probable complete graph at every step. The assignment's probabilistic adjacency $\Gamma$ is implicit: node and ordered-edge probabilities can be obtained as marginals of this distribution. The discrete $Z$ is the reconstructed DAG.

**No candidate is fitted in this structural trajectory.** The following example calls only the public structural predictor."""),
        code("""scalar = example_row(predictions, diagnostics, "pde_no_evidence", "scalar", exact=True, damping=True)
obs = load_observation(root, scalar["group"], scalar["id"])
raw = forecast_structure(model, obs, normalization)
print("Predicted decision vectors at steps 1, 4, 8:",
      [CHOICES["scalar"][int(raw["probabilities"][k].argmax())] for k in (0, 3, 7)])
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for index, label in enumerate(("Heat", "Heat + loss", "Wave", "Wave + damping")):
    ax.plot(model.dt * np.arange(1, 9), raw["probabilities"][:, index], "-o", label=label)
ax.set(xlabel="Artificial time τ", ylabel="Graph probability", ylim=(0, 1))
ax.legend()
plt.show()"""),
        md(r"""## 4 · Fit the predicted model and evaluate mechanisms (Lab 2)

Only after the final graph is selected do we estimate its physical parameters from the observation prefix. For an executable candidate $G$, let $\widehat u_G$ denote its reconstructed trajectory, $\mathcal S$ the scoring suffix, and $\mathcal M$ the available measurements. Its normalized squared error is

$$E_G=\frac{\sum_{j\in\mathcal S\cap\mathcal M}(\widehat u_{G,j}-u_j)^2}
{\sum_{j\in\mathcal S\cap\mathcal M}u_j^2}.$$

Average over response blocks. Structure inference sees the complete observation, so the suffix metric is a reconstruction diagnostic, not independent future prediction. Plate fitting instead uses a force-balance residual on measured displacement; it does not provide forward displacement NMSE.

For the predicted damped wave, estimate $\widehat\gamma$ and local standard deviation $s_\gamma$ from the fit Jacobian and residual variance. Define the standardized null distance $z=\widehat\gamma/s_\gamma$. Rank deficiency, unavailable uncertainty or condition number at least $10^4$ means the null distance is unreliable.

Refit the same wave equation **with damping removed**, holding other structural decisions fixed. Let $\delta=E_{\rm reduced}-E_{\rm full}$. The accepted Lab 2 adaptation is:

- **Keep:** $\delta>0.01$, or reliable $z\geq2$.
- **Remove:** reliable and neither condition holds.
- **Uncertain:** otherwise. Nonnested alternatives use the refitted-score difference and a $10^{-5}$ near-tie tolerance.
- **Not evaluated:** mechanism is absent in the forecast; do not search for it or equate it with a removal decision.

Only the selected graph and its legal one-mechanism reductions are fitted. For a first-order vs second-order or fractional alternative, a one-slot comparison is nonnested rather than literal coefficient deletion. For the primary model, the criterion is an advisory post-forecast assessment and a training cost; it does not silently replace the network's graph. Below, the earlier graphs are not fitted; only the final graph and local reductions are."""),
        code("""show_forward_trajectory(root, model, normalization, scalar)"""),
        md("""The physical estimates, uncertainty and decisions are calculated from public observations. If a coefficient is unsupported, the graph forecast is still scored as emitted; the diagnosis identifies a possible refinement. Parameter estimation is separate from structural prediction.

## 5 · Interventions

An intervention is a controlled change in an experiment or its measurements. Four categories are represented in the committed paired records:

- **Measurement:** additive noise, missing measurements, or shuffling within windows of five snapshots. The physical equation and known inputs stay fixed. Noise/masks should preserve structure; shuffling destroys ordering and can hurt identification.
- **Parameter:** change a numerical coefficient while retaining the graph. Changing positive damping is not removing damping.
- **Experimental condition:** change excitation, initial/boundary conditions or the recorded protocol while retaining the equation. The scalar example changes the measurement horizon.
- **Structural:** add, remove or replace a mechanism and use the corresponding different physical model.

These plots show stored training pairs. Private annotations are used only to explain/evaluate the pairs, never as predictor inputs."""),
        code("""display(intervention_gallery(root))"""),
        md("""The first five displayed pairs retain the same graph; the structural pair changes it. Measurement perturbation is not a physical causal intervention, and refitting a computational ablation is not a new physical experiment.

Pair **both-exact** requires both forecast graphs to match their targets. **Response agreement** only checks whether the predicted change/no-change matches the true structure change. Two wrong graphs can have correct response agreement.

## 6 · Supervised training objective"""),
        md(r"""Let $\mathbf b^*$ be the true supervised structural vector, $L_k=-\log p_k(\mathbf b^*)$, $N_G$ the number of graph nodes, and $A_G=\log(1+\min(E_G,20))$ the bounded approximation cost (failure cost $\log21$). For plate, use the force residual instead of $E_G$. Let $C_G$ be the fraction of active structural slots disagreeing with non-abstaining Lab 2 decisions computed from refitted alternatives on the training sample.

The unchanged learned objective is

$$L=L_8+0.25\overline{L_k}+\mathbb E_{G\sim p_8}
[0.30 A_G+0.06N_G/43+0.25C_G]+0.5L_{\rm pair}+0.1L_{\rm op}.$$

$L_{\rm pair}$ penalizes squared probability differences for graph-preserving pairs other than shuffle. $L_{\rm op}$ is binary cross-entropy for operator presence, including singleton cohorts. Structural interventions have distinct supervised targets rather than invariance constraints.

The **training-only** candidate costs can be computed from public fits before training. They are constants in the expectation, not predictor features. Gradients flow through probabilities and the unrolled PDE, not through graph decoding or solvers. During observation-only inference they are absent.

The primary PDE is the existing observation-only checkpoint. The local neural ODE ($D=0$) and one-step direct reaction network were trained once, with the same seed 42, 30 epochs, group batching and validation checkpoint selection. The direct control uses its single available step in place of step 8. All train cohorts are included; held-out groups remain untouched during training."""),
        code("""fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for name, item in report["training"].items():
    history = item["history"]
    ax.plot([r["epoch"] for r in history], [r["validation_group_exact"] for r in history],
            "-o", label=f"{NAMES[name]} (epoch {item['checkpoint']})")
ax.set(xlabel="Epoch", ylabel="Validation group accuracy", ylim=(0, 1))
ax.legend(fontsize=8)
plt.show()"""),
        md(r"""## 7 · Optional sequential feedback

Keep the same trained PDE and readout. After step 4, decode the currently highest-probability graph, fit it and evaluate only its existing mechanisms as above. No model is fitted before this initial graph forecast.

For each active slot $j$, let $d_j\in\{-1,0,1\}$ denote remove, uncertain, keep; let $r_j$ be the reliability indicator and $a_j$ the bounded null support $\tanh((z_j-2)/2)$ when reliable (zero otherwise). Define

$$s_j=d_j\max\{|a_j|,|\tanh(\delta_j/0.01)|,0.25r_j\}.$$

For nonnested alternatives $a_j=0$. Uncertain and unevaluated slots receive zero force, with **different recorded statuses**. A missing comparison is not negative support.

Let $R_c$ be the rows of the existing linear readout corresponding to this schema's active slots. Compute the fixed minimum-norm forcing vector

$$\mathbf f= R_c^\dagger\mathbf s / [(8-4)\Delta\tau],$$

clipping its Euclidean norm to at most 1. The pseudoinverse maps signed structural support to the same eight-channel state without a new network. Evolve steps 5–8 using

$$\partial_\tau\mathbf h=D\Delta_{\boldsymbol\xi}\mathbf h+F_\theta+\mathbf f.$$

The state reaction can change the effect; this is not a guarantee of retaining or removing a mechanism. At step 8, fit and assess the final graph, reusing previously fitted candidates and compatible parameters. A single checkpoint, fixed force and no tuning constitute the entire extension."""),
        code("""selected = example_row(predictions, diagnostics, "pde_sequential", "scalar", exact=True)
show_forward_trajectory(root, model, normalization, selected, sequential=True)"""),
        md("""The dashed line marks the only feedback checkpoint. The first four steps are identical to those of the observation-only PDE on the same input. In this example, the primary incorrectly predicts heat with dissipation; the feedback extension recovers the lossless heat equation. The final graph is still emitted by the neural readout.

For a failing example, consider the circuit family. Its fractional derivative operator is written with its temporal axis, lower terminal, GL (Grünwald–Letnikov), and zero history $H=0$; the signed order comes from port 2. Current $i$, charge $q$ and voltage $V$ are conventional display symbols."""),
        code("""failure = example_row(predictions, diagnostics, "pde_no_evidence", "rlc", exact=False)
show_forward_trajectory(root, model, normalization, failure)"""),
        md("""Graph validity is not structural correctness. The circuit example predicts fractional memory although the target has ordinary temporal dynamics with resistance. Even an executable fitted graph can be structurally wrong. The local criterion deliberately does not seek absent mechanisms; this limits the corrective power of feedback.

## 8 · Experimental comparison

Compare six methods on the same 727 held-out observations in 130 independent groups: the three observation-only predictors, sequential PDE, historical exhaustive hybrid and conventional exhaustive physical selection.

The hybrid first fits every legal model and supplies 36 evidence features to its learned forcing network. It is a separate baseline: it begins with part of the inverse model selection problem already solved. The physical baseline directly minimizes fitted error plus $10^{-5}N_G/43$. Both reuse the original frozen predictions.

Exact recovery compares the full canonical graph. Node and ordered-edge F1 compare expression signatures; mechanism precision and recall refer to positive decisions. The competing subset excludes two singleton cohorts; bootstrap uncertainty and paired contrasts resample independent groups."""),
        code("""display(comparison(report).round(4))
display(pd.DataFrame({
    NAMES[m]: {p: report["metrics"][m][p]["all"]["exact"] for p in report["partitions"]}
    for m in NAMES
}).T.round(4))"""),
        md("""The observation-only PDE recovers 447/727 graphs (368/648 on genuinely competing cohorts); the matched ODE recovers 437 and the direct predictor 442. The group-level paired intervals against these controls include zero. This is not evidence of a diffusion advantage.

Sequential feedback recovers 463/727 (384/648 competing). The competing-group paired improvement over the primary PDE is about 2.71 percentage points in this fixed run; the previously inspected held-out groups and one seed make this exploratory. Exhaustive hybrid and physical selection remain much more accurate (612 and 615/727). The primary method is preferred for methodological alignment, not numerical superiority."""),
        code("""display(physical_summary(report).round(6))
pair_rows = []
for method, name in NAMES.items():
    for category, values in report["metrics"][method]["heldout"]["competing"]["interventions"].items():
        pair_rows.append({"Method": name, "Type": category, "Both exact": values["both_exact"],
                          "Response agreement": values["response"]})
pair_table = pd.DataFrame(pair_rows)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for ax, metric in zip(axes, ("Both exact", "Response agreement")):
    pair_table.pivot(index="Type", columns="Method", values=metric).plot.bar(ax=ax, rot=20)
    ax.set(ylabel=metric, ylim=(0, 1), xlabel="")
    ax.legend(fontsize=7)
plt.show()"""),
        md("""Physical reconstruction NMSE is conditional on an actual forward prediction. Plate force residuals are distinct; all methods have roughly 86% forward coverage because plate records lack a benchmark-wide independent displacement rollout. Structural-intervention recovery is much weaker for observation-only methods than exhaustive selection. The historical results must not be hidden.

## 9 · Cost and number of fits

Count each attempted physical fit, including failures and refitted local reductions. The primary method requires one final fit per record plus reductions for active mechanisms; the extension caches identical candidates within one forecast. In contrast, both exhaustive baselines fit all legal candidates before structural selection.

The new methods were independently replayed on public observations with actual selected-model fitting. Historical cumulative physical-fit times come from the original run; neural/criterion processing and physical selection were remeasured from those cached inputs. The table reports cumulative seconds, not parallel wall time; file I/O is excluded. Hardware/process scheduling differences mean the historical timings are approximate comparative diagnostics."""),
        code("""fit_counts, times = cost_summary(report)
display(fit_counts)
display(times.round(4))
print(report["timing_note"])"""),
        md("""The primary method attempted 1,337 fits, all after its initial forecast; the sequential extension attempted 1,393. Both exhaustive methods require 2,109 fits before selection. The reduction in attempted calls is real for this finite grammar, but speed ratios use historical fitting timings and are not a controlled hardware benchmark. Neural integration is a small fraction of the overall physical cost.

A local check can incidentally cover every candidate in a tiny schema: 148/648 competing records for the primary, 193/648 for sequential. This is local assessment after a graph forecast, not exhaustive preforecast fitting. Final primary decisions comprise 472 keep, 85 remove, 68 uncertain and 441 not evaluated; the latter two must not be interpreted as unsupported mechanisms.

## 10 · Lab 4 task 5 alignment and limitations

| Assignment requirement | Implementation |
|---|---|
| Collection, target equations, interventions | Existing synthetic committed collection, eight schemas, 19 DAGs; preserved frozen partitions |
| Direct learned forecasting, task 5 neural PDE | Observation-only shared reaction–diffusion evolution, complete graph probabilities; no fitting before the first forecast |
| Lab 2 retention/removal criterion | Post-forecast local assessment, fixed training cost, optional mid-trajectory force |
| Accuracy, complexity, intervention robustness | Supervised graph likelihood, expected approximation/complexity/criterion costs, paired consistency |
| Training across collection | All 1,602 committed training observations; validation-only selection; matched controls |
| Successive graphs, parameters and approximation | Executed scalar and circuit trajectories; observed versus reconstructed traces and fitted parameters |
| Reuse and author-independent code | Typed grammar, physical adapters, simple reusable forecasting, fitting and evaluation interfaces |

The Lab 1 inventory contains the scalar wave/damped membrane/heat equations, acoustics (including modulation), Euler, Navier–Stokes, Maxwell, Neo-Hookean elasticity, Yeoh and classical/fractional RLC. These 12 model entries are represented by the 19-graph grammar, with existing structural variants. The inventory and original reference repositories are documented in the archived observation-representation report and `.projects`.

Remaining limitations: full plate forward FEM screening is not completed; the old isolated FEM example is a separate diagnostic. The grammar cannot discover arbitrary new equations or prove general causal identification. Synthetic data are the permitted variant; the 11 real datasets are not separately evaluated. A final presentation/oral defense remains outside this notebook. No additional physical data, training of the feedback rule, new model family or repeated held-out tuning was performed."""),
    ]
    notebook = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    execute_notebook(notebook)
    nb.validate(notebook)
    nb.write(notebook, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument(
        "results", nargs="?", default=".archive/results/forward_correction_v1"
    )
    arguments = parser.parse_args()
    build(arguments.path, arguments.results)
