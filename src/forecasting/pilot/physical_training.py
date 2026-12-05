"""Train matched direct scalar models with optional finite graph supervision."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from src.forecasting.pilot.candidate_supervision import (
    CRITERION_WEIGHT,
    ERROR_CAP,
    PHYSICAL_WEIGHT,
    TEMPERATURE,
    CandidateObjective,
    build_cache,
    cache_summary,
)
from src.forecasting.pilot.data import load_scalar_splits
from src.forecasting.pilot.experiment import EPOCHS, _save
from src.forecasting.pilot.model import load_direct_checkpoint
from src.forecasting.pilot.training import SEED, train

MODES = {
    "structural_pde": (0.2, False),
    "informed_pde": (0.2, True),
    "informed_ode": (0.0, True),
}


def train_comparison(dataset, splits, normalization, frozen, output):
    """Use the same seed, splits, training schedule and selection in all runs."""
    frozen_pde, frozen_norm = load_direct_checkpoint(frozen / "pde.pt")
    if any(
        not torch.equal(frozen_norm[key], torch.from_numpy(value))
        for key, value in normalization.items()
    ):
        raise ValueError(
            "Frozen checkpoint preprocessing differs from this training split"
        )
    cache = build_cache(dataset, splits["train"], frozen_pde)
    _save(output / "train_candidates.json", cache)
    summary = cache_summary(cache)
    print("Candidate cache:", summary, flush=True)
    objective = CandidateObjective(cache, splits["train"])

    training = {}
    for mode, (diffusivity, informed) in MODES.items():
        print(f"Training {mode}", flush=True)
        model, training[mode] = train(
            splits["train"],
            splits["validation"],
            diffusivity,
            EPOCHS,
            auxiliary=objective if informed else None,
        )
        torch.save(
            {
                "weights": model.state_dict(),
                "diffusivity": diffusivity,
                "normalization": frozen_norm,
            },
            output / f"{mode}.pt",
        )
    control, _ = load_direct_checkpoint(output / "structural_pde.pt")
    same_control = all(
        torch.equal(weight, frozen_pde.state_dict()[key])
        for key, weight in control.state_dict().items()
    )
    _save(
        output / "training.json",
        {
            "epochs": EPOCHS,
            "seed": SEED,
            "threads": torch.get_num_threads(),
            "torch_version": str(torch.__version__),
            "matches_frozen_structural_pde": same_control,
            "candidate_cache": summary,
            "objective": {
                "physical_weight": PHYSICAL_WEIGHT,
                "criterion_weight": CRITERION_WEIGHT,
                "temperature": TEMPERATURE,
                "forward_nmse_cap": ERROR_CAP,
            },
            "models": training,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "frozen", "historical", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    start = perf_counter()
    splits, norm = load_scalar_splits(args.dataset)
    print(f"Loaded frozen splits in {perf_counter() - start:.2f} s", flush=True)
    if not args.evaluate_only:
        args.output.mkdir(parents=True, exist_ok=False)
        train_comparison(args.dataset, splits, norm, args.frozen, args.output)
    from src.forecasting.pilot.physical_evaluation import evaluate_run

    evaluate_run(
        args.dataset, splits, args.frozen, args.historical, args.output
    )


if __name__ == "__main__":
    main()
