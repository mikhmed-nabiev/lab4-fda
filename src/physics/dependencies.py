"""Configure the paths of the unchanged Lab 1–3 solver adapters."""

import os
import sys
from pathlib import Path

LAB4_ROOT = Path(__file__).resolve().parents[2]
_configured_root: Path | None = None


def resolve_project_root(workspace_root: str | Path | None = None) -> Path:
    """Locate the solver checkouts in the current or original layout."""
    root = (
        Path(
            workspace_root
            or os.environ.get("LAB4_SOURCE_ROOT", LAB4_ROOT / ".projects")
        )
        .expanduser()
        .resolve()
    )
    for candidate in (root / ".projects", root / "lab4/.projects", root):
        if (candidate / "WavePropagation").is_dir():
            return candidate
    return root


def local_solver_root(root: Path) -> Path:
    """Resolve solver projects previously stored directly under lab4."""
    return root if (root / "lab1").is_dir() else root / "lab4"


def configure_dependencies(workspace_root: str | Path | None = None) -> Path:
    """Resolve external solver repositories without requiring a personal path.

    Args:
        workspace_root: Solver checkout directory, or its workspace parent.
            Defaults to LAB4_SOURCE_ROOT or lab4/.projects.

    Returns:
        Resolved solver project root. Solvers load lazily when fitted.
    """
    from src.forecasting.scalar import fit as scalar_fit
    from src.physics import (
        circuits,
        constitutive,
        constrained,
        coupled,
        pilots,
    )

    global _configured_root
    root = resolve_project_root(workspace_root or _configured_root)
    _configured_root = root
    for module in (pilots, scalar_fit, coupled):
        module.SOURCE_ROOT = root
    local_root = local_solver_root(root)
    constrained.NS_SOURCE = local_root / "NavieStocks_project"
    constrained.EM_SOURCE = local_root / "maxwell/analytic_benchmark.py"
    constitutive.ELASTICITY = root / "stress-tensors-and-elasticity-equations"
    circuits.RLC = local_root / "RLC.lab"
    packages = os.environ.get("LAB4_ELASTICITY_SITE_PACKAGES")
    if packages and packages not in sys.path:
        sys.path.insert(0, packages)
    return root
