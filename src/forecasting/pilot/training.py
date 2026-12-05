"""Masked supervision, small-subset checks and validation-only selection."""

from collections import defaultdict
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.forecasting.pilot.data import Split, graph_key
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.model import DirectGraphPDE
from src.graph import ExpressionDAG

SEED = 42
GROUPS_PER_BATCH = 6
INTERMEDIATE_WEIGHT = 0.25
COMPLEXITY_WEIGHT = 0.01
CONSISTENCY_WEIGHT = 0.1


def _masked_ce(scores, target, mask, *, per_row=False):
    """Return one mean cross-entropy per integration step."""
    batch, steps = scores.shape[:2]
    target = target.masked_fill(~mask, -1)
    labels = target[:, None].expand(batch, steps, *target.shape[1:])
    ce = F.cross_entropy(
        scores.reshape(-1, scores.shape[-1]),
        labels.reshape(-1),
        ignore_index=-1,
        reduction="none",
    )
    if per_row:
        counts = mask.reshape(batch, -1).sum(dim=1)
        return ce.reshape(batch, steps, -1).sum(dim=-1) / counts[
            :, None
        ].clamp_min(1)
    return ce.reshape(batch, steps, -1).sum(dim=(0, 2)) / mask.sum().clamp_min(
        1
    )


def structural_loss(logits, target, *, per_row=False):
    """Use only truth-side masks here. Balance used and unused operation ports."""
    oper = (target["type"] >= 4)[..., None]
    ports = target["operands"]
    slots = logits.node_count.shape[-1]
    used = (ports != slots) & oper
    unused = (ports == slots) & oper
    attributes_active = [
        (scores, target[key], target[key] >= 0)
        for key, scores in logits.nodes.items()
        if key != "type" and scores.shape[-1] > 1 and (target[key] >= 0).any()
    ]
    attribute_losses = [
        _masked_ce(scores, values, mask, per_row=per_row)
        for scores, values, mask in attributes_active
    ]
    if per_row:
        count = sum(
            mask.flatten(1).any(dim=1) for _, _, mask in attributes_active
        )
        attributes = (
            torch.stack(attribute_losses).sum(0) / count[:, None].clamp_min(1)
            if attribute_losses
            else torch.zeros_like(logits.node_count[:, :, 0])
        )
    else:
        attributes = (
            torch.stack(attribute_losses).mean(0)
            if attribute_losses
            else torch.zeros_like(logits.node_count[0, :, 0])
        )
    heads = [
        (logits.node_count, "node_count"),
        (logits.equation_count, "equation_count"),
        (logits.nodes["type"], "type"),
        (logits.roots, "roots"),
        (logits.bindings, "bindings"),
    ]
    terms = [
        _masked_ce(scores, target[key], target[key] >= 0, per_row=per_row)
        for scores, key in heads
    ]
    terms.extend(
        (
            attributes,
            (
                _masked_ce(logits.operands, ports, used, per_row=per_row)
                + _masked_ce(logits.operands, ports, unused, per_row=per_row)
            )
            / 2,
        )
    )
    return torch.stack(terms).mean(0)


def objective(logits, target, pairs):
    """Add expected node count and paired final-step distribution consistency."""
    trajectory = structural_loss(logits, target)
    p = logits.node_count[:, -1].softmax(-1)
    slots = p.shape[-1]
    size = (p * torch.arange(1, slots + 1, device=p.device)).sum(
        -1
    ).mean() / slots
    consistency = p.new_zeros(())
    if pairs:
        left, right = zip(*pairs)
        heads = [
            (logits.node_count, target["node_count"] >= 0),
            (logits.equation_count, target["equation_count"] >= 0),
            (logits.roots, target["roots"] >= 0),
            (logits.bindings, target["bindings"] >= 0),
            (
                logits.operands,
                (target["type"] >= 4)[..., None].expand_as(target["operands"]),
            ),
        ] + [(scores, target[key] >= 0) for key, scores in logits.nodes.items()]
        terms = []
        for scores, active in heads:
            if scores.shape[-1] <= 1:
                continue
            p = scores[:, -1].softmax(-1)
            valid = active[list(left)] & active[list(right)]
            if valid.any():
                delta = p[list(left)] - p[list(right)]
                terms.append(delta.square().sum(-1)[valid].mean())
        consistency = torch.stack(terms).mean()
    return (
        trajectory[-1]
        + INTERMEDIATE_WEIGHT * trajectory[:-1].mean()
        + COMPLEXITY_WEIGHT * size
        + CONSISTENCY_WEIGHT * consistency
    )


def _batch_pairs(split, indices):
    positions = {index: row for row, index in enumerate(indices)}
    return [
        (positions[a], positions[b])
        for a, b in split.pairs
        if a in positions and b in positions
    ]


def _update(model, split, indices, optimizer, auxiliary=None):
    logits, _ = model(split.x[indices], split.mask[indices])
    targets = {key: value[indices] for key, value in split.targets.items()}
    loss = objective(logits, targets, _batch_pairs(split, indices))
    if auxiliary is not None:
        loss = loss + auxiliary(logits, indices)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def _score(model, split, indices, keys):
    exact, valid = [], []
    for start in range(0, len(indices), 24):
        rows = indices[start : start + 24]
        logits, _ = model(split.x[rows], split.mask[rows])
        for i, row in enumerate(rows):
            try:
                decoded = decode_constrained(
                    logits.probabilities(i, -1, split.contexts[row])
                )
                graph = graph_key(decoded.graph)
            except ValueError:
                exact.append(False)
                valid.append(False)
            else:
                exact.append(graph == keys[row])
                valid.append(True)

    logits, _ = model(split.x[indices], split.mask[indices])
    target = {key: value[indices] for key, value in split.targets.items()}
    loss = structural_loss(logits, target)[-1].item()
    return exact, valid, loss


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)


def overfit(split: Split, diffusivity: float) -> dict:
    """Require exact recovery on two group-leading rows per structure."""
    torch.manual_seed(SEED)
    model = DirectGraphPDE(diffusivity)
    optimizer = _optimizer(model)
    keys = [graph_key(ExpressionDAG.from_dict(g)) for g in split.graph_records]
    by_structure = defaultdict(list)
    for group in split.groups:
        row = group[0]
        by_structure[keys[row]].append(row)
    indices = [row for same in by_structure.values() for row in same[:2]]
    if any(len(same) < 2 for same in by_structure.values()):
        raise ValueError("Need two independent groups per debugging structure")
    start = perf_counter()
    for step in range(1, 601):
        loss = _update(model, split, indices, optimizer)
        if step % 25 == 0:
            exact, valid, _ = _score(model, split, indices, keys)
            if all(exact):
                return {
                    "updates": step,
                    "exact": sum(exact),
                    "valid": sum(valid),
                    "records": len(indices),
                    "objective": loss,
                    "seconds": perf_counter() - start,
                    "ids": [split.ids[i] for i in indices],
                }
    raise RuntimeError(
        f"Overfit failed at D={diffusivity}: {sum(exact)}/{len(indices)}"
    )


def train(
    training: Split,
    validation: Split,
    diffusivity: float,
    epochs: int,
    *,
    auxiliary=None,
):
    """Fit complete groups and rank checkpoints by validation group exactness."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = DirectGraphPDE(diffusivity)
    optimizer = _optimizer(model)
    keys = [
        graph_key(ExpressionDAG.from_dict(g)) for g in validation.graph_records
    ]
    rows = list(range(len(keys)))
    best = None
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(training.groups))
        losses = []
        for i in range(0, len(order), GROUPS_PER_BATCH):
            indices = [
                row
                for group in order[i : i + GROUPS_PER_BATCH]
                for row in training.groups[group]
            ]
            losses.append(
                _update(model, training, indices, optimizer, auxiliary)
            )
        if epoch % 5 == 0 or epoch == epochs:
            exact, valid, loss = _score(model, validation, rows, keys)
            group_exact = float(
                np.mean(
                    [
                        np.mean([exact[row] for row in group])
                        for group in validation.groups
                    ]
                )
            )
            history.append(
                {
                    "epoch": epoch,
                    "validation_group_exact": group_exact,
                    "validation_exact": float(np.mean(exact)),
                    "validation_valid": float(np.mean(valid)),
                    "validation_nll": loss,
                    "train_objective": float(np.mean(losses)),
                }
            )
            print(
                f"D={diffusivity} epoch={epoch}: val exact={np.mean(exact):.3f}, "
                f"valid={np.mean(valid):.3f}, NLL={loss:.4f}",
                flush=True,
            )
            rank = (group_exact, -loss)
            if best is None or rank > best[0]:
                best = rank, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    return model.eval(), {
        "checkpoint_epoch": best[1],
        "history": history,
        "seconds": perf_counter() - start,
        "parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
    }
