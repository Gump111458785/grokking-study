"""Dataset generation and deterministic train/test splitting for modular arithmetic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

OpType = Literal["add", "sub", "div", "poly"]


@dataclass(frozen=True)
class ModularArithmeticDataset:
    """Container for modular arithmetic sequence dataset and split indices."""

    p: int
    op: OpType
    train_frac: float
    seed: int
    vocab_size: int
    op_token: int
    eq_token: int
    all_x: torch.Tensor
    all_y: torch.Tensor
    train_indices: torch.Tensor
    test_indices: torch.Tensor
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor


def compute_op(a: int, b: int, p: int, op: OpType) -> int:
    """Compute target c for (a, b) mod p."""
    if op == "add":
        return (a + b) % p
    if op == "sub":
        return (a - b) % p
    if op == "div":
        if b == 0:
            raise ValueError("Division by zero mod p is undefined (b == 0).")
        return (a * pow(b, -1, p)) % p
    if op == "poly":
        return (a * a + a * b + b * b) % p
    raise ValueError(f"Unsupported operation: {op}")


def generate_all_pairs(p: int = 97, op: OpType = "add") -> tuple[torch.Tensor, torch.Tensor]:
    """Generate all valid input sequences [a, op_token, b, eq_token] and targets c."""
    op_token = p
    eq_token = p + 1

    inputs: list[list[int]] = []
    targets: list[int] = []
    for a in range(p):
        for b in range(p):
            if op == "div" and b == 0:
                continue
            inputs.append([a, op_token, b, eq_token])
            targets.append(compute_op(a, b, p, op))

    all_x = torch.tensor(inputs, dtype=torch.long)
    all_y = torch.tensor(targets, dtype=torch.long)
    return all_x, all_y


def make_dataset(
    p: int = 97,
    op: OpType = "add",
    train_frac: float = 0.3,
    seed: int = 0,
) -> ModularArithmeticDataset:
    """Create deterministically split train and test sets controlled by seed."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")

    all_x, all_y = generate_all_pairs(p=p, op=op)
    n_total = all_x.shape[0]
    n_train = int(round(n_total * train_frac))
    if n_train <= 0 or n_train >= n_total:
        raise ValueError(f"Invalid split size n_train={n_train} out of {n_total}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_total, generator=gen)
    train_indices = perm[:n_train]
    test_indices = perm[n_train:]

    return ModularArithmeticDataset(
        p=p,
        op=op,
        train_frac=train_frac,
        seed=seed,
        vocab_size=p + 2,
        op_token=p,
        eq_token=p + 1,
        all_x=all_x,
        all_y=all_y,
        train_indices=train_indices,
        test_indices=test_indices,
        train_x=all_x[train_indices],
        train_y=all_y[train_indices],
        test_x=all_x[test_indices],
        test_y=all_y[test_indices],
    )
