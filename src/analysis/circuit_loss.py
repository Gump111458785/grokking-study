"""S6a: Logits-level 2D DFT decomposition and Restricted / Excluded Loss (Nanda et al., 2023).

Evaluates a DecoderTransformer on the full p x p modular-addition grid, decomposes
the output logits tensor L[a, b, c] via 2D DFT over (a, b), and computes:
  - Restricted Loss: cross-entropy using only DC + key frequency components
  - Excluded Loss:   cross-entropy after removing key frequency components
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.data import ModularArithmeticDataset


def compute_all_grid_logits(
    model: torch.nn.Module,
    ds: ModularArithmeticDataset,
    batch_size: int = 2048,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute full p x p x p logits tensor L[a, b, c] for modular addition."""
    if ds.op != "add":
        raise ValueError(f"2D additive DFT decomposition expects op='add', got op='{ds.op}'")
    p = ds.p
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)

    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, ds.all_x.shape[0], batch_size):
            xb = ds.all_x[start : start + batch_size].to(dev)
            logits = model(xb)[:, -1, :p].detach().cpu().to(torch.float64)
            chunks.append(logits)

    if was_training:
        model.train()

    flat_logits = torch.cat(chunks, dim=0)  # (p*p, p) ordered by (a, b)
    return flat_logits.view(p, p, p)


def compute_logits_2d_dft_decomposition(
    logits_grid: torch.Tensor,
    *,
    key_freqs: Sequence[int] | None = None,
    top_k: int = 5,
    mode: str = "diagonal",
) -> dict[str, Any]:
    """Decompose L[a, b, c] (shape p x p x p) into DC, restricted, and excluded logits.

    Args:
        logits_grid: Tensor of shape (p, p, p) containing logits for (a, b) -> c.
        key_freqs: Optional explicit list of frequencies k in 1..(p-1)//2.
            If None, selects top_k frequencies by diagonal 2D DFT energy.
        top_k: Number of top frequencies to select when key_freqs is None.
        mode:
            - "diagonal": keeps/removes {(k, k), (p-k, p-k)} for each k in key_freqs
              (the exact harmonic diagonal for (a + b) mod p).
            - "subspace": keeps/removes {(k, k), (p-k, p-k), (k, p-k), (p-k, k), (k, 0), (0, k), (p-k, 0), (0, p-k)}.
    """
    if logits_grid.ndim != 3 or logits_grid.shape[0] != logits_grid.shape[1]:
        raise ValueError(f"Expected (p, p, p) logits_grid, got {tuple(logits_grid.shape)}")

    p = logits_grid.shape[0]
    half = (p - 1) // 2
    logits_f64 = logits_grid.to(torch.float64)

    # 2D DFT over input axes (a, b)
    fft2 = torch.fft.fft2(logits_f64, dim=(0, 1))

    # Diagonal energy for each frequency k = 1..half: combine (k, k) and conjugate (p-k, p-k)
    diag_energies: list[float] = []
    for k in range(1, half + 1):
        e_pos = float(fft2[k, k].abs().pow(2).sum().item())
        e_neg = float(fft2[p - k, p - k].abs().pow(2).sum().item())
        diag_energies.append(e_pos + e_neg)

    total_ac_energy = float(fft2.abs().pow(2).sum().item() - fft2[0, 0].abs().pow(2).sum().item())
    total_diag_energy = sum(diag_energies)

    ranked = sorted(range(1, half + 1), key=lambda k: diag_energies[k - 1], reverse=True)
    selected_freqs = list(key_freqs) if key_freqs is not None else ranked[:top_k]

    key_mask = torch.zeros((p, p), dtype=torch.bool)
    for k in selected_freqs:
        if not (1 <= k <= half):
            raise ValueError(f"Frequency k={k} out of valid range [1, {half}]")
        key_mask[k, k] = True
        key_mask[p - k, p - k] = True
        if mode == "subspace":
            key_mask[k, p - k] = True
            key_mask[p - k, k] = True
            key_mask[k, 0] = True
            key_mask[0, k] = True
            key_mask[p - k, 0] = True
            key_mask[0, p - k] = True

    dc_mask = torch.zeros((p, p), dtype=torch.bool)
    dc_mask[0, 0] = True

    restricted_mask = (dc_mask | key_mask).unsqueeze(-1)
    excluded_mask = (~key_mask).unsqueeze(-1)
    dc_only_mask = dc_mask.unsqueeze(-1)

    restricted_logits = torch.fft.ifft2(fft2 * restricted_mask, dim=(0, 1)).real
    excluded_logits = torch.fft.ifft2(fft2 * excluded_mask, dim=(0, 1)).real
    dc_logits = torch.fft.ifft2(fft2 * dc_only_mask, dim=(0, 1)).real

    key_energy = sum(diag_energies[k - 1] for k in selected_freqs)
    return {
        "key_frequencies": [int(k) for k in selected_freqs],
        "top_diagonal_frequencies": [int(k) for k in ranked[:top_k]],
        "diagonal_energies": diag_energies,
        "key_diag_energy_fraction_of_ac": (key_energy / total_ac_energy) if total_ac_energy > 0 else 0.0,
        "key_diag_energy_fraction_of_diag": (key_energy / total_diag_energy) if total_diag_energy > 0 else 0.0,
        "restricted_logits": restricted_logits,
        "excluded_logits": excluded_logits,
        "dc_logits": dc_logits,
    }


def _loss_and_acc(flat_logits: torch.Tensor, indices: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    sub_logits = flat_logits[indices].to(torch.float32)
    loss = float(F.cross_entropy(sub_logits, targets).item())
    acc = float((sub_logits.argmax(dim=-1) == targets).to(torch.float32).mean().item())
    return loss, acc


def evaluate_restricted_excluded_loss(
    model: torch.nn.Module,
    ds: ModularArithmeticDataset,
    *,
    key_freqs: Sequence[int] | None = None,
    top_k: int = 5,
    mode: str = "diagonal",
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Compute full, restricted, and excluded train/test loss and accuracy for one checkpoint."""
    logits_grid = compute_all_grid_logits(model, ds, device=device)
    decomp = compute_logits_2d_dft_decomposition(
        logits_grid,
        key_freqs=key_freqs,
        top_k=top_k,
        mode=mode,
    )

    p = ds.p
    full_flat = logits_grid.view(p * p, p)
    res_flat = decomp["restricted_logits"].view(p * p, p)
    exc_flat = decomp["excluded_logits"].view(p * p, p)

    full_tr_loss, full_tr_acc = _loss_and_acc(full_flat, ds.train_indices, ds.train_y)
    full_te_loss, full_te_acc = _loss_and_acc(full_flat, ds.test_indices, ds.test_y)
    res_tr_loss, res_tr_acc = _loss_and_acc(res_flat, ds.train_indices, ds.train_y)
    res_te_loss, res_te_acc = _loss_and_acc(res_flat, ds.test_indices, ds.test_y)
    exc_tr_loss, exc_tr_acc = _loss_and_acc(exc_flat, ds.train_indices, ds.train_y)
    exc_te_loss, exc_te_acc = _loss_and_acc(exc_flat, ds.test_indices, ds.test_y)

    return {
        "key_frequencies": decomp["key_frequencies"],
        "top_diagonal_frequencies": decomp["top_diagonal_frequencies"],
        "key_diag_energy_fraction_of_ac": decomp["key_diag_energy_fraction_of_ac"],
        "key_diag_energy_fraction_of_diag": decomp["key_diag_energy_fraction_of_diag"],
        "full_train_loss": full_tr_loss,
        "full_train_acc": full_tr_acc,
        "full_test_loss": full_te_loss,
        "full_test_acc": full_te_acc,
        "restricted_train_loss": res_tr_loss,
        "restricted_train_acc": res_tr_acc,
        "restricted_test_loss": res_te_loss,
        "restricted_test_acc": res_te_acc,
        "excluded_train_loss": exc_tr_loss,
        "excluded_train_acc": exc_tr_acc,
        "excluded_test_loss": exc_te_loss,
        "excluded_test_acc": exc_te_acc,
    }
