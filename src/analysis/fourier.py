"""Discrete Fourier analysis of number token embeddings."""

from __future__ import annotations

import math
from typing import Any

import torch


def compute_embedding_fourier_spectrum(
    tok_emb_weight: torch.Tensor,
    p: int = 97,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute DFT frequency norms (k=1..(p-1)//2) and top-k Fourier sparsity.

    Takes the first `p` rows (p x d_model) of the token embedding matrix, computes
    the real DFT along the token dimension, combines cos and sin components for
    each frequency k = 1 .. (p-1)//2 into a single L2 norm across d_model, and
    returns top-k sparsity = sum(top_k norms) / sum(all k=1..(p-1)//2 norms).
    """
    if tok_emb_weight.shape[0] < p:
        raise ValueError(f"Expected at least {p} rows in embedding, got {tok_emb_weight.shape[0]}")

    emb = tok_emb_weight[:p].detach().to(device="cpu", dtype=torch.float32)
    # rfft along token dim gives frequencies k = 0, 1, ..., p // 2
    fft = torch.fft.rfft(emb, dim=0)
    max_k = (p - 1) // 2  # 48 for p = 97
    # Exclude DC (k = 0); combine real (cos) and imag (sin) components over d_model
    freq_components = fft[1 : max_k + 1]  # shape: (max_k, d_model)
    # Magnitude per (k, d) is sqrt(re^2 + im^2); L2 norm across d_model per frequency k:
    norms = torch.sqrt((freq_components.real.pow(2) + freq_components.imag.pow(2)).sum(dim=1))

    total_norm = float(norms.sum().item())
    if total_norm == 0.0 or math.isnan(total_norm):
        sparsity = 0.0
    else:
        top_vals, top_idx = torch.topk(norms, k=min(top_k, norms.numel()))
        sparsity = float(top_vals.sum().item() / total_norm)

    top_vals, top_idx = torch.topk(norms, k=min(top_k, norms.numel()))
    freqs = list(range(1, max_k + 1))

    return {
        "frequencies": freqs,
        "norms": norms.tolist(),
        "total_norm": total_norm,
        "fourier_sparsity": sparsity,
        "top_frequencies": [int(i + 1) for i in top_idx.tolist()],
        "top_norms": [float(v) for v in top_vals.tolist()],
    }
