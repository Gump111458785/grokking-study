"""Unit tests for supplementary audit, S6a 2D DFT circuit loss, and S5 training switches."""

from __future__ import annotations

import math
from pathlib import Path

import pytest


def test_s1_audit_script_passes_on_repo() -> None:
    from scripts.audit_all_runs import audit_repository

    repo_root = Path(__file__).resolve().parents[1]
    report = audit_repository(repo_root, output_json=None)
    assert report["audit_passed"] is True
    assert report["grid_summary"]["total_runs"] == 90
    assert report["grid_summary"]["grokked_q99_count"] == 67
    assert report["grid_summary"]["final_collapse_count"] == 6


def test_s6b_exact_wilcoxon_signed_rank() -> None:
    from scripts.run_supplementary_exps import exact_wilcoxon_signed_rank_two_sided

    # All positive differences for n=10 -> exact two-sided p = 2 / 2^10 = 1/512
    res = exact_wilcoxon_signed_rank_two_sided([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    assert res["n_nonzero"] == 10
    assert math.isclose(res["p_value_exact"], 2.0 / 1024.0, abs_tol=1e-12)


def test_s6a_2d_dft_reconstruction_and_frequency_recovery() -> None:
    torch = pytest.importorskip("torch")
    from src.analysis.circuit_loss import compute_logits_2d_dft_decomposition

    p = 17
    k_true = 3
    a = torch.arange(p, dtype=torch.float64).view(p, 1, 1)
    b = torch.arange(p, dtype=torch.float64).view(1, p, 1)
    c = torch.arange(p, dtype=torch.float64).view(1, 1, p)

    # Pure modular-addition cosine circuit at frequency k_true plus a DC offset
    logits = 2.0 + 5.0 * torch.cos(2.0 * math.pi * k_true * (a + b - c) / p)
    decomp = compute_logits_2d_dft_decomposition(logits, top_k=1, mode="diagonal")

    assert decomp["top_diagonal_frequencies"] == [k_true]
    reconstructed = decomp["restricted_logits"] + decomp["excluded_logits"] - decomp["dc_logits"]
    assert torch.allclose(reconstructed, logits, atol=1e-9)
    assert torch.allclose(decomp["restricted_logits"], logits, atol=1e-9)


def test_s5_cosine_lr_and_grad_clip_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from src.train import run_training

    cfg = {
        "p": 17,
        "op": "add",
        "train_frac": 0.5,
        "seed": 0,
        "n_layers": 1,
        "d_model": 32,
        "n_heads": 2,
        "d_mlp": 64,
        "lr": 1e-3,
        "lr_schedule": "cosine",
        "min_lr_ratio": 0.1,
        "grad_clip_norm": 1.0,
        "weight_decay": 0.1,
        "warmup_steps": 2,
        "max_steps": 6,
        "eval_every": 3,
        "device": "cpu",
        "output_root": str(tmp_path),
    }
    run_dir = run_training(cfg, run_id="smoke_s5_cosine_clip")
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "meta.json").exists()
