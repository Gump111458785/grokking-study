"""Unit tests for model architecture, causal masking, Fourier metric, and training guards."""

from pathlib import Path

import pytest
import torch

from src.analysis.fourier import compute_embedding_fourier_spectrum
from src.analysis.metrics import compute_delay_metrics
from src.model import DecoderTransformer, TransformerConfig
from src.train import run_training


def test_model_param_count_and_dtype() -> None:
    torch.manual_seed(0)
    model = DecoderTransformer(TransformerConfig())
    n_params = model.count_parameters()
    assert 380_000 <= n_params <= 450_000
    for p in model.parameters():
        assert p.dtype == torch.float32


def test_model_causal_mask() -> None:
    torch.manual_seed(0)
    model = DecoderTransformer(TransformerConfig())
    model.eval()

    x1 = torch.tensor([[10, 97, 20, 98]], dtype=torch.long)
    x2 = torch.tensor([[10, 97, 55, 98]], dtype=torch.long)
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    # Positions 0 and 1 must be identical regardless of token at position 2
    assert torch.allclose(y1[:, :2, :], y2[:, :2, :], atol=1e-6)
    # Position 2 and 3 should differ
    assert not torch.allclose(y1[:, 2:, :], y2[:, 2:, :], atol=1e-6)


def test_compute_delay_metrics() -> None:
    records = [
        {"step": 0, "train_acc": 0.01, "test_acc": 0.01},
        {"step": 100, "train_acc": 0.50, "test_acc": 0.01},
        {"step": 200, "train_acc": 0.99, "test_acc": 0.02},
        {"step": 1000, "train_acc": 1.00, "test_acc": 0.995},
    ]
    res = compute_delay_metrics(records)
    assert res["t_train"] == 200
    assert res["t_test"] == 1000
    assert res["delta"] == 800
    assert res["grokked"] is True

    censored = compute_delay_metrics(records[:3])
    assert censored["t_train"] == 200
    assert censored["t_test"] is None
    assert censored["delta"] is None
    assert censored["grokked"] is False


def test_fourier_sparsity_pure_tone() -> None:
    p = 97
    d_model = 128
    emb = torch.zeros((p + 2, d_model), dtype=torch.float32)
    n = torch.arange(p, dtype=torch.float32)
    # Put pure cosine at frequency k = 5 into dimension 0
    emb[:p, 0] = torch.cos(2.0 * torch.pi * 5.0 * n / p)
    res = compute_embedding_fourier_spectrum(emb, p=p, top_k=5)
    assert res["top_frequencies"][0] == 5
    assert pytest.approx(res["fourier_sparsity"], abs=1e-4) == 1.0


def test_no_overwrite_existing_run(tmp_path: Path) -> None:
    cfg = {
        "max_steps": 10,
        "eval_every": 10,
        "device": "cpu",
        "output_root": str(tmp_path),
    }
    run_training(cfg, run_id="test_run_0")
    with pytest.raises(FileExistsError):
        run_training(cfg, run_id="test_run_0")
