"""Unit tests verifying all three Phase 4 extension switches (dropout, optimizer, op)."""

from pathlib import Path

import pytest
import torch

from src.analysis.metrics import load_jsonl
from src.model import DecoderTransformer, TransformerConfig
from src.train import build_optimizer, run_training


def test_dropout_switch_behavior(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = DecoderTransformer(TransformerConfig(dropout=0.3))
    x = torch.tensor([[1, 97, 2, 98]], dtype=torch.long)

    model.train()
    out_a = model(x)
    out_b = model(x)
    assert not torch.allclose(out_a, out_b)

    model.eval()
    with torch.no_grad():
        eval_a = model(x)
        eval_b = model(x)
    assert torch.allclose(eval_a, eval_b)

    run_dir = run_training(
        {
            "dropout": 0.2,
            "weight_decay": 0.0,
            "max_steps": 10,
            "eval_every": 10,
            "device": "cpu",
            "output_root": str(tmp_path),
        },
        run_id="test_dropout",
    )
    assert len(load_jsonl(run_dir / "metrics.jsonl")) == 2


@pytest.mark.parametrize(
    "opt_name,extra",
    [
        ("adam", {"weight_decay": 0.0, "lr": 1e-3}),
        ("sgd", {"weight_decay": 1.0, "lr": 0.05, "momentum": 0.9}),
    ],
)
def test_optimizer_switches(tmp_path: Path, opt_name: str, extra: dict) -> None:
    model = DecoderTransformer(TransformerConfig())
    cfg = {"optimizer": opt_name, "betas": [0.9, 0.98], **extra}
    opt = build_optimizer(model, cfg)
    if opt_name == "adam":
        assert isinstance(opt, torch.optim.Adam)
    else:
        assert isinstance(opt, torch.optim.SGD)

    run_dir = run_training(
        {
            **cfg,
            "max_steps": 10,
            "eval_every": 10,
            "device": "cpu",
            "output_root": str(tmp_path),
        },
        run_id=f"test_opt_{opt_name}",
    )
    assert len(load_jsonl(run_dir / "metrics.jsonl")) == 2


@pytest.mark.parametrize("op_name", ["sub", "div", "poly"])
def test_operation_switches(tmp_path: Path, op_name: str) -> None:
    run_dir = run_training(
        {
            "op": op_name,
            "max_steps": 10,
            "eval_every": 10,
            "device": "cpu",
            "output_root": str(tmp_path),
        },
        run_id=f"test_op_{op_name}",
    )
    rows = load_jsonl(run_dir / "metrics.jsonl")
    assert len(rows) == 2
