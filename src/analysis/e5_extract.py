"""Extract Fourier sparsity, spectrum, and metrics from Phase 3 log-spaced checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.analysis.fourier import compute_embedding_fourier_spectrum
from src.data import make_dataset
from src.model import DecoderTransformer, TransformerConfig
from src.train import compute_param_l2_norm, evaluate


def analyze_run_checkpoints(run_dir: Path) -> dict[str, Any]:
    """Evaluate all step_*.pt checkpoints in run_dir and compute Fourier spectra."""
    cfg_path = run_dir / "config.yaml"
    ckpt_dir = run_dir / "checkpoints"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.yaml in {run_dir}")
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Missing checkpoints directory in {run_dir}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_files = sorted(ckpt_dir.glob("step_*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No step_*.pt checkpoints found in {ckpt_dir}")

    ds = make_dataset(
        p=int(cfg["p"]),
        op=cfg["op"],
        train_frac=float(cfg["train_frac"]),
        seed=int(cfg["seed"]),
    )
    model_cfg = TransformerConfig(
        vocab_size=ds.vocab_size,
        seq_len=4,
        n_layers=int(cfg["n_layers"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        d_mlp=int(cfg["d_mlp"]),
        dropout=float(cfg.get("dropout", 0.0)),
    )
    model = DecoderTransformer(model_cfg)

    checkpoint_records: list[dict[str, Any]] = []
    final_spectrum: dict[str, Any] | None = None

    for ckpt_path in ckpt_files:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(payload["step"])
        model.load_state_dict(payload["model_state_dict"])

        tr_loss, tr_acc = evaluate(model, ds.train_x, ds.train_y)
        te_loss, te_acc = evaluate(model, ds.test_x, ds.test_y)
        p_norm = compute_param_l2_norm(model)
        spec = compute_embedding_fourier_spectrum(
            model.tok_emb.weight,
            p=int(cfg["p"]),
            top_k=5,
        )

        checkpoint_records.append(
            {
                "step": step,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "test_loss": te_loss,
                "test_acc": te_acc,
                "param_norm": p_norm,
                "fourier_sparsity": spec["fourier_sparsity"],
                "fourier_total_norm": spec["total_norm"],
                "top_frequencies": spec["top_frequencies"],
                "top_norms": spec["top_norms"],
            }
        )
        final_spectrum = {
            "step": step,
            **spec,
        }

    checkpoint_records.sort(key=lambda r: r["step"])
    return {
        "run_id": run_dir.name,
        "weight_decay": float(cfg["weight_decay"]),
        "train_frac": float(cfg["train_frac"]),
        "seed": int(cfg["seed"]),
        "checkpoints": checkpoint_records,
        "final_spectrum": final_spectrum,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Phase 3 checkpoint Fourier metrics.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--grok-run", type=str, default="baseline_wd1.0_frac0.3_s0")
    parser.add_argument("--nogrok-run", type=str, default="grid_cuda_wd0.0_frac0.3_s0")
    parser.add_argument("--output", type=str, default="results/e5_mechanism_metrics.json")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    grok_data = analyze_run_checkpoints(runs_dir / args.grok_run)
    nogrok_data = analyze_run_checkpoints(runs_dir / args.nogrok_run)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "grok_run": grok_data,
                "nogrok_run": nogrok_data,
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
