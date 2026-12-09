"""S6a: Evaluate Restricted / Excluded Loss across saved E5/S4 checkpoints and plot curves.

Usage (requires PyTorch & saved step_*.pt checkpoints):
    python -m scripts.eval_restricted_excluded --run-id baseline_wd1.0_frac0.3_s0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.analysis.circuit_loss import (
    compute_all_grid_logits,
    compute_logits_2d_dft_decomposition,
    evaluate_restricted_excluded_loss,
)
from src.analysis.fourier import compute_embedding_fourier_spectrum
from src.data import make_dataset
from src.model import DecoderTransformer, TransformerConfig


def evaluate_run_checkpoints(
    run_dir: Path,
    *,
    top_k: int = 5,
    mode: str = "diagonal",
    device: str = "cpu",
    explicit_freqs: list[int] | None = None,
) -> dict[str, Any]:
    cfg_path = run_dir / "config.yaml"
    ckpt_dir = run_dir / "checkpoints"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.yaml in {run_dir}")
    if not ckpt_dir.exists():
        raise FileNotFoundError(
            f"Missing checkpoints directory in {run_dir}. "
            "Run training with --save-log-checkpoints (or copy E5 checkpoints from cad-v1)."
        )

    ckpt_files = sorted(ckpt_dir.glob("step_*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No step_*.pt checkpoints found in {ckpt_dir}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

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

    # First identify canonical key frequencies from the final checkpoint (Nanda et al., 2023 protocol)
    final_payload = torch.load(ckpt_files[-1], map_location="cpu", weights_only=False)
    model.load_state_dict(final_payload["model_state_dict"])
    final_emb_spec = compute_embedding_fourier_spectrum(model.tok_emb.weight, p=int(cfg["p"]), top_k=top_k)
    final_logits = compute_all_grid_logits(model, ds, device=device)
    final_decomp = compute_logits_2d_dft_decomposition(final_logits, top_k=top_k, mode=mode)

    fixed_key_freqs = explicit_freqs if explicit_freqs is not None else final_decomp["top_diagonal_frequencies"]

    records: list[dict[str, Any]] = []
    for ckpt_path in ckpt_files:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        step = int(payload["step"])
        model.load_state_dict(payload["model_state_dict"])
        metrics = evaluate_restricted_excluded_loss(
            model,
            ds,
            key_freqs=fixed_key_freqs,
            top_k=top_k,
            mode=mode,
            device=device,
        )
        records.append({"step": step, **metrics})

    records.sort(key=lambda r: r["step"])
    emb_top = [int(k) for k in final_emb_spec["top_frequencies"]]
    logits_top = [int(k) for k in final_decomp["top_diagonal_frequencies"]]
    overlap = sorted(set(emb_top) & set(logits_top))

    return {
        "run_id": run_dir.name,
        "weight_decay": float(cfg["weight_decay"]),
        "train_frac": float(cfg["train_frac"]),
        "seed": int(cfg["seed"]),
        "mode": mode,
        "top_k": top_k,
        "evaluated_key_frequencies": [int(k) for k in fixed_key_freqs],
        "final_logits_top_frequencies": logits_top,
        "final_embedding_top_frequencies": emb_top,
        "embedding_logits_freq_overlap": overlap,
        "checkpoints": records,
    }


def plot_s6a_curves(data: dict[str, Any], out_stem: Path) -> None:
    import matplotlib.pyplot as plt
    from scripts.common_plot import save_figure, setup_plot_style

    setup_plot_style()
    ckpts = data["checkpoints"]
    steps = [max(1, int(r["step"])) for r in ckpts]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left panel: Train vs Test Full / Restricted / Excluded Loss
    ax = axes[0]
    ax.plot(steps, [r["full_test_loss"] for r in ckpts], label="Full Test Loss", color="#1f77b4", lw=2.0)
    ax.plot(steps, [r["restricted_test_loss"] for r in ckpts], label="Restricted Test Loss", color="#2ca02c", lw=2.0)
    ax.plot(steps, [r["excluded_train_loss"] for r in ckpts], label="Excluded Train Loss", color="#d62728", lw=2.0, ls="--")
    ax.plot(steps, [r["full_train_loss"] for r in ckpts], label="Full Train Loss", color="#ff7f0e", lw=1.4, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("训练步数 (log)")
    ax.set_ylabel("交叉熵损失 (log)")
    ax.set_title(f"S6a Logits Restricted / Excluded Loss\n({data['run_id']}, freqs={data['evaluated_key_frequencies']})")
    ax.legend(frameon=False, fontsize=8.5)

    # Right panel: Restricted Test Acc vs Key Frequency Energy Fraction
    ax2 = axes[1]
    ax2.plot(steps, [r["full_test_acc"] for r in ckpts], label="Full Test Acc", color="#1f77b4", lw=2.0)
    ax2.plot(steps, [r["restricted_test_acc"] for r in ckpts], label="Restricted Test Acc", color="#2ca02c", lw=2.0, ls="-.")
    ax2.plot(steps, [r["excluded_train_acc"] for r in ckpts], label="Excluded Train Acc", color="#d62728", lw=1.8, ls="--")
    ax2.plot(
        steps,
        [r["key_diag_energy_fraction_of_ac"] for r in ckpts],
        label="Key-Freq 2D DFT Energy Frac",
        color="#9467bd",
        lw=1.8,
        ls=":",
    )
    ax2.set_xscale("log")
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("训练步数 (log)")
    ax2.set_ylabel("准确率 / 能量占比")
    ax2.set_title(
        f"电路准确率与频谱能量占比\n(Emb Top-5 交集: {data['embedding_logits_freq_overlap']})"
    )
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    save_figure(fig, out_stem)


def main() -> None:
    parser = argparse.ArgumentParser(description="S6a Restricted / Excluded Loss evaluation on E5/S4 checkpoints.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--run-id", type=str, default="baseline_wd1.0_frac0.3_s0")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", type=str, default="diagonal", choices=["diagonal", "subspace"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--freqs", type=int, nargs="*", default=None, help="Optional explicit key frequencies.")
    parser.add_argument("--output", type=str, default="results/supplementary/s6a_restricted_excluded.json")
    parser.add_argument("--figure-stem", type=str, default="figures/s6a_restricted_excluded")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    result = evaluate_run_checkpoints(
        Path(args.runs_dir) / args.run_id,
        top_k=args.top_k,
        mode=args.mode,
        device=args.device,
        explicit_freqs=args.freqs,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"  Final logits Top-{args.top_k} freqs   : {result['final_logits_top_frequencies']}")
    print(f"  Final embedding Top-{args.top_k} freqs: {result['final_embedding_top_frequencies']}")
    print(f"  Overlap                           : {result['embedding_logits_freq_overlap']}")

    if not args.no_plot:
        plot_s6a_curves(result, Path(args.figure_stem))
        print(f"Rendered {args.figure_stem}.{{pdf,png}}")


if __name__ == "__main__":
    main()
