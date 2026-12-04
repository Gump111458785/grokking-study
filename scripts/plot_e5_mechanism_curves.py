"""Plot E5 mechanism curves on shared log-step timeline (wd=1.0 vs wd=0.0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt

from src.analysis.metrics import compute_delay_metrics, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E5 mechanism curves.")
    parser.add_argument("--e5-json", type=str, default="results/e5_mechanism_metrics.json")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/e5_mechanism_curves")
    args = parser.parse_args()

    setup_plot_style()
    with open(args.e5_json, "r", encoding="utf-8") as f:
        e5 = json.load(f)

    runs_dir = Path(args.runs_dir)
    entries = [
        ("对照组 A：wd = 1.0（会 grok）", e5["grok_run"], "#1d4ed8"),
        ("对照组 B：wd = 0.0（未 grok）", e5["nogrok_run"], "#dc2626"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(12.2, 10.0), sharex=True)

    for col, (col_title, run_data, color) in enumerate(entries):
        run_id = run_data["run_id"]
        dense = load_jsonl(runs_dir / run_id / "metrics.jsonl")
        delay = compute_delay_metrics(dense)

        dense_log = [r for r in dense if int(r["step"]) >= 100]
        d_steps = [int(r["step"]) for r in dense_log]
        d_test_acc = [float(r["test_acc"]) for r in dense_log]
        d_param_norm = [float(r["param_norm"]) for r in dense_log]
        d_train_loss = [max(1e-10, float(r["train_loss"])) for r in dense_log]

        ckpts = [c for c in run_data["checkpoints"] if int(c["step"]) >= 1]
        c_steps = [int(c["step"]) for c in ckpts]
        c_test_acc = [float(c["test_acc"]) for c in ckpts]
        c_param_norm = [float(c["param_norm"]) for c in ckpts]
        c_sparsity = [float(c["fourier_sparsity"]) for c in ckpts]
        c_train_loss = [max(1e-10, float(c["train_loss"])) for c in ckpts]

        # Row 0: Test accuracy
        ax = axes[0, col]
        ax.plot(d_steps, d_test_acc, color=color, alpha=0.45, linewidth=1.1, label="每100步日志")
        ax.plot(c_steps, c_test_acc, color=color, marker="o", markersize=3.0, linewidth=1.5, label="检查点实测")
        ax.axhline(0.99, color="#666666", linestyle=":", linewidth=1.0)
        ax.set_ylim(-0.04, 1.05)
        ax.set_title(col_title)
        if col == 0:
            ax.set_ylabel("测试准确率")
        ax.legend(loc="center left", fontsize=8, frameon=True)

        # Row 1: Parameter L2 norm
        ax = axes[1, col]
        ax.plot(d_steps, d_param_norm, color=color, alpha=0.45, linewidth=1.1)
        ax.plot(c_steps, c_param_norm, color=color, marker="o", markersize=3.0, linewidth=1.5)
        if col == 0:
            ax.set_ylabel("全部参数 L2 范数")

        # Row 2: Fourier sparsity
        ax = axes[2, col]
        ax.plot(c_steps, c_sparsity, color="#0f766e" if col == 0 else "#b45309", marker="s", markersize=3.2, linewidth=1.7)
        ax.set_ylim(0.0, 1.0)
        if col == 0:
            ax.set_ylabel("傅里叶稀疏度 (Top-5 占比)")

        # Row 3: Train loss
        ax = axes[3, col]
        ax.plot(d_steps, d_train_loss, color=color, alpha=0.45, linewidth=1.1)
        ax.plot(c_steps, c_train_loss, color=color, marker="o", markersize=3.0, linewidth=1.5)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("训练步数（对数坐标）")
        if col == 0:
            ax.set_ylabel("训练交叉熵损失（对数）")

        # Annotate t_train and t_test across all 4 rows
        for row_idx in range(4):
            axi = axes[row_idx, col]
            axi.set_xscale("log")
            axi.set_xlim(1, 120000)
            if delay["t_train"] is not None:
                axi.axvline(delay["t_train"], color="#374151", linestyle="--", linewidth=1.0, alpha=0.7)
            if delay["t_test"] is not None:
                axi.axvline(delay["t_test"], color="#059669", linestyle="-.", linewidth=1.2, alpha=0.85)

        if delay["t_train"] is not None:
            axes[0, col].text(delay["t_train"] * 1.12, 0.86, f"t_train={delay['t_train']}", fontsize=8, color="#374151")
        if delay["t_test"] is not None:
            axes[0, col].text(delay["t_test"] * 1.12, 0.55, f"t_test={delay['t_test']}", fontsize=8, color="#059669")

    fig.suptitle("E5 机制对照轨迹：测试准确率、参数 L2 范数、傅里叶稀疏度与训练损失（frac = 0.3, seed = 0）", fontsize=12, y=1.01)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
