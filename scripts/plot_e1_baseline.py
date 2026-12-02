"""Plot E1 baseline learning curves (accuracy and loss on log-step x-axis)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt
from src.analysis.metrics import compute_delay_metrics, load_jsonl

DEFAULT_RUN_IDS = (
    "baseline_wd1.0_frac0.3_s0",
    "baseline_wd1.0_frac0.3_s1",
    "baseline_wd1.0_frac0.3_s2",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E1 baseline grokking curves.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/e1_baseline_curves")
    parser.add_argument("--run-ids", nargs="+", default=list(DEFAULT_RUN_IDS))
    args = parser.parse_args()

    setup_plot_style()

    runs_dir = Path(args.runs_dir)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax_acc, ax_loss = axes

    for idx, run_id in enumerate(args.run_ids):
        metrics_path = runs_dir / run_id / "metrics.jsonl"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        records = load_jsonl(metrics_path)
        if not records:
            raise ValueError(f"Empty metrics file: {metrics_path}")

        stats = compute_delay_metrics(records)
        # Filter step >= 100 for logarithmic x-axis
        log_records = [r for r in records if int(r["step"]) >= 100]
        steps = [int(r["step"]) for r in log_records]
        train_acc = [float(r["train_acc"]) for r in log_records]
        test_acc = [float(r["test_acc"]) for r in log_records]
        train_loss = [float(r["train_loss"]) for r in log_records]
        test_loss = [float(r["test_loss"]) for r in log_records]

        c = colors[idx % len(colors)]
        seed_label = f"seed {idx}"
        delta_str = f"Δ={stats['delta']}" if stats["delta"] is not None else "未grok"

        ax_acc.plot(steps, train_acc, color=c, linestyle="--", alpha=0.65, linewidth=1.1, label=f"{seed_label} 训练")
        ax_acc.plot(steps, test_acc, color=c, linestyle="-", alpha=0.85, linewidth=1.4, label=f"{seed_label} 测试 ({delta_str})")

        ax_loss.plot(steps, train_loss, color=c, linestyle="--", alpha=0.65, linewidth=1.1, label=f"{seed_label} 训练")
        ax_loss.plot(steps, test_loss, color=c, linestyle="-", alpha=0.85, linewidth=1.4, label=f"{seed_label} 测试")

    ax_acc.axhline(0.99, color="#555555", linestyle=":", linewidth=1.1, label="99% 阈值")
    ax_acc.set_xscale("log")
    ax_acc.set_ylim(-0.03, 1.04)
    ax_acc.set_xlabel("训练步数（对数坐标）")
    ax_acc.set_ylabel("准确率")
    ax_acc.set_title("训练与测试准确率曲线")
    ax_acc.legend(loc="center left", frameon=True, fontsize=8, ncol=1)

    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("训练步数（对数坐标）")
    ax_loss.set_ylabel("交叉熵损失（对数坐标）")
    ax_loss.set_title("训练与测试损失曲线")
    ax_loss.legend(loc="lower left", frameon=True, fontsize=8, ncol=1)

    fig.suptitle("E1 基线实验学习曲线（wd = 1.0, 训练比例 = 0.3, 3 个随机种子）", fontsize=12, y=1.02)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
