"""Plot E2 slice: fixed train_frac=0.3 across weight_decay values."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.metrics import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E2 weight_decay slice at frac=0.3.")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--frac", type=float, default=0.3)
    parser.add_argument("--out-stem", type=str, default="figures/e2_wd_slice")
    args = parser.parse_args()

    setup_plot_style()
    df = pd.read_csv(args.summary_csv)
    sub = df[np.isclose(df["frac"].astype(float), args.frac)].copy()
    if sub.empty:
        raise ValueError(f"No rows found in {args.summary_csv} for frac={args.frac}")

    wds = sorted(sub["wd"].astype(float).unique())
    runs_dir = Path(args.runs_dir)
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(wds)))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax_acc, ax_loss = axes

    for idx, wd in enumerate(wds):
        grp = sub[np.isclose(sub["wd"].astype(float), wd)].sort_values("seed")
        steps_ref = None
        test_accs = []
        test_losses = []
        grok_deltas = []

        for _, row in grp.iterrows():
            metrics_path = runs_dir / str(row["run_id"]) / "metrics.jsonl"
            records = [r for r in load_jsonl(metrics_path) if int(r["step"]) >= 100]
            steps = np.array([int(r["step"]) for r in records])
            if steps_ref is None:
                steps_ref = steps
            test_accs.append(np.array([float(r["test_acc"]) for r in records]))
            test_losses.append(np.array([float(r["test_loss"]) for r in records]))
            if bool(row["grokked"]):
                grok_deltas.append(float(row["delta"]))

        acc_arr = np.vstack(test_accs)
        loss_arr = np.vstack(test_losses)
        c = colors[idx]

        n_grok = len(grok_deltas)
        if n_grok >= 2:
            # Exact median when >=2 of 3 seeds grokked (censored treated as +inf)
            sorted_d = sorted(grok_deltas) + [float("inf")] * (len(grp) - n_grok)
            med_d = int(round(sorted_d[len(grp) // 2]))
            label = f"wd={wd:g} ({n_grok}/{len(grp)} grok, Δ中位={med_d})"
        elif n_grok == 1:
            label = f"wd={wd:g} (1/{len(grp)} grok, Δ中位=未grok)"
        else:
            label = f"wd={wd:g} (0/{len(grp)} grok)"

        acc_mean = acc_arr.mean(axis=0)
        ax_acc.plot(steps_ref, acc_mean, color=c, linewidth=1.8, label=label)
        ax_acc.fill_between(steps_ref, acc_arr.min(axis=0), acc_arr.max(axis=0), color=c, alpha=0.14)

        loss_mean = loss_arr.mean(axis=0)
        ax_loss.plot(steps_ref, loss_mean, color=c, linewidth=1.6, label=f"wd={wd:g}")
        ax_loss.fill_between(steps_ref, loss_arr.min(axis=0), loss_arr.max(axis=0), color=c, alpha=0.12)

    ax_acc.axhline(0.99, color="#555555", linestyle=":", linewidth=1.1, label="99% 阈值")
    ax_acc.set_xscale("log")
    ax_acc.set_ylim(-0.03, 1.04)
    ax_acc.set_xlabel("训练步数（对数坐标）")
    ax_acc.set_ylabel("测试准确率（3 种子均值与极值范围）")
    ax_acc.set_title(f"不同权重衰减下的测试准确率曲线（frac={args.frac:g}）")
    ax_acc.legend(loc="upper left", frameon=True, fontsize=8)

    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("训练步数（对数坐标）")
    ax_loss.set_ylabel("测试交叉熵损失（对数坐标）")
    ax_loss.set_title(f"不同权重衰减下的测试损失曲线（frac={args.frac:g}）")
    ax_loss.legend(loc="lower left", frameon=True, fontsize=8)

    fig.suptitle(f"E2 权重衰减切片实验（固定训练比例 = {args.frac:g}，每组 3 种子）", fontsize=12, y=1.02)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
