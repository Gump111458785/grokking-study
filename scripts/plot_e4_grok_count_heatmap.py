"""Plot E4 grokking success count heatmap (0..3 seeds out of 3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E4 grokking count heatmap (0-3 seeds).")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--out-stem", type=str, default="figures/e4_grok_count_heatmap")
    args = parser.parse_args()

    setup_plot_style()
    df = pd.read_csv(args.summary_csv)

    wds = sorted(df["wd"].astype(float).unique(), reverse=True)
    fracs = sorted(df["frac"].astype(float).unique())

    count_grid = np.zeros((len(wds), len(fracs)), dtype=int)
    total_grid = np.zeros((len(wds), len(fracs)), dtype=int)

    for i, wd in enumerate(wds):
        for j, frac in enumerate(fracs):
            sub = df[
                np.isclose(df["wd"].astype(float), wd)
                & np.isclose(df["frac"].astype(float), frac)
            ]
            total_grid[i, j] = len(sub)
            count_grid[i, j] = int((sub["grokked"] == True).sum())  # noqa: E712

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.grid(False)

    cmap = mcolors.ListedColormap(["#e5e7eb", "#fde68a", "#93c5fd", "#1d4ed8"])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    im = ax.imshow(count_grid, cmap=cmap, norm=norm, aspect="auto")

    for i in range(len(wds)):
        for j in range(len(fracs)):
            cnt = int(count_grid[i, j])
            tot = int(total_grid[i, j])
            txt_color = "white" if cnt == 3 else "#111827"
            ax.text(
                j,
                i,
                f"{cnt} / {tot}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10.5,
                fontweight="bold",
            )

    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f:g}" for f in fracs])
    ax.set_yticks(range(len(wds)))
    ax.set_yticklabels([f"{w:g}" for w in wds])
    ax.set_xlabel("训练集比例（frac）")
    ax.set_ylabel("权重衰减（weight_decay）")
    ax.set_title("E4 各超参组合发生 Grokking 的种子数（100,000 步内测试准确率 ≥ 99%）")

    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], pad=0.03)
    cbar.set_label("成功 grokking 的种子数")

    fig.tight_layout()
    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
