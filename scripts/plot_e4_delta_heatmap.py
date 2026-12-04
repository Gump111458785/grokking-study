"""Plot E4 phase diagram heatmap: median Delta (censored runs marked separately)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E4 median Delta phase diagram heatmap.")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--out-stem", type=str, default="figures/e4_delta_heatmap")
    args = parser.parse_args()

    setup_plot_style()
    df = pd.read_csv(args.summary_csv)

    wds = sorted(df["wd"].astype(float).unique(), reverse=True)
    fracs = sorted(df["frac"].astype(float).unique())

    med_grid = np.full((len(wds), len(fracs)), np.nan, dtype=float)
    count_grid = np.zeros((len(wds), len(fracs)), dtype=int)
    total_grid = np.zeros((len(wds), len(fracs)), dtype=int)

    for i, wd in enumerate(wds):
        for j, frac in enumerate(fracs):
            sub = df[
                np.isclose(df["wd"].astype(float), wd)
                & np.isclose(df["frac"].astype(float), frac)
            ]
            total_grid[i, j] = len(sub)
            grok_rows = sub[sub["grokked"] == True]  # noqa: E712
            count_grid[i, j] = len(grok_rows)
            # With N seeds and censored non-grokked runs at +inf, median is finite iff > N/2 seeds grokked
            if len(grok_rows) * 2 > len(sub) and len(sub) > 0:
                sorted_vals = sorted(grok_rows["delta"].astype(float).tolist()) + [float("inf")] * (
                    len(sub) - len(grok_rows)
                )
                med_grid[i, j] = sorted_vals[len(sub) // 2]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.grid(False)

    valid_vals = med_grid[~np.isnan(med_grid)]
    if len(valid_vals) > 0:
        vmin = max(100.0, float(valid_vals.min()))
        vmax = float(valid_vals.max())
        if vmin == vmax:
            vmax = vmin * 2.0
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = mcolors.LogNorm(vmin=100.0, vmax=100000.0)

    cmap = plt.cm.YlGnBu.copy()
    masked = np.ma.masked_invalid(med_grid)
    cmap.set_bad(color="#e6e6e6")

    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")

    for i in range(len(wds)):
        for j in range(len(fracs)):
            val = med_grid[i, j]
            cnt = count_grid[i, j]
            tot = total_grid[i, j]
            if np.isnan(val):
                rect = patches.Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    hatch="///",
                    edgecolor="#999999",
                    linewidth=0.6,
                )
                ax.add_patch(rect)
                ax.text(
                    j,
                    i,
                    f"未 grok\n({cnt}/{tot})",
                    ha="center",
                    va="center",
                    color="#333333",
                    fontsize=8.5,
                    fontweight="bold",
                )
            else:
                normed = norm(val)
                txt_color = "white" if normed > 0.58 else "#111111"
                suffix = f"\n({cnt}/{tot})" if cnt < tot else ""
                ax.text(
                    j,
                    i,
                    f"{int(round(val)):,}{suffix}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9.5,
                    fontweight="bold",
                )

    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f:g}" for f in fracs])
    ax.set_yticks(range(len(wds)))
    ax.set_yticklabels([f"{w:g}" for w in wds])
    ax.set_xlabel("训练集比例（frac）")
    ax.set_ylabel("权重衰减（weight_decay）")
    ax.set_title("E4 Grokking 延迟 Δ 中位数相图（灰色斜线格为未发生 grokking）")

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("延迟步数 Δ 中位数（对数色标）")

    fig.tight_layout()
    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
