"""Plot Fig 1 (supp_final_acc_heatmap): 5x6 heatmap of median test_acc over steps 99100-100000."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.metrics import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot final-10-step median test accuracy heatmap.")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/supp_final_acc_heatmap")
    args = parser.parse_args()

    setup_plot_style()
    df = pd.read_csv(args.summary_csv)
    runs_dir = Path(args.runs_dir)

    wds = sorted(df["wd"].astype(float).unique(), reverse=True)
    fracs = sorted(df["frac"].astype(float).unique())

    med_grid = np.zeros((len(wds), len(fracs)), dtype=float)
    min_grid = np.zeros((len(wds), len(fracs)), dtype=float)
    max_grid = np.zeros((len(wds), len(fracs)), dtype=float)
    grok_cnt_grid = np.zeros((len(wds), len(fracs)), dtype=int)
    total_grid = np.zeros((len(wds), len(fracs)), dtype=int)

    print("=== supp_final_acc_heatmap (step 99100-100000 末10点中位数) ===")
    for i, wd in enumerate(wds):
        for j, frac in enumerate(fracs):
            sub = df[
                np.isclose(df["wd"].astype(float), wd)
                & np.isclose(df["frac"].astype(float), frac)
            ].sort_values("seed")
            seed_medians: list[float] = []
            for _, row in sub.iterrows():
                recs = load_jsonl(runs_dir / str(row["run_id"]) / "metrics.jsonl")
                last10 = [float(r["test_acc"]) * 100.0 for r in recs if 99100 <= int(r["step"]) <= 100000]
                if len(last10) != 10:
                    raise ValueError(f"Expected 10 points in 99100-100000 for {row['run_id']}, got {len(last10)}")
                seed_medians.append(float(np.median(last10)))

            med_val = float(np.median(seed_medians))
            min_val = float(np.min(seed_medians))
            max_val = float(np.max(seed_medians))
            grok_cnt = int((sub["grokked"] == True).sum())  # noqa: E712

            med_grid[i, j] = med_val
            min_grid[i, j] = min_val
            max_grid[i, j] = max_val
            grok_cnt_grid[i, j] = grok_cnt
            total_grid[i, j] = len(sub)

            print(
                f"wd={wd:g}, frac={frac:g}: med={med_val:.1f}%, "
                f"range=[{min_val:.1f}%, {max_val:.1f}%], "
                f"seeds={[round(x, 2) for x in seed_medians]}, grok={grok_cnt}/{len(sub)}"
            )

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.grid(False)

    im = ax.imshow(med_grid, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")

    for i in range(len(wds)):
        for j in range(len(fracs)):
            val = med_grid[i, j]
            lo = min_grid[i, j]
            hi = max_grid[i, j]
            txt_color = "white" if val >= 58.0 else "#111827"
            ax.text(
                j,
                i - 0.08,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold",
            )
            ax.text(
                j,
                i + 0.22,
                f"({lo:.1f}–{hi:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.2,
            )
            if grok_cnt_grid[i, j] >= 2:
                rect = patches.Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#dc2626",
                    linewidth=2.0,
                )
                ax.add_patch(rect)

    border_handle = patches.Patch(
        facecolor="none",
        edgecolor="#dc2626",
        linewidth=2.0,
        label="红框：首次达到 99% 种子数 ≥ 2/3",
    )
    ax.legend(
        handles=[border_handle],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=True,
        fontsize=9,
    )

    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f:g}" for f in fracs])
    ax.set_yticks(range(len(wds)))
    ax.set_yticklabels([f"{w:g}" for w in wds])
    ax.set_xlabel("训练集比例（frac）")
    ax.set_ylabel("权重衰减（weight_decay）")
    ax.set_title("末 10 点（step 99100–100000）测试准确率中位数（wd × frac）")

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("测试准确率中位数（%）")

    fig.tight_layout()
    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
