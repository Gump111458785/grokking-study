"""Plot Fig 3 (supp_speed_vs_dips): median Delta vs post-99% test_acc<0.95 dip fraction."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.metrics import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot speed (Delta) vs post-grokking dip fraction.")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/supp_speed_vs_dips")
    args = parser.parse_args()

    setup_plot_style()
    df = pd.read_csv(args.summary_csv)
    runs_dir = Path(args.runs_dir)

    wds = [0.1, 0.3, 1.0, 3.0]
    fracs = [0.3, 0.4, 0.5, 0.6, 0.7]
    colors = plt.cm.viridis(np.linspace(0.08, 0.90, len(fracs)))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax_delta, ax_dip = axes

    print("=== supp_speed_vs_dips ===")
    for idx, frac in enumerate(fracs):
        med_deltas: list[float] = []
        med_dips: list[float] = []
        print(f"frac={frac:g}:")
        for wd in wds:
            sub = df[
                np.isclose(df["wd"].astype(float), wd)
                & np.isclose(df["frac"].astype(float), frac)
            ].sort_values("seed")
            deltas: list[float] = []
            dip_pcts: list[float] = []
            for _, row in sub.iterrows():
                deltas.append(float(row["delta"]))
                t_test = int(row["t_test"])
                recs = load_jsonl(runs_dir / str(row["run_id"]) / "metrics.jsonl")
                post = [r for r in recs if int(r["step"]) >= t_test]
                n_dips = sum(1 for r in post if float(r["test_acc"]) < 0.95)
                dip_pcts.append(100.0 * n_dips / len(post))

            med_d = float(np.median(deltas))
            med_p = float(np.median(dip_pcts))
            med_deltas.append(med_d)
            med_dips.append(med_p)
            print(
                f"  wd={wd:g}: delta_med={med_d:.0f} (seeds={[int(x) for x in deltas]}), "
                f"dip_pct_med={med_p:.2f}% (seeds={[round(x, 2) for x in dip_pcts]})"
            )

        c = colors[idx]
        ax_delta.plot(wds, med_deltas, color=c, marker="o", linewidth=1.8, label=f"frac={frac:g}")
        ax_dip.plot(wds, med_dips, color=c, marker="o", linewidth=1.8, label=f"frac={frac:g}")

    for ax in (ax_delta, ax_dip):
        ax.set_xscale("log")
        ax.set_xticks(wds)
        ax.set_xticklabels([f"{w:g}" for w in wds])
        ax.minorticks_off()
        ax.set_xlabel("权重衰减（wd）")
        ax.legend(frameon=True, fontsize=8.5)

    ax_delta.set_yscale("log")
    ax_delta.set_ylabel("Δ = t_test − t_train 中位数（步，对数坐标）")
    ax_delta.set_title("泛化延迟 Δ 中位数（按 frac 分组）")

    ax_dip.set_ylabel("达标后 test_acc < 0.95 评估点占比中位数（%）")
    ax_dip.set_title("达标后低谷评估点占比中位数（按 frac 分组）")

    fig.suptitle("固定训练集比例下的泛化延迟 Δ 与达标后低谷占比（wd ∈ {0.1, 0.3, 1.0, 3.0}）", fontsize=11.5, y=1.02)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
