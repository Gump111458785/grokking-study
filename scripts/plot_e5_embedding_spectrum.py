"""Plot E5 final embedding Fourier spectrum (k=1..48) for wd=1.0 vs wd=0.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E5 final embedding Fourier spectrum.")
    parser.add_argument("--e5-json", type=str, default="results/e5_mechanism_metrics.json")
    parser.add_argument("--out-stem", type=str, default="figures/e5_embedding_spectrum")
    args = parser.parse_args()

    setup_plot_style()
    with open(args.e5_json, "r", encoding="utf-8") as f:
        e5 = json.load(f)

    entries = [
        ("对照组 A：wd = 1.0（步数 100,000，会 grok）", e5["grok_run"]["final_spectrum"]),
        ("对照组 B：wd = 0.0（步数 100,000，未 grok）", e5["nogrok_run"]["final_spectrum"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    for idx, (title, spec) in enumerate(entries):
        ax = axes[idx]
        freqs = spec["frequencies"]
        norms = spec["norms"]
        top_freqs = set(spec["top_frequencies"])

        bar_colors = ["#dc2626" if k in top_freqs else "#64748b" for k in freqs]
        ax.bar(freqs, norms, color=bar_colors, width=0.75, alpha=0.9)

        ymax = max(norms) if norms else 1.0
        for k, n in zip(freqs, norms):
            if k in top_freqs:
                ax.text(
                    k,
                    n + ymax * 0.025,
                    f"k={k}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#b91c1c",
                    fontweight="bold",
                )

        ax.set_ylim(0.0, ymax * 1.18)
        ax.set_xlim(0, 49)
        ax.set_xlabel("离散傅里叶频率 k（1 … 48）")
        ax.set_ylabel("频率分量 L2 范数（cos + sin 合并）")
        ax.set_title(
            f"{title}\nTop-5 频率: {spec['top_frequencies']} | 傅里叶稀疏度 = {spec['fourier_sparsity']:.4f}",
            fontsize=10,
        )

    fig.suptitle("E5 训练结束时数字 Token Embedding 的离散傅里叶频谱对比（p = 97）", fontsize=12, y=1.03)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
