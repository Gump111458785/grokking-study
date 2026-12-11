"""Plot Fig 4 (supp_e5_absolute_spectrum): absolute Fourier norms vs relative sparsity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E5 absolute Fourier norms and relative sparsity.")
    parser.add_argument("--e5-json", type=str, default="results/e5_mechanism_metrics.json")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/supp_e5_absolute_spectrum")
    args = parser.parse_args()

    setup_plot_style()
    with open(args.e5_json, "r", encoding="utf-8") as f:
        e5 = json.load(f)

    grok = e5["grok_run"]
    nogrok = e5["nogrok_run"]

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.8), sharex=True)
    ax_top, ax_bot = axes

    print("=== supp_e5_absolute_spectrum ===")
    for label_prefix, run_data, ls in (
        ("wd=1.0 (grok)", grok, "-"),
        ("wd=0.0 (未grok)", nogrok, "--"),
    ):
        ckpts = [c for c in run_data["checkpoints"] if int(c["step"]) >= 1]
        steps = [int(c["step"]) for c in ckpts]
        tot = [float(c["fourier_total_norm"]) for c in ckpts]
        top5 = [float(sum(c["top_norms"])) for c in ckpts]
        rest = [t - k5 for t, k5 in zip(tot, top5)]
        sparsity = [float(c["fourier_sparsity"]) for c in ckpts]
        test_acc = [float(c["test_acc"]) for c in ckpts]

        ax_top.plot(steps, tot, color="#1f2937", linestyle=ls, linewidth=1.7, label=f"{label_prefix} 总范数")
        ax_top.plot(steps, top5, color="#dc2626", linestyle=ls, linewidth=1.7, label=f"{label_prefix} Top-5 绝对范数之和")
        ax_top.plot(steps, rest, color="#2563eb", linestyle=ls, linewidth=1.6, label=f"{label_prefix} 其余频率范数")

        ax_bot.plot(steps, sparsity, color="#0f766e", linestyle=ls, linewidth=1.8, label=f"{label_prefix} fourier_sparsity")
        ax_bot.plot(steps, test_acc, color="#d97706", linestyle=ls, linewidth=1.7, label=f"{label_prefix} test_acc")

        print(f"{label_prefix} ({run_data['run_id']}, n_ckpts={len(ckpts)}):")
        for idx in (0, len(ckpts) // 2, -1):
            print(
                f"  step={steps[idx]:6d}: total={tot[idx]:.2f}, top5={top5[idx]:.2f}, "
                f"rest={rest[idx]:.2f}, sparsity={sparsity[idx]:.4f}, test_acc={test_acc[idx]:.4f}"
            )

    ax_top.set_yscale("log")
    ax_top.set_ylabel("Embedding 离散傅里叶范数（对数坐标）")
    ax_top.set_title("绝对傅里叶范数分解与相对稀疏度轨迹（实线 wd = 1.0，虚线 wd = 0.0）")
    ax_top.legend(
        loc="lower left",
        ncol=2,
        fontsize=8,
        frameon=True,
        title="注：Top-5 为各检查点各自范数最大的 5 个频率，非固定频率集合",
        title_fontsize=8,
    )

    ax_bot.set_xscale("log")
    ax_bot.set_xlim(1, 120000)
    ax_bot.set_ylim(-0.04, 1.05)
    ax_bot.set_xlabel("训练步数（对数坐标）")
    ax_bot.set_ylabel("稀疏度 / 测试准确率")
    ax_bot.legend(loc="center left", ncol=2, fontsize=8, frameon=True)

    fig.tight_layout()
    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")

    # Check if local .pt checkpoints remain for fixed-frequency [4, 44, 13, 10, 41] plot
    runs_dir = Path(args.runs_dir)
    grok_ckpts = list((runs_dir / grok["run_id"] / "checkpoints").glob("step_*.pt"))
    nogrok_ckpts = list((runs_dir / nogrok["run_id"] / "checkpoints").glob("step_*.pt"))
    if not grok_ckpts or not nogrok_ckpts:
        print(
            "Skipped fixed-frequency [4, 44, 13, 10, 41] plot: "
            f"local .pt checkpoints missing under {runs_dir} "
            f"(grok_ckpts={len(grok_ckpts)}, nogrok_ckpts={len(nogrok_ckpts)})."
        )


if __name__ == "__main__":
    main()
