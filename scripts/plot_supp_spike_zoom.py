"""Plot Fig 2 (supp_spike_zoom): 2x2 zoom-in panels of train_acc and test_acc."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt

from src.analysis.metrics import compute_delay_metrics, load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2x2 post-grokking spike zoom panels.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/supp_spike_zoom")
    args = parser.parse_args()

    setup_plot_style()
    runs_dir = Path(args.runs_dir)

    rid_main = "grid_cuda2_wd1.0_frac0.7_s2"
    rid_nogrok = "grid_cuda2_wd0.0_frac0.7_s0"

    recs_main = load_jsonl(runs_dir / rid_main / "metrics.jsonl")
    recs_nogrok = load_jsonl(runs_dir / rid_nogrok / "metrics.jsonl")
    delay_main = compute_delay_metrics(recs_main)
    delay_nogrok = compute_delay_metrics(recs_nogrok)

    panels = [
        ("(a)", rid_main, recs_main, 0, 100000, delay_main["t_test"]),
        ("(b)", rid_main, recs_main, 40800, 41800, None),
        ("(c)", rid_main, recs_main, 99000, 100000, None),
        ("(d)", rid_nogrok, recs_nogrok, 69000, 100000, None),
    ]

    print("=== supp_spike_zoom ===")
    print(f"{rid_main}: t_train={delay_main['t_train']}, t_test={delay_main['t_test']}, delta={delay_main['delta']}")
    print(f"{rid_nogrok}: t_train={delay_nogrok['t_train']}, t_test={delay_nogrok['t_test']}, delta={delay_nogrok['delta']}")

    label_map = {
        rid_main: "wd = 1.0，frac = 0.7，种子 2",
        rid_nogrok: "wd = 0.0，frac = 0.7，种子 0",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    axes_flat = axes.ravel()

    for ax, (tag, rid, recs, s_min, s_max, vline_step) in zip(axes_flat, panels):
        sub = [r for r in recs if s_min <= int(r["step"]) <= s_max]
        steps = [int(r["step"]) for r in sub]
        tr_acc = [float(r["train_acc"]) for r in sub]
        te_acc = [float(r["test_acc"]) for r in sub]

        ms = 2.0 if (s_max - s_min) > 20000 else 3.8
        lw = 0.9 if (s_max - s_min) > 20000 else 1.4

        ax.plot(
            steps,
            tr_acc,
            color="#2563eb",
            marker="o",
            markersize=ms,
            linewidth=lw,
            alpha=0.8,
            label="train_acc",
        )
        ax.plot(
            steps,
            te_acc,
            color="#dc2626",
            marker="o",
            markersize=ms,
            linewidth=lw,
            alpha=0.85,
            label="test_acc",
        )
        ax.axhline(0.99, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75, label="0.99")
        ax.axhline(0.95, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.75, label="0.95")

        if vline_step is not None:
            ax.axvline(
                vline_step,
                color="#059669",
                linestyle="--",
                linewidth=1.3,
                label=f"首次达 99%: step {vline_step}",
            )

        ax.set_xlim(s_min, s_max)
        ax.set_ylim(-0.03, 1.04)
        ax.set_xlabel("训练步数")
        ax.set_ylabel("准确率")
        ax.set_title(f"{tag} {label_map.get(rid, rid)} (step {s_min}–{s_max})")
        ax.legend(loc="lower left", fontsize=8, frameon=True)

        n_lt95 = sum(1 for v in te_acc if v < 0.95)
        print(
            f"  {tag} {rid} [{s_min}-{s_max}]: n={len(sub)}, "
            f"train_acc=[{min(tr_acc):.4f}, {max(tr_acc):.4f}], "
            f"test_acc=[{min(te_acc):.4f}, {max(te_acc):.4f}], "
            f"last_test={te_acc[-1]:.4f}, n_test_lt_0.95={n_lt95}"
        )

    fig.suptitle("训练与测试准确率及局部步数窗口放大", fontsize=12, y=1.01)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
