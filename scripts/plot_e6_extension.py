"""Plot E6 extension experiment comparison: mod division (a / b) vs baseline mod addition (a + b)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.metrics import compute_delay_metrics, load_jsonl


def _load_group(runs_dir: Path, run_ids: list[str]) -> dict[str, object]:
    steps_ref = None
    train_accs, test_accs, train_losses, test_losses, deltas = [], [], [], [], []
    n_grok = 0
    for rid in run_ids:
        path = runs_dir / rid / "metrics.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing metrics file: {path}")
        records = load_jsonl(path)
        stats = compute_delay_metrics(records)
        if stats["grokked"]:
            n_grok += 1
            deltas.append(float(stats["delta"]))
        log_recs = [r for r in records if int(r["step"]) >= 100]
        if steps_ref is None:
            steps_ref = np.array([int(r["step"]) for r in log_recs])
        train_accs.append(np.array([float(r["train_acc"]) for r in log_recs]))
        test_accs.append(np.array([float(r["test_acc"]) for r in log_recs]))
        train_losses.append(np.array([max(1e-10, float(r["train_loss"])) for r in log_recs]))
        test_losses.append(np.array([max(1e-10, float(r["test_loss"])) for r in log_recs]))

    n_seeds = len(run_ids)
    if n_grok * 2 > n_seeds:
        sorted_d = sorted(deltas) + [float("inf")] * (n_seeds - n_grok)
        med_str = f"Δ中位={int(round(sorted_d[n_seeds // 2]))}"
    else:
        med_str = "未grok"

    return {
        "steps": steps_ref,
        "train_acc": np.vstack(train_accs),
        "test_acc": np.vstack(test_accs),
        "train_loss": np.vstack(train_losses),
        "test_loss": np.vstack(test_losses),
        "n_grok": n_grok,
        "n_seeds": n_seeds,
        "summary_str": f"{n_grok}/{n_seeds} grok, {med_str}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot E6 mod division vs E1 mod addition.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-stem", type=str, default="figures/e6_div_comparison")
    args = parser.parse_args()

    setup_plot_style()
    runs_dir = Path(args.runs_dir)

    add_grp = _load_group(runs_dir, [f"baseline_wd1.0_frac0.3_s{s}" for s in (0, 1, 2)])
    div_grp = _load_group(runs_dir, [f"ext_div_wd1.0_frac0.3_s{s}" for s in (0, 1, 2)])

    groups = [
        ("模加法 a + b (E1 基线)", add_grp, "#1d4ed8"),
        ("模除法 a ÷ b (E6 延伸)", div_grp, "#d97706"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax_acc, ax_loss = axes

    for name, grp, color in groups:
        steps = grp["steps"]
        te_acc = grp["test_acc"]
        tr_acc = grp["train_acc"]
        te_loss = grp["test_loss"]
        tr_loss = grp["train_loss"]

        ax_acc.plot(steps, tr_acc.mean(axis=0), color=color, linestyle="--", alpha=0.6, linewidth=1.2, label=f"{name} 训练")
        ax_acc.plot(steps, te_acc.mean(axis=0), color=color, linestyle="-", linewidth=1.9, label=f"{name} 测试 ({grp['summary_str']})")
        ax_acc.fill_between(steps, te_acc.min(axis=0), te_acc.max(axis=0), color=color, alpha=0.14)

        ax_loss.plot(steps, tr_loss.mean(axis=0), color=color, linestyle="--", alpha=0.6, linewidth=1.2, label=f"{name} 训练")
        ax_loss.plot(steps, te_loss.mean(axis=0), color=color, linestyle="-", linewidth=1.9, label=f"{name} 测试")
        ax_loss.fill_between(steps, te_loss.min(axis=0), te_loss.max(axis=0), color=color, alpha=0.12)

    ax_acc.axhline(0.99, color="#555555", linestyle=":", linewidth=1.1, label="99% 阈值")
    ax_acc.set_xscale("log")
    ax_acc.set_ylim(-0.03, 1.04)
    ax_acc.set_xlabel("训练步数（对数坐标）")
    ax_acc.set_ylabel("准确率（3 种子均值与极值范围）")
    ax_acc.set_title("训练与测试准确率对比")
    ax_acc.legend(loc="center left", frameon=True, fontsize=8)

    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("训练步数（对数坐标）")
    ax_loss.set_ylabel("交叉熵损失（对数坐标）")
    ax_loss.set_title("训练与测试损失对比")
    ax_loss.legend(loc="lower left", frameon=True, fontsize=8)

    fig.suptitle("E6 延伸实验：模除法 (a ÷ b mod 97) 与基线模加法对比（wd = 1.0, frac = 0.3, 3 种子）", fontsize=12, y=1.02)
    fig.tight_layout()

    pdf_path, png_path = save_figure(fig, Path(args.out_stem))
    print(f"Saved: {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
