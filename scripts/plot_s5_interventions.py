"""S5: counterfactual interventions on the collapse seed (wd=1.0, frac=0.7, seed=2).

Compares the original run (grid_cuda2_wd1.0_frac0.7_s2) with cosine-LR, low-LR and grad-clip reruns.
Reads only logs under results/.

Usage:
    python -m scripts.plot_s5_interventions
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.common_plot import save_figure, setup_plot_style

import matplotlib.pyplot as plt

from src.analysis.metrics import compute_delay_metrics, load_jsonl

RUNS = [
    ("原始运行（constant lr 1e-3）", "results/runs/grid_cuda2_wd1.0_frac0.7_s2", "#6b7280"),
    ("S5a cosine 学习率", "results/supplementary/runs/s5_cosine_wd1.0_frac0.7_s2", "#1d4ed8"),
    ("S5b 低学习率 3e-4", "results/supplementary/runs/s5_lowlr_wd1.0_frac0.7_s2", "#d97706"),
    ("S5c 梯度裁剪 1.0", "results/supplementary/runs/s5_gradclip_wd1.0_frac0.7_s2", "#059669"),
]


def summarize(records: list[dict]) -> dict:
    stats = compute_delay_metrics(records)
    t_test = stats["t_test"]
    post = [r for r in records if t_test is not None and int(r["step"]) > t_test]
    stats["min_test_acc_after_t_test"] = min((float(r["test_acc"]) for r in post), default=None)
    stats["n_dips_below_0.9_after_t_test"] = sum(1 for r in post if float(r["test_acc"]) < 0.9)
    stats["max_param_norm"] = max(float(r["param_norm"]) for r in records)
    return stats


def main() -> None:
    root = Path(".").resolve()
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    summary = {}
    for label, rel, color in RUNS:
        records = load_jsonl(root / rel / "metrics.jsonl")
        summary[Path(rel).name] = summarize(records)
        recs = [r for r in records if int(r["step"]) >= 100]
        steps = [int(r["step"]) for r in recs]
        axes[0].plot(steps, [float(r["test_acc"]) for r in recs], color=color, linewidth=1.3, label=label)
        axes[1].plot(steps, [max(1e-10, float(r["train_loss"])) for r in recs], color=color, linewidth=1.1, label=label)
        axes[2].plot(steps, [float(r["param_norm"]) for r in recs], color=color, linewidth=1.3, label=label)

    axes[0].axhline(0.99, color="#555555", linestyle=":", linewidth=1.0)
    axes[0].set_ylim(-0.03, 1.04)
    axes[0].set_ylabel("测试准确率")
    axes[0].set_title("测试准确率")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("训练损失（对数坐标）")
    axes[1].set_title("训练损失")
    axes[2].set_ylabel("参数 L2 范数")
    axes[2].set_title("参数 L2 范数")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("训练步数（对数坐标）")
    fig.suptitle("S5 坍塌种子干预对比（wd = 1.0, frac = 0.7, seed = 2）", fontsize=12, y=1.02)
    fig.tight_layout()
    pdf, png = save_figure(fig, root / "figures" / "s5_intervention_comparison")
    print(f"Saved: {pdf} and {png}")

    out = root / "results" / "supplementary" / "s5_intervention_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
