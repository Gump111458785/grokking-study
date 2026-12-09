"""S2 & S3: 3D generalization metrics (speed x degree x stability), threshold sensitivity,
and post-grokking collapse trajectory diagnostics.

Computes and saves all JSON/CSV tables using Python standard library only.
When matplotlib is available (e.g. inside .venv), also renders:
  - figures/s2_final_acc_heatmap.{pdf,png}
  - figures/s2_threshold_sensitivity.{pdf,png}
  - figures/s3_collapse_trajectories.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

WDS = [0.0, 0.1, 0.3, 1.0, 3.0]
FRACS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
THRESHOLDS = [0.90, 0.95, 0.99]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def first_crossing(records: list[dict[str, Any]], key: str, threshold: float) -> int | None:
    for row in records:
        if float(row[key]) >= threshold:
            return int(row["step"])
    return None


def analyze_single_run(
    run_id: str,
    wd: float,
    frac: float,
    seed: int,
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    last = records[-1]
    final_train_acc = float(last["train_acc"])
    final_test_acc = float(last["test_acc"])
    final_train_loss = float(last["train_loss"])
    final_test_loss = float(last["test_loss"])
    final_param_norm = float(last["param_norm"])

    max_test_row = max(records, key=lambda r: float(r["test_acc"]))
    max_test_acc = float(max_test_row["test_acc"])
    max_test_step = int(max_test_row["step"])

    per_q: dict[str, dict[str, Any]] = {}
    for q in THRESHOLDS:
        q_key = f"q{int(round(q * 100))}"
        t_tr = first_crossing(records, "train_acc", q)
        t_te = first_crossing(records, "test_acc", q)
        delta = (t_te - t_tr) if (t_te is not None and t_tr is not None) else None
        per_q[q_key] = {
            "t_train": t_tr,
            "t_test": t_te,
            "delta": delta,
            "grokked": t_te is not None,
        }

    t_test_99 = per_q["q99"]["t_test"]
    min_post_test_acc: float | None = None
    min_post_test_step: int | None = None
    min_post_train_acc: float | None = None
    n_dips_95 = 0
    n_dips_90 = 0
    sustained_stable_95 = False
    sustained_stable_90 = False
    final_collapsed = False
    collapse_diag: dict[str, Any] | None = None

    if t_test_99 is not None:
        post = [r for r in records if int(r["step"]) >= t_test_99]
        min_te_row = min(post, key=lambda r: float(r["test_acc"]))
        min_tr_row = min(post, key=lambda r: float(r["train_acc"]))
        min_post_test_acc = float(min_te_row["test_acc"])
        min_post_test_step = int(min_te_row["step"])
        min_post_train_acc = float(min_tr_row["train_acc"])
        n_dips_95 = sum(1 for r in post if float(r["test_acc"]) < 0.95)
        n_dips_90 = sum(1 for r in post if float(r["test_acc"]) < 0.90)
        sustained_stable_95 = (min_post_test_acc >= 0.95) and (final_test_acc >= 0.99)
        sustained_stable_90 = (min_post_test_acc >= 0.90) and (final_test_acc >= 0.99)
        final_collapsed = final_test_acc < 0.99

        if final_collapsed:
            first_dip_95 = next((r for r in post if float(r["test_acc"]) < 0.95), None)
            grok_row = next(r for r in post if int(r["step"]) == t_test_99)
            max_tr_loss_row = max(post, key=lambda r: float(r["train_loss"]))
            max_te_loss_row = max(post, key=lambda r: float(r["test_loss"]))
            collapse_diag = {
                "run_id": run_id,
                "wd": wd,
                "frac": frac,
                "seed": seed,
                "t_train_99": per_q["q99"]["t_train"],
                "t_test_99": t_test_99,
                "param_norm_at_t_test": float(grok_row["param_norm"]),
                "first_dip_below_95_step": int(first_dip_95["step"]) if first_dip_95 else None,
                "first_dip_below_95_test_acc": float(first_dip_95["test_acc"]) if first_dip_95 else None,
                "first_dip_below_95_train_acc": float(first_dip_95["train_acc"]) if first_dip_95 else None,
                "worst_post_step": min_post_test_step,
                "worst_post_test_acc": min_post_test_acc,
                "worst_post_train_acc": float(min_te_row["train_acc"]),
                "worst_post_train_loss": float(min_te_row["train_loss"]),
                "worst_post_test_loss": float(min_te_row["test_loss"]),
                "worst_post_param_norm": float(min_te_row["param_norm"]),
                "max_post_train_loss": float(max_tr_loss_row["train_loss"]),
                "max_post_train_loss_step": int(max_tr_loss_row["step"]),
                "max_post_test_loss": float(max_te_loss_row["test_loss"]),
                "max_post_test_loss_step": int(max_te_loss_row["step"]),
                "n_post_evals_below_95": n_dips_95,
                "n_post_evals_below_90": n_dips_90,
                "final_step": int(last["step"]),
                "final_train_acc": final_train_acc,
                "final_test_acc": final_test_acc,
                "final_train_loss": final_train_loss,
                "final_test_loss": final_test_loss,
                "final_param_norm": final_param_norm,
            }

    row_out = {
        "run_id": run_id,
        "wd": wd,
        "frac": frac,
        "seed": seed,
        "grokked_q90": per_q["q90"]["grokked"],
        "delta_q90": per_q["q90"]["delta"],
        "grokked_q95": per_q["q95"]["grokked"],
        "delta_q95": per_q["q95"]["delta"],
        "grokked_q99": per_q["q99"]["grokked"],
        "t_train_q99": per_q["q99"]["t_train"],
        "t_test_q99": t_test_99,
        "delta_q99": per_q["q99"]["delta"],
        "final_train_acc": round(final_train_acc, 6),
        "final_test_acc": round(final_test_acc, 6),
        "max_test_acc": round(max_test_acc, 6),
        "max_test_step": max_test_step,
        "min_post_grok_test_acc": None if min_post_test_acc is None else round(min_post_test_acc, 6),
        "min_post_grok_step": min_post_test_step,
        "min_post_grok_train_acc": None if min_post_train_acc is None else round(min_post_train_acc, 6),
        "n_post_dips_below_95": n_dips_95,
        "n_post_dips_below_90": n_dips_90,
        "sustained_stable_95": sustained_stable_95,
        "sustained_stable_90": sustained_stable_90,
        "final_collapsed": final_collapsed,
    }
    return row_out, collapse_diag


def compute_s2_s3(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    runs_dir = repo_root / "results" / "runs"
    summary_path = repo_root / "results" / "summary.csv"
    out_dir = repo_root / "results" / "supplementary"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(summary_path, "r", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))

    per_run_rows: list[dict[str, Any]] = []
    collapse_diags: list[dict[str, Any]] = []
    cell_buckets: dict[tuple[float, float], list[dict[str, Any]]] = {}

    for srow in summary_rows:
        wd = float(srow["wd"])
        frac = float(srow["frac"])
        seed = int(srow["seed"])
        run_id = srow["run_id"]
        records = load_jsonl(runs_dir / run_id / "metrics.jsonl")
        metrics_row, cdiag = analyze_single_run(run_id, wd, frac, seed, records)
        per_run_rows.append(metrics_row)
        cell_buckets.setdefault((wd, frac), []).append(metrics_row)
        if cdiag is not None:
            collapse_diags.append(cdiag)

    collapse_diags.sort(key=lambda d: d["final_test_acc"])

    # Write per-run 3D metrics CSV
    csv_out = out_dir / "s2_grid_3d_metrics.csv"
    fieldnames = list(per_run_rows[0].keys())
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in per_run_rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})

    # Aggregate cell-level 3D metrics
    cells: list[dict[str, Any]] = []
    for wd in WDS:
        for frac in FRACS:
            bucket = sorted(cell_buckets[(wd, frac)], key=lambda r: r["seed"])
            final_accs = [r["final_test_acc"] for r in bucket]
            cell_entry: dict[str, Any] = {
                "wd": wd,
                "frac": frac,
                "n_seeds": len(bucket),
                "final_test_acc_median": round(statistics.median(final_accs), 6),
                "final_test_acc_mean": round(statistics.mean(final_accs), 6),
                "final_test_acc_min": round(min(final_accs), 6),
                "final_test_acc_max": round(max(final_accs), 6),
                "sustained_stable_95_count": sum(1 for r in bucket if r["sustained_stable_95"]),
                "sustained_stable_90_count": sum(1 for r in bucket if r["sustained_stable_90"]),
                "final_collapsed_count": sum(1 for r in bucket if r["final_collapsed"]),
                "final_ge_99_count": sum(1 for r in bucket if r["final_test_acc"] >= 0.99),
            }
            for q_key in ("q90", "q95", "q99"):
                g_count = sum(1 for r in bucket if r[f"grokked_{q_key}"])
                deltas = [r[f"delta_{q_key}"] for r in bucket if r[f"delta_{q_key}"] is not None]
                cell_entry[f"grokked_{q_key}_count"] = g_count
                cell_entry[f"delta_{q_key}_median"] = (
                    statistics.median(deltas) if g_count >= 2 else None
                )
                cell_entry[f"delta_{q_key}_mean"] = (
                    round(statistics.mean(deltas), 2) if g_count == len(bucket) else None
                )
            cells.append(cell_entry)

    # Low-data frac=0.2 mean vs median check (wd=1.0 vs wd=3.0)
    low_data_check = {}
    for wd in (1.0, 3.0):
        bucket = sorted(cell_buckets[(wd, 0.2)], key=lambda r: r["seed"])
        deltas = [r["delta_q99"] for r in bucket]
        low_data_check[f"wd_{wd}"] = {
            "seeds": [r["seed"] for r in bucket],
            "deltas": deltas,
            "median": statistics.median(deltas),
            "mean": round(statistics.mean(deltas), 2),
        }

    s2_summary = {
        "overall_threshold_counts": {
            "q90_grokked": sum(1 for r in per_run_rows if r["grokked_q90"]),
            "q95_grokked": sum(1 for r in per_run_rows if r["grokked_q95"]),
            "q99_grokked": sum(1 for r in per_run_rows if r["grokked_q99"]),
            "final_ge_99": sum(1 for r in per_run_rows if r["final_test_acc"] >= 0.99),
            "sustained_stable_95": sum(1 for r in per_run_rows if r["sustained_stable_95"]),
            "sustained_stable_90": sum(1 for r in per_run_rows if r["sustained_stable_90"]),
            "final_collapsed": sum(1 for r in per_run_rows if r["final_collapsed"]),
            "total_runs": len(per_run_rows),
        },
        "low_data_frac02_mean_vs_median": low_data_check,
        "cells": cells,
    }

    with open(out_dir / "s2_stability_and_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(s2_summary, f, indent=2, ensure_ascii=False)

    with open(out_dir / "s3_collapse_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_final_collapse_runs": len(collapse_diags),
                "runs": collapse_diags,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    return per_run_rows, s2_summary, collapse_diags


def render_figures(
    repo_root: Path,
    s2_summary: dict[str, Any],
    collapse_diags: list[dict[str, Any]],
) -> bool:
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from scripts.common_plot import save_figure, setup_plot_style
    except ImportError as exc:
        print(f"[INFO] Skipping figure rendering (missing plotting dependency: {exc}).")
        print("       Run `.venv/bin/python -m scripts.analyze_stability_and_thresh` to render PDF/PNG figures.")
        return False

    setup_plot_style()
    fig_dir = repo_root / "figures"
    runs_dir = repo_root / "results" / "runs"

    cell_map = {(c["wd"], c["frac"]): c for c in s2_summary["cells"]}
    wds_desc = list(reversed(WDS))  # 3.0 at top -> 0.0 at bottom

    # Figure S2a: Final test accuracy heatmap (median + min/max)
    mat_med = np.zeros((len(wds_desc), len(FRACS)))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for i, wd in enumerate(wds_desc):
        for j, frac in enumerate(FRACS):
            c = cell_map[(wd, frac)]
            mat_med[i, j] = c["final_test_acc_median"]
    im = ax.imshow(mat_med, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    for i, wd in enumerate(wds_desc):
        for j, frac in enumerate(FRACS):
            c = cell_map[(wd, frac)]
            med = c["final_test_acc_median"]
            mn = c["final_test_acc_min"]
            color = "black" if med > 0.65 else "white"
            label = f"{med * 100:.1f}%\n(min {mn * 100:.0f}%)"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8)
    ax.set_xticks(range(len(FRACS)))
    ax.set_xticklabels([f"{f:.1f}" for f in FRACS])
    ax.set_yticks(range(len(wds_desc)))
    ax.set_yticklabels([f"{w:g}" for w in wds_desc])
    ax.set_xlabel("训练数据比例 (train_frac)")
    ax.set_ylabel("权重衰减 (weight_decay)")
    ax.set_title("S2 终态测试准确率热力图（step=100,000，中位数与三折最小值）")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("终态测试准确率")
    save_figure(fig, fig_dir / "s2_final_acc_heatmap")

    # Figure S2b: Threshold sensitivity (q=0.90, 0.95, 0.99) + final >= 0.99
    panels = [
        ("grokked_q90_count", "首次达标 q = 0.90"),
        ("grokked_q95_count", "首次达标 q = 0.95"),
        ("grokked_q99_count", "首次达标 q = 0.99"),
        ("final_ge_99_count", "终态保持 >= 0.99"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), sharey=True)
    for ax, (field, title) in zip(axes, panels):
        mat = np.zeros((len(wds_desc), len(FRACS)))
        for i, wd in enumerate(wds_desc):
            for j, frac in enumerate(FRACS):
                mat[i, j] = cell_map[(wd, frac)][field]
        ax.imshow(mat, cmap="YlGn", vmin=0, vmax=3, aspect="auto")
        for i in range(len(wds_desc)):
            for j in range(len(FRACS)):
                val = int(mat[i, j])
                ax.text(
                    j,
                    i,
                    f"{val}/3",
                    ha="center",
                    va="center",
                    color="white" if val >= 2 else "black",
                    fontsize=8.5,
                    fontweight="bold" if val == 3 else "normal",
                )
        ax.set_xticks(range(len(FRACS)))
        ax.set_xticklabels([f"{f:.1f}" for f in FRACS], fontsize=8)
        ax.set_yticks(range(len(wds_desc)))
        ax.set_yticklabels([f"{w:g}" for w in wds_desc])
        ax.set_xlabel("train_frac")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
    axes[0].set_ylabel("weight_decay")
    fig.suptitle("S2 阈值敏感性与终态保持对比（各格成功种子数 / 3）", y=1.02, fontsize=11)
    fig.tight_layout()
    save_figure(fig, fig_dir / "s2_threshold_sensitivity")

    # Figure S3: 6 post-grokking final collapse trajectories
    n_runs = len(collapse_diags)
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), sharex=True)
    for ax, diag in zip(axes.flat, collapse_diags):
        recs = load_jsonl(runs_dir / diag["run_id"] / "metrics.jsonl")
        steps = [int(r["step"]) / 1000.0 for r in recs]
        tr_acc = [float(r["train_acc"]) for r in recs]
        te_acc = [float(r["test_acc"]) for r in recs]
        p_norm = [float(r["param_norm"]) for r in recs]

        ax.plot(steps, te_acc, label="Test Acc", color="#1f77b4", lw=1.3)
        ax.plot(steps, tr_acc, label="Train Acc", color="#ff7f0e", lw=1.0, alpha=0.8, ls="--")
        ax.axhline(0.99, color="gray", ls=":", lw=0.8)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(
            f"wd={diag['wd']:g}, frac={diag['frac']:.1f}, s{diag['seed']}\n"
            f"t_test={diag['t_test_99']}, final={diag['final_test_acc']*100:.1f}%",
            fontsize=9.5,
        )
        ax2 = ax.twinx()
        ax2.plot(steps, p_norm, color="#2ca02c", lw=0.9, alpha=0.55, label="Param L2")
        ax2.spines["top"].set_visible(False)
        ax2.tick_params(axis="y", labelcolor="#2ca02c", labelsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("训练步数 (×1000)")
    for ax in axes[:, 0]:
        ax.set_ylabel("准确率")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("S3 6 组达标后终态回落运行轨迹（准确率与全局参数 L2 范数）", y=1.03, fontsize=11.5)
    fig.tight_layout()
    save_figure(fig, fig_dir / "s3_collapse_trajectories")
    print(f"Rendered 3 figures to {fig_dir}/s2_* and s3_*")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="S2/S3 stability, threshold sensitivity, and collapse analysis.")
    parser.add_argument("--repo-root", type=str, default=".", help="Repository root directory.")
    parser.add_argument("--no-plot", action="store_true", help="Compute JSON/CSV only without plotting.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    _, s2_summary, collapse_diags = compute_s2_s3(repo_root)

    ov = s2_summary["overall_threshold_counts"]
    print("=" * 72)
    print("S2 & S3 ANALYSIS COMPLETE")
    print("=" * 72)
    print(f"q=0.90 grokked       : {ov['q90_grokked']} / {ov['total_runs']}")
    print(f"q=0.95 grokked       : {ov['q95_grokked']} / {ov['total_runs']}")
    print(f"q=0.99 grokked       : {ov['q99_grokked']} / {ov['total_runs']}")
    print(f"Final test_acc >=.99 : {ov['final_ge_99']} / {ov['total_runs']}")
    print(f"Sustained >=.95&.99  : {ov['sustained_stable_95']} / {ov['total_runs']}")
    print(f"Sustained >=.90&.99  : {ov['sustained_stable_90']} / {ov['total_runs']}")
    print(f"Final collapsed      : {ov['final_collapsed']} / {ov['q99_grokked']}")
    print(f"Low-data frac=0.2    : {s2_summary['low_data_frac02_mean_vs_median']}")
    print(f"Outputs written      : results/supplementary/s2_* and s3_*")

    if not args.no_plot:
        render_figures(repo_root, s2_summary, collapse_diags)


if __name__ == "__main__":
    main()
