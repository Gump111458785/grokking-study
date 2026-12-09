"""S1: Independent full-repository audit of all 90 grid runs, E1/E5/E6 logs, and anomalies.

Uses Python standard library only so any reviewer can verify all reported numbers
in seconds without installing PyTorch or Pandas:

    python3 -m scripts.audit_all_runs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_run_stats(
    records: list[dict[str, Any]],
    threshold: float = 0.99,
    stability_floor: float = 0.95,
) -> dict[str, Any]:
    t_train: int | None = None
    t_test: int | None = None
    max_test_acc = -1.0
    max_test_step = 0

    for row in records:
        step = int(row["step"])
        tr_acc = float(row["train_acc"])
        te_acc = float(row["test_acc"])
        if te_acc > max_test_acc:
            max_test_acc = te_acc
            max_test_step = step
        if t_train is None and tr_acc >= threshold:
            t_train = step
        if t_test is None and te_acc >= threshold:
            t_test = step

    grokked = t_test is not None
    delta = (t_test - t_train) if (t_test is not None and t_train is not None) else None
    last = records[-1]
    final_train_acc = float(last["train_acc"])
    final_test_acc = float(last["test_acc"])

    min_post_grok_test_acc: float | None = None
    min_post_grok_step: int | None = None
    sustained_stable = False
    if t_test is not None:
        post = [r for r in records if int(r["step"]) >= t_test]
        min_row = min(post, key=lambda r: float(r["test_acc"]))
        min_post_grok_test_acc = float(min_row["test_acc"])
        min_post_grok_step = int(min_row["step"])
        sustained_stable = (
            min_post_grok_test_acc >= stability_floor and final_test_acc >= threshold
        )

    return {
        "n_rows": len(records),
        "first_step": int(records[0]["step"]),
        "final_step": int(last["step"]),
        "t_train": t_train,
        "t_test": t_test,
        "delta": delta,
        "grokked": grokked,
        "final_train_acc": final_train_acc,
        "final_test_acc": final_test_acc,
        "max_test_acc": max_test_acc,
        "max_test_step": max_test_step,
        "min_post_grok_test_acc": min_post_grok_test_acc,
        "min_post_grok_step": min_post_grok_step,
        "sustained_stable": sustained_stable,
    }


def check_no_nan(records: list[dict[str, Any]], run_id: str) -> None:
    for idx, row in enumerate(records):
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                raise AssertionError(f"{run_id} row {idx}: invalid float in {k}={v}")


def audit_repository(
    repo_root: Path,
    output_json: Path | None = None,
) -> dict[str, Any]:
    runs_dir = repo_root / "results" / "runs"
    summary_path = repo_root / "results" / "summary.csv"
    e5_path = repo_root / "results" / "e5_mechanism_metrics.json"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))

    if len(summary_rows) != 90:
        raise AssertionError(f"Expected 90 rows in summary.csv, found {len(summary_rows)}")

    grid_run_ids: set[str] = set()
    device_counts: dict[str, int] = {}
    summary_mismatches: list[str] = []
    meta_mismatches: list[str] = []

    zero_delta_runs: list[dict[str, Any]] = []
    partial_gen_runs: list[dict[str, Any]] = []
    final_collapse_runs: list[dict[str, Any]] = []
    unstable_post_grok_runs: list[dict[str, Any]] = []

    grokked_count = 0
    sustained_stable_count = 0

    for row in summary_rows:
        run_id = row["run_id"]
        wd = float(row["wd"])
        frac = float(row["frac"])
        seed = int(row["seed"])
        grid_run_ids.add(run_id)

        run_dir = runs_dir / run_id
        records = load_jsonl(run_dir / "metrics.jsonl")
        check_no_nan(records, run_id)
        if len(records) != 1001 or int(records[0]["step"]) != 0 or int(records[-1]["step"]) != 100_000:
            summary_mismatches.append(f"{run_id}: unexpected step range or row count ({len(records)})")

        stats = compute_run_stats(records)

        csv_t_train = None if row["t_train"] == "" else int(float(row["t_train"]))
        csv_t_test = None if row["t_test"] == "" else int(float(row["t_test"]))
        csv_delta = None if row["delta"] == "" else int(float(row["delta"]))
        csv_grokked = row["grokked"].strip().lower() == "true"
        csv_final_tr = float(row["final_train_acc"])
        csv_final_te = float(row["final_test_acc"])

        if (
            csv_t_train != stats["t_train"]
            or csv_t_test != stats["t_test"]
            or csv_delta != stats["delta"]
            or csv_grokked != stats["grokked"]
            or not math.isclose(csv_final_tr, stats["final_train_acc"], abs_tol=1e-5)
            or not math.isclose(csv_final_te, stats["final_test_acc"], abs_tol=1e-5)
        ):
            summary_mismatches.append(f"{run_id}: summary.csv != metrics.jsonl")

        meta_path = run_dir / "meta.json"
        device = "unknown"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            device = str(meta.get("device", "unknown"))
            if meta.get("status") != "completed":
                meta_mismatches.append(f"{run_id}: meta.status={meta.get('status')}")
            if (
                meta.get("t_train") != stats["t_train"]
                or meta.get("t_test") != stats["t_test"]
                or meta.get("delta") != stats["delta"]
                or bool(meta.get("grokked")) != stats["grokked"]
            ):
                meta_mismatches.append(f"{run_id}: meta.json delay stats != metrics.jsonl")
        else:
            meta_mismatches.append(f"{run_id}: missing meta.json")

        device_counts[device] = device_counts.get(device, 0) + 1

        if stats["grokked"]:
            grokked_count += 1
        if stats["sustained_stable"]:
            sustained_stable_count += 1

        entry = {
            "run_id": run_id,
            "wd": wd,
            "frac": frac,
            "seed": seed,
            "device": device,
            **stats,
        }

        if stats["delta"] == 0:
            zero_delta_runs.append(entry)
        if (not stats["grokked"]) and stats["max_test_acc"] >= 0.05:
            partial_gen_runs.append(entry)
        if stats["grokked"] and stats["final_test_acc"] < 0.99:
            final_collapse_runs.append(entry)
        if stats["grokked"] and not stats["sustained_stable"]:
            unstable_post_grok_runs.append(entry)

    # Audit E1 & E6 runs
    e1_audit = []
    for s in (0, 1, 2):
        rid = f"baseline_wd1.0_frac0.3_s{s}"
        recs = load_jsonl(runs_dir / rid / "metrics.jsonl")
        check_no_nan(recs, rid)
        with open(runs_dir / rid / "meta.json", "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        e1_audit.append({"run_id": rid, "device": meta.get("device"), **compute_run_stats(recs)})

    e6_audit = []
    for s in (0, 1, 2):
        rid = f"ext_div_wd1.0_frac0.3_s{s}"
        recs = load_jsonl(runs_dir / rid / "metrics.jsonl")
        check_no_nan(recs, rid)
        with open(runs_dir / rid / "meta.json", "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        e6_audit.append({"run_id": rid, "device": meta.get("device"), **compute_run_stats(recs)})

    # Audit E5 checkpoint re-evaluation vs raw log discrepancy
    with open(e5_path, "r", encoding="utf-8") as f:
        e5 = json.load(f)

    e5_discrepancy: dict[str, Any] = {}
    for key in ("grok_run", "nogrok_run"):
        sub = e5[key]
        rid = sub["run_id"]
        ckpts = sub["checkpoints"]
        first_ckpt = ckpts[0]
        last_ckpt = ckpts[-1]
        raw_last = load_jsonl(runs_dir / rid / "metrics.jsonl")[-1]
        with open(runs_dir / rid / "meta.json", "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        n_test = int(meta["n_test"])
        diff_acc = float(last_ckpt["test_acc"]) - float(raw_last["test_acc"])
        e5_discrepancy[key] = {
            "run_id": rid,
            "train_device": meta.get("device"),
            "reeval_device": "cpu (src/analysis/e5_extract.py)",
            "n_checkpoints": len(ckpts),
            "n_test": n_test,
            "ckpt_final_test_acc": float(last_ckpt["test_acc"]),
            "raw_final_test_acc": float(raw_last["test_acc"]),
            "test_acc_diff": diff_acc,
            "test_sample_count_diff": round(diff_acc * n_test, 4),
            "ckpt_final_param_norm": float(last_ckpt["param_norm"]),
            "raw_final_param_norm": float(raw_last["param_norm"]),
            "top5_abs_norm_step0": float(sum(first_ckpt["top_norms"])),
            "top5_abs_norm_step100k": float(sum(last_ckpt["top_norms"])),
            "total_fourier_norm_step0": float(first_ckpt["fourier_total_norm"]),
            "total_fourier_norm_step100k": float(last_ckpt["fourier_total_norm"]),
            "fourier_sparsity_step0": float(first_ckpt["fourier_sparsity"]),
            "fourier_sparsity_step100k": float(last_ckpt["fourier_sparsity"]),
            "final_top5_frequencies": last_ckpt["top_frequencies"],
        }

    # Inventory all non-grid directories in results/runs/
    all_run_dirs = sorted(d.name for d in runs_dir.iterdir() if d.is_dir())
    non_grid_runs = [d for d in all_run_dirs if d not in grid_run_ids]

    report = {
        "audit_passed": (len(summary_mismatches) == 0 and len(meta_mismatches) == 0),
        "grid_summary": {
            "total_runs": len(summary_rows),
            "grokked_q99_count": grokked_count,
            "not_grokked_q99_count": len(summary_rows) - grokked_count,
            "sustained_stable_count": sustained_stable_count,
            "final_collapse_count": len(final_collapse_runs),
            "unstable_post_grok_count": len(unstable_post_grok_runs),
            "device_counts": device_counts,
            "summary_mismatches": summary_mismatches,
            "meta_mismatches": meta_mismatches,
        },
        "anomalies": {
            "zero_delta_runs": zero_delta_runs,
            "partial_generalization_non_grokked_runs": sorted(
                partial_gen_runs, key=lambda r: r["final_test_acc"], reverse=True
            ),
            "final_collapse_runs": sorted(
                final_collapse_runs, key=lambda r: r["final_test_acc"]
            ),
            "unstable_post_grok_runs_count": len(unstable_post_grok_runs),
        },
        "e1_baseline": {
            "runs": e1_audit,
            "median_delta": statistics.median([r["delta"] for r in e1_audit]),
        },
        "e6_mod_div": {
            "runs": e6_audit,
            "median_delta": statistics.median([r["delta"] for r in e6_audit]),
        },
        "e5_checkpoint_vs_raw_audit": e5_discrepancy,
        "runs_directory_inventory": {
            "total_run_dirs": len(all_run_dirs),
            "grid_run_dirs": len(grid_run_ids),
            "non_grid_run_dirs": non_grid_runs,
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def print_summary(report: dict[str, Any]) -> None:
    gs = report["grid_summary"]
    an = report["anomalies"]
    print("=" * 72)
    print("S1 FULL-REPOSITORY AUDIT REPORT (grokking-study)")
    print("=" * 72)
    print(f"Audit status            : {'PASSED' if report['audit_passed'] else 'FAILED'}")
    print(f"Grid runs verified      : {gs['total_runs']} / 90 (summary.csv == metrics.jsonl == meta.json)")
    print(f"Devices in 90-run grid  : {gs['device_counts']}")
    print(f"Grokked (first >= 0.99) : {gs['grokked_q99_count']} / {gs['total_runs']}")
    print(f"Sustained stable        : {gs['sustained_stable_count']} / {gs['total_runs']} (post-grok min >= 0.95 & final >= 0.99)")
    print(f"Final collapse (< 0.99) : {gs['final_collapse_count']} / {gs['grokked_q99_count']} grokked runs")
    print()

    print("[1] Zero-Delta Runs (t_test == t_train):")
    for r in an["zero_delta_runs"]:
        print(f"    - {r['run_id']}: wd={r['wd']}, frac={r['frac']}, s{r['seed']}, t_train={r['t_train']}, t_test={r['t_test']}, final_test_acc={r['final_test_acc']:.4f}")

    print("\n[2] Post-Grokking Final Collapse Runs (grokked=True, final_test_acc < 0.99):")
    for r in an["final_collapse_runs"]:
        print(
            f"    - {r['run_id']}: wd={r['wd']}, frac={r['frac']}, s{r['seed']} | "
            f"t_test={r['t_test']}, min_post={r['min_post_grok_test_acc']:.4f} (@{r['min_post_grok_step']}), "
            f"final_test={r['final_test_acc']:.4f}, final_train={r['final_train_acc']:.4f}"
        )

    print("\n[3] Non-Grokked Partial Generalization Runs (max_test_acc >= 0.05):")
    for r in an["partial_generalization_non_grokked_runs"]:
        print(
            f"    - {r['run_id']}: wd={r['wd']}, frac={r['frac']}, s{r['seed']} | "
            f"max_test={r['max_test_acc']:.4f} (@{r['max_test_step']}), final_test={r['final_test_acc']:.4f}"
        )

    e5_ng = report["e5_checkpoint_vs_raw_audit"]["nogrok_run"]
    e5_g = report["e5_checkpoint_vs_raw_audit"]["grok_run"]
    print("\n[4] E5 Checkpoint Re-evaluation vs Raw Log Discrepancy:")
    print(
        f"    - {e5_ng['run_id']}: ckpt(cpu)={e5_ng['ckpt_final_test_acc']:.6f} vs "
        f"raw({e5_ng['train_device']})={e5_ng['raw_final_test_acc']:.6f} | "
        f"diff={e5_ng['test_acc_diff']:+.6f} ({e5_ng['test_sample_count_diff']:+.1f} / {e5_ng['n_test']} samples)"
    )
    print(
        f"    - {e5_g['run_id']} Top-5 abs Fourier norm: "
        f"{e5_g['top5_abs_norm_step0']:.2f} (step 0) -> {e5_g['top5_abs_norm_step100k']:.2f} (step 100k) | "
        f"relative S_5: {e5_g['fourier_sparsity_step0']:.4f} -> {e5_g['fourier_sparsity_step100k']:.4f}"
    )

    inv = report["runs_directory_inventory"]
    print(
        f"\n[5] Directory Inventory: {inv['total_run_dirs']} dirs in results/runs/ "
        f"({inv['grid_run_dirs']} grid + {len(inv['non_grid_run_dirs'])} non-grid)"
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="S1 independent audit of all grokking-study logs.")
    parser.add_argument("--repo-root", type=str, default=".", help="Repository root directory.")
    parser.add_argument(
        "--output",
        type=str,
        default="results/supplementary/audit_report.json",
        help="Path to write JSON audit report.",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_path = repo_root / args.output
    report = audit_repository(repo_root, output_json=out_path)
    print_summary(report)
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
