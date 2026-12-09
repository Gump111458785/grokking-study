"""Scheduler & statistical analyzer for supplementary experiments S4, S5, and S6b.

Examples:
    # Preview all S4 / S5 / S6b jobs without running
    python3 -m scripts.run_supplementary_exps --exp all --dry-run

    # Execute S4 (3 CUDA baseline runs with log checkpoints) on RTX 4090
    python -m scripts.run_supplementary_exps --exp s4 --device cuda

    # Execute S5 (3 counterfactual collapse interventions)
    python -m scripts.run_supplementary_exps --exp s5 --device cuda

    # Execute S6b (14 additional runs: frac=0.2, wd in {1, 3}, seeds 3..9)
    python -m scripts.run_supplementary_exps --exp s6b --device cuda

    # Run S6b paired statistical test once seeds 0..9 are available
    python3 -m scripts.run_supplementary_exps --analyze-s6b
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any


def build_jobs(exp: str, device: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    if exp in ("s4", "all"):
        for seed in (0, 1, 2):
            jobs.append(
                {
                    "group": "S4",
                    "run_id": f"s4_cuda_wd1.0_frac0.3_s{seed}",
                    "config": "configs/supplementary/s4_cuda_baseline.yaml",
                    "extra_args": ["--seed", str(seed), "--device", device, "--save-log-checkpoints"],
                }
            )

    if exp in ("s5", "all"):
        s5_specs = [
            ("s5_cosine_wd1.0_frac0.7_s2", "configs/supplementary/s5_collapse_cosine_lr.yaml"),
            ("s5_lowlr_wd1.0_frac0.7_s2", "configs/supplementary/s5_collapse_low_lr.yaml"),
            ("s5_gradclip_wd1.0_frac0.7_s2", "configs/supplementary/s5_collapse_grad_clip.yaml"),
        ]
        for run_id, cfg_path in s5_specs:
            jobs.append(
                {
                    "group": "S5",
                    "run_id": run_id,
                    "config": cfg_path,
                    "extra_args": ["--device", device],
                }
            )

    if exp in ("s6b", "all"):
        for wd_tag, cfg_path in (
            ("wd1.0", "configs/supplementary/s6b_low_data_wd1.yaml"),
            ("wd3.0", "configs/supplementary/s6b_low_data_wd3.yaml"),
        ):
            for seed in range(3, 10):
                jobs.append(
                    {
                        "group": "S6b",
                        "run_id": f"s6b_{wd_tag}_frac0.2_s{seed}",
                        "config": cfg_path,
                        "extra_args": ["--seed", str(seed), "--device", device],
                    }
                )

    return jobs


def exact_wilcoxon_signed_rank_two_sided(diffs: list[float]) -> dict[str, Any]:
    """Exact two-sided Wilcoxon signed-rank test (handles small n<=15 cleanly in stdlib)."""
    nonzero = [d for d in diffs if d != 0]
    n = len(nonzero)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "w_stat": 0.0, "p_value_exact": 1.0}

    abs_vals = sorted((abs(d), idx, d) for idx, d in enumerate(nonzero))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and math.isclose(abs_vals[j + 1][0], abs_vals[i][0], abs_tol=1e-12):
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    w_plus = sum(r for (_, _, d), r in zip(abs_vals, ranks) if d > 0)
    w_minus = sum(r for (_, _, d), r in zip(abs_vals, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)

    # Exact permutation distribution over 2^n sign assignments (exact for n <= 20)
    total = 1 << n
    extreme = 0
    for signs in itertools.product((1, -1), repeat=n):
        wp = sum(r for s, r in zip(signs, ranks) if s > 0)
        wm = sum(r for s, r in zip(signs, ranks) if s < 0)
        if min(wp, wm) <= w_stat + 1e-12:
            extreme += 1

    return {
        "n_nonzero": n,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "w_stat": w_stat,
        "p_value_exact": extreme / total,
    }


def analyze_s6b(repo_root: Path, n_bootstrap: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """Collect seeds 0..9 for frac=0.2 (wd=1.0 vs wd=3.0) and run locked pre-registered test."""
    main_runs = repo_root / "results" / "runs"
    supp_runs = repo_root / "results" / "supplementary" / "runs"

    def load_delta(wd: float, s: int) -> int | None:
        candidates = [
            main_runs / f"grid_cuda2_wd{wd:.1f}_frac0.2_s{s}" / "meta.json",
            supp_runs / f"s6b_wd{wd:.1f}_frac0.2_s{s}" / "meta.json",
        ]
        for meta_path in candidates:
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("status") == "completed":
                    return meta.get("delta")
        return None

    pairs: list[dict[str, Any]] = []
    missing: list[str] = []
    for s in range(10):
        d1 = load_delta(1.0, s)
        d3 = load_delta(3.0, s)
        if d1 is None:
            missing.append(f"wd=1.0, seed={s}")
        if d3 is None:
            missing.append(f"wd=3.0, seed={s}")
        if d1 is not None and d3 is not None:
            pairs.append({"seed": s, "delta_wd1": d1, "delta_wd3": d3, "diff_wd3_minus_wd1": d3 - d1})

    diffs = [p["diff_wd3_minus_wd1"] for p in pairs]
    rng = random.Random(seed)
    boot_medians: list[float] = []
    if diffs:
        for _ in range(n_bootstrap):
            sample = [rng.choice(diffs) for _ in range(len(diffs))]
            boot_medians.append(statistics.median(sample))
        boot_medians.sort()
        ci_low = boot_medians[int(0.025 * n_bootstrap)]
        ci_high = boot_medians[int(0.975 * n_bootstrap)]
    else:
        ci_low = ci_high = None

    wilcoxon = exact_wilcoxon_signed_rank_two_sided(diffs) if diffs else None
    result = {
        "n_paired_seeds": len(pairs),
        "missing_runs": missing,
        "pairs": pairs,
        "median_diff_wd3_minus_wd1": statistics.median(diffs) if diffs else None,
        "mean_diff_wd3_minus_wd1": round(statistics.mean(diffs), 2) if diffs else None,
        "bootstrap_95_ci_median": [ci_low, ci_high],
        "wilcoxon_two_sided": wilcoxon,
        "decision_alpha_0_05": (
            "significant"
            if (wilcoxon is not None and len(pairs) == 10 and wilcoxon["p_value_exact"] < 0.05)
            else ("incomplete_seeds" if len(pairs) < 10 else "not_significant")
        ),
    }

    out_path = repo_root / "results" / "supplementary" / "s6b_statistical_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Schedule S4/S5/S6b supplementary runs or analyze S6b.")
    parser.add_argument("--exp", type=str, default="all", choices=["s4", "s5", "s6b", "all"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-resume", action="store_true")
    parser.add_argument("--analyze-s6b", action="store_true")
    args = parser.parse_args()

    repo_root = Path(".").resolve()
    if args.analyze_s6b:
        analyze_s6b(repo_root)
        return

    jobs = build_jobs(args.exp, args.device)
    print(f"Prepared {len(jobs)} supplementary jobs (exp={args.exp}, device={args.device}):")
    for idx, job in enumerate(jobs, 1):
        cmd = [
            sys.executable,
            "-m",
            "src.train",
            "--config",
            job["config"],
            "--run-id",
            job["run_id"],
            *job["extra_args"],
        ]
        if args.allow_resume:
            cmd.append("--allow-resume")
        print(f"  [{idx:02d}/{len(jobs):02d}] ({job['group']}) {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
