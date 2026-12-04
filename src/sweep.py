"""Grid sweep scheduler with multi-process parallelism and breakpoint resume."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import torch
import yaml

from src.analysis.metrics import collect_grid_summary, load_jsonl
from src.train import run_training

DEFAULT_WDS = (0.0, 0.1, 0.3, 1.0, 3.0)
DEFAULT_FRACS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_SEEDS = (0, 1, 2)


def find_completed_runs(
    runs_dir: Path,
    *,
    op: str = "add",
    optimizer: str = "adamw",
    max_steps: int = 100_000,
) -> dict[tuple[float, float, int], str]:
    """Scan existing runs and return completed (wd, frac, seed) -> run_id mapping."""
    completed: dict[tuple[float, float, int], str] = {}
    if not runs_dir.exists():
        return completed

    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_file = run_dir / "config.yaml"
        metrics_file = run_dir / "metrics.jsonl"
        meta_file = run_dir / "meta.json"
        if not (cfg_file.exists() and metrics_file.exists()):
            continue

        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if cfg.get("op", "add") != op or cfg.get("optimizer", "adamw") != optimizer:
            continue
        if int(cfg.get("max_steps", -1)) != max_steps:
            continue
        if float(cfg.get("dropout", 0.0)) != 0.0:
            continue

        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("status") != "completed":
                continue

        records = load_jsonl(metrics_file)
        if not records or int(records[-1]["step"]) < max_steps:
            continue

        key = (
            round(float(cfg["weight_decay"]), 8),
            round(float(cfg["train_frac"]), 8),
            int(cfg["seed"]),
        )
        completed.setdefault(key, run_dir.name)
    return completed


def _worker_run(task: tuple[dict[str, Any], str, int | None]) -> str:
    cfg, run_id, threads_per_worker = task
    if threads_per_worker is not None:
        torch.set_num_threads(threads_per_worker)
    run_dir = run_training(cfg, run_id=run_id, allow_resume=True)
    return str(run_dir)


def run_sweep(
    base_config_path: Path,
    *,
    output_root: Path = Path("results/runs"),
    summary_csv: Path = Path("results/summary.csv"),
    workers: int = 1,
    threads_per_worker: int | None = 1,
    device: str | None = None,
    wds: tuple[float, ...] = DEFAULT_WDS,
    fracs: tuple[float, ...] = DEFAULT_FRACS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    run_prefix: str = "grid_",
    log_ckpt_runs: set[str] | None = None,
    dry_run: bool = False,
) -> None:
    """Execute the Phase 2 grid sweep, reusing completed runs and skipping finished ones."""
    with open(base_config_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f) or {}

    if device is not None:
        base_cfg["device"] = device
    base_cfg["output_root"] = str(output_root)

    op = str(base_cfg.get("op", "add"))
    optimizer = str(base_cfg.get("optimizer", "adamw"))
    max_steps = int(base_cfg.get("max_steps", 100_000))

    completed = find_completed_runs(
        output_root,
        op=op,
        optimizer=optimizer,
        max_steps=max_steps,
    )

    tasks: list[tuple[dict[str, Any], str, int | None]] = []
    skipped = 0
    for wd in wds:
        for frac in fracs:
            for seed in seeds:
                key = (round(float(wd), 8), round(float(frac), 8), int(seed))
                if key in completed:
                    skipped += 1
                    continue
                cfg = dict(base_cfg)
                cfg["weight_decay"] = float(wd)
                cfg["train_frac"] = float(frac)
                cfg["seed"] = int(seed)
                run_id = f"{run_prefix}wd{wd}_frac{frac}_s{seed}"
                if log_ckpt_runs and run_id in log_ckpt_runs:
                    cfg["save_log_checkpoints"] = True
                tasks.append((cfg, run_id, threads_per_worker))

    print(
        f"Sweep grid total={len(wds) * len(fracs) * len(seeds)}, "
        f"reused/skipped={skipped}, pending={len(tasks)}"
    )
    if dry_run:
        for _, rid, _ in tasks:
            print(f"  [pending] {rid}")
        return

    if tasks:
        if workers <= 1:
            for task in tasks:
                rid = task[1]
                out = _worker_run(task)
                print(f"[done] {rid} -> {out}")
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                future_to_rid = {pool.submit(_worker_run, t): t[1] for t in tasks}
                for fut in as_completed(future_to_rid):
                    rid = future_to_rid[fut]
                    out = fut.result()
                    print(f"[done] {rid} -> {out}")

    rows = collect_grid_summary(
        output_root,
        summary_csv,
        op=op,
        optimizer=optimizer,
        max_steps=max_steps,
        wds=wds,
        fracs=fracs,
        seeds=seeds,
    )
    print(f"Wrote {len(rows)} rows to {summary_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 2 grokking grid sweep.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--output-root", type=str, default="results/runs")
    parser.add_argument("--summary-csv", type=str, default="results/summary.csv")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="torch.set_num_threads per worker (set 1 for multi-process CPU runs).",
    )
    parser.add_argument("--device", type=str, default=None, help="Device override (cpu/mps/cuda).")
    parser.add_argument("--run-prefix", type=str, default="grid_", help="Prefix for generated run_ids.")
    parser.add_argument(
        "--log-ckpt-runs",
        nargs="*",
        default=[],
        help="Optional run_ids for which ~40 log-spaced checkpoints should be saved.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print pending runs without running.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sweep(
        Path(args.config),
        output_root=Path(args.output_root),
        summary_csv=Path(args.summary_csv),
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        device=args.device,
        run_prefix=args.run_prefix,
        log_ckpt_runs=set(args.log_ckpt_runs),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
