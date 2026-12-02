"""Metrics loading, delay computation (t_train, t_test, Delta), and summary aggregation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL metrics file into a list of records."""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_delay_metrics(
    records: list[dict[str, Any]],
    threshold: float = 0.99,
) -> dict[str, Any]:
    """Compute t_train, t_test, Delta, grokking flag, and final accuracies from logged metrics."""
    if not records:
        raise ValueError("Cannot compute delay metrics from empty records.")

    t_train: int | None = None
    t_test: int | None = None
    for row in records:
        step = int(row["step"])
        if t_train is None and float(row["train_acc"]) >= threshold:
            t_train = step
        if t_test is None and float(row["test_acc"]) >= threshold:
            t_test = step

    grokked = t_test is not None
    delta = (t_test - t_train) if (t_test is not None and t_train is not None) else None
    last = records[-1]

    return {
        "t_train": t_train,
        "t_test": t_test,
        "delta": delta,
        "grokked": grokked,
        "final_train_acc": float(last["train_acc"]),
        "final_test_acc": float(last["test_acc"]),
        "final_step": int(last["step"]),
    }


def collect_grid_summary(
    runs_dir: str | Path,
    output_csv: str | Path,
    *,
    op: str = "add",
    optimizer: str = "adamw",
    max_steps: int = 100_000,
    wds: tuple[float, ...] = (0.0, 0.1, 0.3, 1.0, 3.0),
    fracs: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    seeds: tuple[int, ...] = (0, 1, 2),
) -> list[dict[str, Any]]:
    """Aggregate completed runs matching the Phase 2 grid into summary.csv."""
    runs_path = Path(runs_dir)
    matched: dict[tuple[float, float, int], tuple[dict[str, Any], Path]] = {}

    for run_dir in sorted(runs_path.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_file = run_dir / "config.yaml"
        metrics_file = run_dir / "metrics.jsonl"
        meta_file = run_dir / "meta.json"
        if not (cfg_file.exists() and metrics_file.exists()):
            continue
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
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

        key = (round(float(cfg["weight_decay"]), 8), round(float(cfg["train_frac"]), 8), int(cfg["seed"]))
        if key not in matched:
            matched[key] = (cfg, metrics_file)

    rows: list[dict[str, Any]] = []
    for wd in wds:
        for frac in fracs:
            for seed in seeds:
                key = (round(float(wd), 8), round(float(frac), 8), int(seed))
                if key not in matched:
                    continue
                _, metrics_file = matched[key]
                records = load_jsonl(metrics_file)
                stats = compute_delay_metrics(records)
                rows.append(
                    {
                        "wd": wd,
                        "frac": frac,
                        "seed": seed,
                        "t_train": "" if stats["t_train"] is None else stats["t_train"],
                        "t_test": "" if stats["t_test"] is None else stats["t_test"],
                        "delta": "" if stats["delta"] is None else stats["delta"],
                        "grokked": stats["grokked"],
                        "final_train_acc": f"{stats['final_train_acc']:.6f}",
                        "final_test_acc": f"{stats['final_test_acc']:.6f}",
                        "run_id": metrics_file.parent.name,
                    }
                )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "wd",
        "frac",
        "seed",
        "t_train",
        "t_test",
        "delta",
        "grokked",
        "final_train_acc",
        "final_test_acc",
        "run_id",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows
