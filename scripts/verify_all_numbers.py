"""Independent verification script: recomputes all reported numbers from raw logs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.metrics import compute_delay_metrics, load_jsonl


def verify_run(run_dir: Path, expected_steps: int = 100_000) -> dict:
    records = load_jsonl(run_dir / "metrics.jsonl")
    assert len(records) == 1001, f"{run_dir}: expected 1001 rows, got {len(records)}"
    for row in records:
        for k, v in row.items():
            assert not (isinstance(v, float) and math.isnan(v)), f"{run_dir}: NaN in {k}"
    assert int(records[0]["step"]) == 0
    assert int(records[-1]["step"]) == expected_steps
    return compute_delay_metrics(records)


def main() -> None:
    runs_dir = Path("results/runs")
    summary_df = pd.read_csv("results/summary.csv")
    assert len(summary_df) == 90, f"Expected 90 rows in summary.csv, got {len(summary_df)}"

    # Verify every row in summary.csv against its raw metrics.jsonl
    for row in summary_df.itertuples():
        stats = verify_run(runs_dir / row.run_id)
        t_train = None if pd.isna(row.t_train) else int(row.t_train)
        t_test = None if pd.isna(row.t_test) else int(row.t_test)
        delta = None if pd.isna(row.delta) else int(row.delta)
        assert t_train == stats["t_train"], f"t_train mismatch for {row.run_id}"
        assert t_test == stats["t_test"], f"t_test mismatch for {row.run_id}"
        assert delta == stats["delta"], f"delta mismatch for {row.run_id}"
        assert bool(row.grokked) == stats["grokked"], f"grokked mismatch for {row.run_id}"
        assert math.isclose(float(row.final_train_acc), stats["final_train_acc"], abs_tol=1e-5)
        assert math.isclose(float(row.final_test_acc), stats["final_test_acc"], abs_tol=1e-5)

    # Verify E6 runs
    e6_stats = []
    for s in (0, 1, 2):
        rid = f"ext_div_wd1.0_frac0.3_s{s}"
        e6_stats.append((rid, verify_run(runs_dir / rid)))

    # Verify E5 extracted JSON
    with open("results/e5_mechanism_metrics.json", "r", encoding="utf-8") as f:
        e5 = json.load(f)
    assert len(e5["grok_run"]["checkpoints"]) == 39
    assert len(e5["nogrok_run"]["checkpoints"]) == 39

    print("VERIFICATION PASSED:")
    print(f"  - summary.csv rows verified: {len(summary_df)}")
    print(f"  - grokked in grid: {int((summary_df['grokked'] == True).sum())} / {len(summary_df)}")
    print(f"  - E5 checkpoints verified: {len(e5['grok_run']['checkpoints'])} + {len(e5['nogrok_run']['checkpoints'])}")
    for rid, st in e6_stats:
        print(f"  - {rid}: t_train={st['t_train']}, t_test={st['t_test']}, delta={st['delta']}, final_test_acc={st['final_test_acc']:.4f}")


if __name__ == "__main__":
    main()
