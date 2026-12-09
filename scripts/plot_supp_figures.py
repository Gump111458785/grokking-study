"""Unified figure generator for supplementary analyses (S2, S3, S5, S6a).

Usage:
    .venv/bin/python -m scripts.plot_supp_figures
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_stability_and_thresh import compute_s2_s3, render_figures


def main() -> None:
    repo_root = Path(".").resolve()
    _, s2_summary, collapse_diags = compute_s2_s3(repo_root)
    ok = render_figures(repo_root, s2_summary, collapse_diags)
    if not ok:
        return

    # If S6a JSON already exists, render S6a figure automatically
    s6a_json = repo_root / "results" / "supplementary" / "s6a_restricted_excluded.json"
    if s6a_json.exists():
        from scripts.eval_restricted_excluded import plot_s6a_curves

        with open(s6a_json, "r", encoding="utf-8") as f:
            s6a_data = json.load(f)
        plot_s6a_curves(s6a_data, repo_root / "figures" / "s6a_restricted_excluded")
        print("Rendered figures/s6a_restricted_excluded.{pdf,png}")


if __name__ == "__main__":
    main()
