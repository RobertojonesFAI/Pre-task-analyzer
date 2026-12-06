"""Unit tests for `scripts/repo_stats.py` including `truth/`, `task_v2`, `thermal_v1`,
and `route_planner_eval` summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import repo_stats as RS  # noqa: E402
from test_task_v2 import _build_synthetic_db  # noqa: E402


def test_repo_stats_collects_v2_truth_thermal_v1_and_backtest(tmp_path: Path):
    db = tmp_path / "db"
    _build_synthetic_db(db)

    # Add minimal extra metadata files that repo_stats summarizes when present.
    (db / "truth" / "audit_1hz_vs_5s.json").write_text(
        json.dumps({"verdict": "5s_sufficient", "n_flights": 10}), encoding="utf-8"
    )
    (db / "models" / "task_v2").mkdir(parents=True, exist_ok=True)
    (db / "models" / "task_v2" / "metrics.json").write_text(
        json.dumps({
            "splits": {
                "new competition": {
                    "stages": {
                        "M1_task_v1_strict": {"winner_time_mae_min": 17.43, "within_15_min": 0.57, "goal_share_mae_pts": 19.06},
                        "M5_slim_blend": {"winner_time_mae_min": 16.72, "within_15_min": 0.60, "goal_share_mae_pts": 18.18},
                    }
                }
            },
            "stopped": {"auc": 0.795, "brier": 0.0436},
        }),
        encoding="utf-8",
    )
    (db / "models" / "thermal_v1").mkdir(parents=True, exist_ok=True)
    (db / "models" / "thermal_v1" / "metrics.json").write_text(
        json.dumps({
            "rows": 1000, "sites": 4,
            "climb": {
                "v0_baseline": {"all": {"auc": 0.671, "log_loss_skill": 0.059}, "searching": {"auc": 0.690}},
                "v1_forecast_compat": {"all": {"auc": 0.705, "log_loss_skill": 0.082}, "searching": {"auc": 0.725}},
            },
            "landout": {"landout_fc": {"calibrated": {"auc": 0.812, "brier": 0.031, "log_loss_skill": 0.145}}},
        }),
        encoding="utf-8",
    )
    (db / "models" / "route_planner_eval").mkdir(parents=True, exist_ok=True)
    (db / "models" / "route_planner_eval" / "metrics.json").write_text(
        json.dumps({
            "tasks_evaluated": 120,
            "astar_geometry": {"overall": {"astar_med_dist_km": 1.42, "straight_med_dist_km": 1.85}},
            "leg_risk": {"spearman_risk_vs_landout_share": 0.41},
        }),
        encoding="utf-8",
    )
    # Add required site columns used by sites_table/geojsons/coverage_png.
    sites = pd.read_parquet(db / "sites.parquet")
    sites["n_events"] = 2
    sites["n_flights"] = 40
    sites["n_chips"] = 4
    sites["first_date"] = "2022-06-01"
    sites["last_date"] = "2025-06-01"
    sites.to_parquet(db / "sites.parquet", index=False)
    sc = pd.read_parquet(db / "site_chips.parquet")
    sc["n_flights"] = 20
    sc["n_fixes"] = 2000
    sc.to_parquet(db / "site_chips.parquet", index=False)

    out = tmp_path / "repo_results"
    out.mkdir(parents=True, exist_ok=True)
    s = RS.collect(db)
    sites_df, chips_df, n_cells = RS.geojsons(db, out)
    RS.coverage_png(sites_df, chips_df, out)
    md = RS.markdown(s, sites_df, n_cells)
    (out / "STATS.md").write_text(md, encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")

    assert "IGC atmospheric truth" in md
    assert "5s_sufficient" in md
    assert "Thermal model v1" in md
    assert "Landout risk model" in md
    assert "Task model v2" in md
    assert "16.72 min" in md
    assert "Route planner backtest" in md
    assert (out / "sites.geojson").exists()
    assert (out / "chips.geojson").exists()
    assert (out / "coverage_world.png").exists()
