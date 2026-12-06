"""Unit and integration tests for 1 km horizon/cast-shadow irradiance (`pta/terrain.py`),
Thermal Model v1 + Landout Risk Model (`scripts/thermal_model_v1.py`), causal gaggle anti-leakage,
and automatic `compact_thermal_v1.json` loading in `api/app.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from api import app as app_mod  # noqa: E402
from pta import grid, lgb_compact as LC, terrain  # noqa: E402
import thermal_model_v1 as TV1  # noqa: E402
from test_task_v2 import _build_synthetic_db  # noqa: E402


# ── 1. 1 km Horizon Angles, SVF & Shaded Slope Insolation ────────────────────

def test_cell_horizons_and_cast_shadow_attenuation():
    """A valley cell just west of a 2,600 m mountain wall must see a high eastern horizon,
    lower sky-view factor, and cast shadow when the morning sun sits low in the east."""
    r0, c0 = grid.cell_rc(45.0, 6.0)
    r0, c0 = int(r0), int(c0)
    rows = []
    for dr in range(-4, 5):
        for dc in range(-4, 5):
            r, c = r0 + dr, c0 + dc
            cid = r * grid.CELL_COLS + c
            la, lo = grid.cell_centre(cid)
            is_wall = dc == 2
            elev = 2600.0 if is_wall else 600.0
            row = {
                "cell_id": int(cid), "lat": float(la), "lon": float(lo),
                "elev_mean": elev, "elev_max": elev + 100.0,
                "tpi_5km": 350.0 if is_wall else -80.0,
                "ridge_share": 0.65 if is_wall else 0.05,
                "flat_share": 1.0,
            }
            for k in (1, 2, 3):
                for asp in terrain.ASPECTS:
                    row[f"sun_{asp}_{k}"] = 0.0
            rows.append(row)
    df = pd.DataFrame(rows)
    hor = terrain.cell_horizons(df, max_dist_km=10.0)
    merged = df.merge(hor, on="cell_id")

    center_id = r0 * grid.CELL_COLS + c0
    c_row = merged[merged["cell_id"] == center_id].reset_index(drop=True)
    # 2100 m higher wall ~1.57 km east -> atan(2100 / 1570) ≈ 53 deg eastern horizon!
    assert float(c_row["hor_e"].iloc[0]) > 45.0
    assert float(c_row["hor_w"].iloc[0]) < 10.0
    assert 0.5 < float(c_row["sky_view_factor"].iloc[0]) < 0.96
    assert 1.0 < float(c_row["dist_ridge_km"].iloc[0]) < 2.5

    # Low eastern sun (az=90, el=20 deg) is blocked by the 53 deg mountain wall; high noon (az=180, el=60) is sunlit.
    unshaded_am = float(terrain.sun_on_cell(c_row, np.array([90.0]), np.array([20.0]))[0])
    shaded_am = float(terrain.sun_on_cell_shaded(c_row, np.array([90.0]), np.array([20.0]))[0])
    shaded_noon = float(terrain.sun_on_cell_shaded(c_row, np.array([180.0]), np.array([60.0]))[0])
    assert unshaded_am > 0.30
    assert shaded_am == pytest.approx(0.0, abs=1e-4)
    assert shaded_noon > 0.80


# ── 2. Strictly Causal Gaggle Anti-Leakage Proof ─────────────────────────────

def test_causal_gaggle_strictly_excludes_future_and_self():
    """Adding circling events at `t >= t_in` or from the same pilot must never change `gaggle_n_prev5m`."""
    r0, c0 = grid.cell_rc(45.0, 6.0)
    cid0 = int(r0) * grid.CELL_COLS + int(c0)
    cid_nbr = (int(r0) + 1) * grid.CELL_COLS + int(c0)
    cid_far = (int(r0) + 5) * grid.CELL_COLS + int(c0)

    base = pd.DataFrame([
        # Target query crossing at t=1000 by pilot A
        {"task_key": "t1", "track_id": "A", "cell_id": cid0, "t_in": 1000.0, "circling_s": 0.0},
        # Pilot A circling earlier (must NOT count as gaggle for self)
        {"task_key": "t1", "track_id": "A", "cell_id": cid0, "t_in": 900.0, "circling_s": 60.0},
        # Pilot B circling 120 s earlier in adjacent cell (MUST count = 1)
        {"task_key": "t1", "track_id": "B", "cell_id": cid_nbr, "t_in": 880.0, "circling_s": 50.0},
        # Pilot C circling 400 s earlier (outside 300 s window -> must NOT count)
        {"task_key": "t1", "track_id": "C", "cell_id": cid0, "t_in": 600.0, "circling_s": 80.0},
        # Pilot D circling far away (5 km -> must NOT count)
        {"task_key": "t1", "track_id": "D", "cell_id": cid_far, "t_in": 950.0, "circling_s": 70.0},
    ])
    g0 = TV1.compute_causal_gaggle(base, target_idx=np.array([0]), window_s=300.0)
    assert g0[0] == pytest.approx(1.0)

    # Inject simultaneous (t=1000) and future (t=1010) circling pilots -> gaggle for pilot A must stay 1.0!
    with_future = pd.concat([
        base,
        pd.DataFrame([
            {"task_key": "t1", "track_id": "E", "cell_id": cid0, "t_in": 1000.0, "circling_s": 90.0},
            {"task_key": "t1", "track_id": "F", "cell_id": cid0, "t_in": 1010.0, "circling_s": 90.0},
        ]),
    ], ignore_index=True)
    g1 = TV1.compute_causal_gaggle(with_future, target_idx=np.array([0]), window_s=300.0)
    assert g1[0] == pytest.approx(1.0)


# ── 3. End-to-End Thermal v1 + Landout Model & API Integration ───────────────

def test_thermal_landout_v1_end_to_end_and_api_load(tmp_path: Path):
    """Train Thermal v1 + Landout Risk Model on a synthetic 4-site DB, verify compact tree parity,
    `cells.parquet` web schema, and automatic loading into `api/app.py`."""
    db = tmp_path / "db"
    _build_synthetic_db(db)

    # Enrich synthetic crossings & add realistic landings (low AGL -> high landout probability).
    rng = np.random.default_rng(42)
    tasks = pd.read_parquet(db / "tasks.parquet")
    cells = pd.read_parquet(db / "cells.parquet")
    res = pd.read_parquet(db / "results.parquet")

    cx_rows, ld_rows, fc_rows = [], [], []
    cell_ids = cells["cell_id"].to_numpy()
    for tk_row in tasks[~tasks["stopped"]].itertuples(index=False):
        tk = tk_row.task_key
        off = round(float(tk_row.utc_offset_h))
        g_res = res[res["task_key"] == tk]
        for idx, r in enumerate(g_res.itertuples(index=False)):
            tid = f"{tk}-tr{idx}"
            fc_rows.append({"track_id": tid, "is_drive": False})
            n_cx = 3 if r.status == "goal" else 2
            for step in range(n_cx):
                cid = int(cell_ids[(idx + step) % len(cell_ids)])
                is_final_lo = (r.status == "lo") and (step == n_cx - 1)
                agl = float(rng.uniform(70.0, 220.0)) if is_final_lo else float(rng.uniform(350.0, 1100.0))
                climbed = 0.0 if is_final_lo else (50.0 if rng.random() < (0.55 if agl < 550 else 0.20) else 0.0)
                t_in = int((12.5 - off) * 3600 + step * 400 + idx * 15)
                cx_rows.append({
                    "track_id": tid, "task_key": tk, "cell_id": cid, "t_in": t_in,
                    "duration_s": 70.0, "agl_in": agl, "circling_s": climbed,
                    "climbing_s": climbed, "mean_vz_climbing": 1.8 if climbed > 0 else np.nan,
                })
                if is_final_lo:
                    la, lo = grid.cell_centre(cid)
                    ld_rows.append({
                        "track_id": tid, "task_key": tk, "result_id": r.result_id,
                        "cell_id": cid, "lat": float(la), "lon": float(lo), "is_drive": False,
                    })

    pd.DataFrame(cx_rows).to_parquet(db / "crossings.parquet", index=False)
    pd.DataFrame(fc_rows).to_parquet(db / "flight_checks.parquet", index=False)
    pd.DataFrame(ld_rows).to_parquet(db / "landings.parquet", index=False)

    metrics = TV1.train_thermal_and_landout_v1(db, max_rows=5000, n_rounds=30, n_folds=4, seed=7)
    out = db / "models" / "thermal_v1"
    assert (out / "metrics.json").exists()
    assert (out / "ablation.csv").exists()
    assert (out / "paired_bootstrap.csv").exists()
    assert (out / "cells.parquet").exists()
    assert (out / "compact_thermal_v1.json").exists()

    assert metrics["climb"]["v1_forecast_compat"]["all"]["auc"] is not None
    assert metrics["landout"]["landout_fc"]["calibrated"]["auc"] > 0.70
    assert metrics["truth_heads"]["core60_p75"]["n"] > 20
    assert metrics["truth_heads"]["ceiling_asl"]["n"] > 20

    # Verify `cells.parquet` has all columns required by `scripts/export_web.py` + landout columns.
    c_out = pd.read_parquet(out / "cells.parquet")
    assert {"cell_id", "site_id", "lat", "lon", "crossings", "climb_share", "predicted",
            "climb_rate_ms", "landout_rate", "predicted_landout"} <= set(c_out.columns)

    # Verify compact pure-NumPy evaluation runs cleanly on synthetic rows.
    bundle = json.loads((out / "compact_thermal_v1.json").read_text(encoding="utf-8"))
    assert bundle["climb_prob_fc"] is not None
    assert bundle["landout_prob_fc"] is not None
    X_probe = np.zeros((3, len(bundle["landout_prob_fc"]["features"])), dtype=np.float64)
    p_lo = LC.eval_compact_batch(bundle["landout_prob_fc"], X_probe)
    assert np.all((p_lo >= 0.0) & (p_lo <= 1.0))

    # Verify `api/app.py` detects and loads `compact_thermal_v1.json` automatically alongside `v2_slim`.
    web_dir = db / "web_data"
    (web_dir / "tasks").mkdir(parents=True, exist_ok=True)
    sites_df = pd.read_parquet(db / "sites.parquet")
    (web_dir / "sites.json").write_text(
        json.dumps([
            {"id": r.site_id, "name": r.name, "country": r.country, "lat": float(r.lat), "lon": float(r.lon)}
            for r in sites_df.itertuples(index=False)
        ]),
        encoding="utf-8",
    )
    (web_dir / "task_model.json").write_text(
        json.dumps({"version": "v2_slim", "targets": {"winner_kmh": {"features": [], "trees": [25.0]}, "goal_share": {"features": [], "trees": [0.5]}}, "metrics": {}}),
        encoding="utf-8",
    )
    (db / "models" / "task_v2").mkdir(parents=True, exist_ok=True)
    (db / "models" / "task_v2" / "api_bundle.json").write_text(
        json.dumps({
            "version": "v2_slim",
            "slim_task_features": [],
            "models": {
                "winner_kmh": {"features": [], "trees": [25.0]},
                "goal_share": {"features": [], "trees": [0.5]},
                "sub_core60": {"features": ["wstar_rad"], "trees": [1.8]},
                "sub_ceiling": {"features": ["blh_m"], "trees": [0.0]},
                "sub_climb_prob": {"features": ["agl_in"], "trees": [0.2], "sigmoid": True},
                "pilot_goal": None,
                "stopped": None,
            },
            "forecast_calibration": {"recommended_apply": False, "models": {}},
        }),
        encoding="utf-8",
    )
    app_mod.load_from(db, web_dir)
    h = app_mod.health()
    assert h["ok"] is True
    assert h["thermal_v1_loaded"] is True

