"""Unit and integration tests for A* thermal route planning, leg-by-leg bottleneck diagnostics,
task difficulty index, and the committee alternative task generator (`pta/route_planner.py`, `api/app.py`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from api import app as app_mod, forecast as FC  # noqa: E402
from pta import grid, lgb_compact as LC, route_planner as RP, route_weather as RW, terrain  # noqa: E402
import export_task_v2_web as EX2  # noqa: E402
from test_api_v2 import _build_mock_open_meteo_fetcher  # noqa: E402
from test_task_v2 import _build_synthetic_db  # noqa: E402


# ── 1. Admissible 16-Neighbor A* Obstacle Avoidance & Optimality ─────────────

def test_astar_avoids_high_unflyable_ridge_and_beats_straight_cost():
    """Place an impassable high massif (usable_m < 0) across the straight north line from
    (45.00, 6.00) to (45.28, 6.00) while leaving a flyable valley/ridge to the east (~6.06).
    Admissible 16-neighbor A* must route around the massif with far safer clearance and lower cost.
    """
    # Include duplicate TAKEOFF == SSS at (45.00, 6.00) to verify <0.5 km leg skipping.
    pts = [
        [45.00, 6.00, 400.0],
        [45.00, 6.00, 2000.0],
        [45.28, 6.00, 400.0],
    ]
    start_utc = pd.Timestamp("2025-07-01 12:00:00")
    end_utc = pd.Timestamp("2025-07-01 15:00:00")

    chips = grid.chips_in_box(44.85, 45.45, 5.75, 6.30)
    hours = pd.date_range("2025-07-01 11:00", "2025-07-01 16:00", freq="h")

    single_rows, lv_rows = [], []
    for cid in chips:
        for h in hours:
            single_rows.append({
                "chip_id": int(cid), "time": h,
                "blh_m": 1800.0, "cloud_base_m": 2200.0, "cape": 200.0, "cin": 10.0,
                "sensible_heat_wm2": 210.0, "latent_heat_wm2": 60.0, "sunshine_wm2": 720.0,
                "cloud_total": 0.15, "cloud_low": 0.05, "rain_mmh": 0.0, "t2m_c": 24.0, "dewpoint_c": 10.0,
                "u10": 0.0, "v10": 1.0, "u100": 0.0, "v100": 2.0, "gust10": 4.0,
            })
            lv_rows.append({
                "chip_id": int(cid), "time": h,
                "u_925": 0.0, "v_925": 2.0, "z_925": 800.0, "t_925": 20.0,
                "u_850": 0.0, "v_850": 2.5, "z_850": 1500.0, "t_850": 14.0, "rh_850": 45.0,
                "u_700": 0.0, "v_700": 3.0, "z_700": 3100.0, "t_700": 3.0, "rh_700": 40.0,
                "u_600": 0.0, "v_600": 3.0, "z_600": 4300.0, "t_600": -5.0,
                "u_500": 0.0, "v_500": 3.0, "z_500": 5600.0, "t_500": -14.0,
            })

    # Build 1 km cell grid covering the corridor: eff_top_asl = ground_m(500) + blh_m(1800) = 2300 m ASL.
    # Place a towering 2750 m impassable wall along 45.09..45.19 and lon <= 6.04 (usable = -450 m <= 0),
    # while lon > 6.04 stays at 700 m elevation (usable = 1600 m AGL).
    r0, c0 = grid.cell_rc(44.92, 5.80)
    r1, c1 = grid.cell_rc(45.36, 6.24)
    cell_rows = []
    for r in range(int(r0), int(r1) + 1):
        for c in range(int(c0), int(c1) + 1):
            cid = r * grid.CELL_COLS + c
            la = grid.LAT0 + (r + 0.5) * grid.CELL_DEG
            lo = grid.LON0 + (c + 0.5) * grid.CELL_DEG
            in_wall = (45.09 <= la <= 45.19) and (lo <= 6.045)
            elev = 2750.0 if in_wall else 700.0
            cell_rows.append({
                "cell_id": int(cid), "chip_id": int(grid.chip_of_cell(cid)),
                "lat": float(la), "lon": float(lo),
                "elev_mean": elev, "elev_min": elev - 50.0, "elev_max": elev + 80.0, "elev_std": 40.0,
                "slope_mean": 12.0, "slope_p90": 22.0, "steep_share": 0.1,
                "facing_east": 0.0, "facing_north": 0.0, "curvature": 0.0,
                "ridge_share": 0.2, "valley_share": 0.2, "tpi_5km": 20.0, "tpi_20km": 30.0,
                "relief_5km": 300.0, "flat_share": 0.3,
            })

    tables = {
        "single": pd.DataFrame(single_rows),
        "levels": pd.DataFrame(lv_rows),
        "extra": None,
        "static": pd.DataFrame({"chip_id": chips, "ground_m": 500.0}),
        "elev": pd.DataFrame({"chip_id": chips, "route_elev": 700.0}),
        "cells": pd.DataFrame(cell_rows),
        "land": None,
    }

    # Zero-residual ceiling & constant lift compact sub-models so terrain clearance drives A* directly.
    sub_models = {
        "sub_core60": {"features": ["wstar_rad"], "trees": [2.1]},
        "sub_ceiling": {"features": ["blh_m"], "trees": [0.0]},
        "sub_climb_prob": {"features": ["agl_in"], "trees": [0.4], "sigmoid": True},
    }

    res = RP.plan_astar_route(pts, start_utc, end_utc, tables, sub_models, glider_class="CCC")
    assert res is not None
    assert len(res["leg_paths"]) == 1  # skipped 0 km TAKEOFF == SSS cleanly
    assert res["nodes_expanded"] > 5
    assert res["corridor_cells"] > 50

    max_lon = max(pt[1] for pt in res["coordinates"])
    assert max_lon > 6.04, f"Expected A* to detour east around impassable wall, got max_lon={max_lon}"
    assert res["min_usable_m"] > 1000.0
    assert res["straight_min_usable_m"] < 0.0
    assert res["risk_cost_saved_min"] > 5.0


# ── 2. Leg-by-Leg Diagnostics, Crux Detection & Difficulty Index ─────────────

def test_leg_diagnostics_identifies_crux_and_same_takeoff_start():
    """Verify 0 km TAKEOFF==SSS leg alignment, crux identification, reasons, and difficulty scaling."""
    pts = [
        [45.00, 6.00, 400.0],    # TP0 TAKEOFF
        [45.00, 6.00, 2000.0],   # TP1 SSS (same coordinates -> 0 km!)
        [45.22, 6.00, 1000.0],   # TP2 North (~24.5 km) — easy tailwind & high ceiling
        [45.00, 6.00, 400.0],    # TP3 Goal (~24.5 km) — brutal headwind, low pass clearance, rain
    ]
    tp_names = ["Launch", "StartGate", "NorthRidge", "GoalField"]
    seg = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts], step_km=5.0)
    seg.insert(0, "task_key", "new")
    seg["has_route"] = True
    assert seg["leg_idx"].nunique() == 2

    lead = seg.copy()
    is_leg1 = lead["leg_idx"] == 1
    lead["seg_tail"] = np.where(is_leg1, -6.5, 4.0)
    lead["seg_cross"] = np.where(is_leg1, 2.0, 0.5)
    lead["wind_flt"] = np.where(is_leg1, 7.0, 4.2)
    lead["gust10"] = np.where(is_leg1, 12.0, 5.0)
    lead["rain_mmh"] = np.where(is_leg1, 1.4, 0.0)
    lead["seg_upslope"] = np.where(is_leg1, -2.5, 1.5)
    lead["time_lead"] = pd.Timestamp("2025-07-01 13:00:00")
    pack = lead.copy()
    pack["time_pack"] = pd.Timestamp("2025-07-01 14:00:00")

    n = len(lead)
    seg_preds = {
        "c60_lead": np.where(is_leg1, 0.9, 2.6),
        "c60_pack": np.where(is_leg1, 0.8, 2.3),
        "u_lead": np.where(is_leg1, 190.0, 1500.0),
        "u_pack": np.where(is_leg1, 170.0, 1400.0),
        "p_low_lead": np.where(is_leg1, 0.14, 0.55),
        "p_cruise_lead": np.where(is_leg1, 0.25, 0.68),
    }

    legs, diff_hard = RP.summarize_legs_and_difficulty(
        lead, pack, seg_preds, pts, goal_share=0.25, stopped_prob=0.35, mc_pack_margin_h=-0.8, tp_names=tp_names,
    )
    assert len(legs) == 2
    assert legs[0]["from_name"] == "StartGate" and legs[0]["to_name"] == "NorthRidge"
    assert legs[1]["from_name"] == "NorthRidge" and legs[1]["to_name"] == "GoalField"
    assert legs[1]["is_crux"] is True
    assert legs[0]["is_crux"] is False
    assert legs[1]["risk_score"] > legs[0]["risk_score"] + 40
    reasons_joined = " | ".join(legs[1]["reasons"])
    assert "Headwind" in reasons_joined
    assert "Tight pass clearance" in reasons_joined

    _, diff_easy = RP.summarize_legs_and_difficulty(
        lead, pack, seg_preds, pts, goal_share=0.85, stopped_prob=0.02, mc_pack_margin_h=1.2, tp_names=tp_names,
    )
    assert 0 <= diff_easy["score"] < diff_hard["score"] <= 100


# ── 3. End-to-End API `/predict` (A* + Legs) & `/alternatives` (ERA5 & Forecast) ─

def test_api_predict_with_astar_legs_and_alternatives_era5_and_forecast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "db"
    _build_synthetic_db(db)

    cmd = [sys.executable, str(ROOT / "scripts" / "task_model_v2.py"), str(db), "--folds", "4", "--thermal-rows", "500"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"task_model_v2.py failed:\n{proc.stderr}"

    web_dir = db / "web_data"
    web_dir.mkdir(parents=True, exist_ok=True)
    sites_df = pd.read_parquet(db / "sites.parquet")
    (web_dir / "sites.json").write_text(
        json.dumps([
            {"id": r.site_id, "name": r.name, "country": r.country, "lat": float(r.lat), "lon": float(r.lon)}
            for r in sites_df.itertuples(index=False)
        ]),
        encoding="utf-8",
    )

    # Create a rich synthetic `waypoints/s1.json` with 12 waypoints around s1 (45.0, 6.0).
    wp_dir = web_dir / "waypoints"
    wp_dir.mkdir(parents=True, exist_ok=True)
    wps = [
        ["LAUNCH", 45.00, 6.00, 1200],
        ["NORTH1", 45.16, 6.02, 1600],
        ["NORTH2", 45.28, 6.05, 1800],
        ["NORTHEAST", 45.22, 6.22, 1500],
        ["EAST1", 45.04, 6.24, 1400],
        ["EAST2", 45.08, 6.38, 1300],
        ["SOUTHEAST", 44.86, 6.20, 1100],
        ["SOUTH1", 44.84, 6.01, 900],
        ["WEST1", 45.02, 5.78, 1000],
        ["NORTHWEST", 45.20, 5.82, 1450],
        ["GOAL_VAL", 45.01, 6.05, 650],
        ["GOAL_FAR", 45.32, 6.18, 600],
    ]
    (wp_dir / "s1.json").write_text(
        json.dumps({
            "waypoints": wps,
            "tasks": {
                "hist_or": {"tps": [[0, 400, "TAKEOFF"], [0, 2000, "SSS"], [2, 1000, ""], [10, 400, ""]], "start": "12:00", "deadline": "16:00", "utc": 2.0},
                "hist_tri": {"tps": [[0, 400, "TAKEOFF"], [0, 2000, "SSS"], [1, 1000, ""], [4, 1000, ""], [10, 400, ""]], "start": "12:00", "deadline": "16:00", "utc": 2.0},
                "hist_dw": {"tps": [[0, 400, "TAKEOFF"], [0, 2000, "SSS"], [3, 1000, ""], [11, 400, ""]], "start": "12:00", "deadline": "16:00", "utc": 2.0},
            },
        }),
        encoding="utf-8",
    )

    EX2.export_all(db)
    app_mod.load_from(db, web_dir)

    s1_cards = json.loads((web_dir / "tasks" / "s1.json").read_text(encoding="utf-8"))
    card0 = next(c for c in s1_cards["tasks"] if len(c["route"]) >= 2 and c["pred_kmh"] is not None)
    tpl_route = [[p[0], p[1], p[2]] for p in card0["route"]]
    tp_names = ["Launch", "TurnNorth", "Goal"]

    # 1. ERA5 `/predict` returns legs, difficulty, and A* route while preserving exact template anchor.
    res_era = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        tp_names=tp_names,
        include_astar=True,
        ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert res_era["winner_kmh"] == pytest.approx(card0["pred_kmh"], abs=0.02)
    assert res_era["difficulty"] is not None and 0 <= res_era["difficulty"]["score"] <= 100
    assert len(res_era["legs"]) == 2
    assert res_era["legs"][0]["from_name"] == "Launch"
    assert res_era["astar_route"] is not None
    assert len(res_era["astar_route"]["coordinates"]) >= 2
    assert res_era["astar_route"]["total_km"] > 10.0

    # 2. Forecast `/predict` returns consensus legs, difficulty, and A* route alongside 3-model blend.
    FC._CACHE.clear()
    monkeypatch.setattr(FC, "MIN_REQUEST_GAP_S", 0.0)
    monkeypatch.setattr(FC, "_http_get_json", _build_mock_open_meteo_fetcher(set(), {}))
    tomorrow = str(FC.utc_today() + timedelta(days=1))

    res_fc = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        tp_names=tp_names,
        include_astar=True,
        ss_km=card0["km"],
        start_solar_h=12.5,
        window_h=4.0,
        weather=app_mod.WeatherSpec(source="forecast", date=tomorrow, models=["ecmwf_ifs", "gfs", "icon"]),
    ))
    assert len(res_fc["models"]) == 3
    assert res_fc["difficulty"] is not None
    assert len(res_fc["legs"]) == 2
    assert res_fc["astar_route"] is not None and res_fc["astar_route"]["nodes_expanded"] > 0

    # 3. `POST /alternatives` in ERA5 mode returns 3 diverse tasks and matches `/predict` on load.
    alt_era = app_mod.suggest_alternatives(app_mod.AlternativesRequest(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        tp_names=tp_names,
        goal_min=0.40,
        goal_max=0.70,
        shape="any",
        n_alternatives=3,
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert alt_era["candidates_evaluated"] >= 3
    assert len(alt_era["alternatives"]) == 3
    for a in alt_era["alternatives"]:
        assert len(a["turnpoints"]) >= 2
        assert a["ss_km"] > 10.0
        assert a["winner_h"] is not None and a["winner_h"] > 0
        assert 0.0 <= a["goal_share"] <= 1.0
        assert a["summary"]

    # Loading alternative #1 into `/predict` (ERA5) must yield identical speed & goal share.
    a0 = alt_era["alternatives"][0]
    a0_route = [[p["lat"], p["lon"], float(p["radius_m"])] for p in a0["turnpoints"]]
    recheck = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=a0_route,
        ss_km=a0["ss_km"],
        include_astar=False,
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert recheck["winner_kmh"] == pytest.approx(a0["winner_kmh"], abs=0.05)
    assert recheck["goal_share"] == pytest.approx(a0["goal_share"], abs=0.005)

    # 4. `POST /alternatives` in Forecast mode with shape filter (`out_and_return`) + custom client waypoints.
    alt_fc = app_mod.suggest_alternatives(app_mod.AlternativesRequest(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        tp_names=tp_names,
        start_solar_h=12.5,
        window_h=4.0,
        goal_min=0.35,
        goal_max=0.75,
        shape="out_and_return",
        n_alternatives=3,
        waypoints=[["CUSTOM_PEAK", 45.24, 6.12, 1750]],
        weather=app_mod.WeatherSpec(source="forecast", date=tomorrow, models=["ecmwf_ifs", "gfs"]),
    ))
    assert alt_fc["source"] == "forecast"
    assert len(alt_fc["alternatives"]) >= 1
    assert all(a["shape"] == "out_and_return" for a in alt_fc["alternatives"])
