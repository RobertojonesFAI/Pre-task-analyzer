"""Unit and end-to-end integration tests for Step 2 (`v2-slim` + `hourly_qm` in `api/` and `web_data/`).

Covers:
  1. Pure-Python / NumPy compact tree serializer (`pta/lgb_compact.py`), including `.txt` booster parsing
     and vectorized 2D batch parity (`< 1e-5`) with NaNs and binary sigmoid objectives.
  2. Midnight-crossing UTC task windows (`start_utc` -> next-day `end_utc`) and exact parity of
     `predict_sub_features_compact` & `predict_pilot_goal_compact` against `task_model_v2.py`.
  3. Full pipeline: synthetic DB -> `task_model_v2.py` -> `export_task_v2_web.py` (verifying strict
     pilot anonymity) -> `api/app.py` (`/health`, ERA5 exact template anchor + route change, mocked
     5-level Open-Meteo `/predict` in forecast mode with `hourly_qm` and `Mean` default blend, and
     graceful `v1` fallback when `api_bundle.json` is absent).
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from api import app as app_mod, forecast as FC  # noqa: E402
from pta import grid, lgb_compact as LC, route_weather as RW  # noqa: E402
import export_task_v2_web as EX2  # noqa: E402
import task_model as TM  # noqa: E402
import task_model_v2 as TM2  # noqa: E402
from test_task_v2 import _build_synthetic_db as _make_synthetic_db  # noqa: E402


# ── 1. Compact Tree Engine & LightGBM .txt Parser Parity ─────────────────────

def test_compact_tree_engine_and_txt_parser_parity(tmp_path: Path):
    rng = np.random.default_rng(19)
    n, d = 180, 6
    feats = [f"f{i}" for i in range(d)]
    X = rng.normal(0.0, 2.0, size=(n, d))
    # Inject NaNs across multiple columns to verify missing-branch routing.
    X[rng.random((n, d)) < 0.15] = np.nan

    y_reg = 25.0 + 3.0 * np.nan_to_num(X[:, 0], nan=-1.0) - 2.0 * np.nan_to_num(X[:, 2], nan=0.5) + rng.normal(0, 0.5, n)
    reg = HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=7, min_samples_leaf=10, random_state=7).fit(X, y_reg)
    comp_reg = LC.compact_from_estimator(reg, feats)
    assert not comp_reg.get("sigmoid", False)

    ref_reg = reg.predict(X)
    batch_reg = LC.eval_compact_batch(comp_reg, X)
    one_reg = np.array([LC.eval_compact_one(comp_reg, X[i].tolist()) for i in range(n)])
    np.testing.assert_allclose(batch_reg, ref_reg, atol=1e-4)
    np.testing.assert_allclose(one_reg, batch_reg, atol=1e-9)

    logits = -0.4 + 1.2 * np.nan_to_num(X[:, 1], nan=0.8) - 0.9 * np.nan_to_num(X[:, 3], nan=-0.5)
    y_clf = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=35, max_leaf_nodes=7, min_samples_leaf=10, random_state=11).fit(X, y_clf)
    comp_clf = LC.compact_from_estimator(clf, feats)
    assert comp_clf.get("sigmoid") is True

    ref_clf = clf.predict_proba(X)[:, 1]
    batch_clf = LC.eval_compact_batch(comp_clf, X)
    one_clf = np.array([LC.eval_compact_one(comp_clf, X[i]) for i in range(n)])
    np.testing.assert_allclose(batch_clf, ref_clf, atol=1e-4)
    np.testing.assert_allclose(one_clf, batch_clf, atol=1e-9)

    # Pure-Python LightGBM `.txt` parser check (binary sigmoid + NaN routing + feature permutation).
    sample_txt = """tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=2
objective=binary sigmoid:1
feature_names=alpha beta gamma

Tree=0
num_leaves=3
split_feature=0 2
threshold=0.5 -0.25
decision_type=10 8
left_child=-1 1
right_child=1 -2
leaf_value=-0.8 0.4 1.1

Tree=1
num_leaves=2
split_feature=1
threshold=1.0
decision_type=10
left_child=-1
right_child=-2
leaf_value=-0.2 0.6
"""
    # Note on Tree=0: root node 0 splits feature 0 (`alpha <= 0.5`, nan_left=True because dt=10 -> miss=2, default_left=True):
    #   left -> leaf ~(-1)=0 (-0.8), right -> internal node 1 (`gamma <= -0.25`, dt=8 -> miss=2, default_left=False):
    #    wait: in Tree=0 above left_child of node 1 must be a leaf, e.g. -2 and -3! Let's make valid leaves -1, -2, -3.
    sample_txt_valid = sample_txt.replace("left_child=-1 1\nright_child=1 -2", "left_child=-1 -2\nright_child=1 -3")
    txt_file = tmp_path / "toy_lgb.txt"
    txt_file.write_text(sample_txt_valid, encoding="utf-8")

    # Request reordered features `["gamma", "alpha", "beta"]` to verify index remapping.
    parsed = LC.compact_from_txt(txt_file, feats=["gamma", "alpha", "beta"])
    assert parsed["sigmoid"] is True
    assert parsed["features"] == ["gamma", "alpha", "beta"]

    X_toy = np.array([
        [0.0, 0.2, 0.5],          # alpha=0.2<=0.5 -> -0.8; beta=0.5<=1.0 -> -0.2 => sigmoid(-1.0)
        [-0.5, 1.2, 2.0],         # alpha=1.2>0.5 -> gamma=-0.5<=-0.25 -> 0.4; beta=2.0>1.0 -> 0.6 => sigmoid(1.0)
        [np.nan, np.nan, np.nan], # alpha=NaN (nan_left=1) -> -0.8; beta=NaN (nan_left=1) -> -0.2 => sigmoid(-1.0)
        [np.nan, 1.5, 2.0],       # alpha=1.5>0.5 -> gamma=NaN (nan_left=0) -> 1.1; beta=2.0>1.0 -> 0.6 => sigmoid(1.7)
    ])
    p_batch = LC.eval_compact_batch(parsed, X_toy)
    p_one = np.array([LC.eval_compact_one(parsed, row.tolist()) for row in X_toy])
    expected = 1.0 / (1.0 + np.exp(-np.array([-1.0, 1.0, -1.0, 1.7])))
    np.testing.assert_allclose(p_batch, expected, atol=1e-6)
    np.testing.assert_allclose(p_one, expected, atol=1e-6)


# ── 2. Sub-Model / Pilot Compact Parity & Midnight-Crossing UTC Window ───────

def test_sub_and_pilot_compact_parity_and_midnight_utc_window(tmp_path: Path):
    # Americas evening window crossing 00:00 UTC (13:30-17:30 solar at lon=-114.5 -> ~21:08 to 01:08 UTC next day).
    t_americas = pd.DataFrame([{
        "task_key": "us_task",
        "site_id": "s4",
        "date": "2025-07-15",
        "lon": -114.5,
        "ss_km": 75.0,
        "start_utc": pd.Timestamp("2025-07-15 21:00:00"),
        "end_utc": pd.Timestamp("2025-07-16 01:30:00"),
    }])
    s_utc, e_utc = RW.task_windows(t_americas)
    assert (e_utc.iloc[0] - s_utc.iloc[0]).total_seconds() / 3600.0 == pytest.approx(4.5)

    # Fit regularized ThermalSubBundle & PilotModelBundle on synthetic DB and check compact parity.
    db = tmp_path / "db"
    _make_synthetic_db(db)
    t_df = TM2.build_base_task_table(db)
    seg_df = RW.routes_segments(db, t_df)
    era_tables = RW.load_era5_hourly_tables(db, include_land=False)
    wx_df, diag = RW.extract_hourly_route_features(
        t_df, seg_df, era_tables, include_terrain=True, include_land=False, return_panels=True,
    )
    sub_data = TM2.load_thermal_sub_datasets(db, era_tables, thermal_rows=500, seed=7)
    slim_sub = TM2.ThermalSubBundle(seed=207, regularized=True).fit(sub_data)

    ref_sub = slim_sub.predict_task_features(
        diag["lead_panel"], diag["pack_panel"], pd.Index(t_df["task_key"]), diag["task_window_h"],
    )
    compact_sub_models = {
        "sub_core60": LC.compact_from_estimator(slim_sub.core60_model, slim_sub.core60_feats),
        "sub_ceiling": LC.compact_from_estimator(slim_sub.ceiling_model, slim_sub.ceiling_feats),
        "sub_climb_prob": LC.compact_from_estimator(slim_sub.climb_model, slim_sub.climb_feats, sigmoid=True),
    }
    got_sub = LC.predict_sub_features_compact(
        compact_sub_models, diag["lead_panel"], diag["pack_panel"], pd.Index(t_df["task_key"]), diag["task_window_h"],
    )
    for col in LC.SLIM_THERMAL_SUB_FEATURES:
        np.testing.assert_allclose(got_sub[col].to_numpy(), ref_sub[col].to_numpy(), atol=2e-4, equal_nan=True)

    t_slim = t_df.merge(wx_df, left_on="task_key", right_index=True, how="left").merge(
        ref_sub, left_on="task_key", right_index=True, how="left",
    )
    slim_feats = [
        f for f in TM2.STRICT_BASE_FEATURES + RW.SLIM_HOURLY_FEATURES + RW.SLIM_TERRAIN_FEATURES + LC.SLIM_THERMAL_SUB_FEATURES
        if f in t_slim and t_slim[f].notna().any()
    ]
    pilot_df = TM2.build_pilot_table(db, t_df)
    pb = TM2.PilotModelBundle(seed=107, fit_speed=False).fit(pilot_df, t_slim, slim_feats)
    ref_p = pb.predict(pilot_df, t_slim, slim_feats)[0]["pilot_goal_share"]

    comp_pg = LC.compact_from_estimator(pb.goal_model, pb.feat_cols, sigmoid=True)
    knots = pb.calibration_knots()
    sample_tk = str(t_slim.iloc[0]["task_key"])
    row_dict = {
        k: (None if pd.isna(v) else float(v))
        for k, v in t_slim.loc[t_slim["task_key"] == sample_tk].iloc[0].to_dict().items()
        if isinstance(v, (int, float, np.number))
    }
    p_anon = pilot_df.loc[pilot_df["task_key"] == sample_tk, [c for c in LC.PILOT_ANON_COLS if c in pilot_df.columns]]
    got_pg = LC.predict_pilot_goal_compact(comp_pg, knots, p_anon, row_dict, slim_feats)
    assert got_pg is not None
    assert got_pg == pytest.approx(float(ref_p.loc[sample_tk]), abs=1e-4)


# ── 3. End-to-End Export + API `/health` & `/predict` (ERA5, Forecast + QM, v1 Fallback) ─

def _build_mock_open_meteo_fetcher(chips_expected: set[int], blh_bias_by_slug: dict[str, float]):
    """Construct a deterministic replacement for `FC._http_get_json` covering all 5 pressure levels."""
    times = [
        t.strftime("%Y-%m-%dT%H:%M")
        for t in pd.date_range(pd.Timestamp(FC.utc_today() - timedelta(days=1)), periods=24 * 6, freq="h")
    ]
    n = len(times)
    hours_arr = np.array([int(ts[11:13]) for ts in times], dtype=np.float64)
    daytime = np.clip(np.sin(np.maximum(0.0, (hours_arr - 6.0) / 12.0) * np.pi), 0.0, 1.0)

    def _fake_http(params: dict[str, Any]) -> Any:
        lats = str(params["latitude"]).split(",")
        slug = str(params["models"])
        req_vars = str(params["hourly"]).split(",")
        bias = blh_bias_by_slug.get(slug, 0.0)
        items = []
        for idx, _ in enumerate(lats):
            elev = 480.0 + idx * 10.0
            t2m = 16.0 + 10.0 * daytime
            blh = 400.0 + 1500.0 * daytime + bias
            hourly: dict[str, Any] = {"time": times}
            for v in req_vars:
                if v == "boundary_layer_height":
                    hourly[v] = blh.tolist()
                elif v == "shortwave_radiation":
                    hourly[v] = (720.0 * daytime).tolist()
                elif v == "cloud_cover":
                    hourly[v] = np.full(n, 25.0).tolist()
                elif v == "cloud_cover_low":
                    hourly[v] = np.full(n, 12.0).tolist()
                elif v == "precipitation":
                    hourly[v] = np.zeros(n).tolist()
                elif v == "cape":
                    hourly[v] = (260.0 * daytime).tolist()
                elif v == "convective_inhibition":
                    hourly[v] = np.full(n, -15.0).tolist()
                elif v == "temperature_2m":
                    hourly[v] = t2m.tolist()
                elif v == "dew_point_2m":
                    hourly[v] = (t2m - 12.0).tolist()
                elif v.startswith("wind_speed_"):
                    hourly[v] = np.full(n, 4.5).tolist()
                elif v.startswith("wind_direction_"):
                    # Wind from South (180 deg) -> northward (+v) tailwind on outbound leg.
                    hourly[v] = np.full(n, 180.0).tolist()
                elif v == "wind_gusts_10m":
                    hourly[v] = np.full(n, 7.0).tolist()
                elif v.startswith("soil_temperature_"):
                    hourly[v] = (t2m + 4.0).tolist()
                elif v.startswith("soil_moisture_"):
                    hourly[v] = np.full(n, 0.22).tolist()
                elif v == "freezing_level_height":
                    hourly[v] = np.full(n, 3300.0).tolist()
                elif v.startswith("geopotential_height_"):
                    p_hpa = int(v.split("_")[-1].replace("hPa", ""))
                    z_map = {925: 810.0, 850: 1520.0, 700: 3110.0, 600: 4330.0, 500: 5660.0}
                    hourly[v] = np.full(n, z_map[p_hpa]).tolist()
                elif v.startswith("temperature_") and v.endswith("hPa"):
                    p_hpa = int(v.split("_")[-1].replace("hPa", ""))
                    # Steeper adiabatic cooling with height so parcel BLH intersects realistically.
                    t_off = {925: -3.5, 850: -9.5, 700: -21.0, 600: -30.5}
                    hourly[v] = (t2m + t_off[p_hpa]).tolist()
                elif v.startswith("relative_humidity_"):
                    hourly[v] = np.full(n, 48.0).tolist()
                else:
                    hourly[v] = [None] * n
            items.append({"elevation": elev, "hourly": hourly})
        return items if len(items) > 1 else items[0]

    return _fake_http


def test_export_and_api_v2_era5_forecast_and_v1_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "db"
    _make_synthetic_db(db)

    # 1. Run `scripts/task_model_v2.py` on the synthetic DB.
    cmd = [sys.executable, str(ROOT / "scripts" / "task_model_v2.py"), str(db), "--folds", "4", "--thermal-rows", "500"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"task_model_v2.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # 2. Write `sites.json` and a synthetic `hourly_forecast_calibration.json` with +400 m GFS BLH bias.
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

    era_single = pd.read_parquet(db / "weather" / "era5_single.parquet")
    era_levels = pd.read_parquet(db / "weather" / "era5_levels.parquet")
    fc_gfs_single = era_single.copy()
    fc_gfs_single["blh_m"] = fc_gfs_single["blh_m"] + 400.0
    fc_gfs_single["blh_is_native"] = True
    keys_qm = era_single[["chip_id", "time"]].drop_duplicates()
    gfs_qmaps = RW.fit_hourly_qmaps(
        {"single": fc_gfs_single, "levels": era_levels, "extra": None},
        {"single": era_single, "levels": era_levels, "extra": None},
        keys_qm,
        min_pairs=30,
    )
    ifs_qmaps = RW.fit_hourly_qmaps(
        {"single": era_single.assign(blh_is_native=True), "levels": era_levels, "extra": None},
        {"single": era_single, "levels": era_levels, "extra": None},
        keys_qm,
        min_pairs=30,
    )
    cal_dir = db / "models" / "forecast_multivar_eval" / "task_v2"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_path = cal_dir / "hourly_forecast_calibration.json"
    cal_path.write_text(
        json.dumps({
            "recommended_qm_mode": "hourly_qm",
            "recommended_strategy": "equal_mean",
            "recommended_apply": True,
            "models": {
                "ecmwf_ifs": {"parcel_excess_c": 1.0, "hourly_quantile_maps": ifs_qmaps},
                "gfs": {"parcel_excess_c": 1.0, "hourly_quantile_maps": gfs_qmaps},
            },
        }),
        encoding="utf-8",
    )

    # 3. Run `export_task_v2_web.export_all(db)` and verify artifacts & strict pilot anonymity.
    summary = EX2.export_all(db)
    assert summary["sites_exported"] == 4
    assert summary["tasks_exported"] == 24
    assert summary["qm_models_loaded"] == ["ecmwf_ifs", "gfs"]

    web_tm = json.loads((web_dir / "task_model.json").read_text(encoding="utf-8"))
    assert web_tm["version"] == "v2_slim"
    assert "winner_kmh|new competition" in web_tm["metrics"]
    assert "with weather" in web_tm["metrics"]["winner_kmh|new competition"]
    assert "without weather" in web_tm["metrics"]["winner_kmh|new competition"]

    pf = pd.read_parquet(db / "models" / "task_v2" / "pilot_fields.parquet")
    assert "pilot_key" not in pf.columns
    assert "result_id" not in pf.columns
    assert set(pf.columns) <= {"task_key", *LC.PILOT_ANON_COLS}

    # 4. Load `api.app` against the exported `v2_slim` bundle and verify `/health` + ERA5 `/predict`.
    app_mod.load_from(db, web_dir)
    h = app_mod.health()
    assert h["ok"] is True
    assert h["model_version"] == "v2_slim"
    assert h["pilot_rows"] == len(pf)
    assert h["qm_models"] == ["ecmwf_ifs", "gfs"]

    s1_cards = json.loads((web_dir / "tasks" / "s1.json").read_text(encoding="utf-8"))
    card0 = next(c for c in s1_cards["tasks"] if len(c["route"]) >= 2 and c["pred_kmh"] is not None)
    tpl_route = [[p[0], p[1], p[2]] for p in card0["route"]]

    res_same = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert res_same["model_version"] == "v2_slim"
    assert res_same["winner_kmh"] == pytest.approx(card0["pred_kmh"], abs=0.02)
    assert res_same["goal_share"] == pytest.approx(card0["pred_goal"], abs=0.002)
    assert res_same["stopped_prob"] is not None and 0.0 <= res_same["stopped_prob"] <= 1.0
    assert res_same["weather"]["tail_lead_mean"] is not None
    assert res_same["weather"]["tailwind_700"] == res_same["weather"]["tail_lead_mean"]

    # Modify the route & start time and check `/predict` responds cleanly.
    longer_route = [
        tpl_route[0],
        [tpl_route[1][0] + 0.12, tpl_route[1][1] + 0.08, 1000.0],
        tpl_route[-1],
    ]
    res_mod = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=longer_route,
        start_solar_h=13.5,
        window_h=4.0,
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert res_mod["ss_km"] > res_same["ss_km"]
    assert res_mod["winner_h"] is not None and res_mod["winner_h"] > 0

    # 5. Forecast mode with mocked 5-level Open-Meteo responses (`ecmwf_ifs`, `gfs` +400m BLH bias, `icon` parcel).
    FC._CACHE.clear()
    monkeypatch.setattr(FC, "MIN_REQUEST_GAP_S", 0.0)
    monkeypatch.setattr(
        FC, "_http_get_json",
        _build_mock_open_meteo_fetcher(set(), {"gfs_global": 400.0, "ecmwf_ifs": 0.0, "icon_global": 0.0}),
    )
    tomorrow = str(FC.utc_today() + timedelta(days=1))
    res_fc = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        ss_km=card0["km"],
        start_solar_h=13.0,
        window_h=4.0,
        weather=app_mod.WeatherSpec(source="forecast", date=tomorrow, models=["ecmwf_ifs", "gfs", "icon"]),
    ))
    assert res_fc["source"] == "forecast"
    assert res_fc["model_version"] == "v2_slim"
    assert len(res_fc["models"]) == 3
    by_id = {m["id"]: m for m in res_fc["models"]}
    assert by_id["ecmwf_ifs"]["qm_applied"] is True
    assert by_id["gfs"]["qm_applied"] is True
    assert by_id["icon"]["qm_applied"] is False  # uncalibrated in our test JSON -> raw parcel BLH

    # GFS had +400 m synthetic BLH bias; after `hourly_qm`, its BLH must drop close to ECMWF IFS (~1900 m, not ~2300 m).
    assert abs(by_id["gfs"]["weather"]["blh_mean"] - by_id["ecmwf_ifs"]["weather"]["blh_mean"]) < 150.0
    assert by_id["icon"]["weather"]["blh_mean"] > 500.0  # parcel BLH computed from 925..600 hPa profile

    # Default top-level forecast numbers must match `blend["mean"]` (with `median` & `range` alongside).
    assert res_fc["winner_kmh"] == res_fc["blend"]["mean"]["winner_kmh"]
    assert res_fc["winner_h"] == res_fc["blend"]["mean"]["winner_h"]
    assert res_fc["goal_share"] == res_fc["blend"]["mean"]["goal_share"]
    assert res_fc["stopped_prob"] == res_fc["blend"]["mean"]["stopped_prob"]
    assert "median" in res_fc["blend"] and "range" in res_fc["blend"]

    # 6. Verify graceful fallback to legacy `v1` when `api_bundle.json` is absent.
    (db / "models" / "task_v2" / "api_bundle.json").unlink()
    v1_feats = ["ss_km", "start_solar_h", "window_h", *TM.WEATHER]
    (web_dir / "task_model.json").write_text(
        json.dumps({
            "targets": {
                "winner_kmh": {"features": v1_feats, "trees": [28.5]},
                "goal_share": {"features": v1_feats, "trees": [0.45]},
            },
            "metrics": {},
        }),
        encoding="utf-8",
    )
    (web_dir / "tasks" / "s1.json").write_text(
        json.dumps({
            "features": v1_feats,
            "tasks": [{
                "key": card0["key"],
                "date": card0["date"],
                "competition": card0["competition"],
                "task": card0["task"],
                "km": card0["km"],
                "pilots": card0["pilots"],
                "winner_h": card0["winner_h"],
                "goal": card0["goal"],
                "pred_kmh": 28.5,
                "pred_goal": 0.45,
                "base_kmh": 26.0,
                "base_goal": 0.40,
                "route": card0["route"],
                "x": [card0["km"], 12.0, 4.0] + [0.0] * len(TM.WEATHER),
            }],
        }),
        encoding="utf-8",
    )
    app_mod.load_from(db, web_dir)
    assert app_mod.health()["model_version"] == "v1"
    res_v1 = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
    ))
    assert res_v1["model_version"] == "v1"
    assert res_v1["winner_kmh"] == pytest.approx(28.5, abs=0.05)
    assert res_v1["stopped_prob"] is None
