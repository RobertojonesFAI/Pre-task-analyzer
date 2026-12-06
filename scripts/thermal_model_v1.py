#!/usr/bin/env python3
"""Thermal Model v1 & Landout Risk Model (`P(landout | agl_in, cell, wx)`).

Upgrades Thermal Model v0 (`scripts/thermal_model.py`, AUC 0.671, climb R² 0.095) with:
  1. Hourly (1 h) ERA5 pressure levels (`pta/route_weather.py`) instead of 3-hourly rounding.
  2. 1 km cast-shadow horizon angles (`hor_n..hor_nw`), sky-view factor (`sky_view_factor`),
     distance to nearest ridge (`dist_ridge_km`), and shaded slope insolation (`pta/terrain.py`).
  3. Upwind thermal trigger-point terrain & insolation features traced along flight wind.
  4. Strictly causal gaggle indicator (`gaggle_n_prev5m`: distinct other pilots circling nearby
     within `[t_in - 300 s, t_in)`), evaluated both live and zeroed (`gaggle = 0`) for physical skill.
  5. Searching-only crossing filter (`agl_in <= 600 m` or `agl_in_frac <= 0.55`) and cell-hour
     aggregated verification, with site-balanced weights and 5-fold site-grouped CV.
  6. 0.1-deg `era5_land` ablation isolated from the `forecast_compat` model used for live serving.
  7. Dedicated `truth_climb_groups` (`core60_p75_ms`) and `truth_ceiling` (`ceiling_p90_asl`) heads.
  8. Calibrated Landout Risk Model (`P(landout | agl_in, cell, wx)`) from `landings.parquet` +
     `crossings.parquet`, with in-fold isotonic calibration and compact pure-NumPy tree export
     (`compact_thermal_v1.json`) directly consumable by `api/app.py` and `pta/route_planner.py`.

Writes `DB/models/thermal_v1/`:
    metrics.json, ablation.csv, paired_bootstrap.csv, importance.csv, cells.parquet,
    models/*.txt, compact_thermal_v1.json

    python3 scripts/thermal_model_v1.py /content/drive/MyDrive/IGCS/database --max-rows 4000000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pta import grid, lgb_compact as LC, route_weather as RW, terrain  # noqa: E402
import thermal_model as TV0  # noqa: E402

CLIMB_S = 30
MIN_CROSS_S = 20
GAGGLE_WINDOW_S = 300.0
BOOTSTRAP_ITERS = 1000

TERRAIN_BASE = [
    "elev_mean", "elev_std", "slope_mean", "slope_p90", "steep_share",
    "facing_east", "facing_north", "curvature", "ridge_share", "valley_share",
    "tpi_5km", "tpi_20km", "relief_5km", "flat_share",
]
TERRAIN_V1_EXTRA = ["sky_view_factor", "dist_ridge_km"]
UPWIND_FEATURES = ["trig_elev_diff_m", "trig_tpi_5km", "trig_ridge_share", "trig_sun_shaded"]
SUN_V0 = ["sun_elev", "solar_hour", "sun_direct", "sun_energy"]
SUN_V1 = ["sun_elev", "solar_hour", "sun_direct_shaded", "sun_energy_shaded", "effective_solar_wm2"]
WX_FC_COMPAT = [
    "blh_m", "cloud_base_m", "cape", "cin", "sunshine_wm2", "cloud_total", "cloud_low",
    "t2m_c", "spread_c", "wind10", "wind100", "wind_flt", "gust10", "rain_mmh",
    "upslope100", "upslope_flt", "usable_m", "agl_in_frac", "cloud_base_above_m",
    "skin_minus_air_c", "soil_moisture", "freezing_level_m",
    "lapse_850_700", "lapse_700_500", "rh_850", "rh_700", "wind_700", "shear_700", "shear_sfc_flt",
    "wstar_rad",
]
WX_ERA5_EXTRA = ["sensible_heat_wm2", "latent_heat_wm2", "albedo", "snow_depth_m", "water_vapour_kgm2", "conv_rain_mmh"]
LAND_V1 = ["land_sensible_heat", "land_sunshine", "land_skin_minus_air", "land_soil_moisture", "land_albedo", "land_snow_cover"]

V1_CLIMB_FC_FEATURES = ["agl_in"] + TERRAIN_BASE + TERRAIN_V1_EXTRA + UPWIND_FEATURES + SUN_V1 + WX_FC_COMPAT
V1_CLIMB_GAGGLE_FEATURES = V1_CLIMB_FC_FEATURES + ["gaggle_n_prev5m"]
V1_CLIMB_FULL_FEATURES = V1_CLIMB_FC_FEATURES + WX_ERA5_EXTRA + LAND_V1

LANDOUT_FC_FEATURES = [
    "agl_in", "agl_in_frac", "usable_m", "cloud_base_above_m", "p_climb_v1",
    "elev_mean", "elev_std", "slope_mean", "steep_share", "ridge_share", "valley_share",
    "tpi_5km", "tpi_20km", "relief_5km", "flat_share", "sky_view_factor", "dist_ridge_km",
    "sun_elev", "solar_hour", "sun_direct_shaded", "effective_solar_wm2",
    "wind10", "wind100", "wind_flt", "gust10", "upslope_flt", "shear_sfc_flt",
    "rain_mmh", "cloud_total", "cape", "cin", "wstar_rad",
]
LANDOUT_FULL_FEATURES = LANDOUT_FC_FEATURES + LAND_V1


def log(msg: str) -> None:
    print(msg, flush=True)


def _make_clf(n_rounds: int, seed: int, min_child: int = 120):
    try:
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=n_rounds, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=3.0,
            random_state=seed, verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=min(n_rounds, 200), learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=min(min_child, 40), l2_regularization=3.0, random_state=seed,
        )


def _make_reg(n_rounds: int, seed: int, min_child: int = 40):
    try:
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=n_rounds, learning_rate=0.04, num_leaves=31, min_child_samples=min_child,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=3.0,
            random_state=seed, verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=min(n_rounds, 200), learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=min(min_child, 20), l2_regularization=3.0, random_state=seed,
        )


def _fit_safe(model, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None):
    """Fit LightGBM (or sklearn HistGB fallback, guarding against all-NaN columns in small sub-folds)."""
    X_use = X
    if not hasattr(model, "booster_") and "HistGradientBoosting" in type(model).__name__:
        all_na = [c for c in X.columns if X[c].isna().all()]
        if all_na:
            X_use = X.copy()
            for c in all_na:
                X_use[c] = 0.0
    if sample_weight is not None:
        return model.fit(X_use, y, sample_weight=sample_weight)
    return model.fit(X_use, y)


def _site_balanced_weights(site_ids: pd.Series) -> np.ndarray:
    """Inverse square-root site frequency weights normalized to mean 1.0."""
    cnts = site_ids.map(site_ids.value_counts()).to_numpy(dtype=np.float64)
    w = 1.0 / np.sqrt(np.maximum(cnts, 1.0))
    return (w / np.mean(w)).astype(np.float32)


def _binary_scores(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray | None = None) -> dict[str, float]:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_i = np.asarray(y, dtype=np.int32)
    base = float(np.average(y_i, weights=sample_weight)) if sample_weight is not None else float(np.mean(y_i))
    base = min(max(base, 1e-6), 1.0 - 1e-6)
    ll = float(log_loss(y_i, p_c, sample_weight=sample_weight, labels=[0, 1]))
    ll_b = float(log_loss(y_i, np.full(len(y_i), base), sample_weight=sample_weight, labels=[0, 1]))
    auc = float(roc_auc_score(y_i, p_c, sample_weight=sample_weight)) if len(np.unique(y_i)) == 2 else float("nan")
    brier = float(brier_score_loss(y_i, p_c, sample_weight=sample_weight))
    return {
        "auc": round(auc, 4) if math.isfinite(auc) else None,
        "log_loss": round(ll, 5),
        "log_loss_skill": round(1.0 - ll / max(ll_b, 1e-9), 4),
        "brier": round(brier, 5),
        "base_rate": round(base, 5),
    }


def _site_paired_bootstrap(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    site_ids: np.ndarray,
    n_iter: int = BOOTSTRAP_ITERS,
    seed: int = 7,
) -> dict[str, Any]:
    """Site-clustered paired bootstrap of `mean(loss_a - loss_b)` (negative = A better)."""
    diff = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    ok = np.isfinite(diff)
    d = diff[ok]
    s = np.asarray(site_ids)[ok]
    uniq, inv = np.unique(s, return_inverse=True)
    n_s = len(uniq)
    if n_s < 2 or len(d) < 5:
        return {"n": int(len(d)), "sites": int(n_s), "diff": None, "ci95": None, "significant": False}

    s_sum = np.bincount(inv, weights=d, minlength=n_s)
    s_cnt = np.bincount(inv, minlength=n_s).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_s, size=(n_iter, n_s))
    boot = s_sum[draws].sum(axis=1) / np.maximum(s_cnt[draws].sum(axis=1), 1.0)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "n": int(len(d)),
        "sites": int(n_s),
        "diff": round(float(np.mean(d)), 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


# ── Strictly Causal Gaggle Feature ───────────────────────────────────────────

def compute_causal_gaggle(
    cx_all: pd.DataFrame,
    target_idx: np.ndarray | None = None,
    window_s: float = GAGGLE_WINDOW_S,
) -> np.ndarray:
    """Count distinct *other* flights circling (`circling_s >= 30`) in the same 1 km cell or its
    8 Moore neighbors strictly BEFORE each crossing's arrival time (`[t_in - window_s, t_in)`).

    Zero future leakage: events at `t >= t_in` or from the same `track_id` are strictly excluded.
    """
    n_all = len(cx_all)
    if target_idx is None:
        target_idx = np.arange(n_all, dtype=np.int64)
    out = np.zeros(len(target_idx), dtype=np.float32)
    if not len(target_idx) or not n_all:
        return out

    circ_col = "circling_s" if "circling_s" in cx_all.columns else "climbing_s"
    is_circ = cx_all[circ_col].fillna(0.0).to_numpy(dtype=np.float64) >= CLIMB_S
    if not is_circ.any():
        return out

    t_in_all = cx_all["t_in"].to_numpy(dtype=np.float64)
    cid_all = cx_all["cell_id"].to_numpy(dtype=np.int64)
    tk_all = cx_all["task_key"].astype(str).to_numpy()
    tr_all = cx_all["track_id"].astype(str).to_numpy()

    # Map global row index -> position in `target_idx`.
    pos_map = pd.Series(np.arange(len(target_idx), dtype=np.int64), index=target_idx)
    target_tks = set(tk_all[target_idx])

    # Group circling events and query rows by task_key.
    circ_rows = np.flatnonzero(is_circ)
    circ_by_tk: dict[str, list[int]] = {}
    for r in circ_rows:
        tk = tk_all[r]
        if tk in target_tks:
            circ_by_tk.setdefault(tk, []).append(int(r))

    query_by_tk: dict[str, list[int]] = {}
    for r in target_idx:
        tk = tk_all[r]
        if tk in circ_by_tk:
            query_by_tk.setdefault(tk, []).append(int(r))

    nbr_offsets = (
        (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
    )

    for tk, q_list in query_by_tk.items():
        c_list = circ_by_tk[tk]
        # Build neighbor index: cell_id -> sorted list of (t_in, track_id)
        cell_events: dict[int, list[tuple[float, str]]] = {}
        for r in c_list:
            c0 = int(cid_all[r])
            row0, col0 = divmod(c0, grid.CELL_COLS)
            ev = (float(t_in_all[r]), tr_all[r])
            for dr, dc in nbr_offsets:
                nc = (row0 + dr) * grid.CELL_COLS + ((col0 + dc) % grid.CELL_COLS)
                cell_events.setdefault(nc, []).append(ev)

        # Sort events per cell once for O(log k) bisect lookups.
        cell_times: dict[int, tuple[np.ndarray, list[str]]] = {}
        for nc, evs in cell_events.items():
            evs.sort(key=lambda x: x[0])
            cell_times[nc] = (
                np.array([x[0] for x in evs], dtype=np.float64),
                [x[1] for x in evs],
            )

        for r in q_list:
            nc = int(cid_all[r])
            rec = cell_times.get(nc)
            if rec is None:
                continue
            ts_arr, trs = rec
            t_q = float(t_in_all[r])
            lo = int(np.searchsorted(ts_arr, t_q - window_s, side="left"))
            hi = int(np.searchsorted(ts_arr, t_q, side="left"))  # strictly `< t_q`
            if hi <= lo:
                continue
            self_tr = tr_all[r]
            others = {trs[k] for k in range(lo, hi) if trs[k] != self_tr}
            out[int(pos_map.loc[r])] = float(len(others))
    return out


# ── Feature & Label Assembly ─────────────────────────────────────────────────

def build_crossing_dataset(
    db: Path,
    max_rows: int = 4_000_000,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load crossings + causal gaggle + landout labels + 1 km horizons/shaded sun + 1 h ERA5 +
    0.1-deg ERA5-Land + upwind trigger terrain. Returns `(cx, cells_with_horizons)`."""
    import pyarrow.parquet as pq

    cx_schema = set(pq.ParquetFile(db / "crossings.parquet").schema.names)
    want_cx = [c for c in ("track_id", "task_key", "cell_id", "t_in", "duration_s", "agl_in",
                           "circling_s", "climbing_s", "mean_vz_climbing") if c in cx_schema]
    cx_raw = pd.read_parquet(db / "crossings.parquet", columns=want_cx)
    n_all = len(cx_raw)

    checks = pd.read_parquet(db / "flight_checks.parquet", columns=["track_id", "is_drive"])
    drives = set(checks.loc[checks["is_drive"].fillna(False).astype(bool), "track_id"])
    valid_mask = (cx_raw["duration_s"] >= MIN_CROSS_S) & cx_raw["agl_in"].notna() & ~cx_raw["track_id"].isin(drives)
    cx_valid = cx_raw.loc[valid_mask].reset_index(drop=True)

    # Identify exact landout crossings BEFORE subsampling so every landout event is preserved accurately.
    landout_flag = np.zeros(len(cx_valid), dtype=np.int8)
    has_landings = (db / "landings.parquet").exists()
    if has_landings:
        ld = pd.read_parquet(db / "landings.parquet")
        if "is_drive" in ld:
            ld = ld[~ld["is_drive"].fillna(False).astype(bool)]
        if "result_id" in ld and (db / "results.parquet").exists():
            res = pd.read_parquet(db / "results.parquet", columns=["result_id", "status"])
            ld = ld.merge(res, on="result_id", how="left")
            ld_lo = ld[ld["status"] == "lo"]
            if len(ld_lo):
                ld = ld_lo
        if len(ld) and "track_id" in ld:
            lo_tracks = set(ld["track_id"].astype(str))
            # Mark the final crossing (largest t_in) of each landed-out flight.
            in_lo = cx_valid["track_id"].astype(str).isin(lo_tracks)
            if in_lo.any():
                last_idx = cx_valid.loc[in_lo].groupby("track_id")["t_in"].idxmax().to_numpy(dtype=np.int64)
                landout_flag[last_idx] = 1
    cx_valid["landout"] = landout_flag

    # Sample crossings (stratified to keep all landouts when subsampling massive 18.6 M table).
    if max_rows and len(cx_valid) > max_rows:
        lo_pos = np.flatnonzero(cx_valid["landout"].to_numpy() == 1)
        non_pos = np.flatnonzero(cx_valid["landout"].to_numpy() == 0)
        rng = np.random.default_rng(seed)
        keep_non = rng.choice(non_pos, size=max(0, max_rows - len(lo_pos)), replace=False)
        sample_idx = np.sort(np.concatenate([lo_pos, keep_non]))
    else:
        sample_idx = np.arange(len(cx_valid), dtype=np.int64)

    # Compute strictly causal gaggle on full valid task crossings BEFORE slicing to `sample_idx`.
    t_g0 = time.time()
    gaggle_vals = compute_causal_gaggle(cx_valid, target_idx=sample_idx, window_s=GAGGLE_WINDOW_S)
    cx = cx_valid.iloc[sample_idx].copy().reset_index(drop=True)
    cx["gaggle_n_prev5m"] = gaggle_vals
    log(f"crossings: {n_all:,} total -> {len(cx):,} used, landouts={int(cx['landout'].sum()):,}, "
        f"gaggle>0={(cx['gaggle_n_prev5m'] > 0).mean():.1%} ({time.time() - t_g0:.1f} s)")

    tasks = pd.read_parquet(db / "tasks.parquet", columns=["task_key", "event_key", "date"])
    sites = pd.read_parquet(db / "event_sites.parquet", columns=["event_key", "site_id"])
    tasks = tasks.merge(sites, on="event_key", how="left")
    tasks["date"] = pd.to_datetime(tasks["date"], errors="coerce")
    cx = cx.merge(tasks[["task_key", "event_key", "date", "site_id"]], on="task_key", how="inner")
    cx = cx.dropna(subset=["date", "site_id"]).reset_index(drop=True)
    cx["time"] = cx["date"] + pd.to_timedelta(cx["t_in"], unit="s")
    cx["hour"] = cx["time"].dt.round("h")
    cx["climb"] = (cx["climbing_s"] >= CLIMB_S).astype("int8")
    cx["chip_id"] = grid.chip_of_cell(cx["cell_id"].to_numpy())

    # Load 1 km cells (with a halo around crossed chips so horizon ray-casting sees neighbouring peaks).
    cell_schema = set(pq.ParquetFile(db / "cells.parquet").schema.names)
    sun_cols = [c for c in cell_schema if c.startswith("sun_")]
    want_cells = ["cell_id", "chip_id", "lat", "lon", "elev_max"] + [c for c in TERRAIN_BASE if c in cell_schema] + sun_cols
    want_cells = list(dict.fromkeys(c for c in want_cells if c in cell_schema))
    cells_all = pd.read_parquet(db / "cells.parquet", columns=want_cells)

    used_chips = set(int(x) for x in cx["chip_id"].unique())
    # Include immediate 1-chip neighbors for horizon ray casting (~27 km margin > 15 km max_dist_km).
    halo_chips: set[int] = set()
    for ch in used_chips:
        cr, cc = divmod(ch, grid.CHIP_COLS)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                halo_chips.add((cr + dr) * grid.CHIP_COLS + ((cc + dc) % grid.CHIP_COLS))
    cells_sub = cells_all[cells_all["chip_id"].isin(halo_chips)].drop_duplicates("cell_id").reset_index(drop=True)
    hor_df = terrain.cell_horizons(cells_sub, max_dist_km=15.0)
    cells_hor = cells_sub.merge(hor_df, on="cell_id", how="left")

    # Join terrain + horizon features onto crossings.
    join_c = [c for c in cells_hor.columns if c not in ("chip_id", "elev_max")]
    cx = cx.merge(cells_hor[join_c], on="cell_id", how="inner")

    # Unshaded + shaded solar insolation (instantaneous and 10 h trapezoidal accumulation).
    lat = cx["lat"].to_numpy(dtype=np.float64)
    lon = cx["lon"].to_numpy(dtype=np.float64)
    t_arr = cx["time"].to_numpy("datetime64[s]")
    az, el = terrain.sun_position(lat, lon, t_arr)
    cx["sun_elev"] = el.astype(np.float32)
    cx["solar_hour"] = (((t_arr.astype(np.int64) % 86400) / 3600.0 + lon / 15.0) % 24.0).astype(np.float32)
    cx["sun_direct"] = terrain.sun_on_cell(cx, az, el).astype(np.float32)
    cx["sun_direct_shaded"] = terrain.sun_on_cell_shaded(cx, az, el).astype(np.float32)

    en_un = np.zeros(len(cx), dtype=np.float64)
    en_sh = np.zeros(len(cx), dtype=np.float64)
    for k_h in (0, 2, 4, 6, 8, 10):
        a_k, e_k = terrain.sun_position(lat, lon, t_arr - np.timedelta64(3600 * k_h, "s"))
        w_k = 1.0 if k_h in (0, 10) else 2.0
        en_un += terrain.sun_on_cell(cx, a_k, e_k) * w_k
        en_sh += terrain.sun_on_cell_shaded(cx, a_k, e_k) * w_k
    cx["sun_energy"] = en_un.astype(np.float32)
    cx["sun_energy_shaded"] = en_sh.astype(np.float32)

    # Weather: 1 h ERA5 single, 1 h ERA5 levels (with linear fallback), extra, static, and 0.1-deg land.
    w_dir = db / "weather"
    cx, _ = TV0._join(cx, w_dir / "era5_single.parquet", TV0.SINGLE, "hour")
    cx, _ = TV0._join(
        cx, w_dir / "era5_extra.parquet",
        ["skin_temp_c", "soil_moisture", "albedo", "snow_depth_m", "water_vapour_kgm2", "freezing_level_m", "conv_rain_mmh"],
        "hour",
    )
    cx, has_static = TV0._join(cx, w_dir / "era5_static.parquet", ["ground_m"])

    # Hourly (1 h) pressure levels aligned cleanly via `RW._align_levels_hourly` + 3 h baseline columns for v0 ablation.
    lv_path = w_dir / "era5_levels.parquet"
    if lv_path.exists():
        lv_names = set(pq.ParquetFile(lv_path).schema.names)
        lv_want = ["chip_id", "time"] + [c for c in RW.LEVEL_COLS if c in lv_names]
        lv_df = pd.read_parquet(lv_path, columns=lv_want)
        lv_df = lv_df[lv_df["chip_id"].isin(used_chips)].copy()
        ct_keys = cx[["chip_id", "hour"]].drop_duplicates().rename(columns={"hour": "time"})
        lv_1h, native_share = RW.align_levels_hourly(ct_keys, lv_df)
        lv_1h = lv_1h.rename(columns={"time": "hour"})
        cx = cx.merge(lv_1h, on=["chip_id", "hour"], how="left")
        log(f"  era5_levels 1 h aligned (native_1h_share={native_share:.1%})")

        # Keep 3-hourly level baseline features only for exact v0 comparison in ablation.
        cx["hour3"] = cx["hour"].dt.round("3h")
        lv3_want = [c for c in ("t_850", "t_700", "t_500", "z_850", "z_700", "z_500", "u_700", "v_700", "rh_850", "rh_700") if c in lv_names]
        lv3 = lv_df[["chip_id", "time"] + lv3_want].rename(columns={"time": "hour3", **{c: f"v0_{c}" for c in lv3_want}})
        lv3["hour3"] = pd.to_datetime(lv3["hour3"]).astype("datetime64[ns]")
        cx["hour3"] = pd.to_datetime(cx["hour3"]).astype("datetime64[ns]")
        cx = cx.merge(lv3.drop_duplicates(["chip_id", "hour3"]), on=["chip_id", "hour3"], how="left")

    # Derived physics features.
    g = lambda c: cx[c].to_numpy(dtype=np.float64) if c in cx else np.full(len(cx), np.nan)  # noqa: E731
    ground = g("ground_m") if has_static else cx.groupby("chip_id")["elev_mean"].transform("mean").to_numpy(dtype=np.float64)
    cx["ground_m"] = ground.astype(np.float32)
    cx["spread_c"] = (g("t2m_c") - g("dewpoint_c")).astype(np.float32)
    cx["wind10"] = np.hypot(g("u10"), g("v10")).astype(np.float32)
    cx["wind100"] = np.hypot(g("u100"), g("v100")).astype(np.float32)
    cx["upslope100"] = (-(g("u100") * g("facing_east") + g("v100") * g("facing_north"))).astype(np.float32)
    cx["usable_m"] = (ground + g("blh_m") - g("elev_mean")).astype(np.float32)
    cx["agl_in_frac"] = (g("agl_in") / np.maximum(cx["usable_m"].to_numpy(dtype=np.float64), 100.0)).astype(np.float32)
    cx["cloud_base_above_m"] = (ground + g("cloud_base_m") - g("elev_mean")).astype(np.float32)
    cx["skin_minus_air_c"] = (g("skin_temp_c") - g("t2m_c")).astype(np.float32)
    km = lambda a, b: np.where((g(f"z_{b}") - g(f"z_{a}")) > 50.0, (g(f"z_{b}") - g(f"z_{a}")) / 1000.0, np.nan)  # noqa: E731
    cx["lapse_850_700"] = ((g("t_850") - g("t_700")) / km(850, 700)).astype(np.float32)
    cx["lapse_700_500"] = ((g("t_700") - g("t_500")) / km(700, 500)).astype(np.float32)
    cx["wind_700"] = np.hypot(g("u_700"), g("v_700")).astype(np.float32)
    cx["shear_700"] = np.hypot(g("u_700") - g("u10"), g("v_700") - g("v10")).astype(np.float32)

    # Flight-altitude wind interpolated to each crossing's actual arrival ASL (`elev_mean + agl_in`).
    alt_asl = g("elev_mean") + np.clip(g("agl_in"), 50.0, 3500.0)
    u_flt, v_flt = RW.interp_wind_to_height(cx, alt_asl)
    cx["u_flt"] = u_flt.astype(np.float32)
    cx["v_flt"] = v_flt.astype(np.float32)
    cx["wind_flt"] = np.hypot(u_flt, v_flt).astype(np.float32)
    cx["upslope_flt"] = (-(u_flt * g("facing_east") + v_flt * g("facing_north"))).astype(np.float32)
    cx["shear_sfc_flt"] = np.hypot(u_flt - g("u10"), v_flt - g("v10")).astype(np.float32)

    # Radiative convective velocity scale w* and effective shaded solar energy.
    albedo = np.clip(np.where(np.isfinite(g("albedo")), g("albedo"), 0.18), 0.05, 0.85)
    sun_wm2 = np.maximum(np.where(np.isfinite(g("sunshine_wm2")), g("sunshine_wm2"), 0.0), 0.0)
    sin_el = np.maximum(np.sin(np.radians(np.maximum(el, 0.0))), 0.12)
    cx["effective_solar_wm2"] = (sun_wm2 * (1.0 - albedo) * np.clip(g("sun_direct_shaded") / sin_el, 0.0, 2.0)).astype(np.float32)
    h_blh = np.maximum(np.where(np.isfinite(g("blh_m")), g("blh_m"), 0.0), 0.0)
    cx["wstar_rad"] = np.cbrt(np.maximum(0.0, 0.025 * sun_wm2 * (1.0 - albedo) * h_blh / 1000.0)).astype(np.float32)

    # Upwind thermal trigger-point terrain features traced along flight wind.
    dt_rise = np.clip(g("agl_in") / 1.5, 0.0, 1200.0)
    u_safe = np.where(np.isfinite(u_flt), u_flt, 0.0)
    v_safe = np.where(np.isfinite(v_flt), v_flt, 0.0)
    cos_lat = np.maximum(np.cos(np.radians(lat)), 0.15)
    trig_lat = lat - (v_safe * dt_rise) / 111320.0
    trig_lon = lon - (u_safe * dt_rise) / (111320.0 * cos_lat)
    trig_cid = grid.cell_id(trig_lat, trig_lon)
    trig_lookup = cells_hor.set_index("cell_id")[["elev_mean", "tpi_5km", "ridge_share", "flat_share"] + sun_cols + terrain.HORIZON_COLS]
    trig_idx = trig_lookup.reindex(trig_cid)
    cx["trig_elev_diff_m"] = (trig_idx["elev_mean"].to_numpy(dtype=np.float64) - g("elev_mean")).astype(np.float32)
    cx["trig_tpi_5km"] = trig_idx["tpi_5km"].to_numpy(dtype=np.float32)
    cx["trig_ridge_share"] = trig_idx["ridge_share"].to_numpy(dtype=np.float32)
    trig_sun = np.where(
        trig_idx["flat_share"].notna().to_numpy(),
        terrain.sun_on_cell_shaded(trig_idx, az, el),
        cx["sun_direct_shaded"].to_numpy(dtype=np.float64),
    )
    cx["trig_sun_shaded"] = trig_sun.astype(np.float32)

    # 0.1-deg ERA5-Land nearest point join (for ERA5-full ablation only).
    land_p = w_dir / "era5_land.parquet"
    if land_p.exists():
        ld_names = set(pq.ParquetFile(land_p).schema.names)
        ld_cols = [c for c in ("chip_id", "time", "lat", "lon", "sensible_heat_wm2", "sunshine_wm2",
                               "skin_temp_c", "soil_moisture", "albedo", "snow_cover") if c in ld_names]
        ld_df = pd.read_parquet(land_p, columns=ld_cols)
        ld_df = ld_df[ld_df["chip_id"].isin(used_chips)].copy()
        if len(ld_df) and {"lat", "lon", "time"} <= set(ld_df.columns):
            ld_df["lat01"] = np.round(ld_df["lat"].to_numpy(dtype=np.float64) * 10.0).astype(np.int32)
            ld_df["lon01"] = np.round(ld_df["lon"].to_numpy(dtype=np.float64) * 10.0).astype(np.int32)
            ld_df["hour"] = pd.to_datetime(ld_df["time"]).astype("datetime64[ns]")
            ld_df = ld_df.drop_duplicates(["lat01", "lon01", "hour"])
            ren = {
                "sensible_heat_wm2": "land_sensible_heat",
                "sunshine_wm2": "land_sunshine",
                "soil_moisture": "land_soil_moisture",
                "albedo": "land_albedo",
                "snow_cover": "land_snow_cover",
                "skin_temp_c": "land_skin_temp",
            }
            keep_l = ["lat01", "lon01", "hour"] + [k for k in ren if k in ld_df.columns]
            ld_df = ld_df[keep_l].rename(columns=ren)
            cx["lat01"] = np.round(lat * 10.0).astype(np.int32)
            cx["lon01"] = np.round(lon * 10.0).astype(np.int32)
            cx = cx.merge(ld_df, on=["lat01", "lon01", "hour"], how="left")
            if "land_skin_temp" in cx:
                cx["land_skin_minus_air"] = (cx["land_skin_temp"].to_numpy(dtype=np.float64) - g("t2m_c")).astype(np.float32)
            cx = cx.drop(columns=[c for c in ("lat01", "lon01", "land_skin_temp") if c in cx])

    # Ensure every expected feature column exists (float32, NaN when source absent) in one shot.
    all_feat_cols = sorted(set(V1_CLIMB_GAGGLE_FEATURES + V1_CLIMB_FULL_FEATURES + LANDOUT_FULL_FEATURES + TV0.GROUPS["+ weather"]))
    missing_cols = [c for c in all_feat_cols if c not in cx.columns]
    if missing_cols:
        pad_df = pd.DataFrame(
            {c: np.full(len(cx), np.nan, dtype=np.float32) for c in missing_cols},
            index=cx.index,
        )
        cx = pd.concat([cx, pad_df], axis=1)
    for c in all_feat_cols:
        if cx[c].dtype != np.float32:
            cx[c] = cx[c].astype(np.float32)

    cx = cx.drop(columns=[c for c in sun_cols + terrain.HORIZON_COLS if c in cx.columns], errors="ignore")
    return cx, cells_hor


# ── Truth Climb & Ceiling Heads ──────────────────────────────────────────────

def _evaluate_truth_heads(
    db: Path,
    cells_hor: pd.DataFrame,
    n_folds: int,
    n_rounds: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate 1 h shaded+horizon features on `truth_climb_groups` (`core60_p75_ms`) and
    `truth_ceiling` (`ceiling_p90_asl`) with 5-fold site-grouped CV."""
    out: dict[str, Any] = {}
    t_dir = db / "truth"
    w_dir = db / "weather"
    if not (w_dir / "era5_single.parquet").exists():
        return out

    chip_terr = (
        cells_hor.groupby("chip_id")
        .agg(
            elev_mean=("elev_mean", "mean"),
            relief_5km=("relief_5km", "mean"),
            sky_view_factor=("sky_view_factor", "mean"),
            ridge_share=("ridge_share", "mean"),
        )
        .reset_index()
    )
    single = pd.read_parquet(w_dir / "era5_single.parquet")
    single["hour"] = pd.to_datetime(single["time"]).astype("datetime64[ns]")
    static = pd.read_parquet(w_dir / "era5_static.parquet", columns=["chip_id", "ground_m"]) if (w_dir / "era5_static.parquet").exists() else None
    lv_path = w_dir / "era5_levels.parquet"
    lv_df = pd.read_parquet(lv_path) if lv_path.exists() else None

    for name, fname, target_col, extra_filter in (
        ("core60_p75", "truth_climb_groups.parquet", "core60_p75_ms", None),
        ("ceiling_asl", "truth_ceiling.parquet", "ceiling_p90_asl", "airspace_cap_flag"),
    ):
        p = t_dir / fname
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if extra_filter and extra_filter in df.columns:
            df = df[~df[extra_filter].fillna(False).astype(bool)]
        df = df.dropna(subset=["site_id", "chip_id", "hour", target_col]).copy()
        if len(df) < 30 or df["site_id"].nunique() < 2:
            continue
        df["hour"] = pd.to_datetime(df["hour"]).astype("datetime64[ns]")
        df = df.merge(single.drop(columns=["time"], errors="ignore").drop_duplicates(["chip_id", "hour"]), on=["chip_id", "hour"], how="inner")
        if static is not None:
            df = df.merge(static.drop_duplicates("chip_id"), on="chip_id", how="left")
        else:
            df["ground_m"] = np.nan
        df = df.merge(chip_terr, on="chip_id", how="left")
        if lv_df is not None and len(lv_df):
            ct = df[["chip_id", "hour"]].drop_duplicates().rename(columns={"hour": "time"})
            lv_1h, _ = RW.align_levels_hourly(ct, lv_df[lv_df["chip_id"].isin(df["chip_id"].unique())])
            df = df.merge(lv_1h.rename(columns={"time": "hour"}), on=["chip_id", "hour"], how="left")
            if {"t_850", "t_700", "z_850", "z_700"} <= set(df.columns):
                df["lapse_850_700"] = (df["t_850"] - df["t_700"]) / np.maximum((df["z_700"] - df["z_850"]) / 1000.0, 0.2)
            if {"u_700", "v_700"} <= set(df.columns):
                df["wind_700"] = np.hypot(df["u_700"], df["v_700"])
        if {"t2m_c", "dewpoint_c"} <= set(df.columns):
            df["spread_c"] = df["t2m_c"] - df["dewpoint_c"]
        if {"u100", "v100"} <= set(df.columns):
            df["wind100"] = np.hypot(df["u100"], df["v100"])

        feats = [
            c for c in ("blh_m", "cloud_base_m", "cape", "cin", "sensible_heat_wm2", "sunshine_wm2",
                        "cloud_total", "cloud_low", "t2m_c", "spread_c", "wind100", "gust10", "rain_mmh",
                        "ground_m", "elev_mean", "relief_5km", "sky_view_factor", "ridge_share",
                        "lapse_850_700", "rh_850", "rh_700", "wind_700", "solar_hour")
            if c in df.columns and df[c].notna().any()
        ]
        k_use = min(n_folds, int(df["site_id"].nunique()))
        folds = TV0.site_folds(df["site_id"], k_use, seed)
        y = df[target_col].to_numpy(dtype=np.float64)
        pred = np.zeros(len(df), dtype=np.float64)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            if tr.sum() < 10 or te.sum() == 0:
                continue
            m = _make_reg(min(n_rounds, 250), seed + int(f), min_child=min(30, max(5, int(tr.sum()) // 10)))
            _fit_safe(m, df.loc[tr, feats], y[tr])
            pred[te] = m.predict(df.loc[te, feats])
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - float(np.sum((y - pred) ** 2)) / max(ss_tot, 1e-9)
        mae = float(np.mean(np.abs(y - pred)))
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        out[name] = {"n": int(len(df)), "sites": int(df["site_id"].nunique()), "r2": round(r2, 4), "mae": round(mae, 3), "rmse": round(rmse, 3)}
        log(f"  truth head {name:12s}: R2={r2:.3f}, MAE={mae:.2f}, RMSE={rmse:.2f} (n={len(df):,})")
    return out


# ── Main Training & Ablation Pipeline ────────────────────────────────────────

def train_thermal_and_landout_v1(
    db: Path,
    out_dir: Path | None = None,
    max_rows: int = 4_000_000,
    n_rounds: int = 300,
    n_folds: int = 5,
    seed: int = 7,
) -> dict[str, Any]:
    t0 = time.time()
    out = out_dir or (db / "models" / "thermal_v1")
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    cx, cells_hor = build_crossing_dataset(db, max_rows=max_rows, seed=seed)
    n_sites = int(cx["site_id"].nunique())
    k_folds = min(n_folds, max(2, n_sites))
    folds = TV0.site_folds(cx["site_id"], k_folds, seed)
    w_site = _site_balanced_weights(cx["site_id"])

    y_climb = cx["climb"].to_numpy(dtype=np.int32)
    is_search = ((cx["agl_in"].to_numpy(dtype=np.float64) <= 600.0) | (cx["agl_in_frac"].to_numpy(dtype=np.float64) <= 0.55))
    log(f"Training table: {len(cx):,} rows ({n_sites} sites, {k_folds} site folds), "
        f"searching={is_search.mean():.1%} (climb rate all={y_climb.mean():.1%}, searching={y_climb[is_search].mean():.1%})")

    # Build v0 baseline feature view (using 3 h levels if available, unshaded sun).
    v0_df = cx.copy()
    if "v0_t_850" in cx.columns and "v0_t_700" in cx.columns and "v0_z_850" in cx.columns and "v0_z_700" in cx.columns:
        v0_df["lapse_850_700"] = (cx["v0_t_850"] - cx["v0_t_700"]) / np.maximum((cx["v0_z_700"] - cx["v0_z_850"]) / 1000.0, 0.2)
    if "v0_t_700" in cx.columns and "v0_t_500" in cx.columns and "v0_z_700" in cx.columns and "v0_z_500" in cx.columns:
        v0_df["lapse_700_500"] = (cx["v0_t_700"] - cx["v0_t_500"]) / np.maximum((cx["v0_z_500"] - cx["v0_z_700"]) / 1000.0, 0.2)
    if "v0_rh_850" in cx.columns:
        v0_df["rh_850"] = cx["v0_rh_850"]
    if "v0_rh_700" in cx.columns:
        v0_df["rh_700"] = cx["v0_rh_700"]
    if "v0_u_700" in cx.columns and "v0_v_700" in cx.columns:
        v0_df["wind_700"] = np.hypot(cx["v0_u_700"], cx["v0_v_700"])
        v0_df["shear_700"] = np.hypot(cx["v0_u_700"] - cx["u10"], cx["v0_v_700"] - cx["v10"])

    v0_feats = [f for f in TV0.GROUPS["+ weather"] if f in v0_df.columns and v0_df[f].notna().any()]
    v1_fc_feats = [f for f in V1_CLIMB_FC_FEATURES if f in cx.columns and cx[f].notna().any()]
    v1_gag_feats = [f for f in V1_CLIMB_GAGGLE_FEATURES if f in cx.columns and cx[f].notna().any()]
    v1_full_feats = [f for f in V1_CLIMB_FULL_FEATURES if f in cx.columns and cx[f].notna().any()]

    min_ch = min(120, max(10, len(cx) // 50))
    oof: dict[str, np.ndarray] = {}
    oof_zero_gaggle = np.zeros(len(cx), dtype=np.float64)

    stages = [
        ("v0_baseline", v0_df, v0_feats, False),
        ("v1_forecast_compat", cx, v1_fc_feats, True),
        ("v1_with_gaggle", cx, v1_gag_feats, True),
        ("v1_era5_full", cx, v1_full_feats, True),
    ]
    ablation_rows: list[dict[str, Any]] = []
    stage_metrics: dict[str, Any] = {}

    for st_name, frame, feats, use_site_w in stages:
        p = np.zeros(len(cx), dtype=np.float64)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            m = _make_clf(n_rounds, seed + int(f), min_child=min_ch)
            _fit_safe(m, frame.loc[tr, feats], y_climb[tr], sample_weight=w_site[tr] if use_site_w else None)
            p[te] = m.predict_proba(frame.loc[te, feats])[:, 1]
            if st_name == "v1_with_gaggle" and "gaggle_n_prev5m" in feats:
                X_zero = frame.loc[te, feats].copy()
                X_zero["gaggle_n_prev5m"] = 0.0
                oof_zero_gaggle[te] = m.predict_proba(X_zero)[:, 1]
        oof[st_name] = p

        sc_all = _binary_scores(y_climb, p)
        sc_w = _binary_scores(y_climb, p, sample_weight=w_site)
        sc_srch = _binary_scores(y_climb[is_search], p[is_search]) if is_search.sum() >= 20 else {}
        stage_metrics[st_name] = {"features": len(feats), "all": sc_all, "site_balanced": sc_w, "searching": sc_srch}
        ablation_rows.append({
            "stage": st_name, "features": len(feats),
            "auc_all": sc_all["auc"], "skill_all": sc_all["log_loss_skill"], "brier_all": sc_all["brier"],
            "auc_site_bal": sc_w["auc"], "auc_searching": sc_srch.get("auc"), "skill_searching": sc_srch.get("log_loss_skill"),
        })
        log(f"  {st_name:20s} AUC={sc_all['auc']} (site-bal={sc_w['auc']}, searching={sc_srch.get('auc')}) "
            f"skill={sc_all['log_loss_skill']:+.1%} ({len(feats)} feats)")

    if "gaggle_n_prev5m" in v1_gag_feats:
        sc_g0 = _binary_scores(y_climb, oof_zero_gaggle)
        stage_metrics["v1_with_gaggle_eval_zero"] = {"features": len(v1_gag_feats), "all": sc_g0}
        log(f"  {'v1_gaggle_at_0':20s} AUC={sc_g0['auc']} skill={sc_g0['log_loss_skill']:+.1%} (physical skill with gaggle=0)")

    # Cell-hour aggregated evaluation on searching crossings (`>= 3` searching crossings per cell-hour).
    cell_hr_metrics: dict[str, Any] = {}
    if is_search.sum() >= 20:
        ch_df = pd.DataFrame({
            "cell_id": cx.loc[is_search, "cell_id"].to_numpy(),
            "hour": cx.loc[is_search, "hour"].to_numpy(),
            "y": y_climb[is_search],
            "p_v0": oof["v0_baseline"][is_search],
            "p_v1": oof["v1_forecast_compat"][is_search],
        })
        ch_agg = ch_df.groupby(["cell_id", "hour"], sort=False).agg(
            n=("y", "size"), obs=("y", "mean"), p_v0=("p_v0", "mean"), p_v1=("p_v1", "mean"),
        ).reset_index()
        ch_agg = ch_agg[ch_agg["n"] >= 3]
        if len(ch_agg) >= 10:
            for tag, col in (("v0", "p_v0"), ("v1_fc", "p_v1")):
                r_c = float(ch_agg["obs"].corr(ch_agg[col]))
                mae_c = float(np.mean(np.abs(ch_agg["obs"] - ch_agg[col])))
                cell_hr_metrics[tag] = {"n_cell_hours": int(len(ch_agg)), "corr": round(r_c, 4) if math.isfinite(r_c) else None, "mae": round(mae_c, 4)}

    # Site-clustered paired bootstrap on per-crossing log-loss vs v0_baseline.
    boot_rows: list[dict[str, Any]] = []
    eps = 1e-6
    ll_v0 = -(y_climb * np.log(np.clip(oof["v0_baseline"], eps, 1 - eps)) + (1 - y_climb) * np.log(np.clip(1 - oof["v0_baseline"], eps, 1 - eps)))
    site_arr = cx["site_id"].to_numpy()
    for st_name in ("v1_forecast_compat", "v1_with_gaggle", "v1_era5_full"):
        p_s = np.clip(oof[st_name], eps, 1 - eps)
        ll_s = -(y_climb * np.log(p_s) + (1 - y_climb) * np.log(1 - p_s))
        b_all = _site_paired_bootstrap(ll_s, ll_v0, site_arr, seed=seed)
        boot_rows.append({"comparison": f"{st_name}_vs_v0_logloss_all", **b_all})
        if is_search.sum() >= 20:
            b_sr = _site_paired_bootstrap(ll_s[is_search], ll_v0[is_search], site_arr[is_search], seed=seed)
            boot_rows.append({"comparison": f"{st_name}_vs_v0_logloss_searching", **b_sr})

    # Attach strictly OOF `p_climb_v1` for the Landout Risk Model (zero leakage).
    cx["p_climb_v1"] = oof["v1_forecast_compat"].astype(np.float32)

    # ── Head 3: Calibrated Landout Risk Model P(landout | agl_in, cell, wx) ──
    y_lo = cx["landout"].to_numpy(dtype=np.int32)
    landout_metrics: dict[str, Any] = {}
    lo_fc_feats = [f for f in LANDOUT_FC_FEATURES if f in cx.columns and cx[f].notna().any()]
    lo_full_feats = [f for f in LANDOUT_FULL_FEATURES if f in cx.columns and cx[f].notna().any()]
    oof_lo_fc = np.full(len(cx), float(y_lo.mean()), dtype=np.float64)
    lo_cal_knots: dict[str, list[float]] | None = None
    lo_fc_final = None

    if int(y_lo.sum()) >= 10 and len(np.unique(y_lo)) == 2:
        for lname, lfeats in (("landout_fc", lo_fc_feats), ("landout_era5_full", lo_full_feats)):
            p_raw = np.zeros(len(cx), dtype=np.float64)
            p_cal = np.zeros(len(cx), dtype=np.float64)
            for f in np.unique(folds):
                tr, te = folds != f, folds == f
                if y_lo[tr].sum() < 2 or y_lo[tr].sum() == tr.sum():
                    p_raw[te] = float(y_lo[tr].mean())
                    p_cal[te] = float(y_lo[tr].mean())
                    continue
                m_lo = _make_clf(min(n_rounds, 250), seed + 100 + int(f), min_child=min(80, max(5, int(tr.sum()) // 40)))
                _fit_safe(m_lo, cx.loc[tr, lfeats], y_lo[tr], sample_weight=w_site[tr])
                pr_te = m_lo.predict_proba(cx.loc[te, lfeats])[:, 1]
                p_raw[te] = pr_te

                # In-fold isotonic calibration using inner 2-fold OOF on training sites (strictly leak-free).
                tr_idx = np.flatnonzero(tr)
                tr_sites = cx["site_id"].iloc[tr_idx]
                if tr_sites.nunique() >= 2 and y_lo[tr].sum() >= 6:
                    in_f = TV0.site_folds(tr_sites, min(3, int(tr_sites.nunique())), seed + int(f))
                    in_oof = np.zeros(len(tr_idx), dtype=np.float64)
                    for kf in np.unique(in_f):
                        itr, ite = in_f != kf, in_f == kf
                        if y_lo[tr_idx[itr]].sum() < 1 or y_lo[tr_idx[itr]].sum() == itr.sum():
                            in_oof[ite] = float(y_lo[tr_idx[itr]].mean())
                            continue
                        mi = _make_clf(min(n_rounds, 150), seed + 200 + int(kf), min_child=min(60, max(5, int(itr.sum()) // 40)))
                        _fit_safe(mi, cx.iloc[tr_idx[itr]][lfeats], y_lo[tr_idx[itr]], sample_weight=w_site[tr_idx[itr]])
                        in_oof[ite] = mi.predict_proba(cx.iloc[tr_idx[ite]][lfeats])[:, 1]
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(in_oof, y_lo[tr_idx])
                    p_cal[te] = iso.predict(pr_te)
                else:
                    p_cal[te] = pr_te

            if lname == "landout_fc":
                oof_lo_fc = p_cal
            sc_raw = _binary_scores(y_lo, p_raw)
            sc_cal = _binary_scores(y_lo, p_cal)
            cal_tbl = TV0.calibration(y_lo, p_cal, bins=min(10, max(3, int(y_lo.sum()) // 3)))
            landout_metrics[lname] = {
                "features": len(lfeats),
                "raw": sc_raw,
                "calibrated": sc_cal,
                "calibration": cal_tbl.to_dict(orient="list"),
            }
            log(f"  {lname:20s} AUC={sc_cal['auc']} Brier={sc_cal['brier']:.5f} skill={sc_cal['log_loss_skill']:+.1%} (n_pos={int(y_lo.sum()):,})")

        # Fit final forecast-compatible landout model + global isotonic knots on OOF predictions.
        lo_fc_final = _make_clf(min(n_rounds, 250), seed + 300, min_child=min(80, max(5, len(cx) // 40)))
        _fit_safe(lo_fc_final, cx[lo_fc_feats], y_lo, sample_weight=w_site)
        iso_full = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof_lo_fc, y_lo)
        lo_cal_knots = {
            "x": [round(float(v), 6) for v in iso_full.X_thresholds_],
            "y": [round(float(v), 6) for v in iso_full.y_thresholds_],
        }

    # Truth climb strength & ASL ceiling heads.
    truth_metrics = _evaluate_truth_heads(db, cells_hor, k_folds, n_rounds, seed)

    # Fit final full-data models (`climb_prob_fc` for live serving & `climb_prob_full` for ERA5 inspection).
    m_climb_fc = _fit_safe(_make_clf(n_rounds, seed, min_child=min_ch), cx[v1_fc_feats], y_climb, sample_weight=w_site)
    m_climb_full = _fit_safe(_make_clf(n_rounds, seed + 1, min_child=min_ch), cx[v1_full_feats], y_climb, sample_weight=w_site)

    imp_frames = []
    for tag, mod, feats in (
        ("climb_v1_fc", m_climb_fc, v1_fc_feats),
        ("climb_v1_full", m_climb_full, v1_full_feats),
        ("landout_v1_fc", lo_fc_final, lo_fc_feats),
    ):
        if mod is None:
            continue
        if hasattr(mod, "booster_"):
            mod.booster_.save_model(str(models_dir / f"{tag}.txt"))
            gain = mod.booster_.feature_importance("gain")
            tot = max(float(np.sum(gain)), 1e-9)
            imp_frames.append(pd.DataFrame({"target": tag, "feature": feats, "gain": gain, "share": gain / tot}).sort_values("share", ascending=False))

    if imp_frames:
        pd.concat(imp_frames, ignore_index=True).to_csv(out / "importance.csv", index=False)

    # Compact pure-NumPy tree bundle for `api/app.py` and `pta/route_planner.py`.
    compact_bundle = {
        "version": "thermal_v1",
        "climb_prob_fc": LC.compact_from_estimator(m_climb_fc, v1_fc_feats, sigmoid=True),
        "landout_prob_fc": LC.compact_from_estimator(lo_fc_final, lo_fc_feats, sigmoid=True) if lo_fc_final is not None else None,
        "landout_calibration": lo_cal_knots,
        "meta": {
            "climb_fc_features": v1_fc_feats,
            "landout_fc_features": lo_fc_feats,
            "rows": int(len(cx)),
            "sites": n_sites,
        },
    }
    (out / "compact_thermal_v1.json").write_text(json.dumps(compact_bundle, separators=(",", ":")), encoding="utf-8")

    # Export per-cell summary compatible with `scripts/export_web.py` (+ landout rates).
    vz_col = cx["mean_vz_climbing"].to_numpy() if "mean_vz_climbing" in cx.columns else np.full(len(cx), np.nan)
    cell_frame = pd.DataFrame({
        "cell_id": cx["cell_id"].to_numpy(),
        "site_id": cx["site_id"].to_numpy(),
        "lat": cx["lat"].to_numpy(),
        "lon": cx["lon"].to_numpy(),
        "climb": cx["climb"].to_numpy(),
        "landout": cx["landout"].to_numpy(),
        "p_v1": oof["v1_forecast_compat"],
        "p_lo": oof_lo_fc,
        "vz_c": vz_col,
    })
    cells_out = cell_frame.groupby("cell_id").agg(
        site_id=("site_id", "first"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        crossings=("climb", "size"),
        climb_share=("climb", "mean"),
        predicted=("p_v1", "mean"),
        climb_rate_ms=("vz_c", "mean"),
        landout_rate=("landout", "mean"),
        predicted_landout=("p_lo", "mean"),
    ).reset_index()
    cells_out.to_parquet(out / "cells.parquet", index=False)

    pd.DataFrame(ablation_rows).to_csv(out / "ablation.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "paired_bootstrap.csv", index=False)

    metrics = {
        "version": "thermal_v1",
        "rows": int(len(cx)),
        "sites": n_sites,
        "folds": k_folds,
        "searching_share": round(float(is_search.mean()), 4),
        "climb": stage_metrics,
        "cell_hour": cell_hr_metrics,
        "landout": landout_metrics,
        "truth_heads": truth_metrics,
        "paired_bootstrap": boot_rows,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    log(f"Saved Thermal & Landout v1 outputs to {out} in {metrics['runtime_s']} s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="database folder")
    parser.add_argument("--out", type=Path, help="output folder (default DB/models/thermal_v1)")
    parser.add_argument("--max-rows", type=int, default=4_000_000, help="crossings sampled (default 4M)")
    parser.add_argument("--rounds", type=int, default=300, help="boosting rounds (default 300)")
    parser.add_argument("--folds", type=int, default=5, help="site folds (default 5)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    train_thermal_and_landout_v1(
        args.db, out_dir=args.out, max_rows=args.max_rows, n_rounds=args.rounds, n_folds=args.folds, seed=args.seed,
    )


if __name__ == "__main__":
    main()
