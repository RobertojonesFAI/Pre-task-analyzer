#!/usr/bin/env python3
"""Empirical gaggle size, inter-pilot spacing, and goal arrival-time distribution model.

Measures directly from the 5 s `fixes/`, `ratings.parquet`, and `results.parquet` across every
valid competition task:
  1. Gaggle size & inter-pilot spacing during the race window (`lead_gaggle_size_med`,
     `gaggle_size_med`, `gaggle_size_p75`, `solo_share`, nearest-neighbor spacing `nn_dist_km_med`,
     `top10_spread_km_med`, `pack_spread_km_med`), stratified by field Elo tier.
  2. Full arrival-time quantiles (`winner_h`, `p25_goal_h`, `median_goal_h`, `p75_goal_h`,
     `p90_goal_h`) and relative gaps behind the winner (`dt_p25_min..dt_p90_min`).
  3. Strictly leak-free 5-fold competition-grouped compact models predicting pre-task gaggle
     dynamics and arrival-time curves from the registered pilot roster (Elo distribution + wing
     classes) and route/weather features (`models/gaggle_arrivals/compact_gaggle_v1.json`).
  4. Out-of-fold paired-bootstrap ablation testing whether pre-task predicted gaggle metrics add
     skill to `v2_slim` `winner_kmh` and `goal_share` (foundation for Task Model v3).

Writes `DB/gaggle_task_stats.parquet` and `DB/models/gaggle_arrivals/`:
    compact_gaggle_v1.json, metrics.json, tier_summary.csv, paired_bootstrap.csv

    python3 scripts/build_gaggle_dynamics.py /content/drive/MyDrive/IGCS/database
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
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pta import lgb_compact as LC  # noqa: E402
import task_baseline as TB  # noqa: E402

GAGGLE_RADIUS_KM = 1.5
GAGGLE_ALT_M = 400.0
SNAPSHOT_STEP_S = 60

GAGGLE_BASE_FEATURES = [
    "launched", "n_rated", "field_top10", "field_top30", "field_mean", "field_iqr",
    "ccc_share", "en_d_share", "en_c_share",
    "ss_km", "n_turnpoints", "window_h", "abs_lat",
    "route_relief_5km_mean", "wind_flt_mean", "tail_lead_mean", "usable_lead_mean",
    "wstar_rad_mean", "mc_sub_speed_lead_kmh",
]

ARRIVAL_EXTRA_FEATURES = [
    "pred_winner_h", "pred_goal_share",
    "pred_lead_gaggle_size", "pred_gaggle_size_med", "pred_nn_dist_km", "pred_solo_share",
]

GAGGLE_TARGETS = (
    ("lead_gaggle_size", "lead_gaggle_size_med"),
    ("gaggle_size_med", "gaggle_size_med"),
    ("nn_dist_km", "nn_dist_km_med"),
    ("solo_share", "solo_share"),
)

ARRIVAL_TARGETS = (
    ("dt_p25_min", "dt_p25_min"),
    ("dt_p50_min", "dt_p50_min"),
    ("dt_p75_min", "dt_p75_min"),
    ("dt_p90_min", "dt_p90_min"),
)


def log(msg: str) -> None:
    print(msg, flush=True)


def _make_reg(n_rounds: int = 200, seed: int = 7, min_child: int = 20):
    try:
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=n_rounds, learning_rate=0.035, num_leaves=15, max_depth=4,
            min_child_samples=min_child, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=4.0,
            random_state=seed, verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=min(n_rounds, 180), learning_rate=0.04, max_leaf_nodes=15, max_depth=4,
            min_samples_leaf=min(min_child, 15), l2_regularization=4.0, random_state=seed,
        )


def _fit_safe(model: Any, X: pd.DataFrame, y: np.ndarray) -> Any:
    X_use = X
    if not hasattr(model, "booster_") and "HistGradientBoosting" in type(model).__name__:
        all_na = [c for c in X.columns if X[c].isna().all()]
        if all_na:
            X_use = X.copy()
            for c in all_na:
                X_use[c] = 0.0
    return model.fit(X_use, y)


def _clustered_paired_bootstrap(
    err_a: np.ndarray,
    err_b: np.ndarray,
    clusters: np.ndarray,
    n_iter: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    diff = np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64)
    ok = np.isfinite(diff)
    d = diff[ok]
    cl = clusters[ok]
    if len(d) < 5:
        return {"n": int(len(d)), "clusters": int(len(np.unique(cl))), "diff": None, "ci95": None, "significant": False}
    uniq, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq)
    cl_sum = np.bincount(inv, weights=d, minlength=n_cl)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_iter, n_cl))
    boot = cl_sum[draws].sum(axis=1) / np.maximum(cl_cnt[draws].sum(axis=1), 1.0)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {
        "n": int(len(d)),
        "clusters": int(n_cl),
        "diff": round(float(np.mean(d)), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


# ── 1. Empirical Gaggle & Inter-Pilot Spacing Extraction from 5 s fixes/ ─────

def extract_single_task_gaggle(
    fix_path: Path,
    top10_track_ids: set[str] | None = None,
    valid_track_ids: set[str] | None = None,
    radius_km: float = GAGGLE_RADIUS_KM,
    alt_band_m: float = GAGGLE_ALT_M,
    step_s: int = SNAPSHOT_STEP_S,
) -> dict[str, Any] | None:
    """Measure gaggle sizes, nearest-neighbor spacing, and pack dispersion on one task's `fixes/`."""
    if not fix_path.exists():
        return None
    try:
        fx = pd.read_parquet(fix_path, columns=["track_id", "t", "lat", "lon", "alt"])
    except Exception:
        try:
            fx = pd.read_parquet(fix_path, columns=["track_id", "t", "lat", "lon"])
            fx["alt"] = np.nan
        except Exception:
            return None
    if not len(fx):
        return None
    fx["track_id"] = fx["track_id"].astype(str)
    if valid_track_ids:
        fx = fx[fx["track_id"].isin(valid_track_ids)]
    fx = fx.dropna(subset=["t", "lat", "lon"])
    if fx["track_id"].nunique() < 5:
        return None

    # Downsample to 60 s bins (one fix per pilot per minute).
    fx = fx.copy()
    fx["t_bin"] = (fx["t"].to_numpy(dtype=np.int64) // step_s) * step_s
    fx = fx.drop_duplicates(["track_id", "t_bin"], keep="first")

    # Select main race snapshots where at least max(5, 35% of task tracks) are airborne simultaneously.
    n_tracks = int(fx["track_id"].nunique())
    min_air = max(5, int(math.ceil(0.35 * n_tracks)))
    bin_counts = fx.groupby("t_bin")["track_id"].size()
    active_bins = bin_counts[bin_counts >= min_air].index.to_numpy()
    if len(active_bins) < 3:
        active_bins = bin_counts[bin_counts >= 5].index.to_numpy()
    if len(active_bins) < 2:
        return None
    # Trim the first 10% and last 15% of active bins to focus on the race section rather than launch/landing.
    if len(active_bins) >= 12:
        lo_i = int(round(0.10 * len(active_bins)))
        hi_i = max(lo_i + 3, int(round(0.85 * len(active_bins))))
        active_bins = active_bins[lo_i:hi_i]

    fx = fx[fx["t_bin"].isin(active_bins)]
    ref_lat = float(np.nanmedian(fx["lat"].to_numpy(dtype=np.float64)))
    cos_lat = max(math.cos(math.radians(ref_lat)), 0.15)
    top10_set = top10_track_ids or set()

    lead_g_list: list[float] = []
    med_g_list: list[float] = []
    p75_g_list: list[float] = []
    solo_list: list[float] = []
    nn_list: list[float] = []
    top10_sp_list: list[float] = []
    pack_sp_list: list[float] = []

    for _, grp in fx.groupby("t_bin", sort=False):
        n_p = len(grp)
        if n_p < 5:
            continue
        x = grp["lon"].to_numpy(dtype=np.float64) * 111.32 * cos_lat
        y = grp["lat"].to_numpy(dtype=np.float64) * 111.32
        alt = grp["alt"].to_numpy(dtype=np.float64)

        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        D = np.hypot(dx, dy)
        np.fill_diagonal(D, np.inf)
        nn = np.min(D, axis=1)
        nn_list.append(float(np.median(nn)))

        # Pack spatial spread: 75th-percentile radial distance from median field position.
        cx, cy = float(np.median(x)), float(np.median(y))
        pack_sp_list.append(float(np.quantile(np.hypot(x - cx, y - cy), 0.75)))

        # Gaggle clusters: connected components within `radius_km` horizontally and `alt_band_m` vertically.
        np.fill_diagonal(D, 0.0)
        hor_ok = D <= radius_km
        if np.isfinite(alt).all():
            vert_ok = np.abs(alt[:, None] - alt[None, :]) <= alt_band_m
            adj = hor_ok & vert_ok
        else:
            adj = hor_ok
        _, labels = connected_components(adj, directed=False)
        comp_sizes = np.bincount(labels)
        g_sizes = comp_sizes[labels].astype(np.float64)

        med_g_list.append(float(np.median(g_sizes)))
        p75_g_list.append(float(np.quantile(g_sizes, 0.75)))
        solo_list.append(float(np.mean(g_sizes <= 1.0)))

        # Lead gaggle size & top-10 spacing (using top-10 finishers when linked, else largest active gaggle).
        if top10_set:
            tids = grp["track_id"].to_numpy()
            is_top = np.fromiter((tid in top10_set for tid in tids), dtype=bool, count=n_p)
            if int(is_top.sum()) >= 2:
                lead_g_list.append(float(np.median(g_sizes[is_top])))
                D_top = D[np.ix_(is_top, is_top)]
                tri = D_top[np.triu_indices(int(is_top.sum()), k=1)]
                if len(tri):
                    top10_sp_list.append(float(np.median(tri)))
            else:
                lead_g_list.append(float(np.max(comp_sizes)))
        else:
            lead_g_list.append(float(np.max(comp_sizes)))

    if not med_g_list:
        return None
    return {
        "n_tracks_gaggle": n_tracks,
        "n_snapshots": len(med_g_list),
        "lead_gaggle_size_med": round(float(np.median(lead_g_list)), 2),
        "gaggle_size_med": round(float(np.median(med_g_list)), 2),
        "gaggle_size_p75": round(float(np.median(p75_g_list)), 2),
        "solo_share": round(float(np.median(solo_list)), 4),
        "nn_dist_km_med": round(float(np.median(nn_list)), 3),
        "top10_spread_km_med": round(float(np.median(top10_sp_list)), 3) if top10_sp_list else float("nan"),
        "pack_spread_km_med": round(float(np.median(pack_sp_list)), 3),
    }


def _extract_roster_and_arrival_tables(db: Path, tasks_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, set[str]]]:
    """Extract per-task Elo dispersion (`field_mean`, `field_iqr`, `en_c_share`), goal arrival-time
    quantiles (`p25..p90`), and top-10 / valid track ID maps."""
    import pyarrow.parquet as pq

    res_have = set(pq.ParquetFile(db / "results.parquet").schema.names)
    res_cols = [c for c in ("result_id", "task_key", "pilot_key", "status", "time_s") if c in res_have]
    res = pd.read_parquet(db / "results.parquet", columns=res_cols)
    res = res[res["task_key"].isin(tasks_df["task_key"]) & ~res["status"].isin(["abs", "dnf", "dsq"])].copy()

    # Attach Elo `rating_before` for field mean & IQR.
    if (db / "ratings.parquet").exists():
        rat = pd.read_parquet(db / "ratings.parquet", columns=["task_key", "pilot_key", "rating_before"]).drop_duplicates(["task_key", "pilot_key"])
        res = res.merge(rat, on=["task_key", "pilot_key"], how="left")
    else:
        res["rating_before"] = 1500.0
    res["rating_before"] = res["rating_before"].fillna(1500.0)

    # Attach wing classes for `en_c_share` & `en_b_share`.
    if (db / "result_gliders.parquet").exists():
        rg = pd.read_parquet(db / "result_gliders.parquet", columns=["result_id", "glider_class"]).drop_duplicates("result_id")
        res = res.merge(rg, on="result_id", how="left")
    else:
        res["glider_class"] = None

    rows: list[dict[str, Any]] = []
    for tk, g in res.groupby("task_key", sort=False):
        R = g["rating_before"].to_numpy(dtype=np.float64)
        n = len(g)
        f_mean = float(np.mean(R)) if n else float("nan")
        f_iqr = float(np.quantile(R, 0.75) - np.quantile(R, 0.25)) if n >= 4 else 0.0
        gc = g["glider_class"]
        en_c_sh = float((gc == "EN-C").mean()) if gc.notna().any() else float("nan")
        en_b_sh = float((gc == "EN-B").mean()) if gc.notna().any() else float("nan")

        fin = g[(g["status"] == "goal") & g["time_s"].notna() & (g["time_s"] > 600.0)]
        t_h = np.sort(fin["time_s"].to_numpy(dtype=np.float64) / 3600.0)
        n_goal = len(t_h)
        rec: dict[str, Any] = {
            "task_key": str(tk),
            "field_mean_calc": f_mean,
            "field_iqr": f_iqr,
            "en_c_share": en_c_sh,
            "en_b_share": en_b_sh,
            "n_goal_times": n_goal,
        }
        if n_goal >= 5:
            win_h = float(t_h[0])
            q25, q50, q75, q90 = [float(np.quantile(t_h, q)) for q in (0.25, 0.50, 0.75, 0.90)]
            rec.update({
                "arr_winner_h": win_h,
                "p25_goal_h": q25,
                "median_goal_h": q50,
                "p75_goal_h": q75,
                "p90_goal_h": q90,
                "dt_p25_min": max(0.0, (q25 - win_h) * 60.0),
                "dt_p50_min": max(0.0, (q50 - win_h) * 60.0),
                "dt_p75_min": max(0.0, (q75 - win_h) * 60.0),
                "dt_p90_min": max(0.0, (q90 - win_h) * 60.0),
            })
        rows.append(rec)

    top10_tracks: dict[str, set[str]] = {}
    valid_tracks: dict[str, set[str]] = {}
    if (db / "flights.parquet").exists():
        fl = pd.read_parquet(db / "flights.parquet", columns=["track_id", "task_key", "result_id", "error", "same_flight_as"])
        fl = fl[fl["task_key"].isin(tasks_df["task_key"]) & fl["error"].isna() & fl["same_flight_as"].isna()].copy()
        fl["track_id"] = fl["track_id"].astype(str)
        for tk, g in fl.groupby("task_key", sort=False):
            valid_tracks[str(tk)] = set(g["track_id"].tolist())
        fl_r = fl.merge(res[["result_id", "status", "time_s"]], on="result_id", how="inner")
        fin_fl = fl_r[(fl_r["status"] == "goal") & fl_r["time_s"].notna() & (fl_r["time_s"] > 0)]
        for tk, g in fin_fl.groupby("task_key", sort=False):
            top10_tracks[str(tk)] = set(g.sort_values("time_s").head(10)["track_id"].tolist())

    return pd.DataFrame(rows), top10_tracks, valid_tracks


# ── 2. Full Training, Evaluation & Compact Export Pipeline ───────────────────

def build_and_train_gaggle_arrivals(
    db: Path,
    out_dir: Path | None = None,
    max_tasks: int = 0,
    n_folds: int = 5,
    n_rounds: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    t0 = time.time()
    out = out_dir or (db / "models" / "gaggle_arrivals")
    out.mkdir(parents=True, exist_ok=True)

    tasks = TB.tasks_table(db)
    if max_tasks and len(tasks) > max_tasks:
        tasks = tasks.sample(max_tasks, random_state=seed).sort_values("date").reset_index(drop=True)

    # Merge optional v2 slim features & OOF predictions when present (zero leakage).
    v2_dir = db / "models" / "task_v2"
    slim_p = v2_dir / "features_task_slim.parquet"
    if slim_p.exists():
        f_df = pd.read_parquet(slim_p)
        keep_wx = ["task_key"] + [c for c in GAGGLE_BASE_FEATURES if c in f_df.columns and c not in tasks.columns]
        if len(keep_wx) > 1:
            tasks = tasks.merge(f_df[keep_wx].drop_duplicates("task_key"), on="task_key", how="left")
    pred_p = v2_dir / "predictions.parquet"
    if pred_p.exists():
        p_df = pd.read_parquet(pred_p)
        k_col = "M5_slim_blend_kmh_ev" if "M5_slim_blend_kmh_ev" in p_df else ("M4_slim_kmh_ev" if "M4_slim_kmh_ev" in p_df else None)
        g_col = "M5_slim_blend_goal_ev" if "M5_slim_blend_goal_ev" in p_df else ("M4_slim_goal_ev" if "M4_slim_goal_ev" in p_df else None)
        p_keep = ["task_key"] + [c for c in (k_col, g_col) if c is not None]
        if len(p_keep) > 1:
            p_sub = p_df[p_keep].drop_duplicates("task_key").rename(columns={
                **({k_col: "oof_v2_kmh"} if k_col else {}),
                **({g_col: "oof_v2_goal"} if g_col else {}),
            })
            tasks = tasks.merge(p_sub, on="task_key", how="left")

    extra_df, top10_tracks, valid_tracks = _extract_roster_and_arrival_tables(db, tasks)
    tasks = tasks.merge(extra_df, on="task_key", how="left")
    if "field_mean" not in tasks.columns:
        tasks["field_mean"] = tasks["field_mean_calc"]
    else:
        tasks["field_mean"] = tasks["field_mean"].fillna(tasks["field_mean_calc"])
    tasks["pred_winner_h"] = np.where(
        tasks.get("oof_v2_kmh", pd.Series(np.nan, index=tasks.index)).notna() & (tasks.get("oof_v2_kmh", 0) > 5.0),
        tasks["ss_km"] / tasks.get("oof_v2_kmh", pd.Series(28.0, index=tasks.index)).clip(lower=5.0),
        tasks["ss_km"] / 28.0,
    )
    tasks["pred_goal_share"] = tasks["oof_v2_goal"].fillna(0.45) if "oof_v2_goal" in tasks.columns else 0.45

    # Extract per-task empirical gaggle & inter-pilot spacing across all available fixes/.
    fixes_dir = db / "fixes"
    g_rows: list[dict[str, Any]] = []
    if fixes_dir.exists():
        for tk in tasks["task_key"].astype(str):
            fp = fixes_dir / f"{tk.replace(':', '_')}.parquet"
            res_g = extract_single_task_gaggle(
                fp,
                top10_track_ids=top10_tracks.get(tk),
                valid_track_ids=valid_tracks.get(tk),
            )
            if res_g is not None:
                res_g["task_key"] = tk
                g_rows.append(res_g)

    g_df = pd.DataFrame(g_rows)
    if len(g_df):
        tasks = tasks.merge(g_df, on="task_key", how="left")
    log(f"Gaggle extraction: {len(g_df):,} / {len(tasks):,} tasks with 5 s fixes ({time.time() - t0:.1f} s)")

    # Persist empirical per-task table for downstream Task v3 / Thermal v2 experiments.
    stat_cols = [c for c in (
        "task_key", "event_key", "site_id", "date", "ss_km", "launched", "n_rated",
        "field_top10", "field_top30", "field_mean", "field_iqr", "ccc_share", "en_d_share", "en_c_share",
        "winner_kmh", "winner_h", "goal_share",
        "n_tracks_gaggle", "n_snapshots", "lead_gaggle_size_med", "gaggle_size_med", "gaggle_size_p75",
        "solo_share", "nn_dist_km_med", "top10_spread_km_med", "pack_spread_km_med",
        "n_goal_times", "p25_goal_h", "median_goal_h", "p75_goal_h", "p90_goal_h",
        "dt_p25_min", "dt_p50_min", "dt_p75_min", "dt_p90_min",
    ) if c in tasks.columns]
    tasks[stat_cols].to_parquet(db / "gaggle_task_stats.parquet", index=False)

    # Empirical Elo-tier breakdown table.
    tier_rows: list[dict[str, Any]] = []
    if "field_top10" in tasks.columns:
        bins = [
            ("<1600 (Sport)", tasks["field_top10"] < 1600.0),
            ("1600-1750 (Cat 2)", (tasks["field_top10"] >= 1600.0) & (tasks["field_top10"] < 1750.0)),
            ("1750-1900 (Cat 2 High)", (tasks["field_top10"] >= 1750.0) & (tasks["field_top10"] < 1900.0)),
            ("1900-2050 (Cat 1)", (tasks["field_top10"] >= 1900.0) & (tasks["field_top10"] < 2050.0)),
            (">=2050 (PWC / Worlds)", tasks["field_top10"] >= 2050.0),
        ]
        for label, m in bins:
            sub = tasks[m]
            if not len(sub):
                continue
            def _med(col: str, nd: int = 2) -> float | None:
                if col not in sub or not sub[col].notna().any():
                    return None
                return round(float(sub[col].median()), nd)
            tier_rows.append({
                "tier": label,
                "tasks": int(len(sub)),
                "tasks_with_gaggle": int(sub["gaggle_size_med"].notna().sum()) if "gaggle_size_med" in sub else 0,
                "launched_med": _med("launched", 0),
                "ccc_share_med": _med("ccc_share", 2),
                "lead_gaggle_med": _med("lead_gaggle_size_med", 1),
                "gaggle_size_med": _med("gaggle_size_med", 1),
                "nn_dist_km_med": _med("nn_dist_km_med", 2),
                "solo_share_med": _med("solo_share", 3),
                "top10_spread_km_med": _med("top10_spread_km_med", 2),
                "dt_p25_min_med": _med("dt_p25_min", 1),
                "dt_p50_min_med": _med("dt_p50_min", 1),
                "dt_p75_min_med": _med("dt_p75_min", 1),
            })
    pd.DataFrame(tier_rows).to_csv(out / "tier_summary.csv", index=False)

    # Ensure every base feature column exists cleanly.
    g_feats = [c for c in GAGGLE_BASE_FEATURES if c in tasks.columns and tasks[c].notna().any()]

    # ── Stage 1: Pre-task Gaggle & Spacing Models (5-fold competition-grouped CV) ──
    gaggle_metrics: dict[str, Any] = {}
    compact_gaggle_models: dict[str, Any] = {}
    oof_gaggle: dict[str, np.ndarray] = {k: np.full(len(tasks), np.nan, dtype=np.float64) for k, _ in GAGGLE_TARGETS}
    boot_rows: list[dict[str, Any]] = []

    if len(g_df) >= 10 and g_feats:
        has_g = tasks["gaggle_size_med"].notna().to_numpy()
        g_idx = np.flatnonzero(has_g)
        ev_g = tasks.iloc[g_idx]["event_key"].astype(str).to_numpy()
        k_use = min(n_folds, int(len(np.unique(ev_g))))
        if k_use >= 2:
            gkf = GroupKFold(n_splits=k_use)
            splits = list(gkf.split(g_idx, groups=ev_g))
            for m_key, col in GAGGLE_TARGETS:
                if col not in tasks.columns:
                    continue
                y_sub = tasks.iloc[g_idx][col].to_numpy(dtype=np.float64)
                oof_p = np.full(len(g_idx), np.nan, dtype=np.float64)
                base_p = np.full(len(g_idx), np.nan, dtype=np.float64)
                X_g = tasks.iloc[g_idx][g_feats]
                for tr, te in splits:
                    ok_tr = np.isfinite(y_sub[tr])
                    if int(ok_tr.sum()) < 8:
                        continue
                    tr_i = tr[ok_tr]
                    mod = _make_reg(n_rounds, seed, min_child=min(20, max(3, len(tr_i) // 10)))
                    _fit_safe(mod, X_g.iloc[tr_i], y_sub[tr_i])
                    oof_p[te] = mod.predict(X_g.iloc[te])
                    base_p[te] = float(np.median(y_sub[tr_i]))
                ok_e = np.isfinite(y_sub) & np.isfinite(oof_p)
                if int(ok_e.sum()) >= 5:
                    y_e, p_e, b_e = y_sub[ok_e], oof_p[ok_e], base_p[ok_e]
                    mae = float(np.mean(np.abs(y_e - p_e)))
                    mae_b = float(np.mean(np.abs(y_e - b_e)))
                    ss_tot = float(np.sum((y_e - np.mean(y_e)) ** 2))
                    r2 = 1.0 - float(np.sum((y_e - p_e) ** 2)) / max(ss_tot, 1e-9)
                    sp = float(spearmanr(y_e, p_e).statistic) if (np.std(y_e) > 1e-12 and np.std(p_e) > 1e-12) else float("nan")
                    bt = _clustered_paired_bootstrap(np.abs(y_e - p_e), np.abs(y_e - b_e), ev_g[ok_e], seed=seed)
                    gaggle_metrics[m_key] = {
                        "n": int(len(y_e)), "mae": round(mae, 3), "baseline_mae": round(mae_b, 3),
                        "r2": round(r2, 4), "spearman": round(sp, 4) if math.isfinite(sp) else None,
                        "bootstrap_vs_median": bt,
                    }
                    boot_rows.append({"target": m_key, "comparison": "model_vs_median_mae", **bt})
                    log(f"  gaggle {m_key:18s}: MAE={mae:.2f} (base {mae_b:.2f}), R2={r2:.3f}, Spearman={sp:.3f}")

                # Populate OOF for tasks with fixes, and full-fit predictions for tasks without fixes.
                ok_all = np.isfinite(y_sub)
                if int(ok_all.sum()) >= 8:
                    fin_mod = _make_reg(n_rounds, seed, min_child=min(20, max(3, int(ok_all.sum()) // 10)))
                    _fit_safe(fin_mod, X_g.iloc[np.flatnonzero(ok_all)], y_sub[ok_all])
                    compact_gaggle_models[m_key] = LC.compact_from_estimator(fin_mod, g_feats, sigmoid=False)
                    pred_all = fin_mod.predict(tasks[g_feats])
                    oof_gaggle[m_key] = pred_all
                    oof_gaggle[m_key][g_idx[ok_e]] = oof_p[ok_e]

    for m_key, _ in GAGGLE_TARGETS:
        tasks[f"pred_{m_key}"] = oof_gaggle[m_key]

    # ── Stage 2: Arrival-Time Gap Models (dt_p25..dt_p90 behind winner, minutes) ──
    arr_feats = [c for c in (g_feats + ARRIVAL_EXTRA_FEATURES) if c in tasks.columns and tasks[c].notna().any()]
    arrival_metrics: dict[str, Any] = {}
    compact_arrival_models: dict[str, Any] = {}

    if "dt_p50_min" in tasks.columns and arr_feats:
        has_a = tasks["dt_p50_min"].notna().to_numpy()
        a_idx = np.flatnonzero(has_a)
        ev_a = tasks.iloc[a_idx]["event_key"].astype(str).to_numpy()
        k_a = min(n_folds, int(len(np.unique(ev_a))))
        if len(a_idx) >= 10 and k_a >= 2:
            gkf_a = GroupKFold(n_splits=k_a)
            splits_a = list(gkf_a.split(a_idx, groups=ev_a))
            X_a = tasks.iloc[a_idx][arr_feats]
            win_min_a = (tasks.iloc[a_idx]["pred_winner_h"].to_numpy(dtype=np.float64) * 60.0)

            oof_arr_mat: dict[str, np.ndarray] = {}
            base_arr_mat: dict[str, np.ndarray] = {}
            for a_key, col in ARRIVAL_TARGETS:
                y_a = tasks.iloc[a_idx][col].to_numpy(dtype=np.float64)
                oof_p = np.full(len(a_idx), np.nan, dtype=np.float64)
                base_p = np.full(len(a_idx), np.nan, dtype=np.float64)
                for tr, te in splits_a:
                    ok_tr = np.isfinite(y_a[tr])
                    if int(ok_tr.sum()) < 8:
                        continue
                    tr_i = tr[ok_tr]
                    mod = _make_reg(n_rounds, seed + 10, min_child=min(20, max(3, len(tr_i) // 10)))
                    _fit_safe(mod, X_a.iloc[tr_i], y_a[tr_i])
                    oof_p[te] = np.maximum(0.0, mod.predict(X_a.iloc[te]))
                    # Proportional baseline: median(dt / pred_winner_min) * pred_winner_min
                    rat_med = float(np.median(y_a[tr_i] / np.maximum(win_min_a[tr_i], 30.0)))
                    base_p[te] = np.maximum(0.0, rat_med * win_min_a[te])
                oof_arr_mat[a_key] = oof_p
                base_arr_mat[a_key] = base_p

                ok_all = np.isfinite(y_a)
                if int(ok_all.sum()) >= 8:
                    fin_a = _make_reg(n_rounds, seed + 10, min_child=min(20, max(3, int(ok_all.sum()) // 10)))
                    _fit_safe(fin_a, X_a.iloc[np.flatnonzero(ok_all)], y_a[ok_all])
                    compact_arrival_models[a_key] = LC.compact_from_estimator(fin_a, arr_feats, sigmoid=False)

            # Enforce strict non-crossing monotonicity across predicted arrival quantiles (p25 <= p50 <= p75 <= p90).
            prev_p = np.zeros(len(a_idx), dtype=np.float64)
            for a_key, col in ARRIVAL_TARGETS:
                p_cur = np.maximum(oof_arr_mat[a_key], prev_p)
                prev_p = p_cur
                y_a = tasks.iloc[a_idx][col].to_numpy(dtype=np.float64)
                b_cur = base_arr_mat[a_key]
                ok_e = np.isfinite(y_a) & np.isfinite(p_cur)
                if int(ok_e.sum()) >= 5:
                    y_e, p_e, b_e = y_a[ok_e], p_cur[ok_e], b_cur[ok_e]
                    mae = float(np.mean(np.abs(y_e - p_e)))
                    mae_b = float(np.mean(np.abs(y_e - b_e)))
                    ss_tot = float(np.sum((y_e - np.mean(y_e)) ** 2))
                    r2 = 1.0 - float(np.sum((y_e - p_e) ** 2)) / max(ss_tot, 1e-9)
                    sp = float(spearmanr(y_e, p_e).statistic) if (np.std(y_e) > 1e-12 and np.std(p_e) > 1e-12) else float("nan")
                    bt = _clustered_paired_bootstrap(np.abs(y_e - p_e), np.abs(y_e - b_e), ev_a[ok_e], seed=seed)
                    arrival_metrics[a_key] = {
                        "n": int(len(y_e)), "mae_min": round(mae, 2), "baseline_mae_min": round(mae_b, 2),
                        "r2": round(r2, 4), "spearman": round(sp, 4) if math.isfinite(sp) else None,
                        "bootstrap_vs_ratio": bt,
                    }
                    boot_rows.append({"target": a_key, "comparison": "model_vs_ratio_mae_min", **bt})
                    log(f"  arrival {a_key:17s}: MAE={mae:.2f} min (ratio base {mae_b:.2f}), R2={r2:.3f}, Spearman={sp:.3f}")

    # ── Stage 3: Task v3 Readiness Ablation (does adding predicted gaggle/IQR help v2?) ──
    v3_ablation: dict[str, Any] = {}
    base_v3_feats = [c for c in GAGGLE_BASE_FEATURES if c in tasks.columns and tasks[c].notna().any() and c not in ("field_iqr", "en_c_share")]
    plus_v3_feats = base_v3_feats + [c for c in ("field_iqr", "en_c_share", "pred_lead_gaggle_size", "pred_nn_dist_km", "pred_solo_share") if c in tasks.columns and tasks[c].notna().any()]
    if len(plus_v3_feats) > len(base_v3_feats) and len(tasks) >= 20:
        for tgt_name, y_col in (("winner_kmh", "winner_kmh"), ("goal_share", "goal_share")):
            sub_t = tasks.dropna(subset=[y_col, "event_key"]).reset_index(drop=True)
            if len(sub_t) < 20 or sub_t["event_key"].nunique() < 2:
                continue
            k_t = min(n_folds, int(sub_t["event_key"].nunique()))
            gkf_t = GroupKFold(n_splits=k_t)
            ev_t = sub_t["event_key"].astype(str).to_numpy()
            y_t = sub_t[y_col].to_numpy(dtype=np.float64)
            p_base = np.zeros(len(sub_t), dtype=np.float64)
            p_plus = np.zeros(len(sub_t), dtype=np.float64)
            for tr, te in gkf_t.split(sub_t, groups=ev_t):
                m0 = _make_reg(n_rounds, seed + 20, min_child=min(20, max(4, len(tr) // 10)))
                m1 = _make_reg(n_rounds, seed + 20, min_child=min(20, max(4, len(tr) // 10)))
                _fit_safe(m0, sub_t.iloc[tr][base_v3_feats], y_t[tr])
                _fit_safe(m1, sub_t.iloc[tr][plus_v3_feats], y_t[tr])
                p_base[te] = m0.predict(sub_t.iloc[te][base_v3_feats])
                p_plus[te] = m1.predict(sub_t.iloc[te][plus_v3_feats])
            bt = _clustered_paired_bootstrap(np.abs(y_t - p_plus), np.abs(y_t - p_base), ev_t, seed=seed)
            v3_ablation[tgt_name] = {
                "n": int(len(sub_t)),
                "mae_base": round(float(np.mean(np.abs(y_t - p_base))), 4),
                "mae_plus_gaggle": round(float(np.mean(np.abs(y_t - p_plus))), 4),
                "bootstrap": bt,
            }
            boot_rows.append({"target": f"v3_ablation_{tgt_name}", "comparison": "plus_gaggle_vs_base_mae", **bt})

    # Export pure-NumPy compact bundle for `api/app.py`.
    compact_bundle = {
        "version": "gaggle_v1",
        "gaggle_models": compact_gaggle_models,
        "arrival_models": compact_arrival_models,
        "gaggle_features": g_feats,
        "arrival_features": arr_feats,
        "meta": {
            "tasks_total": int(len(tasks)),
            "tasks_with_gaggle": int(len(g_df)),
            "gaggle_radius_km": GAGGLE_RADIUS_KM,
            "gaggle_alt_m": GAGGLE_ALT_M,
        },
    }
    (out / "compact_gaggle_v1.json").write_text(json.dumps(compact_bundle, separators=(",", ":")), encoding="utf-8")
    pd.DataFrame(boot_rows).to_csv(out / "paired_bootstrap.csv", index=False)

    metrics = {
        "version": "gaggle_v1",
        "tasks_total": int(len(tasks)),
        "tasks_with_gaggle": int(len(g_df)),
        "tier_summary": tier_rows,
        "gaggle": gaggle_metrics,
        "arrivals": arrival_metrics,
        "v3_ablation": v3_ablation,
        "runtime_s": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    log(f"Saved Gaggle & Arrival Dynamics outputs to {out} in {metrics['runtime_s']} s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="database folder")
    parser.add_argument("--out", type=Path, help="output folder (default DB/models/gaggle_arrivals)")
    parser.add_argument("--max-tasks", type=int, default=0, help="optional task sample cap (0 = all)")
    parser.add_argument("--folds", type=int, default=5, help="competition-grouped CV folds")
    parser.add_argument("--rounds", type=int, default=200, help="boosting rounds")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    build_and_train_gaggle_arrivals(
        args.db, out_dir=args.out, max_tasks=args.max_tasks, n_folds=args.folds, n_rounds=args.rounds, seed=args.seed,
    )


if __name__ == "__main__":
    main()
