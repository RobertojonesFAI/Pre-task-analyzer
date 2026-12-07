#!/usr/bin/env python3
"""Empirical backtest of the A* thermal route planner and leg-by-leg risk diagnostics
against real competition IGC flights (`fixes/`) and real landouts (`landings.parquet`).

Evaluates two core questions on historical competition tasks:
  1. Do top finishers' actual flight paths stay closer to the A* thermal line than to the
     straight FAI S7F line between cylinders, and does A* MacCready time correlate better
     with the official winner's time (overall and stratified by mountain vs flatland relief)?
  2. Do leg risk scores (`risk_score`, and optional learned `pred_landout_prob` from Thermal v1)
     predict where pilots actually land out along the task, and identify the true crux leg?

All paired gains are tested with competition-clustered bootstrap 95% confidence intervals.

Writes `DB/models/route_planner_eval/`:
    metrics.json, task_astar_eval.parquet, leg_landout_eval.parquet, paired_bootstrap.csv

    python3 scripts/eval_route_planner.py /content/drive/MyDrive/IGCS/database --max-tasks 400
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pta import grid, lgb_compact as LC, route_planner as RP, route_weather as RW, s7f  # noqa: E402
import task_baseline as TB  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


# ── Fast Vectorized Polyline & Leg Distance Helpers ──────────────────────────

def _polyline_min_dist_km(
    pts_lat: np.ndarray,
    pts_lon: np.ndarray,
    poly: list[list[float]],
) -> np.ndarray:
    """Minimum perpendicular distance (km) from each `(lat, lon)` fix to a polyline `[[lat, lon], ...]`."""
    n = len(pts_lat)
    if n == 0 or len(poly) < 2:
        return np.full(n, np.nan, dtype=np.float64)

    ref_lat = float(np.nanmedian(pts_lat))
    cos_lat = max(math.cos(math.radians(ref_lat)), 0.15)
    px = pts_lon * 111.32 * cos_lat
    py = pts_lat * 111.32

    vx = np.array([p[1] for p in poly], dtype=np.float64) * 111.32 * cos_lat
    vy = np.array([p[0] for p in poly], dtype=np.float64) * 111.32

    best_sq = np.full(n, np.inf, dtype=np.float64)
    for i in range(len(poly) - 1):
        ax, ay = vx[i], vy[i]
        dx = vx[i + 1] - ax
        dy = vy[i + 1] - ay
        seg_sq = dx * dx + dy * dy
        if seg_sq <= 1e-9:
            d_sq = (px - ax) ** 2 + (py - ay) ** 2
        else:
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / seg_sq, 0.0, 1.0)
            d_sq = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
        best_sq = np.minimum(best_sq, d_sq)
    return np.sqrt(best_sq)


def _nearest_leg_index(
    pts_lat: np.ndarray,
    pts_lon: np.ndarray,
    leg_segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(nearest_leg_idx, min_dist_km)` for each `(lat, lon)` point across active task legs."""
    n = len(pts_lat)
    if n == 0 or not leg_segments:
        return np.full(n, -1, dtype=np.int64), np.full(n, np.nan, dtype=np.float64)

    ref_lat = float(np.nanmedian(pts_lat))
    cos_lat = max(math.cos(math.radians(ref_lat)), 0.15)
    px = pts_lon * 111.32 * cos_lat
    py = pts_lat * 111.32

    best_sq = np.full(n, np.inf, dtype=np.float64)
    best_leg = np.full(n, -1, dtype=np.int64)
    for idx, ((la0, lo0), (la1, lo1)) in enumerate(leg_segments):
        ax, ay = lo0 * 111.32 * cos_lat, la0 * 111.32
        dx = (lo1 - lo0) * 111.32 * cos_lat
        dy = (la1 - la0) * 111.32
        seg_sq = dx * dx + dy * dy
        if seg_sq <= 1e-9:
            d_sq = (px - ax) ** 2 + (py - ay) ** 2
        else:
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / seg_sq, 0.0, 1.0)
            d_sq = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
        better = d_sq < best_sq
        best_sq = np.where(better, d_sq, best_sq)
        best_leg = np.where(better, idx, best_leg)
    return best_leg, np.sqrt(best_sq)


def _clustered_paired_bootstrap(
    diff: np.ndarray,
    clusters: np.ndarray,
    n_iter: int = 2000,
    seed: int = 7,
) -> dict[str, Any]:
    """Cluster-resampled paired bootstrap of `mean(diff)` (negative = A better than B)."""
    ok = np.isfinite(diff)
    d = diff[ok]
    cl = clusters[ok]
    if len(d) < 3:
        return {"n": int(len(d)), "clusters": int(len(np.unique(cl))), "mean": None, "ci95": None, "significant": False}

    uniq, inv = np.unique(cl, return_inverse=True)
    n_cl = len(uniq)
    cl_sum = np.bincount(inv, weights=d, minlength=n_cl)
    cl_cnt = np.bincount(inv, minlength=n_cl).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_cl, size=(n_iter, n_cl))
    boot = cl_sum[draws].sum(axis=1) / np.maximum(cl_cnt[draws].sum(axis=1), 1.0)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    mean_v = float(np.mean(d))
    return {
        "n": int(len(d)),
        "clusters": int(n_cl),
        "mean": round(mean_v, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_not_better": round(float(np.mean(boot >= 0.0)), 4),
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


def _slice_sorted(df: pd.DataFrame | None, key_col: str, keys: set[int]) -> pd.DataFrame | None:
    if df is None or not len(df) or not keys:
        return df.iloc[0:0] if df is not None else None
    arr = df[key_col].to_numpy()
    ranges: list[tuple[int, int]] = []
    for k in sorted(keys):
        lo = int(np.searchsorted(arr, k, side="left"))
        hi = int(np.searchsorted(arr, k, side="right"))
        if hi > lo:
            if ranges and ranges[-1][1] == lo:
                ranges[-1] = (ranges[-1][0], hi)
            else:
                ranges.append((lo, hi))
    if not ranges:
        return df.iloc[0:0]
    if len(ranges) == 1:
        return df.iloc[ranges[0][0]:ranges[0][1]]
    return pd.concat([df.iloc[lo:hi] for lo, hi in ranges], ignore_index=True)


def _prepare_sorted(df: pd.DataFrame | None, key_col: str) -> pd.DataFrame | None:
    if df is None or not len(df) or key_col not in df.columns:
        return df
    out = df.copy()
    out[key_col] = out[key_col].astype(np.int64)
    sort_cols = [key_col, "time"] if "time" in out.columns else [key_col]
    return out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def _load_sub_models(db: Path, bundle_path: Path | None, thermal_v1_path: Path | None) -> dict[str, dict[str, Any] | None]:
    sub: dict[str, dict[str, Any] | None] = {
        "sub_core60": None, "sub_ceiling": None, "sub_climb_prob": None, "landout_prob": None,
    }
    bp = bundle_path or (db / "models" / "task_v2" / "api_bundle.json")
    if bp.exists():
        b = json.loads(bp.read_text(encoding="utf-8"))
        mods = b.get("models") or {}
        for k in ("sub_core60", "sub_ceiling", "sub_climb_prob"):
            sub[k] = mods.get(k)
    else:
        c_p = db / "models" / "task_v2" / "models" / "compact_slim.json"
        if c_p.exists():
            cm = json.loads(c_p.read_text(encoding="utf-8"))
            sub["sub_core60"] = cm.get("sub_core60_slim")
            sub["sub_ceiling"] = cm.get("sub_ceiling_slim")
            sub["sub_climb_prob"] = cm.get("sub_climb_prob_slim")

    tv1 = thermal_v1_path or (db / "models" / "thermal_v1" / "compact_thermal_v1.json")
    if tv1.exists():
        tmod = json.loads(tv1.read_text(encoding="utf-8"))
        if tmod.get("landout_prob_fc") is not None:
            sub["landout_prob"] = tmod["landout_prob_fc"]
        elif tmod.get("landout_prob") is not None:
            sub["landout_prob"] = tmod["landout_prob"]
        if tmod.get("landout_calibration") is not None:
            sub["landout_calibration"] = tmod["landout_calibration"]
    return sub


# ── Main Evaluation Pipeline ─────────────────────────────────────────────────

def evaluate_route_planner(
    db: Path,
    out_dir: Path | None = None,
    max_tasks: int = 400,
    top_k_leaders: int = 10,
    seed: int = 7,
    bundle_path: Path | None = None,
    thermal_v1_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out = out_dir or (db / "models" / "route_planner_eval")
    out.mkdir(parents=True, exist_ok=True)

    sub_models = _load_sub_models(db, bundle_path, thermal_v1_path)
    has_landout_model = sub_models.get("landout_prob") is not None
    log(f"Loaded sub-models: core60={sub_models['sub_core60'] is not None}, "
        f"ceiling={sub_models['sub_ceiling'] is not None}, "
        f"climb={sub_models['sub_climb_prob'] is not None}, "
        f"landout_v1={has_landout_model}")

    # Load base valid competition tasks & turnpoints.
    tasks = TB.tasks_table(db)
    tp = pd.read_parquet(db / "turnpoints.parquet")
    tp = tp[tp["task_key"].isin(tasks["task_key"])].dropna(subset=["lat", "lon"]).sort_values(["task_key", "seq"])
    tp_groups: dict[str, list[dict[str, Any]]] = {}
    for tk, g in tp.groupby("task_key"):
        rows = [
            {
                "name": str(getattr(r, "name", "") or f"TP{i + 1:02d}"),
                "lat": float(r.lat),
                "lon": float(r.lon),
                "radius_m": float(r.radius_m) if pd.notna(getattr(r, "radius_m", np.nan)) else 400.0,
                "type": str(getattr(r, "type", "") or ""),
            }
            for i, r in enumerate(g.itertuples(index=False))
        ]
        if len(rows) >= 2:
            tp_groups[str(tk)] = rows

    tasks = tasks[tasks["task_key"].isin(tp_groups)].copy()
    if max_tasks and len(tasks) > max_tasks:
        tasks = tasks.sample(max_tasks, random_state=seed).sort_values("date").reset_index(drop=True)
    log(f"Evaluating {len(tasks):,} tasks ({tasks['event_key'].nunique()} competitions, {tasks['site_id'].nunique()} sites)")

    # Load hourly ERA5 + 1 km cells sorted for O(log N) slicing.
    raw_tables = RW.load_era5_hourly_tables(db, include_land=False)
    for k in ("single", "levels", "extra", "static", "elev"):
        raw_tables[k] = _prepare_sorted(raw_tables.get(k), "chip_id")
    raw_tables["cells"] = _prepare_sorted(raw_tables.get("cells"), "cell_id")

    def _cell_slicer(cids: set[int]) -> pd.DataFrame | None:
        return _slice_sorted(raw_tables.get("cells"), "cell_id", cids)

    # Load results & landings for top-K finishers and leg landout counts.
    import pyarrow.parquet as pq

    res_have = set(pq.ParquetFile(db / "results.parquet").schema.names)
    res_cols = [c for c in ("result_id", "task_key", "status", "time_s") if c in res_have]
    res_df = pd.read_parquet(db / "results.parquet", columns=res_cols)
    res_df = res_df[res_df["task_key"].isin(tasks["task_key"])].copy()

    tracks_by_task: dict[str, set[str]] = {}
    if (db / "flights.parquet").exists():
        fl = pd.read_parquet(db / "flights.parquet", columns=["track_id", "task_key", "result_id", "error", "same_flight_as"])
        ok_fl = fl["task_key"].isin(tasks["task_key"]) & fl["error"].isna() & fl["same_flight_as"].isna()
        fl = fl[ok_fl]
        if len(fl):
            fl_r = fl.merge(res_df[["result_id", "status", "time_s"]], on="result_id", how="inner")
            fin = fl_r[(fl_r["status"] == "goal") & fl_r["time_s"].notna() & (fl_r["time_s"] > 0)]
            for tk, g in fin.groupby("task_key"):
                top_ids = g.sort_values("time_s").head(top_k_leaders)["track_id"].astype(str).tolist()
                if top_ids:
                    tracks_by_task[str(tk)] = set(top_ids)

    landings_by_task: dict[str, pd.DataFrame] = {}
    if (db / "landings.parquet").exists():
        ld = pd.read_parquet(db / "landings.parquet")
        ld = ld[ld["task_key"].isin(tasks["task_key"])].copy()
        if "is_drive" in ld:
            ld = ld[~ld["is_drive"].fillna(False).astype(bool)]
        if "result_id" in ld and "result_id" in res_df:
            ld = ld.merge(res_df[["result_id", "status"]], on="result_id", how="left")
            ld = ld[ld["status"] == "lo"]
        for tk, g in ld.groupby("task_key"):
            landings_by_task[str(tk)] = g[["lat", "lon"]].dropna()

    fixes_dir = db / "fixes"
    task_rows: list[dict[str, Any]] = []
    leg_rows: list[dict[str, Any]] = []

    for row in tasks.itertuples(index=False):
        tk = str(row.task_key)
        tps = tp_groups[tk]
        pts = [[p["lat"], p["lon"], p["radius_m"]] for p in tps]
        tp_names = [p["name"] for p in tps]
        opt = s7f.optimize_task_route(tps)
        opt_route = opt["route"] if len(opt["route"]) == len(pts) else None

        # Resolve task flying window in UTC.
        start_solar = float(row.start_solar_h) if pd.notna(row.start_solar_h) else float(RW.DEFAULT_WINDOW[0])
        win_h = float(row.window_h) if pd.notna(row.window_h) and row.window_h > 0 else 3.5
        win_h = min(max(win_h, 0.5), float(RW.MAX_WINDOW_H))
        start_utc = pd.Timestamp(row.date) + pd.Timedelta(hours=start_solar - float(row.lon) / 15.0)
        end_utc = start_utc + pd.Timedelta(hours=win_h)

        # Build route segments & slice corridor tables.
        seg = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts])
        if not len(seg):
            continue
        seg.insert(0, "task_key", tk)
        seg["has_route"] = True
        lats_all = [p[0] for p in pts]
        lons_all = [p[1] for p in pts]
        pad = 0.35
        corridor_chips = set(int(c) for c in grid.chips_in_box(
            min(lats_all) - pad, max(lats_all) + pad, min(lons_all) - pad, max(lons_all) + pad
        ))
        corridor_chips.update(int(c) for c in seg["chip_id"].unique())
        seg_cells = set(int(c) for c in seg["cell_id"].unique())

        tbls = {k: _slice_sorted(raw_tables.get(k), "chip_id", corridor_chips) for k in ("single", "levels", "extra", "static", "elev")}
        tbls["cells"] = _cell_slicer(seg_cells)
        tbls["land"] = None

        # Evaluate leg panels & sub-model predictions (matching live API).
        one_task = pd.DataFrame([{
            "task_key": tk, "event_key": row.event_key, "site_id": row.site_id,
            "date": str(row.date)[:10], "lat": float(row.lat), "lon": float(row.lon),
            "ss_km": float(row.ss_km), "start_utc": start_utc, "end_utc": end_utc,
        }])
        try:
            wx_df, diag = RW.extract_hourly_route_features(
                one_task, seg, tbls, include_terrain=True, include_land=False, return_panels=True,
            )
        except Exception:
            continue
        if tk not in wx_df.index:
            continue
        wx_row = wx_df.loc[tk]
        lead_panel = diag.get("lead_panel", pd.DataFrame())
        pack_panel = diag.get("pack_panel", pd.DataFrame())

        sub_df, seg_preds = LC.predict_sub_features_compact(
            sub_models,
            lead_panel,
            pack_panel,
            pd.Index([tk], name="task_key"),
            diag.get("task_window_h", {tk: win_h}),
            return_segment_preds=True,
        )
        sub_row = sub_df.loc[tk] if tk in sub_df.index else pd.Series(dtype=float)
        if has_landout_model and len(lead_panel):
            cells_halo = RP.slice_cells_box(
                raw_tables.get("cells"),
                min(lats_all) - 0.10, max(lats_all) + 0.10,
                min(lons_all) - 0.10, max(lons_all) + 0.10,
            )
            p_lo = RP.predict_landout_prob(
                lead_panel,
                sub_models,
                usable_m=seg_preds.get("u_lead"),
                p_low=seg_preds.get("p_low_lead"),
                cells_context=cells_halo,
            )
            if p_lo is not None:
                seg_preds["p_landout_lead"] = p_lo

        legs_diag, diff_info = RP.summarize_legs_and_difficulty(
            lead_panel, pack_panel, seg_preds, pts,
            goal_share=float(row.goal_share), stopped_prob=0.0,
            mc_pack_margin_h=sub_row.get("mc_sub_margin_pack_h"), tp_names=tp_names,
        )

        # Plan A* route.
        astar = RP.plan_astar_route(
            pts, start_utc, end_utc, tbls, sub_models,
            opt_route=opt_route, glider_class="CCC", cell_slicer=_cell_slicer,
        )

        # Geometric comparison vs top-K finishers' actual 5 s cruise fixes (when fixes/ exists).
        astar_med_km = float("nan")
        straight_med_km = float("nan")
        n_leader_fixes = 0
        fix_file = fixes_dir / f"{tk.replace(':', '_')}.parquet"
        if astar is not None and fix_file.exists():
            fx = pd.read_parquet(fix_file, columns=["track_id", "lat", "lon", "circling"])
            if tk in tracks_by_task:
                fx = fx[fx["track_id"].astype(str).isin(tracks_by_task[tk])]
            if "circling" in fx:
                cruise = fx[~fx["circling"].fillna(False).astype(bool)]
                if len(cruise) >= 20:
                    fx = cruise
            fx = fx.dropna(subset=["lat", "lon"])
            if len(fx) >= 20:
                f_lat = fx["lat"].to_numpy(dtype=np.float64)
                f_lon = fx["lon"].to_numpy(dtype=np.float64)
                straight_poly = opt_route if opt_route is not None else [[p[0], p[1]] for p in pts]
                d_a = _polyline_min_dist_km(f_lat, f_lon, astar["coordinates"])
                d_s = _polyline_min_dist_km(f_lat, f_lon, straight_poly)
                astar_med_km = float(np.nanmedian(d_a))
                straight_med_km = float(np.nanmedian(d_s))
                n_leader_fixes = int(len(fx))

        relief_5km = float(wx_row.get("route_relief_5km_mean", np.nan))
        act_win_min = float(row.winner_h * 60.0) if pd.notna(row.winner_h) else float("nan")
        if astar is not None:
            task_rows.append({
                "task_key": tk,
                "event_key": str(row.event_key),
                "site_id": str(row.site_id),
                "ss_km": float(row.ss_km),
                "launched": int(row.launched),
                "goal_share": float(row.goal_share),
                "actual_winner_min": act_win_min,
                "astar_time_min": float(astar["astar_time_min"]),
                "straight_time_min": float(astar["straight_time_min"]),
                "astar_detour_pct": float(astar["detour_pct"]),
                "risk_cost_saved_min": float(astar["risk_cost_saved_min"]),
                "astar_med_dist_km": astar_med_km,
                "straight_med_dist_km": straight_med_km,
                "n_leader_fixes": n_leader_fixes,
                "relief_5km": relief_5km,
                "difficulty_score": int(diff_info["score"]),
            })

        # Leg-by-leg landout assignment.
        ld_df = landings_by_task.get(tk)
        if legs_diag and ld_df is not None and len(ld_df):
            to_lat, to_lon = pts[0][0], pts[0][1]
            ld_lat = ld_df["lat"].to_numpy(dtype=np.float64)
            ld_lon = ld_df["lon"].to_numpy(dtype=np.float64)
            dist_to = np.array([float(RW.km_between(to_lat, to_lon, la, lo)) for la, lo in zip(ld_lat, ld_lon)])
            away = dist_to >= 2.0
            ld_lat, ld_lon = ld_lat[away], ld_lon[away]
            if len(ld_lat):
                leg_segs = [
                    ((pts[lg["from_idx"]][0], pts[lg["from_idx"]][1]), (pts[lg["to_idx"]][0], pts[lg["to_idx"]][1]))
                    for lg in legs_diag
                ]
                l_idx, l_dist = _nearest_leg_index(ld_lat, ld_lon, leg_segs)
                valid_ld = (l_idx >= 0) & (l_dist <= 20.0)
                counts = np.bincount(l_idx[valid_ld], minlength=len(legs_diag))
                max_cnt = int(counts.max()) if len(counts) else 0
                for j, lg in enumerate(legs_diag):
                    cnt = int(counts[j])
                    leg_rows.append({
                        "task_key": tk,
                        "event_key": str(row.event_key),
                        "site_id": str(row.site_id),
                        "leg": int(lg["leg"]),
                        "n_legs": len(legs_diag),
                        "km": float(lg["km"]),
                        "risk_score": int(lg["risk_score"]),
                        "risk_level": str(lg["risk_level"]),
                        "is_crux_pred": bool(lg["is_crux"]),
                        "pred_landout_prob": lg.get("pred_landout_prob"),
                        "pred_landout_exposure": lg.get("pred_landout_exposure"),
                        "landouts": cnt,
                        "launched": int(row.launched),
                        "landout_share": cnt / max(int(row.launched), 1),
                        "is_crux_actual": bool(max_cnt >= 3 and cnt == max_cnt),
                    })

    t_df = pd.DataFrame(task_rows)
    l_df = pd.DataFrame(leg_rows)
    t_df.to_parquet(out / "task_astar_eval.parquet", index=False)
    l_df.to_parquet(out / "leg_landout_eval.parquet", index=False)

    # Aggregate metrics & competition-clustered paired bootstraps.
    metrics: dict[str, Any] = {
        "tasks_evaluated": int(len(t_df)),
        "legs_evaluated": int(len(l_df)),
        "has_landout_model_v1": has_landout_model,
        "astar_geometry": {},
        "astar_timing": {},
        "leg_risk": {},
    }
    boot_rows: list[dict[str, Any]] = []

    if len(t_df):
        geom = t_df.dropna(subset=["astar_med_dist_km", "straight_med_dist_km"])
        if len(geom):
            diff_g = (geom["astar_med_dist_km"] - geom["straight_med_dist_km"]).to_numpy(dtype=np.float64)
            b_all = _clustered_paired_bootstrap(diff_g, geom["event_key"].to_numpy(), seed=seed)
            metrics["astar_geometry"]["overall"] = {
                "tasks_with_fixes": int(len(geom)),
                "astar_med_dist_km": round(float(geom["astar_med_dist_km"].mean()), 3),
                "straight_med_dist_km": round(float(geom["straight_med_dist_km"].mean()), 3),
                "closer_share": round(float((diff_g < 0).mean()), 3),
                "bootstrap": b_all,
            }
            boot_rows.append({"metric": "astar_minus_straight_dist_km", "slice": "overall", **b_all})

            for label, mask in (
                ("mountain_relief_ge_500m", geom["relief_5km"] >= 500.0),
                ("flatland_relief_lt_500m", geom["relief_5km"] < 500.0),
            ):
                sub_g = geom[mask]
                if len(sub_g) >= 5:
                    dg = (sub_g["astar_med_dist_km"] - sub_g["straight_med_dist_km"]).to_numpy(dtype=np.float64)
                    b_s = _clustered_paired_bootstrap(dg, sub_g["event_key"].to_numpy(), seed=seed)
                    metrics["astar_geometry"][label] = {
                        "tasks": int(len(sub_g)),
                        "astar_med_dist_km": round(float(sub_g["astar_med_dist_km"].mean()), 3),
                        "straight_med_dist_km": round(float(sub_g["straight_med_dist_km"].mean()), 3),
                        "closer_share": round(float((dg < 0).mean()), 3),
                        "bootstrap": b_s,
                    }
                    boot_rows.append({"metric": "astar_minus_straight_dist_km", "slice": label, **b_s})

        tm = t_df.dropna(subset=["actual_winner_min", "astar_time_min", "straight_time_min"])
        if len(tm) >= 5:
            y = tm["actual_winner_min"].to_numpy(dtype=np.float64)
            ta = tm["astar_time_min"].to_numpy(dtype=np.float64)
            ts = tm["straight_time_min"].to_numpy(dtype=np.float64)
            # Linear-scaled MacCready time vs actual winner time (removes constant polar offset).
            r_a = float(np.corrcoef(ta, y)[0, 1]) if np.std(ta) > 1e-6 and np.std(y) > 1e-6 else float("nan")
            r_s = float(np.corrcoef(ts, y)[0, 1]) if np.std(ts) > 1e-6 and np.std(y) > 1e-6 else float("nan")
            sp_a = float(spearmanr(ta, y).statistic)
            sp_s = float(spearmanr(ts, y).statistic)
            metrics["astar_timing"] = {
                "tasks": int(len(tm)),
                "pearson_astar": round(r_a, 4) if math.isfinite(r_a) else None,
                "pearson_straight": round(r_s, 4) if math.isfinite(r_s) else None,
                "spearman_astar": round(sp_a, 4) if math.isfinite(sp_a) else None,
                "spearman_straight": round(sp_s, 4) if math.isfinite(sp_s) else None,
                "mean_detour_pct": round(float(tm["astar_detour_pct"].mean()), 2),
            }

    if len(l_df) >= 5:
        sp_leg = float(spearmanr(l_df["risk_score"], l_df["landout_share"]).statistic)
        y_hi = (l_df["landout_share"] >= 0.15).astype(int).to_numpy()
        auc_hi = float(roc_auc_score(y_hi, l_df["risk_score"])) if len(np.unique(y_hi)) == 2 else None

        # Top-1 crux hit rate across multi-leg tasks that had a clear crux (>=3 landouts).
        multi = l_df[l_df["n_legs"] >= 2]
        crux_hits, crux_rand = [], []
        for _, g in multi.groupby("task_key"):
            if not g["is_crux_actual"].any():
                continue
            top_pred = g.sort_values("risk_score", ascending=False).iloc[0]
            crux_hits.append(1.0 if bool(top_pred["is_crux_actual"]) else 0.0)
            crux_rand.append(1.0 / len(g))

        by_level = (
            l_df.groupby("risk_level", observed=True)
            .agg(legs=("landout_share", "size"), mean_landout_share=("landout_share", "mean"), mean_landouts=("landouts", "mean"))
            .reset_index()
            .to_dict(orient="records")
        )
        metrics["leg_risk"] = {
            "legs": int(len(l_df)),
            "spearman_risk_vs_landout_share": round(sp_leg, 4) if math.isfinite(sp_leg) else None,
            "auc_high_landout_leg_ge_15pct": round(auc_hi, 4) if auc_hi is not None else None,
            "crux_tasks": len(crux_hits),
            "crux_top1_hit_rate": round(float(np.mean(crux_hits)), 4) if crux_hits else None,
            "crux_random_baseline": round(float(np.mean(crux_rand)), 4) if crux_rand else None,
            "by_risk_level": by_level,
        }
        if l_df["pred_landout_prob"].notna().sum() >= 5:
            sub_lo = l_df.dropna(subset=["pred_landout_prob"])
            sp_lo = float(spearmanr(sub_lo["pred_landout_prob"], sub_lo["landout_share"]).statistic)
            metrics["leg_risk"]["spearman_landout_v1_vs_landout_share"] = round(sp_lo, 4) if math.isfinite(sp_lo) else None
        if "pred_landout_exposure" in l_df and l_df["pred_landout_exposure"].notna().sum() >= 5:
            sub_ex = l_df.dropna(subset=["pred_landout_exposure"])
            sp_ex = float(spearmanr(sub_ex["pred_landout_exposure"], sub_ex["landout_share"]).statistic)
            metrics["leg_risk"]["spearman_exposure_v1_vs_landout_share"] = round(sp_ex, 4) if math.isfinite(sp_ex) else None
            y_hi_ex = (sub_ex["landout_share"] >= 0.15).astype(int).to_numpy()
            if len(np.unique(y_hi_ex)) == 2:
                metrics["leg_risk"]["auc_landout_v1_high_leg_ge_15pct"] = round(
                    float(roc_auc_score(y_hi_ex, sub_ex["pred_landout_exposure"])), 4,
                )
            multi_ex = sub_ex[sub_ex["n_legs"] >= 2]
            ex_hits = []
            for _, g in multi_ex.groupby("task_key"):
                if not g["is_crux_actual"].any():
                    continue
                top_ex = g.sort_values("pred_landout_exposure", ascending=False).iloc[0]
                ex_hits.append(1.0 if bool(top_ex["is_crux_actual"]) else 0.0)
            if ex_hits:
                metrics["leg_risk"]["crux_top1_hit_rate_landout_v1"] = round(float(np.mean(ex_hits)), 4)

    metrics["runtime_s"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(boot_rows).to_csv(out / "paired_bootstrap.csv", index=False)
    log(f"Route planner backtest complete in {metrics['runtime_s']} s -> {out}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="database folder")
    parser.add_argument("--out", type=Path, help="output folder (default DB/models/route_planner_eval)")
    parser.add_argument("--max-tasks", type=int, default=400, help="tasks to sample (0 = all)")
    parser.add_argument("--top-k", type=int, default=10, help="top-K goal finishers for geometric comparison")
    parser.add_argument("--bundle", type=Path, help="optional path to api_bundle.json")
    parser.add_argument("--thermal-v1", type=Path, help="optional path to compact_thermal_v1.json")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    evaluate_route_planner(
        args.db,
        out_dir=args.out,
        max_tasks=args.max_tasks,
        top_k_leaders=args.top_k,
        seed=args.seed,
        bundle_path=args.bundle,
        thermal_v1_path=args.thermal_v1,
    )


if __name__ == "__main__":
    main()
