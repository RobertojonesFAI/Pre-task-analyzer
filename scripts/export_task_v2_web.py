#!/usr/bin/env python3
"""Export Task Model v2-slim artifacts for the browser (`web_data/`) and prediction API.

Reads the trained outputs of `scripts/task_model_v2.py` (`DB/models/task_v2/`) and the chip-hour
quantile maps from `scripts/forecast_multivar_eval.py` (`DB/models/forecast_multivar_eval/task_v2/`)
without re-running cross-validation (~10-15 s total), and writes:

  1. `DB/web_data/task_model.json`          compact `winner_kmh_slim` & `goal_share_slim` trees + OOF metrics
  2. `DB/web_data/tasks/<site_id>.json`     per-site task cards (`M5_slim_blend` OOF preds + `slim` features)
  3. `DB/models/task_v2/api_bundle.json`    compact trees for task, thermal sub-models, pilot goal & stopped + QMs
  4. `DB/models/task_v2/pilot_fields.parquet` anonymous pre-task numeric pilot vectors keyed only by `task_key`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from api import civlcomps as CC  # noqa: E402
from pta import lgb_compact as LC  # noqa: E402
import task_model_v2 as TM2  # noqa: E402


def _load_compact_models(models_dir: Path, meta: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Load compact nested-array trees from `compact_slim.json` or LightGBM `.txt` files."""
    pre_path = models_dir / "compact_slim.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.exists() else {}

    specs: list[tuple[str, str, list[str] | None, bool]] = [
        ("winner_kmh_slim", "winner_kmh_slim.txt", meta.get("slim_task_features"), False),
        ("goal_share_slim", "goal_share_slim.txt", meta.get("slim_task_features"), False),
        ("sub_core60_slim", "sub_core60_slim.txt", meta.get("sub_core60_features"), False),
        ("sub_ceiling_slim", "sub_ceiling_slim.txt", meta.get("sub_ceiling_features"), False),
        ("sub_climb_prob_slim", "sub_climb_prob_slim.txt", meta.get("sub_climb_features"), True),
        ("pilot_goal_slim", "pilot_goal_slim.txt", meta.get("slim_pilot_features"), True),
        ("stopped", "stopped.txt", meta.get("stopped_features"), True),
    ]
    out: dict[str, dict[str, Any] | None] = {}
    for key, fname, feats, sig in specs:
        txt_p = models_dir / fname
        if txt_p.exists():
            out[key] = LC.compact_from_txt(txt_p, feats=feats, sigmoid=sig)
        elif pre.get(key) is not None:
            out[key] = pre[key]
        else:
            out[key] = None
    if out["winner_kmh_slim"] is None or out["goal_share_slim"] is None:
        raise FileNotFoundError(f"Missing slim task models in {models_dir}; run scripts/task_model_v2.py first.")
    return out


def _web_metrics_format(v2_metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert `models/task_v2/metrics.json` into the schema expected by `web/src/scripts/tasks.ts`."""
    splits = v2_metrics.get("splits") or {}
    web_m: dict[str, Any] = {}
    for label in ("new competition", "new site"):
        stages = (splits.get(label) or {}).get("stages") or {}
        base = stages.get("M0_baseline_strict") or stages.get("M0_baseline") or {}
        best = stages.get("M5_slim_blend") or stages.get("M4_slim") or {}
        if base and best:
            web_m[f"winner_kmh|{label}"] = {
                "without weather": {
                    "mae": float(base.get("winner_kmh_mae", 0.0)),
                    "time_mae_min": float(base.get("winner_time_mae_min", 0.0)),
                    "within_15_min": float(base.get("within_15_min", 0.0)),
                    "within_30_min": float(base.get("within_30_min", 0.0)),
                },
                "with weather": {
                    "mae": float(best.get("winner_kmh_mae", 0.0)),
                    "time_mae_min": float(best.get("winner_time_mae_min", 0.0)),
                    "within_15_min": float(best.get("within_15_min", 0.0)),
                    "within_30_min": float(best.get("within_30_min", 0.0)),
                },
            }
            web_m[f"goal_share|{label}"] = {
                "without weather": {
                    "mae": round(float(base.get("goal_share_mae_pts", 0.0)) / 100.0, 5),
                    "within_10_points": float(base.get("within_10_pts", 0.0)),
                },
                "with weather": {
                    "mae": round(float(best.get("goal_share_mae_pts", 0.0)) / 100.0, 5),
                    "within_10_points": float(best.get("within_10_pts", 0.0)),
                },
            }
    return web_m


def compute_conformal_uncertainty(
    w: pd.DataFrame,
    fc_scores_path: Path | None = None,
) -> dict[str, Any]:
    """Compute split-conformal OOF residual quantiles (`P15–P85` / 70% and `P05–P95` / 90%)
    for winner's time and goal share on `M5_slim_blend`, with forecast inflation scaling."""
    out: dict[str, Any] = {"coverage_default": 0.70}

    # Winner time OOF residuals (actual_h - pred_h) on tasks with both actual and OOF predicted speed
    ok_t = (
        w["winner_h"].notna()
        & w["pred_winner_kmh"].notna()
        & w["ss_km"].notna()
        & (w["pred_winner_kmh"] > 1.0)
        & (w["winner_h"] > 0.1)
    )
    era5_u: dict[str, Any] = {}
    if int(ok_t.sum()) >= 15:
        pred_h = (w.loc[ok_t, "ss_km"] / w.loc[ok_t, "pred_winner_kmh"]).to_numpy(dtype=np.float64)
        act_h = w.loc[ok_t, "winner_h"].to_numpy(dtype=np.float64)
        res_min = (act_h - pred_h) * 60.0
        res_rel = (act_h - pred_h) / np.maximum(pred_h, 0.4)
        era5_u.update({
            "n_time": int(len(res_min)),
            "time_mae_min": round(float(np.mean(np.abs(res_min))), 2),
            "time_min_q15": round(float(np.quantile(res_min, 0.15)), 2),
            "time_min_q85": round(float(np.quantile(res_min, 0.85)), 2),
            "time_min_q05": round(float(np.quantile(res_min, 0.05)), 2),
            "time_min_q95": round(float(np.quantile(res_min, 0.95)), 2),
            "time_rel_q15": round(float(np.quantile(res_rel, 0.15)), 4),
            "time_rel_q85": round(float(np.quantile(res_rel, 0.85)), 4),
            "time_min_abs_q70": round(float(np.quantile(np.abs(res_min), 0.70)), 2),
            "time_min_abs_q90": round(float(np.quantile(np.abs(res_min), 0.90)), 2),
        })

    ok_g = w["goal_share"].notna() & w["pred_goal_share"].notna()
    if int(ok_g.sum()) >= 15:
        res_g = (w.loc[ok_g, "goal_share"] - w.loc[ok_g, "pred_goal_share"]).to_numpy(dtype=np.float64)
        era5_u.update({
            "n_goal": int(len(res_g)),
            "goal_mae": round(float(np.mean(np.abs(res_g))), 4),
            "goal_q15": round(float(np.quantile(res_g, 0.15)), 4),
            "goal_q85": round(float(np.quantile(res_g, 0.85)), 4),
            "goal_q05": round(float(np.quantile(res_g, 0.05)), 4),
            "goal_q95": round(float(np.quantile(res_g, 0.95)), 4),
            "goal_abs_q70": round(float(np.quantile(np.abs(res_g), 0.70)), 4),
            "goal_abs_q90": round(float(np.quantile(np.abs(res_g), 0.90)), 4),
        })

    # Empirical ERA5 -> Forecast uncertainty inflation ratio (from NB 17 paired 5-arch evaluation).
    t_scale, g_scale = 1.04, 1.026
    if fc_scores_path is not None and fc_scores_path.exists():
        try:
            sc = pd.read_csv(fc_scores_path)
            if {"arch", "mode", "winner_time_mae_min", "goal_share_mae_pts"} <= set(sc.columns):
                era_row = sc[(sc["arch"] == "v2_slim") & (sc["mode"] == "reanalysis")]
                fc_row = sc[(sc["arch"] == "v2_slim") & (sc["mode"].isin(["hourly_qm", "feature_qm"]))]
                if len(era_row) and len(fc_row):
                    et = float(era_row["winner_time_mae_min"].iloc[0])
                    ft = float(fc_row["winner_time_mae_min"].min())
                    eg = float(era_row["goal_share_mae_pts"].iloc[0])
                    fg = float(fc_row["goal_share_mae_pts"].min())
                    if et > 0 and ft > 0:
                        t_scale = float(np.clip(ft / et, 1.0, 1.35))
                    if eg > 0 and fg > 0:
                        g_scale = float(np.clip(fg / eg, 1.0, 1.35))
        except Exception:
            pass

    fc_u: dict[str, Any] = {}
    for k, v in era5_u.items():
        if k.startswith("time_") and k != "n_time":
            fc_u[k] = round(float(v) * t_scale, 4 if "rel" in k else 2)
        elif k.startswith("goal_") and k != "n_goal":
            fc_u[k] = round(float(v) * g_scale, 4)
        else:
            fc_u[k] = v
    fc_u["time_scale_vs_era5"] = round(t_scale, 4)
    fc_u["goal_scale_vs_era5"] = round(g_scale, 4)

    out["era5"] = era5_u
    out["forecast"] = fc_u
    return out


def export_pilot_elo_index_and_priors(
    db: Path,
    v2_dir: Path,
    pilot_df: pd.DataFrame,
    tasks_df: pd.DataFrame,
) -> tuple[int, dict[str, Any]]:
    """Export anonymous `pilot_elo_index.parquet` (keyed only by `civl_id` and hashed name,
    zero plain-text names) plus empirical `field_priors` (`by_class`, `wprs_to_elo`,
    `glider_classes`, and `presets`) for live CIVL Comps roster evaluation."""
    priors = json.loads(json.dumps(CC.DEFAULT_FIELD_PRIORS))

    # 1. Glider model -> class map from `DB/gliders.parquet` (~2,256 models, ~35 KB in JSON)
    gliders_p = db / "gliders.parquet"
    if gliders_p.exists():
        try:
            gdf = pd.read_parquet(gliders_p, columns=["glider_key", "glider_class"])
            gdf = gdf.dropna(subset=["glider_key", "glider_class"])
            valid_cls = {"CCC", "EN-D", "EN-C", "EN-B", "EN-A"}
            gmap = {
                str(r.glider_key): str(r.glider_class)
                for r in gdf.itertuples(index=False)
                if str(r.glider_key) and str(r.glider_class) in valid_cls
            }
            if gmap:
                priors["glider_classes"] = gmap
        except Exception:
            pass

    # 2. Per-class empirical priors from `pilot_df`
    if len(pilot_df) and "glider_class" in pilot_df.columns:
        by_cls = dict(priors["by_class"])
        for cls in ("CCC", "EN-D", "EN-C", "EN-B", "EN-A"):
            sub = pilot_df[pilot_df["glider_class"] == cls]
            if len(sub) >= 20:
                sr = sub["pilot_prev_speed_ratio"].dropna()
                by_cls[cls] = {
                    "rating": round(float(sub["rating_before"].median()), 1),
                    "prev_goal_rate": round(float(sub["pilot_prev_goal_rate"].median()), 3),
                    "prev_speed_ratio": round(float(sr.median()), 3) if len(sr) >= 10 else by_cls[cls]["prev_speed_ratio"],
                    "harness_code": round(float(sub["harness_code"].median()), 1) if "harness_code" in sub else by_cls[cls]["harness_code"],
                }
        priors["by_class"] = by_cls

    # 3. Anonymous `pilot_elo_index.parquet` from `pilot_ratings.parquet` + `pilots.parquet` + `results.parquet`
    pr_path = db / "pilot_ratings.parquet"
    elo_path = v2_dir / "pilot_elo_index.parquet"
    n_indexed = 0
    if pr_path.exists():
        pr = pd.read_parquet(pr_path, columns=["pilot_key", "rating", "tasks"]).drop_duplicates("pilot_key")
        if len(pr):
            # Calibrate `wprs_to_elo` curve quantiles against the real Elo distribution.
            if len(pr) >= 500:
                rated = pr[pr["tasks"] >= 3]["rating"].to_numpy(dtype=np.float64)
                if len(rated) >= 200:
                    qs = [0.999, 0.992, 0.975, 0.93, 0.85, 0.70, 0.50, 0.30, 0.15, 0.05]
                    priors["wprs_to_elo"] = {
                        "rank": [1, 10, 30, 80, 200, 500, 1000, 2000, 4000, 8000],
                        "elo": [round(float(np.quantile(rated, q)), 1) for q in qs],
                    }

            # Attach integer `civl_id` and hashed identity (plain names never written to disk).
            civl_map: dict[str, int] = {}
            hash_map: dict[str, str] = {}
            pilots_p = db / "pilots.parquet"
            if pilots_p.exists():
                import pyarrow.parquet as pq

                p_have = set(pq.ParquetFile(pilots_p).schema.names)
                p_cols = [c for c in ("pilot_key", "civl_id", "name", "nat") if c in p_have]
                pdf = pd.read_parquet(pilots_p, columns=p_cols).drop_duplicates("pilot_key")
                for r in pdf.itertuples(index=False):
                    pk = str(r.pilot_key)
                    cid_v = getattr(r, "civl_id", None)
                    if cid_v is not None and pd.notna(cid_v):
                        try:
                            iv = int(float(cid_v))
                            if iv > 0:
                                civl_map[pk] = iv
                        except (TypeError, ValueError):
                            pass
                    nm = getattr(r, "name", None)
                    nt = getattr(r, "nat", "")
                    if isinstance(nm, str) and nm.strip():
                        nh = CC.hash_pilot_identity(nm, nt)
                        if nh:
                            hash_map[pk] = nh

            # Parse `civl:<id>` directly from `pilot_key` when `pilots.parquet` lacks an entry.
            for pk in pr["pilot_key"].astype(str):
                if pk not in civl_map and pk.startswith("civl:"):
                    tail = pk.split(":", 1)[1]
                    if tail.isdigit():
                        civl_map[pk] = int(tail)

            # Aggregate each pilot's historical goal rate, speed ratio, and usual glider class.
            goal_rate_map: dict[str, float] = {}
            speed_ratio_map: dict[str, float] = {}
            glider_cls_map: dict[str, str] = {}
            res_p = db / "results.parquet"
            if res_p.exists():
                import pyarrow.parquet as pq

                r_have = set(pq.ParquetFile(res_p).schema.names)
                r_cols = [c for c in ("result_id", "task_key", "pilot_key", "status", "time_s", "name", "nat") if c in r_have]
                res = pd.read_parquet(res_p, columns=r_cols)
                res = res[~res["status"].isin(["abs", "dnf", "dsq"]) & res["pilot_key"].notna()].copy()
                # Also backfill name_hash from results if pilots.parquet missed any row.
                if "name" in res.columns:
                    sub_nh = res.drop_duplicates("pilot_key", keep="last")
                    for r in sub_nh.itertuples(index=False):
                        pk = str(r.pilot_key)
                        if pk not in hash_map:
                            nh = CC.hash_pilot_identity(getattr(r, "name", ""), getattr(r, "nat", ""))
                            if nh:
                                hash_map[pk] = nh

                res["in_goal"] = (res["status"] == "goal").astype(np.int32)
                if len(tasks_df) and {"task_key", "ss_km", "winner_kmh"} <= set(tasks_df.columns):
                    res = res.merge(
                        tasks_df[["task_key", "ss_km", "winner_kmh"]].drop_duplicates("task_key"),
                        on="task_key", how="left",
                    )
                    p_kmh = np.where(
                        (res["in_goal"] == 1) & (res["time_s"] > 0) & res["ss_km"].notna(),
                        res["ss_km"] / (res["time_s"] / 3600.0),
                        np.nan,
                    )
                    p_kmh = np.where((p_kmh >= 5.0) & (p_kmh <= 80.0), p_kmh, np.nan)
                    res["sr"] = np.where(np.isfinite(p_kmh) & (res["winner_kmh"] > 0), p_kmh / res["winner_kmh"], np.nan)
                else:
                    res["sr"] = np.nan

                agg = res.groupby("pilot_key", sort=False).agg(
                    n_res=("in_goal", "size"),
                    n_goal=("in_goal", "sum"),
                    sr_sum=("sr", "sum"),
                    sr_cnt=("sr", "count"),
                )
                for pk, row in agg.iterrows():
                    pk_s = str(pk)
                    nr = float(row["n_res"])
                    ng = float(row["n_goal"])
                    goal_rate_map[pk_s] = (ng + 2.5) / (nr + 5.0)
                    sc = float(row["sr_cnt"])
                    if sc > 0:
                        speed_ratio_map[pk_s] = (float(row["sr_sum"]) + 2.0 * 0.86) / (sc + 2.0)

                rg_p = db / "result_gliders.parquet"
                if rg_p.exists() and "result_id" in res.columns:
                    rg = pd.read_parquet(rg_p, columns=["result_id", "glider_class"]).dropna()
                    rm = res[["result_id", "pilot_key"]].merge(rg, on="result_id", how="inner")
                    if len(rm):
                        last_cls = rm.groupby("pilot_key", sort=False)["glider_class"].last()
                        glider_cls_map = {str(k): str(v) for k, v in last_cls.items()}

            idx_rows = []
            for r in pr.itertuples(index=False):
                pk = str(r.pilot_key)
                cid_i = civl_map.get(pk, -1)
                nh = hash_map.get(pk, "")
                if cid_i < 0 and not nh:
                    continue
                idx_rows.append({
                    "civl_id": int(cid_i),
                    "name_hash": nh,
                    "rating": float(r.rating),
                    "tasks": int(r.tasks),
                    "prev_goal_rate": float(goal_rate_map.get(pk, 0.45)),
                    "prev_speed_ratio": float(speed_ratio_map.get(pk, float("nan"))),
                    "usual_glider_class": str(glider_cls_map.get(pk, "")),
                })

            if idx_rows:
                idx_df = pd.DataFrame(idx_rows)
                idx_df["civl_id"] = idx_df["civl_id"].astype(np.int64)
                idx_df["rating"] = idx_df["rating"].astype(np.float32)
                idx_df["tasks"] = idx_df["tasks"].astype(np.int32)
                idx_df["prev_goal_rate"] = idx_df["prev_goal_rate"].astype(np.float32)
                idx_df["prev_speed_ratio"] = idx_df["prev_speed_ratio"].astype(np.float32)
                idx_df.to_parquet(elo_path, index=False)
                n_indexed = len(idx_df)

    return n_indexed, priors


def export_all(
    db: Path,
    v2_dir: Path | None = None,
    cal_path: Path | None = None,
    web_dir: Path | None = None,
) -> dict[str, Any]:
    v2 = v2_dir or (db / "models" / "task_v2")
    models_dir = v2 / "models"
    cal_file = cal_path or (db / "models" / "forecast_multivar_eval" / "task_v2" / "hourly_forecast_calibration.json")
    web = web_dir or (db / "web_data")
    (web / "tasks").mkdir(parents=True, exist_ok=True)

    meta = json.loads((models_dir / "meta.json").read_text(encoding="utf-8"))
    v2_metrics = json.loads((v2 / "metrics.json").read_text(encoding="utf-8"))
    compact = _load_compact_models(models_dir, meta)
    slim_feats: list[str] = list(compact["winner_kmh_slim"]["features"])

    # 1. Base tasks + slim features + OOF predictions
    t_base = TM2.build_base_task_table(db)
    feat_slim_p = v2 / "features_task_slim.parquet"
    feat_full_p = v2 / "features_task.parquet"
    feat_df = pd.read_parquet(feat_slim_p if feat_slim_p.exists() else feat_full_p)
    keep_f = ["task_key"] + [c for c in slim_feats if c in feat_df.columns and c not in t_base.columns]
    t = t_base.merge(feat_df[keep_f], on="task_key", how="left")
    for c in slim_feats:
        if c not in t.columns:
            t[c] = np.nan

    preds = pd.read_parquet(v2 / "predictions.parquet")
    pred_kmh_col = "M5_slim_blend_kmh_ev" if "M5_slim_blend_kmh_ev" in preds else "M4_slim_kmh_ev"
    pred_goal_col = "M5_slim_blend_goal_ev" if "M5_slim_blend_goal_ev" in preds else "M4_slim_goal_ev"

    if "M0_baseline_strict_kmh_ev" in preds and "M0_baseline_strict_goal_ev" in preds:
        preds["base_kmh"] = preds["M0_baseline_strict_kmh_ev"]
        preds["base_goal"] = preds["M0_baseline_strict_goal_ev"]
    else:
        base_cols = [f for f in TM2.STRICT_BASE_FEATURES if f in t_base and t_base[f].notna().any()]
        bk, bg = TM2._cv_task_only(t_base, base_cols, "event_key", n_splits=5, seed=7)
        b_df = pd.DataFrame({"task_key": t_base["task_key"].to_numpy(), "base_kmh": bk, "base_goal": bg})
        preds = preds.merge(b_df, on="task_key", how="left")

    p_keep = preds[["task_key", pred_kmh_col, pred_goal_col, "base_kmh", "base_goal"]].rename(
        columns={pred_kmh_col: "pred_winner_kmh", pred_goal_col: "pred_goal_share"}
    )
    w = t.merge(p_keep, on="task_key", how="left")

    events = pd.read_parquet(db / "events.parquet", columns=["event_key", "name"]).rename(columns={"name": "competition"})
    tk = pd.read_parquet(db / "tasks.parquet", columns=["task_key", "name"]).rename(columns={"name": "task"})
    w = w.merge(events, on="event_key", how="left").merge(tk, on="task_key", how="left")

    routes: dict[str, list[list[Any]]] = {}
    if (db / "turnpoints.parquet").exists():
        tp = pd.read_parquet(db / "turnpoints.parquet", columns=["task_key", "seq", "lat", "lon", "radius_m", "type"])
        tp = tp[tp["task_key"].isin(w["task_key"])].dropna(subset=["lat", "lon"]).sort_values(["task_key", "seq"])
        routes = {
            str(k): [
                [
                    round(float(r.lat), 5),
                    round(float(r.lon), 5),
                    int(r.radius_m) if pd.notna(r.radius_m) else 0,
                    str(r.type or ""),
                ]
                for r in g.itertuples(index=False)
            ]
            for k, g in tp.groupby("task_key")
        }

    # 2. Write web_data/task_model.json & web_data/tasks/<site_id>.json
    web_metrics = _web_metrics_format(v2_metrics)
    web_model_payload = {
        "version": "v2_slim",
        "targets": {
            "winner_kmh": compact["winner_kmh_slim"],
            "goal_share": compact["goal_share_slim"],
        },
        "metrics": web_metrics,
    }
    (web / "task_model.json").write_text(
        json.dumps(web_model_payload, separators=(",", ":")), encoding="utf-8"
    )

    n_sites = 0
    for site_id, g in w.groupby("site_id"):
        g = g.sort_values("date", ascending=False)
        rows = []
        for r in g.itertuples(index=False):
            x_vals = [
                None if pd.isna(getattr(r, f)) else round(float(getattr(r, f)), 4)
                for f in slim_feats
            ]
            rows.append({
                "key": r.task_key,
                "date": str(r.date)[:10],
                "competition": r.competition,
                "task": r.task,
                "km": round(float(r.ss_km), 1) if pd.notna(r.ss_km) else None,
                "pilots": int(r.launched),
                "winner_h": None if pd.isna(r.winner_h) else round(float(r.winner_h), 3),
                "goal": round(float(r.goal_share), 3) if pd.notna(r.goal_share) else 0.0,
                "pred_kmh": None if pd.isna(r.pred_winner_kmh) else round(float(r.pred_winner_kmh), 2),
                "pred_goal": None if pd.isna(r.pred_goal_share) else round(float(r.pred_goal_share), 3),
                "base_kmh": None if pd.isna(r.base_kmh) else round(float(r.base_kmh), 2),
                "base_goal": None if pd.isna(r.base_goal) else round(float(r.base_goal), 3),
                "route": routes.get(str(r.task_key), []),
                "x": x_vals,
            })
        (web / "tasks" / f"{site_id}.json").write_text(
            json.dumps({"version": "v2_slim", "features": slim_feats, "tasks": rows}, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
        n_sites += 1

    # 3. Write anonymous pre-task pilot fields table (strictly zero pilot_key / result_id / names)
    pilot_df = TM2.build_pilot_table(db, t_base)
    n_pilot_rows = 0
    pilot_parquet = v2 / "pilot_fields.parquet"
    if len(pilot_df):
        keep_anon = ["task_key"] + [c for c in LC.PILOT_ANON_COLS if c in pilot_df.columns]
        anon = pilot_df[keep_anon].copy()
        for c in anon.columns:
            if c not in ("task_key", "glider_class"):
                anon[c] = anon[c].astype(np.float32)
        anon.to_parquet(pilot_parquet, index=False)
        n_pilot_rows = len(anon)

    # 4. Write API bundle (`DB/models/task_v2/api_bundle.json`) including hourly forecast calibration QMs
    cal_models: dict[str, Any] = {}
    rec_qm_mode = "hourly_qm"
    rec_qm_apply = False
    if cal_file.exists():
        cal_raw = json.loads(cal_file.read_text(encoding="utf-8"))
        cal_models = cal_raw.get("models") or {}
        rec_qm_mode = str(cal_raw.get("recommended_qm_mode") or "hourly_qm")
        rec_qm_apply = bool(cal_raw.get("recommended_apply", True))

    blend_meta = meta.get("blend_weights") or {}
    w_slim_goal = float(blend_meta.get("blend_weight_slim_goal_task", 0.5))
    fc_scores_p = db / "models" / "forecast_multivar_eval" / "task_v2" / "task_v2_e2e_scores.csv"
    uncertainty_cfg = compute_conformal_uncertainty(w, fc_scores_path=fc_scores_p)
    n_elo_indexed, field_priors = export_pilot_elo_index_and_priors(db, v2, pilot_df, w)

    api_bundle = {
        "version": "v2_slim",
        "slim_task_features": slim_feats,
        "models": {
            "winner_kmh": compact["winner_kmh_slim"],
            "goal_share": compact["goal_share_slim"],
            "sub_core60": compact["sub_core60_slim"],
            "sub_ceiling": compact["sub_ceiling_slim"],
            "sub_climb_prob": compact["sub_climb_prob_slim"],
            "pilot_goal": compact["pilot_goal_slim"],
            "stopped": compact["stopped"],
        },
        "pilot_goal_calibration": meta.get("slim_pilot_goal_calibration"),
        "blend_weight_slim_goal_task": w_slim_goal,
        "uncertainty": uncertainty_cfg,
        "field_priors": field_priors,
        "forecast_calibration": {
            "recommended_qm_mode": rec_qm_mode,
            "recommended_apply": rec_qm_apply,
            "models": cal_models,
        },
    }
    bundle_path = v2 / "api_bundle.json"
    bundle_path.write_text(json.dumps(api_bundle, separators=(",", ":")), encoding="utf-8")

    summary = {
        "sites_exported": n_sites,
        "tasks_exported": int(len(w)),
        "pilot_rows_exported": n_pilot_rows,
        "elo_index_pilots": n_elo_indexed,
        "qm_models_loaded": sorted(cal_models.keys()),
        "web_model_mb": round((web / "task_model.json").stat().st_size / 1e6, 2),
        "api_bundle_mb": round(bundle_path.stat().st_size / 1e6, 2),
        "pilot_fields_mb": round(pilot_parquet.stat().st_size / 1e6, 2) if pilot_parquet.exists() else 0.0,
    }
    print(
        f"Exported v2_slim -> web_data ({n_sites} sites, {len(w):,} tasks, task_model.json={summary['web_model_mb']:.2f} MB) "
        f"& api_bundle.json={summary['api_bundle_mb']:.2f} MB (QM models={len(cal_models)}, "
        f"pilot_fields={summary['pilot_fields_mb']:.2f} MB, elo_index={n_elo_indexed:,} pilots)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="database folder")
    parser.add_argument("--v2-dir", type=Path, help="Task v2 folder (default DB/models/task_v2)")
    parser.add_argument("--cal", type=Path, help="hourly_forecast_calibration.json path")
    parser.add_argument("--web", type=Path, help="web_data output folder (default DB/web_data)")
    args = parser.parse_args()
    export_all(args.db, v2_dir=args.v2_dir, cal_path=args.cal, web_dir=args.web)


if __name__ == "__main__":
    main()
