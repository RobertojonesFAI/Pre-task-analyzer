"""Pre-task Analyzer API: predictions for a task a committee draws on the map.

Runs on the OptiPlex behind a Cloudflare Tunnel (api/README.md). The web page calls it to evaluate
a route drawn on the map using either:
  - a past competition day's 1 h ERA5 reanalysis + 1 km DEM cells (same day, same pilots, new route/start), or
  - live Open-Meteo forecasts (5 pressure levels + surface, chip-hour quantile mapped to ERA5, plus
    multi-model mean/median blend) with a past competition day's anonymous pilot field as template.

Serves Task Model `v2_slim` (`M5_slim_blend` + regularized thermal sub-models + `pilot_goal_slim`
blend + `hourly_qm` + auxiliary `P(stopped)`) when `models/task_v2/api_bundle.json` is present, and
falls back cleanly to legacy `v1` (`web_data/task_model.json`) during rollout if absent.

    PTA_DB=C:/pta/database  python -m uvicorn api.app:app --host 127.0.0.1 --port 8000

Endpoints:
    GET  /health           what is loaded (including model_version and qm_models)
    GET  /forecast/models  forecast models available for a site (and optional date)
    POST /predict          predict winner's time, goal share, and stop risk for a route (ERA5 or forecast)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import date as date_cls
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from pta import lgb_compact as LC, route_weather as RW  # noqa: E402
import task_model as TM  # noqa: E402
from api import forecast as FC  # noqa: E402

DB = Path(os.environ.get("PTA_DB", ROOT / "database"))
WEB = Path(os.environ.get("PTA_WEB", DB / "web_data"))
ORIGINS = [o.strip() for o in os.environ.get("PTA_ORIGINS", "*").split(",") if o.strip()]
MAX_POINTS, MAX_KM, MAX_FROM_SITE_DEG = 25, 400.0, 3.0

WEATHER_KEEP_V1 = [
    "blh_mean", "blh_max", "usable_m", "cloud_base_above_m", "sensible_heat_wm2", "sunshine_wm2",
    "cloud_total", "cape", "wind100", "tailwind_100", "wind_700", "tailwind_700", "crosswind_700",
    "lapse_850_700", "rain_mm", "route_chips",
]

WEATHER_KEEP_V2 = [
    *WEATHER_KEEP_V1,
    "usable_lead_mean", "usable_lead_min", "gust10_max_h",
    "wind_flt_mean", "tail_lead_mean", "tail_lead_min_leg", "tail_pack_mean", "cross_lead_mean",
    "pred_core60_lead_mean", "pred_usable_lead_mean", "mc_sub_speed_lead_kmh",
]

app = FastAPI(title="Pre-task Analyzer API", version="2")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
STATE: dict[str, Any] = {}


# ── Zero-Overhead Sorted Table Slicing ───────────────────────────────────────

def _prepare_sorted_df(df: pd.DataFrame | None, key_col: str) -> pd.DataFrame | None:
    """Sort `df` once at startup by integer `key_col` (and `time` if present) for O(log N) slicing."""
    if df is None or not len(df) or key_col not in df.columns:
        return df
    out = df
    if out[key_col].dtype != np.int64:
        out = out.copy()
        out[key_col] = out[key_col].astype(np.int64)
    sort_cols = [key_col, "time"] if "time" in out.columns else ([key_col, "time3"] if "time3" in out.columns else [key_col])
    if not out[key_col].is_monotonic_increasing:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return out


def _slice_sorted_int(df: pd.DataFrame | None, key_col: str, keys: list[int] | set[int]) -> pd.DataFrame | None:
    """Extract all rows matching `keys` from a `key_col`-sorted DataFrame in O(K log N) time."""
    if df is None or not len(df) or not keys:
        return df.iloc[0:0] if df is not None else None
    arr = df[key_col].to_numpy()
    ranges: list[tuple[int, int]] = []
    for k in sorted(int(x) for x in keys):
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
        lo, hi = ranges[0]
        return df.iloc[lo:hi]
    return pd.concat([df.iloc[lo:hi] for lo, hi in ranges], ignore_index=True)


def _slice_tables(
    tables: dict[str, pd.DataFrame | None],
    chips: list[int] | set[int],
    cells: list[int] | set[int] | None = None,
) -> dict[str, pd.DataFrame | None]:
    """Slice global weather & terrain tables down to a single route's chips and 1 km cells."""
    out: dict[str, pd.DataFrame | None] = {}
    for k in ("single", "levels", "extra", "static", "elev"):
        out[k] = _slice_sorted_int(tables.get(k), "chip_id", chips)
    out["land"] = None
    if cells is not None and tables.get("cells") is not None:
        out["cells"] = _slice_sorted_int(tables.get("cells"), "cell_id", cells)
    else:
        out["cells"] = None
    return out


def _index_pilot_fields(df: pd.DataFrame | None) -> tuple[pd.DataFrame | None, dict[str, tuple[int, int]]]:
    if df is None or not len(df) or "task_key" not in df.columns:
        return None, {}
    s = df.sort_values("task_key", kind="mergesort").reset_index(drop=True)
    keys, starts, counts = np.unique(s["task_key"].astype(str).to_numpy(), return_index=True, return_counts=True)
    idx = {str(k): (int(st), int(st + ct)) for k, st, ct in zip(keys, starts, counts)}
    return s, idx


def _pilot_rows_for_task(task_key: str) -> pd.DataFrame | None:
    pdf = STATE.get("pilot_df")
    pidx = STATE.get("pilot_idx") or {}
    if pdf is None or task_key not in pidx:
        return None
    lo, hi = pidx[task_key]
    return pdf.iloc[lo:hi]


# ── Legacy v1 Tree Evaluator ─────────────────────────────────────────────────

def evaluate(trees, x):
    s = 0.0
    for node in trees:
        while isinstance(node, list):
            f, thr, nan_left, left, right = node
            v = x[f]
            node = (left if nan_left else right) if v is None or (isinstance(v, float) and math.isnan(v)) else (
                left if v <= thr else right)
        s += node
    return s


# ── Startup & Health ─────────────────────────────────────────────────────────

def load_from(db_dir: Path | None = None, web_dir: Path | None = None) -> None:
    """Load site metadata, model bundle (`v2_slim` when present, else `v1`), and ERA5/terrain tables."""
    global DB, WEB
    if db_dir is not None:
        DB = Path(db_dir)
    if web_dir is not None:
        WEB = Path(web_dir)
    elif db_dir is not None:
        WEB = DB / "web_data"

    t0 = time.time()
    site_tasks.cache_clear()
    STATE.clear()
    STATE["db"] = DB
    STATE["web"] = WEB
    STATE["model"] = json.loads((WEB / "task_model.json").read_text(encoding="utf-8"))
    STATE["sites"] = {s["id"]: s for s in json.loads((WEB / "sites.json").read_text(encoding="utf-8"))}

    bundle_candidates = [
        DB / "models" / "task_v2" / "api_bundle.json",
        WEB / "task_v2_api_bundle.json",
    ]
    bundle_path = next((p for p in bundle_candidates if p.exists()), None)

    if bundle_path is not None:
        v2_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        STATE["v2"] = v2_bundle
        STATE["model_version"] = str(v2_bundle.get("version") or "v2_slim")

        raw_tables = RW.load_era5_hourly_tables(DB, include_land=False)
        for k in ("single", "levels", "extra", "static", "elev"):
            raw_tables[k] = _prepare_sorted_df(raw_tables.get(k), "chip_id")
        raw_tables["cells"] = _prepare_sorted_df(raw_tables.get("cells"), "cell_id")
        STATE["tables"] = raw_tables

        pilot_candidates = [
            bundle_path.parent / "pilot_fields.parquet",
            DB / "models" / "task_v2" / "pilot_fields.parquet",
        ]
        pilot_path = next((p for p in pilot_candidates if p.exists()), None)
        pdf = pd.read_parquet(pilot_path) if pilot_path is not None else None
        STATE["pilot_df"], STATE["pilot_idx"] = _index_pilot_fields(pdf)
    else:
        STATE["v2"] = None
        STATE["model_version"] = str(STATE["model"].get("version") or "v1")
        raw_tables = TM.load_tables(DB)
        for k in ("single", "levels", "extra", "static", "elev"):
            if k in raw_tables:
                raw_tables[k] = _prepare_sorted_df(raw_tables.get(k), "chip_id")
        STATE["tables"] = raw_tables
        STATE["pilot_df"], STATE["pilot_idx"] = None, {}

    STATE["loaded_s"] = round(time.time() - t0, 1)


@app.on_event("startup")
def load():  # noqa: D401  (FastAPI startup hook)
    load_from()


@lru_cache(maxsize=64)
def site_tasks(site_id: str) -> dict[str, Any]:
    web_root = STATE.get("web", WEB)
    p = web_root / "tasks" / f"{site_id}.json"
    if not p.exists():
        raise HTTPException(404, f"no tasks for site {site_id}")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    t = STATE.get("tables", {})
    v2 = STATE.get("v2") or {}
    cal_models = ((v2.get("forecast_calibration") or {}).get("models") or {})
    qm_models = sorted(
        mid for mid, cfg in cal_models.items()
        if isinstance(cfg, dict) and bool(cfg.get("hourly_quantile_maps"))
    )
    return {
        "ok": "model" in STATE,
        "model_version": STATE.get("model_version", "v1"),
        "sites": len(STATE.get("sites", {})),
        "loaded_in_s": STATE.get("loaded_s"),
        "weather_rows": {k: (0 if v is None else len(v)) for k, v in t.items()},
        "pilot_rows": 0 if STATE.get("pilot_df") is None else len(STATE["pilot_df"]),
        "forecast_models": len(FC.MODELS),
        "qm_models": qm_models,
    }


def _parse_date(raw: str | None) -> date_cls | None:
    if raw is None:
        return None
    try:
        return date_cls.fromisoformat(raw[:10])
    except ValueError as exc:
        raise HTTPException(422, f"invalid date {raw!r}, expected YYYY-MM-DD") from exc


@app.get("/forecast/models")
def forecast_models(
    site: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    date: str | None = None,
):
    if site is not None:
        s = STATE.get("sites", {}).get(site)
        if s is None:
            raise HTTPException(404, "unknown site")
        lat, lon = float(s["lat"]), float(s["lon"])
    elif lat is None or lon is None:
        raise HTTPException(422, "provide either site or both lat and lon")
    target = _parse_date(date)
    d_min, d_max = FC.date_bounds()
    return {
        "site": site,
        "today_utc": str(FC.utc_today()),
        "min_date": str(d_min),
        "max_date": str(d_max),
        "models": FC.available_models(lat, lon, target),
    }


class WeatherSpec(BaseModel):
    source: Literal["era5", "forecast"] = "era5"
    date: str | None = Field(None, description="YYYY-MM-DD forecast date (required when source='forecast')")
    models: list[str] | None = Field(None, description="forecast model ids; omit for all models available at this site/date")
    weights: dict[str, float] | None = Field(None, description="optional per-model blend weights")


class Request(BaseModel):
    site: str
    template: str = Field(description="task_key of the day to re-plan (or pilot-field template in forecast mode)")
    route: list[list[float]] = Field(description="[[lat, lon, radius_m], ...] in order, takeoff first")
    start_solar_h: float | None = None
    window_h: float | None = Field(None, description="task window from start gate to deadline, hours")
    ss_km: float | None = Field(None, description="the route's optimized speed-section distance (S7F), when the page "
                                                  "computed it from the cylinders")
    weather: WeatherSpec | None = None


def route_km(pts):
    return sum(TM.km_between(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1))


def _resolve_window(task_x, at, site, date_str, start_solar_h, window_h_given):
    start_solar = start_solar_h if start_solar_h is not None else task_x[at["start_solar_h"]] if "start_solar_h" in at else None
    window = window_h_given if (window_h_given is not None and window_h_given > 0) else (
        task_x[at["window_h"]] if "window_h" in at and task_x[at["window_h"]] is not None else None
    )
    if start_solar is None:
        start_solar = TM.DEFAULT_WINDOW[0]
        if window is None:
            window = TM.DEFAULT_WINDOW[1] - TM.DEFAULT_WINDOW[0]
    window = min(max(float(window) if window and window > 0 else 3.0, 0.5), float(TM.MAX_WINDOW_H))
    start = pd.Timestamp(date_str) + pd.Timedelta(hours=float(start_solar) - site["lon"] / 15.0)
    end = start + pd.Timedelta(hours=window)
    return float(start_solar), window, start, end


def _resolve_ss_km(task, pts, tpl, ss_given):
    km = route_km(pts)
    if ss_given is not None:
        return ss_given, km
    if task.get("km") and len(tpl) >= 2 and route_km(tpl) > 0:
        return task["km"] * km / route_km(tpl), km
    return km, km


def _clean_num(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(fv) or math.isinf(fv) else round(fv, ndigits)


def _format_weather_v1(wx) -> dict[str, float | None]:
    return {k: _clean_num(wx.get(k), 2) for k in WEATHER_KEEP_V1}


def _format_weather_v2(wx: pd.Series, sub: pd.Series) -> dict[str, float | None]:
    usable = wx.get("usable_lead_mean")
    if usable is None or pd.isna(usable):
        usable = wx.get("usable_mean")
    raw = {
        "blh_mean": wx.get("blh_mean"),
        "blh_max": wx.get("blh_max"),
        "usable_m": usable,
        "usable_lead_mean": wx.get("usable_lead_mean"),
        "usable_lead_min": wx.get("usable_lead_min"),
        "cloud_base_above_m": wx.get("cloud_base_above_mean"),
        "sensible_heat_wm2": wx.get("sensible_heat_mean"),
        "sunshine_wm2": wx.get("sunshine_mean"),
        "cloud_total": wx.get("cloud_total_mean"),
        "cape": wx.get("cape_mean"),
        "wind100": wx.get("wind100_mean"),
        "gust10_max_h": wx.get("gust10_max_h"),
        "wind_flt_mean": wx.get("wind_flt_mean"),
        "tail_lead_mean": wx.get("tail_lead_mean"),
        "tail_lead_min_leg": wx.get("tail_lead_min_leg"),
        "tail_pack_mean": wx.get("tail_pack_mean"),
        "cross_lead_mean": wx.get("cross_lead_mean"),
        # Backward-compatible aliases so v1 clients keep working seamlessly.
        "tailwind_100": wx.get("tail_lead_mean"),
        "wind_700": wx.get("wind_flt_mean"),
        "tailwind_700": wx.get("tail_lead_mean"),
        "crosswind_700": wx.get("cross_lead_mean"),
        "lapse_850_700": wx.get("lapse_850_700_mean"),
        "rain_mm": wx.get("rain_total_mm"),
        "pred_core60_lead_mean": sub.get("pred_core60_lead_mean"),
        "pred_usable_lead_mean": sub.get("pred_usable_lead_mean"),
        "mc_sub_speed_lead_kmh": sub.get("mc_sub_speed_lead_kmh"),
        "route_chips": wx.get("route_chips"),
    }
    return {k: _clean_num(raw.get(k), 2) for k in WEATHER_KEEP_V2}


# ── Legacy v1 Scoring Helpers ────────────────────────────────────────────────

def features(task, feats, site, pts, start_solar_h, tpl, ss_given=None, window_h_given=None):
    """Legacy v1 5 h route feature builder."""
    at = {f: i for i, f in enumerate(feats)}
    x = list(task["x"])
    _, window, start, end = _resolve_window(x, at, site, task["date"], start_solar_h, window_h_given)
    chips, legs = TM.route_from_points([p[0] for p in pts], [p[1] for p in pts])
    need = pd.DataFrame(TM.need_rows("new", chips, start, end), columns=["task_key", "chip_id", "time"])
    tbls = _slice_tables(STATE["tables"], list(chips))
    wx = TM.features_from(need, tbls, {"new": legs}).loc["new"]
    for f in TM.WEATHER:
        if f in at:
            x[at[f]] = None if pd.isna(wx[f]) else float(wx[f])
    ss_km, _ = _resolve_ss_km(task, pts, tpl, ss_given)
    if "ss_km" in at:
        x[at["ss_km"]] = ss_km
    if "n_turnpoints" in at and x[at["n_turnpoints"]] is not None:
        x[at["n_turnpoints"]] = float(len(pts))
    if "start_solar_h" in at and start_solar_h is not None:
        x[at["start_solar_h"]] = float(start_solar_h)
    if "window_h" in at and window_h_given is not None and window_h_given > 0:
        x[at["window_h"]] = window
    return x, ss_km, wx, [str(start), str(end)]


def _forecast_base_dict(
    task: dict[str, Any],
    feats: list[str],
    site: dict[str, Any],
    all_tasks: list[dict[str, Any]],
    pts: list[list[float]],
    target_date: date_cls | None,
    start_solar_h: float | None,
    window_h_given: float | None,
    tpl: list[list[float]],
    ss_given: float | None,
) -> tuple[dict[str, float | None], float, float, float, float, pd.Timestamp, pd.Timestamp]:
    """Build non-weather feature dict for either an ERA5 day (`target_date=None`) or a future forecast date."""
    at = {f: i for i, f in enumerate(feats)}
    x_raw = list(task["x"])
    date_str = str(target_date) if target_date is not None else str(task["date"])
    start_solar, window, start, end = _resolve_window(x_raw, at, site, date_str, start_solar_h, window_h_given)
    ss_km, km = _resolve_ss_km(task, pts, tpl, ss_given)

    row: dict[str, float | None] = {
        f: (None if x_raw[i] is None else float(x_raw[i]))
        for i, f in enumerate(feats)
        if i < len(x_raw)
    }
    row.setdefault("abs_lat", abs(float(site["lat"])))
    if row.get("launched") is None and task.get("pilots") is not None:
        row["launched"] = float(task["pilots"])

    # Bridge strict <-> non-strict site history aliases if cards come from an older export.
    for base_nm in ("site_prev_winner_kmh", "site_prev_goal_share", "site_prev_tasks"):
        strict_nm = f"{base_nm}_strict"
        if row.get(strict_nm) is None and row.get(base_nm) is not None:
            row[strict_nm] = row[base_nm]
        if row.get(base_nm) is None and row.get(strict_nm) is not None:
            row[base_nm] = row[strict_nm]

    if target_date is not None:
        doy = target_date.timetuple().tm_yday
        decl = 23.44 * math.sin(math.radians(360.0 / 365.0 * (doy - 81)))
        lat_rad = math.radians(float(site["lat"]))
        cos_h = max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(math.radians(decl))))
        row["day_length_h"] = 2.0 * math.degrees(math.acos(cos_h)) / 15.0
        row["sun_decl_local"] = decl * (1.0 if float(site["lat"]) >= 0 else -1.0)

        speeds = [t["km"] / t["winner_h"] for t in all_tasks if t.get("km") and t.get("winner_h") and t["winner_h"] > 0]
        goals = [t["goal"] for t in all_tasks if t.get("goal") is not None]
        if speeds:
            med_s = float(np.median(speeds))
            row["site_prev_winner_kmh"] = med_s
            row["site_prev_winner_kmh_strict"] = med_s
        if goals:
            med_g = float(np.median(goals))
            row["site_prev_goal_share"] = med_g
            row["site_prev_goal_share_strict"] = med_g
        if all_tasks:
            n_t = float(len(all_tasks))
            row["site_prev_tasks"] = n_t
            row["site_prev_tasks_strict"] = n_t

    row["ss_km"] = float(ss_km)
    if row.get("n_turnpoints") is not None or "n_turnpoints" not in at:
        row["n_turnpoints"] = float(len(pts))
    if start_solar_h is not None or row.get("start_solar_h") is None:
        row["start_solar_h"] = float(start_solar)
    if (window_h_given is not None and window_h_given > 0) or row.get("window_h") is None:
        row["window_h"] = float(window)

    return row, ss_km, km, start_solar, window, start, end


# ── Task Model v2-slim End-to-End Route Scorer ───────────────────────────────

def _score_route_v2(
    v2: dict[str, Any],
    base_row: dict[str, float | None],
    site: dict[str, Any],
    task_key_for_pilots: str,
    pts: list[list[float]],
    ss_km: float,
    date_str: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    tables_slice: dict[str, pd.DataFrame | None],
    seg_df: pd.DataFrame | None = None,
) -> tuple[float, float, float | None, pd.Series, pd.Series]:
    """Evaluate `v2_slim` (`winner_kmh`, `goal_share` + `pilot_goal_slim` blend, `stopped_prob`) on one route."""
    if seg_df is None:
        seg_df = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts])
        seg_df.insert(0, "task_key", "new")
        seg_df["has_route"] = True

    t_one = pd.DataFrame([{
        "task_key": "new",
        "site_id": str(site["id"]),
        "date": date_str[:10],
        "lon": float(site["lon"]),
        "ss_km": float(ss_km),
        "start_utc": start_utc,
        "end_utc": end_utc,
    }])

    wx_df, diag = RW.extract_hourly_route_features(
        t_one, seg_df, tables_slice, include_terrain=True, include_land=False, return_panels=True,
    )
    wx_row = wx_df.loc["new"] if "new" in wx_df.index else pd.Series(dtype=float)

    models = v2["models"]
    sub_df = LC.predict_sub_features_compact(
        models,
        diag.get("lead_panel", pd.DataFrame()),
        diag.get("pack_panel", pd.DataFrame()),
        pd.Index(["new"], name="task_key"),
        diag.get("task_window_h", {"new": max(0.5, (end_utc - start_utc).total_seconds() / 3600.0)}),
    )
    sub_row = sub_df.loc["new"] if "new" in sub_df.index else pd.Series(dtype=float)

    merged: dict[str, float | None] = dict(base_row)
    for k, val in wx_row.items():
        if k != "has_route":
            merged[k] = None if pd.isna(val) else float(val)
    for k, val in sub_row.items():
        merged[k] = None if pd.isna(val) else float(val)

    mk = models["winner_kmh"]
    mg = models["goal_share"]
    x_kmh = [merged.get(f) for f in mk["features"]]
    x_goal = [merged.get(f) for f in mg["features"]]

    kmh = max(5.0, float(LC.eval_compact_one(mk, x_kmh)))
    goal_task = min(1.0, max(0.0, float(LC.eval_compact_one(mg, x_goal))))

    pilot_rows = _pilot_rows_for_task(task_key_for_pilots)
    goal_pilot = LC.predict_pilot_goal_compact(
        models.get("pilot_goal"),
        v2.get("pilot_goal_calibration"),
        pilot_rows,
        merged,
        v2.get("slim_task_features") or mg["features"],
    )
    if goal_pilot is not None:
        w_task = float(v2.get("blend_weight_slim_goal_task", 0.5))
        goal = min(1.0, max(0.0, w_task * goal_task + (1.0 - w_task) * goal_pilot))
    else:
        goal = goal_task

    m_stop = models.get("stopped")
    stopped_prob: float | None = None
    if m_stop is not None and m_stop.get("features"):
        x_stop = [merged.get(f) for f in m_stop["features"]]
        stopped_prob = min(1.0, max(0.0, float(LC.eval_compact_one(m_stop, x_stop))))

    return kmh, goal, stopped_prob, wx_row, sub_row


# ── Multi-Model Blend Helpers ────────────────────────────────────────────────

def _weighted_median(values: list[float], weights: list[float]) -> float:
    order = sorted(range(len(values)), key=lambda i: values[i])
    vs = [values[i] for i in order]
    ws = [weights[i] for i in order]
    total = sum(ws)
    if total <= 0:
        return float(np.median(vs))
    half = total / 2.0
    acc = 0.0
    for idx, (v, w) in enumerate(zip(vs, ws)):
        acc += w
        if math.isclose(acc, half, rel_tol=1e-9) and idx + 1 < len(vs):
            return 0.5 * (v + vs[idx + 1])
        if acc > half:
            return v
    return vs[-1]


def _blend_predictions(results: list[dict], weights_map: dict[str, float] | None) -> tuple[dict, dict]:
    """Compute mean, median and min/max uncertainty range across per-model predictions."""
    ws = [max(0.0, float(weights_map.get(r["id"], 1.0))) if weights_map else 1.0 for r in results]
    if sum(ws) <= 0:
        ws = [1.0] * len(results)
    w_sum = sum(ws)

    kmhs = [r["winner_kmh"] for r in results]
    hours = [r["winner_h"] for r in results if r["winner_h"] is not None]
    goals = [r["goal_share"] for r in results]
    stops = [(float(r["stopped_prob"]), w) for r, w in zip(results, ws) if r.get("stopped_prob") is not None]

    med_kmh = _weighted_median(kmhs, ws) if weights_map else float(np.median(kmhs))
    mean_kmh = sum(v * w for v, w in zip(kmhs, ws)) / w_sum
    med_h = (_weighted_median(hours, ws) if weights_map else float(np.median(hours))) if len(hours) == len(results) else None
    mean_h = (sum(v * w for v, w in zip(hours, ws)) / w_sum) if len(hours) == len(results) else None
    med_goal = _weighted_median(goals, ws) if weights_map else float(np.median(goals))
    mean_goal = sum(v * w for v, w in zip(goals, ws)) / w_sum

    med_stop: float | None = None
    mean_stop: float | None = None
    stop_range: list[float] | None = None
    if stops:
        sv = [v for v, _ in stops]
        sw = [w for _, w in stops]
        sw_sum = sum(sw) if sum(sw) > 0 else float(len(sw))
        med_stop = round(_weighted_median(sv, sw) if weights_map else float(np.median(sv)), 3)
        mean_stop = round(sum(v * w for v, w in stops) / sw_sum, 3)
        stop_range = [round(min(sv), 3), round(max(sv), 3)]

    blend = {
        "n_models": len(results),
        "mean": {
            "winner_kmh": round(mean_kmh, 2),
            "winner_h": round(mean_h, 3) if mean_h is not None else None,
            "goal_share": round(mean_goal, 3),
            "stopped_prob": mean_stop,
        },
        "median": {
            "winner_kmh": round(med_kmh, 2),
            "winner_h": round(med_h, 3) if med_h is not None else None,
            "goal_share": round(med_goal, 3),
            "stopped_prob": med_stop,
        },
        "range": {
            "winner_kmh": [round(min(kmhs), 2), round(max(kmhs), 2)],
            "winner_h": [round(min(hours), 3), round(max(hours), 3)] if hours else None,
            "goal_share": [round(min(goals), 3), round(max(goals), 3)],
            "stopped_prob": stop_range,
        },
    }
    wx_keys = WEATHER_KEEP_V2 if STATE.get("v2") is not None else WEATHER_KEEP_V1
    wx_med = {}
    for k in wx_keys:
        vals = [r["weather"][k] for r in results if r["weather"].get(k) is not None]
        wx_med[k] = round(float(np.median(vals)), 2) if vals else None
    return blend, wx_med


# ── Forecast Endpoint Implementation ─────────────────────────────────────────

def _predict_forecast(req: Request, site: dict, data: dict, task: dict, pts: list[list[float]]):
    wx_spec = req.weather
    assert wx_spec is not None
    target_date = _parse_date(wx_spec.date)
    if target_date is None:
        raise HTTPException(422, "weather.date (YYYY-MM-DD) is required in forecast mode")
    d_min, d_max = FC.date_bounds()
    if not (d_min <= target_date <= d_max):
        raise HTTPException(422, f"forecast date {target_date} is outside {d_min}..{d_max}")

    avail = FC.available_models(float(site["lat"]), float(site["lon"]), target_date)
    if wx_spec.models:
        requested = list(dict.fromkeys(wx_spec.models))
    else:
        requested = [m["id"] for m in avail if m["available"]]
    if not requested:
        raise HTTPException(422, "no forecast models selected")

    tpl = [p[:3] for p in (task.get("route") or [])]
    base_row, ss_km, km, _, _, start, end = _forecast_base_dict(
        task, data["features"], site, data["tasks"], pts, target_date,
        req.start_solar_h, req.window_h, tpl, req.ss_km,
    )

    v2 = STATE.get("v2")
    model_results = []

    if v2 is not None:
        seg = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts])
        seg.insert(0, "task_key", "new")
        seg["has_route"] = True
        chip_ids = sorted({int(c) for c in seg["chip_id"].unique()})
        cell_ids = sorted({int(c) for c in seg["cell_id"].unique()})
        base_slice = _slice_tables(STATE["tables"], chip_ids, cell_ids)

        cal_cfg = v2.get("forecast_calibration") or {}
        cal_models = cal_cfg.get("models") or {}
        apply_qm = bool(cal_cfg.get("recommended_apply", True))
        excess_map = {
            mid: float(cfg.get("parcel_excess_c", 1.0))
            for mid, cfg in cal_models.items()
            if isinstance(cfg, dict) and cfg.get("parcel_excess_c") is not None
        }

        tables_by_model, skipped = FC.fetch_models(
            chip_ids, requested, target_date, base_slice, parcel_excess_by_model=excess_map,
        )

        for mid in requested:
            tbls = tables_by_model.get(mid)
            if tbls is None:
                continue
            hqm = ((cal_models.get(mid) or {}).get("hourly_quantile_maps") or {}) if apply_qm else {}
            qm_applied = False
            if hqm:
                tbls = RW.apply_hourly_qmaps(tbls, hqm, include_wind=True)
                qm_applied = True
            tbls["cells"] = base_slice.get("cells")
            tbls["land"] = None

            kmh, goal, stop_p, wx_row, sub_row = _score_route_v2(
                v2, base_row, site, str(task["key"]), pts, ss_km,
                str(target_date), start, end, tbls, seg_df=seg,
            )
            if pd.isna(wx_row.get("t2m_mean")) and pd.isna(wx_row.get("wind_flt_mean")) and pd.isna(wx_row.get("wind100_mean")):
                skipped.append({"id": mid, "reason": "forecast does not cover task window"})
                continue
            spec = FC.MODEL_BY_ID[mid]
            model_results.append({
                "id": mid,
                "name": spec["name"],
                "region": spec["region"],
                "resolution_km": spec["resolution_km"],
                "blh_source": spec["blh_source"],
                "qm_applied": qm_applied,
                "winner_kmh": round(kmh, 2),
                "winner_h": round(ss_km / kmh, 3) if kmh > 0 else None,
                "goal_share": round(goal, 3),
                "stopped_prob": round(stop_p, 3) if stop_p is not None else None,
                "weather": _format_weather_v2(wx_row, sub_row),
            })
    else:
        # Legacy v1 fallback when `api_bundle.json` is not yet copied.
        chips, legs = TM.route_from_points([p[0] for p in pts], [p[1] for p in pts])
        need = pd.DataFrame(TM.need_rows("new", chips, start, end), columns=["task_key", "chip_id", "time"])
        base_slice = _slice_tables(STATE["tables"], list(chips))
        tables_by_model, skipped = FC.fetch_models(chips, requested, target_date, base_slice)
        m = STATE["model"]["targets"]
        feats = data["features"]

        for mid in requested:
            tbls = tables_by_model.get(mid)
            if tbls is None:
                continue
            wx = TM.features_from(need, tbls, {"new": legs}).loc["new"]
            if pd.isna(wx.get("t2m_c")) and pd.isna(wx.get("wind_700")) and pd.isna(wx.get("wind100")):
                skipped.append({"id": mid, "reason": "forecast does not cover task window"})
                continue
            row_m = dict(base_row)
            for f in TM.WEATHER:
                row_m[f] = None if pd.isna(wx[f]) else float(wx[f])
            x_m = [row_m.get(f) for f in feats]
            kmh = max(5.0, float(evaluate(m["winner_kmh"]["trees"], x_m)))
            goal = min(1.0, max(0.0, float(evaluate(m["goal_share"]["trees"], x_m))))
            spec = FC.MODEL_BY_ID[mid]
            model_results.append({
                "id": mid,
                "name": spec["name"],
                "region": spec["region"],
                "resolution_km": spec["resolution_km"],
                "blh_source": spec["blh_source"],
                "qm_applied": False,
                "winner_kmh": round(kmh, 2),
                "winner_h": round(ss_km / kmh, 3) if kmh > 0 else None,
                "goal_share": round(goal, 3),
                "stopped_prob": None,
                "weather": _format_weather_v1(wx),
            })

    if not model_results:
        reasons = "; ".join(f"{s['id']}: {s['reason']}" for s in skipped) or "no data"
        raise HTTPException(503, f"no forecast models returned data for {target_date}: {reasons}")

    blend, wx_med = _blend_predictions(model_results, wx_spec.weights)
    return {
        "source": "forecast",
        "model_version": STATE.get("model_version", "v1"),
        "date": str(target_date),
        "ss_km": round(ss_km, 1),
        "route_km": round(km, 1),
        "window_utc": [str(start), str(end)],
        "winner_kmh": blend["mean"]["winner_kmh"],
        "winner_h": blend["mean"]["winner_h"],
        "goal_share": blend["mean"]["goal_share"],
        "stopped_prob": blend["mean"].get("stopped_prob"),
        "weather": wx_med,
        "blend": blend,
        "models": model_results,
        "skipped": skipped,
    }


# ── Main /predict Endpoint ───────────────────────────────────────────────────

@app.post("/predict")
def predict(req: Request):
    site = STATE["sites"].get(req.site)
    if site is None:
        raise HTTPException(404, "unknown site")
    data = site_tasks(req.site)
    task = next((t for t in data["tasks"] if t["key"] == req.template), None)
    if task is None:
        raise HTTPException(404, "unknown task for this site")
    pts = [p[:3] + [0.0] * (3 - len(p[:3])) for p in req.route]
    if not 2 <= len(pts) <= MAX_POINTS:
        raise HTTPException(422, f"a route needs 2 to {MAX_POINTS} points")
    if any(abs(p[0] - site["lat"]) > MAX_FROM_SITE_DEG or abs(p[1] - site["lon"]) > MAX_FROM_SITE_DEG for p in pts):
        raise HTTPException(422, "the route must stay near the site")
    km = route_km(pts)
    if not 1.0 <= km <= MAX_KM:
        raise HTTPException(422, f"route length {km:.0f} km is out of range")
    if req.ss_km is not None and not 1.0 <= req.ss_km <= MAX_KM:
        raise HTTPException(422, f"speed section {req.ss_km:.0f} km is out of range")

    if req.weather is not None and req.weather.source == "forecast":
        return _predict_forecast(req, site, data, task, pts)

    tpl = [p[:3] for p in (task.get("route") or [])]
    v2 = STATE.get("v2")

    if v2 is not None:
        base_new, ss_km, _, _, _, start_new, end_new = _forecast_base_dict(
            task, data["features"], site, data["tasks"], pts, None,
            req.start_solar_h, req.window_h, tpl, req.ss_km,
        )
        seg_new = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts])
        seg_new.insert(0, "task_key", "new")
        seg_new["has_route"] = True
        chips_all = set(int(c) for c in seg_new["chip_id"].unique())
        cells_all = set(int(c) for c in seg_new["cell_id"].unique())

        seg_tpl: pd.DataFrame | None = None
        if len(tpl) >= 2:
            seg_tpl = RW.sample_route_segments([p[0] for p in tpl], [p[1] for p in tpl])
            seg_tpl.insert(0, "task_key", "new")
            seg_tpl["has_route"] = True
            chips_all.update(int(c) for c in seg_tpl["chip_id"].unique())
            cells_all.update(int(c) for c in seg_tpl["cell_id"].unique())

        tbls_slice = _slice_tables(STATE["tables"], chips_all, cells_all)
        kmh_raw, goal_raw, stop_p, wx_row, sub_row = _score_route_v2(
            v2, base_new, site, str(task["key"]), pts, ss_km,
            str(task["date"]), start_new, end_new, tbls_slice, seg_df=seg_new,
        )

        if seg_tpl is not None and len(seg_tpl):
            base_tpl, ss_tpl, _, _, _, start_tpl, end_tpl = _forecast_base_dict(
                task, data["features"], site, data["tasks"], tpl, None,
                None, None, tpl, None,
            )
            kmh_tpl, goal_tpl, _, _, _ = _score_route_v2(
                v2, base_tpl, site, str(task["key"]), tpl, ss_tpl,
                str(task["date"]), start_tpl, end_tpl, tbls_slice, seg_df=seg_tpl,
            )
        else:
            mk, mg = v2["models"]["winner_kmh"], v2["models"]["goal_share"]
            row_card = {f: task["x"][i] for i, f in enumerate(data["features"]) if i < len(task["x"])}
            kmh_tpl = max(5.0, float(LC.eval_compact_one(mk, [row_card.get(f) for f in mk["features"]])))
            goal_tpl = min(1.0, max(0.0, float(LC.eval_compact_one(mg, [row_card.get(f) for f in mg["features"]]))))

        pred_k_anchor = float(task["pred_kmh"]) if task.get("pred_kmh") is not None else kmh_tpl
        pred_g_anchor = float(task["pred_goal"]) if task.get("pred_goal") is not None else goal_tpl
        kmh = max(5.0, pred_k_anchor * kmh_raw / max(kmh_tpl, 1.0))
        goal = min(1.0, max(0.0, pred_g_anchor + goal_raw - goal_tpl))

        return {
            "source": "era5",
            "model_version": STATE.get("model_version", "v2_slim"),
            "ss_km": round(ss_km, 1),
            "route_km": round(km, 1),
            "winner_kmh": round(kmh, 2),
            "winner_h": round(ss_km / kmh, 3) if kmh > 0 else None,
            "goal_share": round(goal, 3),
            "stopped_prob": round(stop_p, 3) if stop_p is not None else None,
            "window_utc": [str(start_new), str(end_new)],
            "weather": _format_weather_v2(wx_row, sub_row),
        }

    # Legacy v1 fallback
    x_new, ss_km, wx, window_utc = features(
        task, data["features"], site, pts, req.start_solar_h, tpl, req.ss_km, req.window_h
    )
    x_tpl = features(task, data["features"], site, tpl, None, tpl)[0] if len(tpl) >= 2 else task["x"]
    m = STATE["model"]["targets"]
    kmh_raw, goal_raw = evaluate(m["winner_kmh"]["trees"], x_new), evaluate(m["goal_share"]["trees"], x_new)
    kmh_tpl, goal_tpl = evaluate(m["winner_kmh"]["trees"], x_tpl), evaluate(m["goal_share"]["trees"], x_tpl)
    kmh = (task.get("pred_kmh") or kmh_tpl) * kmh_raw / max(kmh_tpl, 1.0)
    goal = min(1.0, max(0.0, (task.get("pred_goal") if task.get("pred_goal") is not None else goal_tpl) + goal_raw - goal_tpl))
    return {
        "source": "era5",
        "model_version": STATE.get("model_version", "v1"),
        "ss_km": round(ss_km, 1),
        "route_km": round(km, 1),
        "winner_kmh": round(kmh, 2),
        "winner_h": round(ss_km / kmh, 3) if kmh > 0 else None,
        "goal_share": round(goal, 3),
        "stopped_prob": None,
        "window_utc": window_utc,
        "weather": _format_weather_v1(wx),
    }
