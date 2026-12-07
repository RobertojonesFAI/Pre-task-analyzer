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
from contextlib import asynccontextmanager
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

from pta import grid, lgb_compact as LC, route_planner as RP, route_weather as RW  # noqa: E402
import task_model as TM  # noqa: E402
from api import civlcomps as CC, forecast as FC  # noqa: E402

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

@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_from()
    yield


app = FastAPI(title="Pre-task Analyzer API", version="2", lifespan=lifespan)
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
    site_waypoints_file.cache_clear()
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

        elo_candidates = [
            bundle_path.parent / "pilot_elo_index.parquet",
            DB / "models" / "task_v2" / "pilot_elo_index.parquet",
        ]
        elo_path = next((p for p in elo_candidates if p.exists()), None)
        elo_df = pd.read_parquet(elo_path) if elo_path is not None else None
        STATE["elo_lookup"] = CC.index_elo_table(elo_df)
        STATE["elo_index_pilots"] = 0 if elo_df is None else len(elo_df)

        tv1_candidates = [
            DB / "models" / "thermal_v1" / "compact_thermal_v1.json",
            WEB / "compact_thermal_v1.json",
        ]
        tv1_path = next((p for p in tv1_candidates if p.exists()), None)
        STATE["thermal_v1"] = json.loads(tv1_path.read_text(encoding="utf-8")) if tv1_path is not None else None

        gag_candidates = [
            DB / "models" / "gaggle_arrivals" / "compact_gaggle_v1.json",
            WEB / "compact_gaggle_v1.json",
        ]
        gag_path = next((p for p in gag_candidates if p.exists()), None)
        STATE["gaggle_v1"] = json.loads(gag_path.read_text(encoding="utf-8")) if gag_path is not None else None
    else:
        STATE["v2"] = None
        STATE["thermal_v1"] = None
        STATE["gaggle_v1"] = None
        STATE["elo_lookup"] = CC.index_elo_table(None)
        STATE["elo_index_pilots"] = 0
        STATE["model_version"] = str(STATE["model"].get("version") or "v1")
        raw_tables = TM.load_tables(DB)
        for k in ("single", "levels", "extra", "static", "elev"):
            if k in raw_tables:
                raw_tables[k] = _prepare_sorted_df(raw_tables.get(k), "chip_id")
        STATE["tables"] = raw_tables
        STATE["pilot_df"], STATE["pilot_idx"] = None, {}

    STATE["loaded_s"] = round(time.time() - t0, 1)


def load():
    load_from()


@lru_cache(maxsize=64)
def site_tasks(site_id: str) -> dict[str, Any]:
    web_root = STATE.get("web", WEB)
    p = web_root / "tasks" / f"{site_id}.json"
    if not p.exists():
        raise HTTPException(404, f"no tasks for site {site_id}")
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def site_waypoints_file(site_id: str) -> dict[str, Any] | None:
    """Load `waypoints/<site_id>.json` from WEB or the local web/public/data fallback if available."""
    web_root = STATE.get("web", WEB)
    for p in (
        web_root / "waypoints" / f"{site_id}.json",
        ROOT / "web" / "public" / "data" / "waypoints" / f"{site_id}.json",
    ):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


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
        "thermal_v1_loaded": STATE.get("thermal_v1") is not None,
        "gaggle_v1_loaded": STATE.get("gaggle_v1") is not None,
        "elo_index_pilots": int(STATE.get("elo_index_pilots") or 0),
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


@app.get("/civlcomps/events")
def civlcomps_events(site: str | None = None, refresh: bool = False):
    """List active and upcoming `paragliding-xc` events from `civlcomps.org`, sorted closest to `site`."""
    near_lat: float | None = None
    near_lon: float | None = None
    if site is not None:
        s = STATE.get("sites", {}).get(site)
        if s is not None:
            near_lat, near_lon = float(s["lat"]), float(s["lon"])

    priors = ((STATE.get("v2") or {}).get("field_priors") or CC.DEFAULT_FIELD_PRIORS)
    presets = [
        {"id": k, "label": str(v.get("label") or k), "launched": int(v.get("launched") or 75)}
        for k, v in (priors.get("presets") or CC.DEFAULT_FIELD_PRIORS["presets"]).items()
    ]
    try:
        events = CC.list_pg_events(near_lat=near_lat, near_lon=near_lon, force_refresh=refresh)
    except Exception as exc:
        return {"events": [], "presets": presets, "error": f"Could not reach civlcomps.org: {exc}"}

    # Match each event to our closest known competition site (within 60 km) for quick reference.
    sites_dict = STATE.get("sites") or {}
    if sites_dict and events:
        s_ids = list(sites_dict.keys())
        s_lats = np.array([float(sites_dict[k]["lat"]) for k in s_ids], dtype=np.float64)
        s_lons = np.array([float(sites_dict[k]["lon"]) for k in s_ids], dtype=np.float64)
        for ev in events:
            if ev.get("lat") is not None and ev.get("lon") is not None:
                ela, elo = float(ev["lat"]), float(ev["lon"])
                cos_l = max(math.cos(math.radians(ela)), 0.15)
                dkm = np.hypot((s_lons - elo) * 111.32 * cos_l, (s_lats - ela) * 111.32)
                bi = int(np.argmin(dkm))
                if float(dkm[bi]) <= 60.0:
                    ev["nearest_site_id"] = s_ids[bi]
                    ev["nearest_site_name"] = sites_dict[s_ids[bi]]["name"]
                    ev["nearest_site_km"] = round(float(dkm[bi]), 1)
                else:
                    ev["nearest_site_id"] = None
                    ev["nearest_site_name"] = None
                    ev["nearest_site_km"] = None
    return {"events": events, "presets": presets}


@app.get("/civlcomps/event")
def civlcomps_event_field(event: str, refresh: bool = False):
    """Fetch a CIVL Comps event's confirmed participants and return anonymous Elo & wing summary."""
    try:
        roster = CC.fetch_event_participants(event, force_refresh=refresh)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Could not load CIVL Comps event: {exc}") from exc
    if not roster.get("pilots"):
        raise HTTPException(404, "No participants found for this CIVL Comps event")
    priors = ((STATE.get("v2") or {}).get("field_priors") or CC.DEFAULT_FIELD_PRIORS)
    _, _, summary = CC.build_field_from_roster(roster, elo_lookup=STATE.get("elo_lookup"), priors=priors)
    return summary


class WeatherSpec(BaseModel):
    source: Literal["era5", "forecast"] = "era5"
    date: str | None = Field(None, description="YYYY-MM-DD forecast date (required when source='forecast')")
    models: list[str] | None = Field(None, description="forecast model ids; omit for all models available at this site/date")
    weights: dict[str, float] | None = Field(None, description="optional per-model blend weights")


class FieldSpec(BaseModel):
    source: Literal["template", "civlcomps", "preset"] = "template"
    event: str | None = Field(None, description="CIVL Comps event slug or URL when source='civlcomps'")
    preset: str | None = Field(None, description="Field tier preset ('pwc', 'cat1', 'cat2_open', 'sport_enc') when source='preset'")


class Request(BaseModel):
    site: str
    template: str = Field(description="task_key of the day to re-plan (or pilot-field template in forecast mode)")
    route: list[list[float]] = Field(description="[[lat, lon, radius_m], ...] in order, takeoff first")
    tp_names: list[str] | None = Field(None, description="optional turnpoint names matching `route`")
    opt_route: list[list[float]] | None = Field(None, description="optional FAI S7F optimized touchpoints [[lat, lon], ...]")
    include_astar: bool = Field(True, description="compute admissible 1 km A* thermal route along the task")
    start_solar_h: float | None = None
    window_h: float | None = Field(None, description="task window from start gate to deadline, hours")
    ss_km: float | None = Field(None, description="the route's optimized speed-section distance (S7F), when the page "
                                                  "computed it from the cylinders")
    weather: WeatherSpec | None = None
    field: FieldSpec | None = None


class AlternativesRequest(BaseModel):
    site: str
    template: str = Field(description="task_key of the day / pilot-field template")
    route: list[list[float]] | None = Field(None, description="optional current route [[lat, lon, radius_m], ...]")
    tp_names: list[str] | None = None
    start_solar_h: float | None = None
    window_h: float | None = None
    weather: WeatherSpec | None = None
    field: FieldSpec | None = None
    goal_min: float = Field(0.40, ge=0.05, le=0.95)
    goal_max: float = Field(0.70, ge=0.05, le=0.98)
    target_winner_h: float | None = Field(None, gt=0.4, le=8.0)
    shape: Literal["any", "out_and_return", "triangle", "downwind"] = "any"
    keep_takeoff: bool = True
    keep_goal: bool = False
    max_km: float = Field(150.0, ge=15.0, le=260.0)
    n_alternatives: int = Field(3, ge=1, le=5)
    waypoints: list[list[Any]] | None = Field(None, description="optional [[name, lat, lon, alt_m], ...] from client")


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


_FALLBACK_UNCERTAINTY: dict[str, dict[str, float]] = {
    # Verified M5_slim_blend OOF empirical 70% / 90% residual bands when api_bundle.json predates export.
    "era5": {
        "time_min_q15": -20.5, "time_min_q85": 22.5,
        "time_min_q05": -39.0, "time_min_q95": 44.0,
        "time_rel_q15": -0.145, "time_rel_q85": 0.165,
        "goal_q15": -0.235, "goal_q85": 0.235,
        "goal_q05": -0.410, "goal_q95": 0.410,
    },
    "forecast": {
        "time_min_q15": -21.5, "time_min_q85": 23.5,
        "time_min_q05": -40.5, "time_min_q95": 46.0,
        "time_rel_q15": -0.151, "time_rel_q85": 0.172,
        "goal_q15": -0.242, "goal_q85": 0.242,
        "goal_q05": -0.420, "goal_q95": 0.420,
    },
}


def _prediction_uncertainty(
    v2: dict[str, Any] | None,
    source: str,
    winner_h: float | None,
    goal_share: float,
) -> dict[str, Any]:
    """Build calibrated 70% (P15-P85) and 90% (P05-P95) split-conformal prediction intervals."""
    key = "forecast" if source == "forecast" else "era5"
    u_bundle = (v2 or {}).get("uncertainty") if isinstance(v2, dict) else None
    raw = (u_bundle or {}).get(key) if isinstance(u_bundle, dict) else None
    has_oof = isinstance(raw, dict) and ("goal_q15" in raw or "time_min_q15" in raw)
    cfg = raw if has_oof else _FALLBACK_UNCERTAINTY[key]

    t_band70: list[float] | None = None
    t_band90: list[float] | None = None
    if winner_h is not None and math.isfinite(winner_h) and winner_h > 0:
        # Combine additive and relative quantiles smoothly so short tasks keep tight realistic bands.
        q15_m = float(cfg.get("time_min_q15", -21.0)) / 60.0
        q85_m = float(cfg.get("time_min_q85", 23.0)) / 60.0
        q15_r = float(cfg.get("time_rel_q15", -0.15)) * winner_h
        q85_r = float(cfg.get("time_rel_q85", 0.16)) * winner_h
        d_lo70 = 0.5 * (q15_m + q15_r)
        d_hi70 = 0.5 * (q85_m + q85_r)
        lo70 = max(0.25, winner_h + min(d_lo70, -0.05))
        hi70 = max(lo70 + 0.1, winner_h + max(d_hi70, 0.05))
        t_band70 = [round(lo70, 3), round(hi70, 3)]

        q05_m = float(cfg.get("time_min_q05", q15_m * 1.85 * 60.0)) / 60.0
        q95_m = float(cfg.get("time_min_q95", q85_m * 1.85 * 60.0)) / 60.0
        lo90 = max(0.2, min(lo70, winner_h + q05_m))
        hi90 = max(hi70, winner_h + q95_m)
        t_band90 = [round(lo90, 3), round(hi90, 3)]

    g_q15 = float(cfg.get("goal_q15", -0.235))
    g_q85 = float(cfg.get("goal_q85", 0.235))
    g_q05 = float(cfg.get("goal_q05", -0.410))
    g_q95 = float(cfg.get("goal_q95", 0.410))
    g_lo70 = max(0.0, min(goal_share, goal_share + min(g_q15, -0.02)))
    g_hi70 = min(1.0, max(goal_share, goal_share + max(g_q85, 0.02)))
    g_lo90 = max(0.0, min(g_lo70, goal_share + g_q05))
    g_hi90 = min(1.0, max(g_hi70, goal_share + g_q95))

    return {
        "coverage": 0.70,
        "source": "conformal_oof" if has_oof else "empirical_v2_slim",
        "winner_h": t_band70,
        "winner_h_90": t_band90,
        "goal_share": [round(g_lo70, 3), round(g_hi70, 3)],
        "goal_share_90": [round(g_lo90, 3), round(g_hi90, 3)],
    }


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


def _resolve_live_field(
    field_spec: FieldSpec | None,
    v2: dict[str, Any] | None,
) -> tuple[dict[str, float] | None, pd.DataFrame | None, dict[str, Any] | None]:
    """Resolve an optional live CIVL Comps roster or preset into `(task_overrides, pilot_rows, summary)`."""
    if field_spec is None or field_spec.source == "template":
        return None, None, None
    priors = ((v2 or {}).get("field_priors") or CC.DEFAULT_FIELD_PRIORS)
    if field_spec.source == "civlcomps":
        if not field_spec.event:
            raise HTTPException(422, "field.event (CIVL Comps slug or URL) is required when field.source='civlcomps'")
        try:
            roster = CC.fetch_event_participants(field_spec.event)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, f"Could not load CIVL Comps event: {exc}") from exc
        if not roster.get("pilots"):
            raise HTTPException(404, "No participants found for this CIVL Comps event")
        return CC.build_field_from_roster(roster, elo_lookup=STATE.get("elo_lookup"), priors=priors)
    if field_spec.source == "preset":
        try:
            return CC.build_field_from_preset(field_spec.preset or "cat2_open", priors=priors)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return None, None, None


def _apply_field_overrides(base_row: dict[str, float | None], overrides: dict[str, float] | None) -> None:
    if not overrides:
        return
    for k, v in overrides.items():
        base_row[k] = float(v)


def _evaluate_gaggle_arrivals(
    base_row: dict[str, float | None],
    wx_row: pd.Series | None,
    sub_row: pd.Series | None,
    pilot_rows: pd.DataFrame | None,
    winner_h: float | None,
    goal_share: float | None,
) -> dict[str, Any] | None:
    """Evaluate optional compact `gaggle_v1` models for gaggle size, spacing & goal arrival curve."""
    g_bundle = STATE.get("gaggle_v1")
    if g_bundle is None or winner_h is None:
        return None
    feat: dict[str, Any] = dict(base_row)
    if wx_row is not None:
        for k, val in wx_row.items():
            if k != "has_route" and not pd.isna(val):
                feat[k] = float(val)
    if sub_row is not None:
        for k, val in sub_row.items():
            if not pd.isna(val):
                feat[k] = float(val)
    if pilot_rows is not None and len(pilot_rows):
        if feat.get("field_mean") is None and "rating_before" in pilot_rows:
            feat["field_mean"] = float(pilot_rows["rating_before"].mean())
        if feat.get("field_iqr") is None and "rating_before" in pilot_rows and len(pilot_rows) >= 4:
            r_arr = pilot_rows["rating_before"].to_numpy(dtype=np.float64)
            feat["field_iqr"] = float(np.quantile(r_arr, 0.75) - np.quantile(r_arr, 0.25))
        if feat.get("en_c_share") is None and "glider_class" in pilot_rows:
            feat["en_c_share"] = float((pilot_rows["glider_class"] == "EN-C").mean())
    return LC.predict_gaggle_and_arrivals(g_bundle, feat, winner_h, goal_share)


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
    return_details: bool = False,
    pilot_rows_override: pd.DataFrame | None = None,
) -> tuple[Any, ...]:
    """Evaluate `v2_slim` (`winner_kmh`, `goal_share` + `pilot_goal_slim` blend, `stopped_prob`) on one route.

    When `return_details=True`, appends a dict holding `lead_panel`, `pack_panel`, `seg_preds`,
    and `mc_pack_margin_h` so leg diagnostics reuse the exact sub-model outputs with zero recomputation.
    """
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
    lead_panel = diag.get("lead_panel", pd.DataFrame())
    pack_panel = diag.get("pack_panel", pd.DataFrame())
    sub_res = LC.predict_sub_features_compact(
        models,
        lead_panel,
        pack_panel,
        pd.Index(["new"], name="task_key"),
        diag.get("task_window_h", {"new": max(0.5, (end_utc - start_utc).total_seconds() / 3600.0)}),
        return_segment_preds=return_details,
    )
    if return_details:
        sub_df, seg_preds = sub_res
    else:
        sub_df, seg_preds = sub_res, {}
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

    pilot_rows = pilot_rows_override if pilot_rows_override is not None else _pilot_rows_for_task(task_key_for_pilots)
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

    if return_details:
        sub_lo = _sub_models_with_landout(v2)
        if sub_lo.get("landout_prob") is not None and len(lead_panel):
            cells_ctx = _route_cells_halo(pts, pad_deg=0.10)
            p_lo = RP.predict_landout_prob(
                lead_panel,
                sub_lo,
                usable_m=seg_preds.get("u_lead"),
                p_low=seg_preds.get("p_low_lead"),
                cells_context=cells_ctx,
            )
            if p_lo is not None:
                seg_preds["p_landout_lead"] = p_lo

        pack_margin = sub_row.get("mc_sub_margin_pack_h")
        if pack_margin is None or pd.isna(pack_margin):
            pack_margin = wx_row.get("mc_rad_margin_pack_h")
        details = {
            "lead_panel": lead_panel,
            "pack_panel": pack_panel,
            "seg_preds": seg_preds,
            "mc_pack_margin_h": None if (pack_margin is None or pd.isna(pack_margin)) else float(pack_margin),
        }
        return kmh, goal, stopped_prob, wx_row, sub_row, details
    return kmh, goal, stopped_prob, wx_row, sub_row


def _sub_models_with_landout(v2: dict[str, Any]) -> dict[str, Any]:
    """Combine `v2` sub-models with optional calibrated Thermal v1 landout risk model."""
    mods = dict(v2["models"])
    tv1 = STATE.get("thermal_v1")
    if isinstance(tv1, dict):
        lo_mod = tv1.get("landout_prob_fc") or tv1.get("landout_prob")
        if lo_mod is not None:
            mods["landout_prob"] = lo_mod
            if tv1.get("landout_calibration") is not None:
                mods["landout_calibration"] = tv1["landout_calibration"]
    return mods


def _cells_slicer_global(cell_ids: set[int]) -> pd.DataFrame | None:
    return _slice_sorted_int(STATE["tables"].get("cells"), "cell_id", cell_ids)


def _route_cells_halo(pts: list[list[float]], pad_deg: float = 0.10) -> pd.DataFrame | None:
    """Slice a ~10 km 1 km-cell neighborhood around the route for horizon/shadow features."""
    cells_tbl = STATE.get("tables", {}).get("cells")
    if cells_tbl is None or not len(cells_tbl) or not pts:
        return None
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    return RP.slice_cells_box(
        cells_tbl,
        min(lats) - pad_deg,
        max(lats) + pad_deg,
        min(lons) - pad_deg,
        max(lons) + pad_deg,
    )


def _corridor_era5_tables(pts: list[list[float]]) -> dict[str, pd.DataFrame | None]:
    """Slice ERA5 tables across the route bounding box padded by 0.35 deg for bilinear corridor weather."""
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    chips = grid.chips_in_box(min(lats) - 0.35, max(lats) + 0.35, min(lons) - 0.35, max(lons) + 0.35)
    return _slice_tables(STATE["tables"], chips)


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
    field_overrides, pilot_override, field_summary = _resolve_live_field(req.field, v2)
    _apply_field_overrides(base_row, field_overrides)
    model_results = []
    calibrated_tables: list[dict[str, pd.DataFrame | None]] = []
    single_model_details: dict[str, Any] | None = None
    single_wx_row: pd.Series | None = None
    single_sub_row: pd.Series | None = None
    seg_fc: pd.DataFrame | None = None

    if v2 is not None:
        seg_fc = RW.sample_route_segments([p[0] for p in pts], [p[1] for p in pts])
        seg_fc.insert(0, "task_key", "new")
        seg_fc["has_route"] = True
        chip_ids = sorted({int(c) for c in seg_fc["chip_id"].unique()})
        cell_ids = sorted({int(c) for c in seg_fc["cell_id"].unique()})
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

        need_inline_details = len(requested) == 1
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

            if need_inline_details:
                kmh, goal, stop_p, wx_row, sub_row, det = _score_route_v2(
                    v2, base_row, site, str(task["key"]), pts, ss_km,
                    str(target_date), start, end, tbls, seg_df=seg_fc, return_details=True,
                    pilot_rows_override=pilot_override,
                )
            else:
                kmh, goal, stop_p, wx_row, sub_row = _score_route_v2(
                    v2, base_row, site, str(task["key"]), pts, ss_km,
                    str(target_date), start, end, tbls, seg_df=seg_fc,
                    pilot_rows_override=pilot_override,
                )
                det = None
            if pd.isna(wx_row.get("t2m_mean")) and pd.isna(wx_row.get("wind_flt_mean")) and pd.isna(wx_row.get("wind100_mean")):
                skipped.append({"id": mid, "reason": "forecast does not cover task window"})
                continue
            calibrated_tables.append(tbls)
            if det is not None:
                single_model_details = det
                single_wx_row = wx_row
                single_sub_row = sub_row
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

    legs_diag: list[dict[str, Any]] = []
    difficulty: dict[str, Any] | None = None
    astar_route: dict[str, Any] | None = None
    gaggle_arrivals: dict[str, Any] | None = None
    if v2 is not None and calibrated_tables and seg_fc is not None:
        cons_tbls = RP.average_weather_tables(calibrated_tables)
        if single_model_details is not None and len(calibrated_tables) == 1:
            det_cons = single_model_details
            wx_cons, sub_cons = single_wx_row, single_sub_row
        else:
            _, _, _, wx_cons, sub_cons, det_cons = _score_route_v2(
                v2, base_row, site, str(task["key"]), pts, ss_km,
                str(target_date), start, end, cons_tbls, seg_df=seg_fc, return_details=True,
                pilot_rows_override=pilot_override,
            )
        legs_diag, difficulty = RP.summarize_legs_and_difficulty(
            det_cons["lead_panel"], det_cons["pack_panel"], det_cons["seg_preds"],
            pts, blend["mean"]["goal_share"], blend["mean"].get("stopped_prob"),
            det_cons["mc_pack_margin_h"], tp_names=req.tp_names,
        )
        eff_pilots = pilot_override if pilot_override is not None else _pilot_rows_for_task(str(task["key"]))
        gaggle_arrivals = _evaluate_gaggle_arrivals(
            base_row, wx_cons, sub_cons, eff_pilots,
            blend["mean"]["winner_h"], blend["mean"]["goal_share"],
        )
        if req.include_astar:
            astar_route = RP.plan_astar_route(
                pts, start, end, cons_tbls, _sub_models_with_landout(v2),
                opt_route=req.opt_route, cell_slicer=_cells_slicer_global,
            )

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
        "uncertainty": _prediction_uncertainty(v2, "forecast", blend["mean"]["winner_h"], blend["mean"]["goal_share"]),
        "field_summary": field_summary,
        "gaggle_arrivals": gaggle_arrivals,
        "difficulty": difficulty,
        "legs": legs_diag,
        "astar_route": astar_route,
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
        field_overrides, pilot_override, field_summary = _resolve_live_field(req.field, v2)
        _apply_field_overrides(base_new, field_overrides)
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
        kmh_raw, goal_raw, stop_p, wx_row, sub_row, det_new = _score_route_v2(
            v2, base_new, site, str(task["key"]), pts, ss_km,
            str(task["date"]), start_new, end_new, tbls_slice, seg_df=seg_new, return_details=True,
            pilot_rows_override=pilot_override,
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

        legs_diag, difficulty = RP.summarize_legs_and_difficulty(
            det_new["lead_panel"], det_new["pack_panel"], det_new["seg_preds"],
            pts, goal, stop_p, det_new["mc_pack_margin_h"], tp_names=req.tp_names,
        )
        astar_route = None
        if req.include_astar:
            corridor_tbls = _corridor_era5_tables(pts)
            astar_route = RP.plan_astar_route(
                pts, start_new, end_new, corridor_tbls, _sub_models_with_landout(v2),
                opt_route=req.opt_route, cell_slicer=_cells_slicer_global,
            )

        win_h_era = round(ss_km / kmh, 3) if kmh > 0 else None
        eff_pilots_era = pilot_override if pilot_override is not None else _pilot_rows_for_task(str(task["key"]))
        gaggle_era = _evaluate_gaggle_arrivals(base_new, wx_row, sub_row, eff_pilots_era, win_h_era, goal)
        return {
            "source": "era5",
            "model_version": STATE.get("model_version", "v2_slim"),
            "ss_km": round(ss_km, 1),
            "route_km": round(km, 1),
            "winner_kmh": round(kmh, 2),
            "winner_h": win_h_era,
            "goal_share": round(goal, 3),
            "stopped_prob": round(stop_p, 3) if stop_p is not None else None,
            "uncertainty": _prediction_uncertainty(v2, "era5", win_h_era, goal),
            "field_summary": field_summary,
            "gaggle_arrivals": gaggle_era,
            "difficulty": difficulty,
            "legs": legs_diag,
            "astar_route": astar_route,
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
        "difficulty": None,
        "legs": [],
        "astar_route": None,
        "window_utc": window_utc,
        "weather": _format_weather_v1(wx),
    }


# ── Committee Alternative Task Generator (`POST /alternatives`) ──────────────

def _load_site_waypoints_and_history(
    site: dict[str, Any],
    data: dict[str, Any],
    req_waypoints: list[list[Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble deduplicated candidate waypoints and historical task definitions for a site."""
    raw_wps: list[dict[str, Any]] = []
    hist_tasks: list[dict[str, Any]] = []

    wp_file = site_waypoints_file(str(site["id"]))
    if wp_file and wp_file.get("waypoints"):
        wp_list = wp_file["waypoints"]
        uses = [0] * len(wp_list)
        goal_uses = [0] * len(wp_list)
        to_uses = [0] * len(wp_list)
        for tk, tdef in (wp_file.get("tasks") or {}).items():
            tps_idx = tdef.get("tps") or []
            if len(tps_idx) < 2:
                continue
            ht_tps = []
            for pos, item in enumerate(tps_idx):
                wi, rad, ty = int(item[0]), int(item[1] or 0), str(item[2] or "")
                if 0 <= wi < len(wp_list):
                    uses[wi] += 1
                    if pos == 0:
                        to_uses[wi] += 1
                    if pos == len(tps_idx) - 1:
                        goal_uses[wi] += 1
                    w = wp_list[wi]
                    ht_tps.append({
                        "name": str(w[0]),
                        "lat": float(w[1]),
                        "lon": float(w[2]),
                        "radius_m": rad if rad > 0 else (400 if pos in (0, len(tps_idx) - 1) else 1000),
                        "type": ty,
                    })
            if len(ht_tps) >= 2:
                mid_name = ht_tps[min(2, len(ht_tps) - 1)]["name"]
                hist_tasks.append({"title": f"Proven course via {mid_name}", "turnpoints": ht_tps})
        for i, w in enumerate(wp_list):
            raw_wps.append({
                "name": str(w[0]),
                "lat": float(w[1]),
                "lon": float(w[2]),
                "alt": w[3] if len(w) > 3 else None,
                "uses": max(uses[i], 1),
                "goal_uses": goal_uses[i],
                "takeoff_uses": to_uses[i],
            })

    # Also harvest turnpoints from site_tasks (always available even without waypoints/<site>.json)
    for t in (data.get("tasks") or [])[:40]:
        rt = t.get("route") or []
        if len(rt) < 2:
            continue
        ht_tps = []
        for pos, p in enumerate(rt):
            la, lo = float(p[0]), float(p[1])
            rad = int(p[2]) if len(p) > 2 and p[2] else (400 if pos in (0, len(rt) - 1) else 1000)
            ty = str(p[3]) if len(p) > 3 and p[3] else ("TAKEOFF" if pos == 0 else ("SSS" if pos == 1 else ""))
            nm = f"TP{pos + 1:02d}"
            raw_wps.append({
                "name": nm, "lat": la, "lon": lo, "alt": None,
                "uses": 2, "goal_uses": 1 if pos == len(rt) - 1 else 0,
                "takeoff_uses": 1 if pos == 0 else 0,
            })
            ht_tps.append({"name": nm, "lat": la, "lon": lo, "radius_m": rad, "type": ty})
        if not wp_file and len(ht_tps) >= 2:
            lbl = f"Past task ({str(t.get('date') or '')[:10]})"
            hist_tasks.append({"title": lbl, "turnpoints": ht_tps})

    # Include client-supplied waypoints (includes custom uploaded .cup/.wpt competition waypoints)
    if req_waypoints:
        for w in req_waypoints[:300]:
            if len(w) < 3:
                continue
            raw_wps.append({
                "name": str(w[0] or "").strip() or "WP",
                "lat": float(w[1]),
                "lon": float(w[2]),
                "alt": w[3] if len(w) > 3 else None,
                "uses": 3,
                "goal_uses": 0,
                "takeoff_uses": 0,
            })

    pool = RP.normalize_waypoint_pool(site, raw_wps, min_sep_km=1.5, max_radius_km=120.0)
    return pool, hist_tasks


@app.post("/alternatives")
def suggest_alternatives(req: AlternativesRequest):
    site = STATE["sites"].get(req.site)
    if site is None:
        raise HTTPException(404, "unknown site")
    v2 = STATE.get("v2")
    if v2 is None:
        raise HTTPException(501, "alternative task search requires task model v2_slim")

    data = site_tasks(req.site)
    task = next((t for t in data["tasks"] if t["key"] == req.template), None)
    if task is None:
        raise HTTPException(404, "unknown task for this site")

    goal_min = min(req.goal_min, req.goal_max)
    goal_max = max(req.goal_min, req.goal_max)
    is_fc = req.weather is not None and req.weather.source == "forecast"
    target_date: date_cls | None = None
    requested_models: list[str] = []

    if is_fc:
        assert req.weather is not None
        target_date = _parse_date(req.weather.date)
        if target_date is None:
            raise HTTPException(422, "weather.date (YYYY-MM-DD) is required in forecast mode")
        d_min, d_max = FC.date_bounds()
        if not (d_min <= target_date <= d_max):
            raise HTTPException(422, f"forecast date {target_date} is outside {d_min}..{d_max}")
        avail = FC.available_models(float(site["lat"]), float(site["lon"]), target_date)
        requested_models = list(dict.fromkeys(req.weather.models)) if req.weather.models else [m["id"] for m in avail if m["available"]]
        if not requested_models:
            raise HTTPException(422, "no forecast models selected")

    date_str = str(target_date) if target_date is not None else str(task["date"])
    cur_route = [p[:3] + [0.0] * (3 - len(p[:3])) for p in req.route] if (req.route and len(req.route) >= 2) else None
    tpl = [p[:3] for p in (task.get("route") or [])]

    # Resolve flying window & baseline template speed for ERA5 anchoring.
    at_feat = {f: i for i, f in enumerate(data["features"])}
    start_solar, window_h, start_utc, end_utc = _resolve_window(
        list(task["x"]), at_feat, site, date_str, req.start_solar_h, req.window_h,
    )

    pool, hist_tasks = _load_site_waypoints_and_history(site, data, req.waypoints)
    if not pool and not cur_route:
        raise HTTPException(422, "no waypoints available for this site to generate alternatives")

    # Estimate typical site wind vector & task target distance before Stage 1 synthesis.
    ref_lat = cur_route[0][0] if cur_route else float(site["lat"])
    ref_lon = cur_route[0][1] if cur_route else float(site["lon"])
    ref_chip = int(grid.chip_id(ref_lat, ref_lon))
    candidate_chips_ranked = [ref_chip]
    for w in pool[:28]:
        cid = int(grid.chip_id(w["lat"], w["lon"]))
        if cid not in candidate_chips_ranked:
            candidate_chips_ranked.append(cid)
    if cur_route:
        for p in cur_route:
            cid = int(grid.chip_id(p[0], p[1]))
            if cid not in candidate_chips_ranked:
                candidate_chips_ranked.append(cid)

    # Prepare weather tables once across the candidate site area (capped at 12 chips in Forecast mode).
    calibrated_by_id: dict[str, dict[str, pd.DataFrame | None]] = {}
    eval_tbls: dict[str, pd.DataFrame | None]

    if is_fc:
        assert target_date is not None
        fc_chips = candidate_chips_ranked[:12]
        base_slice = _slice_tables(STATE["tables"], fc_chips)
        cal_cfg = v2.get("forecast_calibration") or {}
        cal_models = cal_cfg.get("models") or {}
        apply_qm = bool(cal_cfg.get("recommended_apply", True))
        excess_map = {
            mid: float(cfg.get("parcel_excess_c", 1.0))
            for mid, cfg in cal_models.items()
            if isinstance(cfg, dict) and cfg.get("parcel_excess_c") is not None
        }
        tables_by_model, skipped = FC.fetch_models(
            fc_chips, requested_models, target_date, base_slice, parcel_excess_by_model=excess_map,
        )
        for mid in requested_models:
            tbls = tables_by_model.get(mid)
            if tbls is None:
                continue
            hqm = ((cal_models.get(mid) or {}).get("hourly_quantile_maps") or {}) if apply_qm else {}
            if hqm:
                tbls = RW.apply_hourly_qmaps(tbls, hqm, include_wind=True)
            calibrated_by_id[mid] = tbls
        if not calibrated_by_id:
            reasons = "; ".join(f"{s['id']}: {s['reason']}" for s in skipped) or "no data"
            raise HTTPException(503, f"no forecast models returned data for {target_date}: {reasons}")
        eval_tbls = RP.average_weather_tables(list(calibrated_by_id.values()))
        # Filter pool to chips covered by the fetched forecast box so every candidate has live weather.
        fc_chip_set = set(fc_chips)
        pool = [w for w in pool if int(grid.chip_id(w["lat"], w["lon"])) in fc_chip_set]
    else:
        eval_tbls = _slice_tables(STATE["tables"], candidate_chips_ranked)

    # Probe site wind at midpoint hour to orient downwind/triangle synthesis.
    mid_t = (start_utc + pd.Timedelta(hours=0.5 * window_h)).round("h")
    probe_ct = pd.DataFrame({"chip_id": [ref_chip], "time": [mid_t]})
    probe_wx, _ = RW._enrich_chip_hours(probe_ct, eval_tbls)
    u_site = float(probe_wx["u_flt"].iloc[0]) if (len(probe_wx) and pd.notna(probe_wx["u_flt"].iloc[0])) else 0.0
    v_site = float(probe_wx["v_flt"].iloc[0]) if (len(probe_wx) and pd.notna(probe_wx["v_flt"].iloc[0])) else 0.0
    typical_kmh = float(task.get("pred_kmh") or 26.0)
    target_h_est = float(req.target_winner_h) if req.target_winner_h else min(max(window_h * 0.65, 1.5), 2.75)
    target_km = max(25.0, min(req.max_km * 0.85, typical_kmh * target_h_est))

    # Stage 1: generate up to 20 structurally varied candidates.
    candidates = RP.generate_candidate_tasks(
        site, pool, hist_tasks, cur_route, req.tp_names,
        (u_site, v_site), target_km,
        max_km=req.max_km, shape=req.shape,
        keep_takeoff=req.keep_takeoff, keep_goal=req.keep_goal,
    )
    if not candidates:
        return {
            "source": "forecast" if is_fc else "era5",
            "model_version": STATE.get("model_version", "v2_slim"),
            "date": date_str,
            "target": {"goal_min": goal_min, "goal_max": goal_max, "target_winner_h": req.target_winner_h, "shape": req.shape},
            "candidates_evaluated": 0,
            "alternatives": [],
        }

    # Compute ERA5 template anchor once if in ERA5 mode.
    kmh_tpl, goal_tpl = 1.0, 0.5
    pred_k_anchor, pred_g_anchor = 1.0, 0.5
    if not is_fc:
        if len(tpl) >= 2:
            seg_tpl = RW.sample_route_segments([p[0] for p in tpl], [p[1] for p in tpl])
            seg_tpl.insert(0, "task_key", "new")
            seg_tpl["has_route"] = True
            tpl_tbls = _slice_tables(
                STATE["tables"],
                set(int(c) for c in seg_tpl["chip_id"].unique()),
                set(int(c) for c in seg_tpl["cell_id"].unique()),
            )
            base_tpl, ss_tpl, _, _, _, st_tpl, en_tpl = _forecast_base_dict(
                task, data["features"], site, data["tasks"], tpl, None, None, None, tpl, None,
            )
            kmh_tpl, goal_tpl, _, _, _ = _score_route_v2(
                v2, base_tpl, site, str(task["key"]), tpl, ss_tpl,
                str(task["date"]), st_tpl, en_tpl, tpl_tbls, seg_df=seg_tpl,
            )
        else:
            mk, mg = v2["models"]["winner_kmh"], v2["models"]["goal_share"]
            row_card = {f: task["x"][i] for i, f in enumerate(data["features"]) if i < len(task["x"])}
            kmh_tpl = max(5.0, float(LC.eval_compact_one(mk, [row_card.get(f) for f in mk["features"]])))
            goal_tpl = min(1.0, max(0.0, float(LC.eval_compact_one(mg, [row_card.get(f) for f in mg["features"]]))))
        pred_k_anchor = float(task["pred_kmh"]) if task.get("pred_kmh") is not None else kmh_tpl
        pred_g_anchor = float(task["pred_goal"]) if task.get("pred_goal") is not None else goal_tpl

    # Stage 2: score all Stage-1 candidates through full `v2_slim` (+ sub-models + pilot_goal_slim + stopped).
    alt_field_overrides, alt_pilot_override, _ = _resolve_live_field(req.field, v2)
    scored: list[dict[str, Any]] = []
    for cand in candidates:
        tps = cand["turnpoints"]
        c_pts = [[p["lat"], p["lon"], float(p["radius_m"])] for p in tps]
        c_names = [p["name"] for p in tps]
        ss_c = float(cand["ss_km_est"])
        r_km = route_km(c_pts)
        seg_c = RW.sample_route_segments([p[0] for p in c_pts], [p[1] for p in c_pts])
        if not len(seg_c):
            continue
        seg_c.insert(0, "task_key", "new")
        seg_c["has_route"] = True
        c_cells = set(int(c) for c in seg_c["cell_id"].unique())
        c_tbls = dict(eval_tbls)
        c_tbls["cells"] = _cells_slicer_global(c_cells)

        base_c, _, _, _, _, st_c, en_c = _forecast_base_dict(
            task, data["features"], site, data["tasks"], c_pts, target_date,
            req.start_solar_h, req.window_h, tpl, ss_c,
        )
        _apply_field_overrides(base_c, alt_field_overrides)
        kmh_r, goal_r, stop_r, _, _, det_c = _score_route_v2(
            v2, base_c, site, str(task["key"]), c_pts, ss_c,
            date_str, st_c, en_c, c_tbls, seg_df=seg_c, return_details=True,
            pilot_rows_override=alt_pilot_override,
        )
        if not is_fc:
            kmh_f = max(5.0, pred_k_anchor * kmh_r / max(kmh_tpl, 1.0))
            goal_f = min(1.0, max(0.0, pred_g_anchor + goal_r - goal_tpl))
        else:
            kmh_f, goal_f = kmh_r, goal_r

        win_h_f = ss_c / kmh_f if kmh_f > 0 else None
        legs_c, diff_c = RP.summarize_legs_and_difficulty(
            det_c["lead_panel"], det_c["pack_panel"], det_c["seg_preds"],
            c_pts, goal_f, stop_r, det_c["mc_pack_margin_h"], tp_names=c_names,
        )
        max_lr = max((lg["risk_score"] for lg in legs_c), default=0)
        obj, in_tgt = RP.score_committee_objective(
            goal_f, win_h_f, stop_r, max_lr, goal_min, goal_max, req.target_winner_h, window_h,
        )
        scored.append({
            "_cid": len(scored),
            "_obj": obj,
            "_seg": seg_c,
            "_base": base_c,
            "_st": st_c,
            "_en": en_c,
            "_pts": c_pts,
            "_names": c_names,
            "_cells": c_cells,
            "title": cand["title"],
            "source": cand["source"],
            "shape": cand["shape"],
            "turnpoints": tps,
            "opt_route": cand.get("opt_route"),
            "ss_km": round(ss_c, 1),
            "route_km": round(r_km, 1),
            "winner_kmh": round(kmh_f, 2),
            "winner_h": round(win_h_f, 3) if win_h_f is not None else None,
            "goal_share": round(goal_f, 3),
            "stopped_prob": round(stop_r, 3) if stop_r is not None else None,
            "difficulty": diff_c,
            "in_target": in_tgt,
            "legs": legs_c,
            "summary": "",
        })

    # Pick top diverse finalists.
    prelim = RP.select_diverse_alternatives(scored, n_alternatives=req.n_alternatives, max_jaccard=0.55)

    # In multi-model forecast mode, refine the winning finalists across every individual model so
    # their numbers match `POST /predict`'s exact `Mean` blend when loaded into the planner.
    by_key = {
        (c["title"], c["ss_km"], tuple((p["lat"], p["lon"], p["radius_m"]) for p in c["turnpoints"])): c
        for c in scored
    }
    final_alts: list[dict[str, Any]] = []
    for alt in prelim:
        raw_c = by_key.get((alt["title"], alt["ss_km"], tuple((p["lat"], p["lon"], p["radius_m"]) for p in alt["turnpoints"])))
        if is_fc and len(calibrated_by_id) > 1 and raw_c is not None:
            m_kmhs, m_hs, m_goals, m_stops = [], [], [], []
            c_cells_df = _cells_slicer_global(raw_c["_cells"])
            for mid, mtbls in calibrated_by_id.items():
                mt = dict(mtbls)
                mt["cells"] = c_cells_df
                mt["land"] = None
                mk_m, mg_m, ms_m, _, _ = _score_route_v2(
                    v2, raw_c["_base"], site, str(task["key"]), raw_c["_pts"], alt["ss_km"],
                    date_str, raw_c["_st"], raw_c["_en"], mt, seg_df=raw_c["_seg"],
                    pilot_rows_override=alt_pilot_override,
                )
                m_kmhs.append(mk_m)
                m_hs.append(alt["ss_km"] / mk_m)
                m_goals.append(mg_m)
                if ms_m is not None:
                    m_stops.append(ms_m)
            alt["winner_kmh"] = round(float(np.mean(m_kmhs)), 2)
            alt["winner_h"] = round(float(np.mean(m_hs)), 3)
            alt["goal_share"] = round(float(np.mean(m_goals)), 3)
            alt["stopped_prob"] = round(float(np.mean(m_stops)), 3) if m_stops else None
            max_lr = max((lg["risk_score"] for lg in alt["legs"]), default=0)
            _, alt["in_target"] = RP.score_committee_objective(
                alt["goal_share"], alt["winner_h"], alt["stopped_prob"], max_lr,
                goal_min, goal_max, req.target_winner_h, window_h,
            )

        # Build concise 1-line committee summary.
        g_pct = int(round(alt["goal_share"] * 100))
        wh = alt["winner_h"]
        wh_s = f"{int(round(wh * 60)) // 60}:{int(round(wh * 60)) % 60:02d}" if wh else "–"
        crux = next((lg for lg in alt["legs"] if lg.get("is_crux")), None)
        tgt_tag = "In target" if alt["in_target"] else ("Harder than target" if alt["goal_share"] < goal_min else "Easier than target")
        crux_tag = f" · crux leg {crux['leg']} ({crux['reasons'][0]})" if crux else " · clean legs"
        alt["summary"] = f"{tgt_tag} ({g_pct}% goal, {wh_s}){crux_tag}"
        final_alts.append(alt)

    return {
        "source": "forecast" if is_fc else "era5",
        "model_version": STATE.get("model_version", "v2_slim"),
        "date": date_str,
        "target": {
            "goal_min": goal_min,
            "goal_max": goal_max,
            "target_winner_h": req.target_winner_h,
            "shape": req.shape,
        },
        "candidates_evaluated": len(scored),
        "alternatives": final_alts,
    }
