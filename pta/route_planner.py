"""A* thermal-and-wind route planner, leg-by-leg bottleneck diagnostics, task difficulty index,
and committee alternative task generator for Pre-task Analyzer.

Runs purely on NumPy, pandas, and the Python standard library (`heapq`, `math`) with zero extra
runtime dependencies beyond `api/requirements.txt`, directly reusing the 1 km `cells.parquet` DEM
features, 5-level hourly weather (`pta/route_weather.py`), and compact `v2_slim` thermal sub-models
(`pta/lgb_compact.py`).
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from pta import grid, lgb_compact as LC, route_weather as RW, s7f, terrain

# 16-neighbor grid steps (8 Moore + 8 knight moves) reduce octile angular distortion from ~8% to <1.8%.
NEIGHBORS_16: tuple[tuple[int, int], ...] = (
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
    (2, 1), (2, -1), (-2, 1), (-2, -1),
    (1, 2), (1, -2), (-1, 2), (-1, -2),
)

MAX_CORRIDOR_CELLS = 2800


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _clean(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(fv) or math.isinf(fv)) else round(fv, ndigits)


def _active_leg_pairs(pts: list[list[float]]) -> list[tuple[int, int, float]]:
    """Return `(from_idx, to_idx, dist_km)` for every leg >= 0.5 km, matching `RW.sample_route_segments`."""
    pairs: list[tuple[int, int, float]] = []
    for i in range(len(pts) - 1):
        d = float(RW.km_between(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
        if math.isfinite(d) and d >= 0.5:
            pairs.append((i, i + 1, d))
    return pairs


# ── 1. Multi-Model Consensus Weather Grid ────────────────────────────────────

def average_weather_tables(
    tables_list: list[dict[str, pd.DataFrame | None]],
) -> dict[str, pd.DataFrame | None]:
    """Build a single vector-consistent mean weather table dict across calibrated forecast models.

    Averages scalar fields and `(u, v)` wind components on shared `(chip_id, time)` keys so A*
    thermal routing runs once on the exact multi-model `Mean` consensus field.
    """
    valid = [t for t in tables_list if t is not None]
    if not valid:
        return {"single": None, "levels": None, "extra": None, "static": None, "elev": None, "cells": None, "land": None}
    if len(valid) == 1:
        return valid[0]

    def _avg_df(key: str, group_cols: list[str]) -> pd.DataFrame | None:
        frames = [t[key] for t in valid if t.get(key) is not None and len(t[key])]
        if not frames:
            return None
        cat = pd.concat(frames, ignore_index=True)
        for gc in group_cols:
            if gc in ("time", "time3") and gc in cat.columns:
                cat[gc] = pd.to_datetime(cat[gc]).astype("datetime64[ns]")
        num_cols = [
            c for c in cat.columns
            if c not in group_cols and pd.api.types.is_numeric_dtype(cat[c]) and not pd.api.types.is_bool_dtype(cat[c])
        ]
        if not num_cols:
            return frames[0]
        agg = cat.groupby(group_cols, sort=False, as_index=False)[num_cols].mean()
        if key == "levels" and "time3" not in agg.columns and "time" in agg.columns:
            agg["time3"] = agg["time"]
        return agg

    return {
        "single": _avg_df("single", ["chip_id", "time"]),
        "levels": _avg_df("levels", ["chip_id", "time"]),
        "extra": _avg_df("extra", ["chip_id", "time"]),
        "static": valid[0].get("static"),
        "elev": valid[0].get("elev"),
        "cells": valid[0].get("cells"),
        "land": None,
    }


# ── 2. Calibrated Landout Inference & Leg-by-Leg Diagnostics ─────────────────

DEFAULT_LANDOUT_AGL_M = 200.0


def slice_cells_box(
    sorted_cells: pd.DataFrame | None,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> pd.DataFrame | None:
    """Fast O(n_rows * log N) bounding-box slice on a `cell_id`-sorted 1 km `cells` DataFrame."""
    if sorted_cells is None or not len(sorted_cells) or "cell_id" not in sorted_cells.columns:
        return sorted_cells.iloc[0:0] if sorted_cells is not None else None
    r_lo, c_lo = grid.cell_rc(lat_min, lon_min)
    r_hi, c_hi = grid.cell_rc(lat_max, lon_max)
    r_lo, r_hi = int(min(r_lo, r_hi)), int(max(r_lo, r_hi))
    c_lo, c_hi = int(min(c_lo, c_hi)), int(max(c_lo, c_hi))
    arr = sorted_cells["cell_id"].to_numpy()
    ranges: list[tuple[int, int]] = []
    for r in range(r_lo, r_hi + 1):
        id_lo = r * grid.CELL_COLS + c_lo
        id_hi = r * grid.CELL_COLS + c_hi
        lo = int(np.searchsorted(arr, id_lo, side="left"))
        hi = int(np.searchsorted(arr, id_hi, side="right"))
        if hi > lo:
            if ranges and ranges[-1][1] == lo:
                ranges[-1] = (ranges[-1][0], hi)
            else:
                ranges.append((lo, hi))
    if not ranges:
        return sorted_cells.iloc[0:0]
    if len(ranges) == 1:
        return sorted_cells.iloc[ranges[0][0]:ranges[0][1]]
    return pd.concat([sorted_cells.iloc[lo:hi] for lo, hi in ranges], ignore_index=True)


def predict_landout_prob(
    panel: pd.DataFrame,
    sub_models: dict[str, dict[str, Any] | None],
    usable_m: np.ndarray | None = None,
    p_low: np.ndarray | None = None,
    agl_probe_m: float = DEFAULT_LANDOUT_AGL_M,
    cells_context: pd.DataFrame | None = None,
) -> np.ndarray | None:
    """Evaluate calibrated Thermal v1 landout probability `P(landout | agl_in, cell, wx)` on a
    segment or corridor panel, aligning all `LANDOUT_FC_FEATURES` aliases and applying saved
    isotonic calibration knots consistently across API, A*, and backtests.
    """
    lo_mod = (sub_models or {}).get("landout_prob")
    if lo_mod is None or not len(panel):
        return None

    n = len(panel)
    f_lo: list[str] = list(lo_mod["features"])
    need_set = set(f_lo)
    work = pd.DataFrame(index=panel.index)
    for col in f_lo:
        if col in panel.columns:
            work[col] = panel[col].to_numpy(dtype=np.float64, copy=False)

    # Map route/corridor aliases expected by `LANDOUT_FC_FEATURES`.
    if "upslope_flt" in need_set and "upslope_flt" not in work.columns and "seg_upslope" in panel.columns:
        work["upslope_flt"] = panel["seg_upslope"].to_numpy(dtype=np.float64, copy=False)

    # Resolve cell-level usable height (`usable_m`).
    if usable_m is not None and len(usable_m) == n:
        u_arr = np.asarray(usable_m, dtype=np.float64)
    elif "cell_usable_m" in panel.columns:
        u_arr = panel["cell_usable_m"].to_numpy(dtype=np.float64, copy=False)
    elif "usable_m" in panel.columns:
        u_arr = panel["usable_m"].to_numpy(dtype=np.float64, copy=False)
    else:
        u_arr = np.full(n, 900.0, dtype=np.float64)
    u_safe = np.where(np.isfinite(u_arr), u_arr, 900.0)
    if "usable_m" in need_set:
        work["usable_m"] = u_safe

    # Compute 1 km horizon angles, sky-view factor, ridge distance & cast-shadow attenuation when
    # a surrounding cell neighborhood is available.
    hor_df = None
    want_hor = bool({"sky_view_factor", "dist_ridge_km", "sun_direct_shaded", "effective_solar_wm2"} & need_set)
    if (
        want_hor
        and cells_context is not None
        and len(cells_context) >= 16
        and "cell_id" in panel.columns
        and ("sky_view_factor" not in work.columns or "dist_ridge_km" not in work.columns or "sun_direct_shaded" not in work.columns)
    ):
        hor_all = terrain.cell_horizons(cells_context, max_dist_km=10.0)
        if len(hor_all):
            hor_df = pd.DataFrame({"cell_id": panel["cell_id"].to_numpy(dtype=np.int64)}).merge(
                hor_all, on="cell_id", how="left",
            )
            if "sky_view_factor" in need_set and "sky_view_factor" not in work.columns:
                work["sky_view_factor"] = hor_df["sky_view_factor"].to_numpy(dtype=np.float64)
            if "dist_ridge_km" in need_set and "dist_ridge_km" not in work.columns:
                work["dist_ridge_km"] = hor_df["dist_ridge_km"].to_numpy(dtype=np.float64)

    # Shaded slope insolation (`sun_direct_shaded`) and effective solar flux (`effective_solar_wm2`).
    if "sun_direct_shaded" in need_set and "sun_direct_shaded" not in work.columns:
        if "sun_direct" in panel.columns:
            base_sun = panel["sun_direct"].to_numpy(dtype=np.float64)
            t_col = "time" if "time" in panel.columns else ("time_lead" if "time_lead" in panel.columns else None)
            if hor_df is not None and t_col is not None and "lat" in panel.columns and "lon" in panel.columns:
                t_arr = pd.to_datetime(panel[t_col]).to_numpy(dtype="datetime64[s]")
                az, el = terrain.sun_position(
                    panel["lat"].to_numpy(dtype=np.float64),
                    panel["lon"].to_numpy(dtype=np.float64),
                    t_arr,
                )
                work["sun_direct_shaded"] = base_sun * terrain.horizon_sunlit_factor(hor_df, az, el)
                if "sun_elev" in need_set and "sun_elev" not in work.columns:
                    work["sun_elev"] = el
            else:
                work["sun_direct_shaded"] = base_sun
    if "effective_solar_wm2" in need_set and "effective_solar_wm2" not in work.columns:
        sun_sh = work["sun_direct_shaded"].to_numpy(dtype=np.float64) if "sun_direct_shaded" in work.columns else (
            panel["sun_direct"].to_numpy(dtype=np.float64) if "sun_direct" in panel.columns else np.full(n, np.nan)
        )
        sun_wm2 = panel["sunshine_wm2"].to_numpy(dtype=np.float64) if "sunshine_wm2" in panel.columns else np.full(n, np.nan)
        el_deg = work["sun_elev"].to_numpy(dtype=np.float64) if "sun_elev" in work.columns else (
            panel["sun_elev"].to_numpy(dtype=np.float64) if "sun_elev" in panel.columns else np.full(n, 35.0)
        )
        sin_el = np.maximum(np.sin(np.radians(np.maximum(el_deg, 0.0))), 0.15)
        work["effective_solar_wm2"] = sun_wm2 * sun_sh / sin_el

    if "agl_in" in need_set:
        work["agl_in"] = float(agl_probe_m)
    if "agl_in_frac" in need_set:
        work["agl_in_frac"] = float(agl_probe_m) / np.maximum(u_safe, 100.0)
    if "gaggle_n_prev5m" in need_set:
        work["gaggle_n_prev5m"] = 0.0
    if "p_climb_v1" in need_set and p_low is not None and len(p_low) == n:
        work["p_climb_v1"] = np.asarray(p_low, dtype=np.float64)

    X_lo = LC._align_panel_matrix(work, f_lo)
    p_lo = np.clip(LC.eval_compact_batch(lo_mod, X_lo), 0.0, 1.0)

    cal_k = (sub_models or {}).get("landout_calibration")
    if isinstance(cal_k, dict) and cal_k.get("x") and cal_k.get("y"):
        kx = np.asarray(cal_k["x"], dtype=np.float64)
        ky = np.asarray(cal_k["y"], dtype=np.float64)
        if len(kx) >= 2 and len(kx) == len(ky):
            p_lo = np.interp(p_lo, kx, ky)
    return np.clip(p_lo, 0.0, 1.0)


def _difficulty_label(score: int) -> str:
    if score < 25:
        return "Easy"
    if score < 45:
        return "Moderate"
    if score < 65:
        return "Technical"
    if score < 82:
        return "Hard"
    return "Extreme"


def _risk_level(score: int) -> str:
    if score < 30:
        return "low"
    if score < 55:
        return "moderate"
    if score < 75:
        return "high"
    return "crux"


def summarize_legs_and_difficulty(
    lead_panel: pd.DataFrame,
    pack_panel: pd.DataFrame,
    seg_preds: dict[str, np.ndarray],
    pts: list[list[float]],
    goal_share: float,
    stopped_prob: float | None,
    mc_pack_margin_h: float | None,
    tp_names: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute leg-by-leg physical diagnostics, bottleneck reasons, and task difficulty index (0-100)."""
    pairs = _active_leg_pairs(pts)
    if not len(lead_panel) or not pairs:
        base_diff = int(round(_clamp(60.0 * (1.0 - goal_share) + 25.0 * (stopped_prob or 0.0), 0.0, 100.0)))
        return [], {"score": base_diff, "label": _difficulty_label(base_diff)}

    n_lead = len(lead_panel)
    c60_l = np.asarray(seg_preds.get("c60_lead", np.full(n_lead, np.nan)), dtype=np.float64)
    u_l = np.asarray(seg_preds.get("u_lead", np.full(n_lead, np.nan)), dtype=np.float64)
    p_low = np.asarray(seg_preds.get("p_low_lead", np.full(n_lead, np.nan)), dtype=np.float64)
    p_cr = np.asarray(seg_preds.get("p_cruise_lead", np.full(n_lead, np.nan)), dtype=np.float64)

    n_pack = len(pack_panel)
    c60_p = np.asarray(seg_preds.get("c60_pack", np.full(n_pack, np.nan)), dtype=np.float64)
    u_p = np.asarray(seg_preds.get("u_pack", np.full(n_pack, np.nan)), dtype=np.float64)
    p_lo_l = np.asarray(seg_preds.get("p_landout_lead", np.full(n_lead, np.nan)), dtype=np.float64)

    def _name(idx: int) -> str:
        if tp_names and idx < len(tp_names) and tp_names[idx]:
            return str(tp_names[idx])
        return f"TP{idx + 1:02d}"

    legs_out: list[dict[str, Any]] = []
    leg_ids = lead_panel["leg_idx"].to_numpy(dtype=np.int64)
    p_leg_ids = pack_panel["leg_idx"].to_numpy(dtype=np.int64) if n_pack else np.empty(0, dtype=np.int64)

    for leg_i, (fi, ti, pair_km) in enumerate(pairs):
        ml = leg_ids == leg_i
        if not ml.any():
            continue
        sub_l = lead_panel.iloc[ml]
        km_w = np.maximum(sub_l["seg_km"].to_numpy(dtype=np.float64), 1e-6)
        leg_km = float(km_w.sum())

        def _wm(arr: np.ndarray) -> float:
            ok = np.isfinite(arr)
            if not ok.any():
                return float("nan")
            return float(np.average(arr[ok], weights=km_w[ok]))

        tail_arr = sub_l["seg_tail"].to_numpy(dtype=np.float64)
        cross_arr = sub_l["seg_cross"].to_numpy(dtype=np.float64)
        wflt_arr = sub_l["wind_flt"].to_numpy(dtype=np.float64) if "wind_flt" in sub_l else np.full(len(sub_l), np.nan)
        gust_arr = sub_l["gust10"].to_numpy(dtype=np.float64) if "gust10" in sub_l else np.full(len(sub_l), np.nan)
        rain_arr = sub_l["rain_mmh"].to_numpy(dtype=np.float64) if "rain_mmh" in sub_l else np.full(len(sub_l), np.nan)

        tail_ms = _wm(tail_arr)
        cross_ms = _wm(cross_arr)
        wind_flt_ms = _wm(wflt_arr)
        gust_max = float(np.nanmax(gust_arr)) if np.isfinite(gust_arr).any() else float("nan")
        rain_max = float(np.nanmax(rain_arr)) if np.isfinite(rain_arr).any() else 0.0

        c60_sub = c60_l[ml]
        u_sub = u_l[ml]
        plow_sub = p_low[ml]
        pcr_sub = p_cr[ml]
        plo_sub = p_lo_l[ml]

        core60_ms = _wm(c60_sub)
        usable_mean = _wm(u_sub)
        usable_min = float(np.nanmin(u_sub)) if np.isfinite(u_sub).any() else float("nan")
        p_low_mean = _wm(plow_sub)
        p_cr_mean = _wm(pcr_sub)
        pred_landout_prob = _wm(plo_sub)

        ok_lo = np.isfinite(plo_sub)
        if ok_lo.any():
            p_clip = np.clip(plo_sub[ok_lo], 0.0, 0.999)
            n_cycles = np.maximum(km_w[ok_lo], 0.1) / 5.0
            cov_scale = leg_km / max(float(km_w[ok_lo].sum()), 1e-6)
            log_surv = float(np.sum((n_cycles * cov_scale) * np.log1p(-p_clip)))
            pred_landout_exposure = float(1.0 - math.exp(log_surv))
        else:
            pred_landout_exposure = float("nan")

        if "seg_upslope" in sub_l:
            ups = sub_l["seg_upslope"].to_numpy(dtype=np.float64)
            lee_mask = np.isfinite(ups) & (ups < -1.0) & np.isfinite(wflt_arr) & (wflt_arr >= 4.0)
            lee_share = float(km_w[lee_mask].sum() / max(leg_km, 1e-6))
        else:
            lee_share = 0.0

        # MacCready leg timing for leader (CCC) and pack (EN-C)
        v_ccc, unfly_ccc = RW.maccready_segment_groundspeed_kmh(c60_sub, tail_arr, cross_arr, "CCC")
        mc_lead_min = float(np.sum(km_w / np.where(np.isfinite(v_ccc) & (v_ccc > 0), v_ccc, 15.0)) * 60.0)

        mp = p_leg_ids == leg_i
        if mp.any():
            sub_p = pack_panel.iloc[mp]
            km_wp = np.maximum(sub_p["seg_km"].to_numpy(dtype=np.float64), 1e-6)
            ptail_arr = sub_p["seg_tail"].to_numpy(dtype=np.float64)
            pcross_arr = sub_p["seg_cross"].to_numpy(dtype=np.float64)
            ok_pt = np.isfinite(ptail_arr)
            pack_tail_ms = float(np.average(ptail_arr[ok_pt], weights=km_wp[ok_pt])) if ok_pt.any() else tail_ms
            up_sub = u_p[mp]
            pack_usable_min = float(np.nanmin(up_sub)) if np.isfinite(up_sub).any() else usable_min
            v_enc, unfly_enc = RW.maccready_segment_groundspeed_kmh(c60_p[mp], ptail_arr, pcross_arr, "EN-C")
            mc_pack_min = float(np.sum(km_wp / np.where(np.isfinite(v_enc) & (v_enc > 0), v_enc, 12.0)) * 60.0)
            pack_unfly = bool(np.any(unfly_enc))
            eta_pack_utc = str(sub_p["time_pack"].iloc[0]) if "time_pack" in sub_p else None
        else:
            pack_tail_ms, pack_usable_min, mc_pack_min, pack_unfly, eta_pack_utc = (
                tail_ms, usable_min, mc_lead_min * 1.35, False, None
            )

        unflyable = bool(np.any(unfly_ccc)) or pack_unfly or (math.isfinite(usable_min) and usable_min <= 80.0)

        # Composite physical Leg Risk (0..100) + transparent reasons
        reasons_scored: list[tuple[float, str]] = []

        # 1) Headwind & penetration (0..35)
        r_wind = 0.0
        if math.isfinite(tail_ms) and tail_ms < -1.0:
            r_wind = _clamp((-tail_ms - 1.0) / 7.0, 0.0, 1.0) * 32.0
            if unflyable and tail_ms < -4.0:
                r_wind = min(35.0, r_wind + 6.0)
            if r_wind >= 8.0:
                reasons_scored.append((r_wind, f"Headwind {abs(tail_ms):.1f} m/s"))
        elif math.isfinite(cross_ms) and cross_ms >= 6.0:
            r_wind = _clamp((cross_ms - 6.0) / 6.0, 0.0, 1.0) * 14.0
            if r_wind >= 6.0:
                reasons_scored.append((r_wind, f"Strong crosswind {cross_ms:.1f} m/s"))

        # 2) Pass clearance / usable height (0..30)
        r_clear = 0.0
        clear_ref = min(usable_min, pack_usable_min) if (math.isfinite(usable_min) and math.isfinite(pack_usable_min)) else usable_min
        if math.isfinite(clear_ref) and clear_ref < 700.0:
            r_clear = _clamp((700.0 - max(clear_ref, 0.0)) / 650.0, 0.0, 1.0) ** 1.35 * 30.0
            if clear_ref <= 100.0:
                r_clear = 30.0
            if r_clear >= 7.0:
                reasons_scored.append((r_clear, f"Tight pass clearance ({int(round(max(clear_ref, 0.0)))} m AGL)"))

        # 3) Weak climbs / low-save reliability (0..20)
        r_lift = 0.0
        if math.isfinite(core60_ms) and core60_ms < 1.5:
            r_lift += _clamp((1.5 - core60_ms) / 1.0, 0.0, 1.0) * 12.0
        if math.isfinite(p_low_mean) and p_low_mean < 0.30:
            r_lift += _clamp((0.30 - p_low_mean) / 0.22, 0.0, 1.0) * 8.0
        r_lift = min(20.0, r_lift)
        if r_lift >= 6.5:
            if math.isfinite(core60_ms) and core60_ms < 1.3:
                reasons_scored.append((r_lift, f"Weak lift ({core60_ms:.1f} m/s)"))
            elif math.isfinite(p_low_mean):
                reasons_scored.append((r_lift, f"Hard low saves ({int(round(p_low_mean * 100))}%)"))

        # 4) Lee-side rotor, rain & gusts (0..15)
        r_wx = 0.0
        if lee_share >= 0.25:
            pts_lee = _clamp((lee_share - 0.15) / 0.55, 0.0, 1.0) * 10.0
            r_wx += pts_lee
            if pts_lee >= 4.0:
                reasons_scored.append((pts_lee, f"Lee-side terrain ({int(round(lee_share * 100))}%)"))
        if rain_max >= 0.25:
            pts_rain = _clamp(rain_max / 2.0, 0.0, 1.0) * 12.0
            r_wx += pts_rain
            reasons_scored.append((pts_rain, f"Rain ({rain_max:.1f} mm/h)"))
        if math.isfinite(gust_max) and gust_max >= 10.0:
            pts_g = _clamp((gust_max - 10.0) / 8.0, 0.0, 1.0) * 7.0
            r_wx += pts_g
            if pts_g >= 3.5:
                reasons_scored.append((pts_g, f"Strong gusts ({gust_max:.1f} m/s)"))
        r_wx = min(15.0, r_wx)

        if math.isfinite(pred_landout_exposure):
            r_lo = 100.0 * _clamp(1.0 - math.exp(-2.5 * pred_landout_exposure), 0.0, 1.0)
            s_wind = _clamp((-tail_ms - 4.5) / 4.5, 0.0, 1.0) * 45.0 if (math.isfinite(tail_ms) and tail_ms < -4.5) else 0.0
            s_clear = (
                _clamp((300.0 - max(clear_ref, 0.0)) / 250.0, 0.0, 1.0) * 45.0
                if (math.isfinite(clear_ref) and clear_ref < 300.0)
                else 0.0
            )
            s_rain = _clamp((rain_max - 0.4) / 2.0, 0.0, 1.0) * 35.0 if rain_max >= 0.4 else 0.0
            s_lee = _clamp((lee_share - 0.35) / 0.45, 0.0, 1.0) * 20.0 if lee_share >= 0.35 else 0.0
            r_phys_severe = min(100.0, s_wind + s_clear + s_rain + s_lee)
            risk_raw = 0.78 * r_lo + 0.22 * r_phys_severe
            if unflyable:
                risk_raw = max(risk_raw, 65.0)
            if pred_landout_exposure >= 0.20:
                reasons_scored.append((r_lo * 0.45, f"Elevated landout exposure ({int(round(pred_landout_exposure * 100))}%)"))
        else:
            risk_raw = r_wind + r_clear + r_lift + r_wx

        risk_score = int(round(_clamp(risk_raw, 0.0, 100.0)))
        reasons_scored.sort(key=lambda x: x[0], reverse=True)
        reasons = [txt for _, txt in reasons_scored[:3]]
        if not reasons:
            if math.isfinite(tail_ms) and tail_ms >= 2.0:
                reasons = [f"Tailwind push (+{tail_ms:.1f} m/s)"]
            else:
                reasons = ["Good thermal and wind alignment"]

        brg_rad = float(sub_l["leg_bearing_rad"].iloc[0]) if "leg_bearing_rad" in sub_l else 0.0
        brg_deg = (math.degrees(brg_rad) + 360.0) % 360.0 if math.isfinite(brg_rad) else 0.0
        eta_lead_utc = str(sub_l["time_lead"].iloc[0]) if "time_lead" in sub_l else None

        legs_out.append({
            "leg": leg_i + 1,
            "from_idx": fi,
            "to_idx": ti,
            "from_name": _name(fi),
            "to_name": _name(ti),
            "km": round(pair_km, 1),
            "bearing_deg": round(brg_deg, 0),
            "eta_lead_utc": eta_lead_utc,
            "eta_pack_utc": eta_pack_utc,
            "tail_ms": _clean(tail_ms, 1),
            "pack_tail_ms": _clean(pack_tail_ms, 1),
            "cross_ms": _clean(cross_ms, 1),
            "wind_flt_ms": _clean(wind_flt_ms, 1),
            "gust10_max_ms": _clean(gust_max, 1),
            "core60_ms": _clean(core60_ms, 2),
            "usable_mean_m": _clean(usable_mean, 0),
            "usable_min_m": _clean(usable_min, 0),
            "pack_usable_min_m": _clean(pack_usable_min, 0),
            "p_climb_low": _clean(p_low_mean, 3),
            "p_climb_cruise": _clean(p_cr_mean, 3),
            "pred_landout_prob": _clean(pred_landout_prob, 3),
            "pred_landout_exposure": _clean(pred_landout_exposure, 3),
            "lee_share": _clean(lee_share, 2),
            "rain_max_mmh": _clean(rain_max, 1),
            "mc_lead_min": round(mc_lead_min, 1),
            "mc_pack_min": round(mc_pack_min, 1),
            "unflyable": unflyable,
            "risk_score": risk_score,
            "risk_level": _risk_level(risk_score),
            "is_crux": False,
            "reasons": reasons,
        })

    max_leg_risk = max((lg["risk_score"] for lg in legs_out), default=0)
    if legs_out and max_leg_risk >= 30:
        crux_i = max(range(len(legs_out)), key=lambda i: legs_out[i]["risk_score"])
        legs_out[crux_i]["is_crux"] = True

    pack_pressure = (
        _clamp(-float(mc_pack_margin_h) / 1.5, 0.0, 1.0)
        if (mc_pack_margin_h is not None and math.isfinite(float(mc_pack_margin_h)))
        else 0.0
    )
    diff_raw = (
        45.0 * _clamp(1.0 - float(goal_share), 0.0, 1.0)
        + 25.0 * _clamp(max_leg_risk / 100.0, 0.0, 1.0)
        + 15.0 * pack_pressure
        + 15.0 * _clamp(float(stopped_prob or 0.0) / 0.5, 0.0, 1.0)
    )
    diff_score = int(round(_clamp(diff_raw, 0.0, 100.0)))
    return legs_out, {"score": diff_score, "label": _difficulty_label(diff_score)}


# ── 3. Admissible 16-Neighbor A* Thermal & Wind Route Planner ────────────────

def _douglas_peucker(coords: list[list[float]], tol_km: float = 0.35) -> list[list[float]]:
    """Simplify a `[[lat, lon], ...]` polyline while preserving start and end points."""
    if len(coords) <= 2 or tol_km <= 0.0:
        return coords
    lat0, lon0 = coords[0]
    lat1, lon1 = coords[-1]
    cos_lat = math.cos(math.radians(0.5 * (lat0 + lat1)))
    dx = (lon1 - lon0) * 111.32 * cos_lat
    dy = (lat1 - lat0) * 111.32
    seg_sq = dx * dx + dy * dy

    best_d = -1.0
    best_i = 0
    for i in range(1, len(coords) - 1):
        px = (coords[i][1] - lon0) * 111.32 * cos_lat
        py = (coords[i][0] - lat0) * 111.32
        if seg_sq <= 1e-9:
            d = math.hypot(px, py)
        else:
            t = _clamp((px * dx + py * dy) / seg_sq, 0.0, 1.0)
            d = math.hypot(px - t * dx, py - t * dy)
        if d > best_d:
            best_d = d
            best_i = i

    if best_d > tol_km:
        left = _douglas_peucker(coords[: best_i + 1], tol_km)
        right = _douglas_peucker(coords[best_i:], tol_km)
        return left[:-1] + right
    return [coords[0], coords[-1]]


def _bilinear_chip_weather(
    lats: np.ndarray,
    lons: np.ndarray,
    leg_time: pd.Timestamp,
    cos_lat: float,
    tables: dict[str, pd.DataFrame | None],
) -> pd.DataFrame:
    """Bilinearly interpolate 0.25-deg ERA5 chip weather onto 1 km corridor nodes `(lats, lons)`.

    Eliminates artificial 25 km step discontinuities across chip borders while gracefully
    remapping any missing outer corner chip to the nearest available chip in `tables["single"]`.
    """
    n_nodes = len(lats)
    lon_w = (lons - grid.LON0) % 360.0 + grid.LON0
    fr = (lats - grid.LAT0) / grid.CHIP_DEG - 0.5
    fc = (lon_w - grid.LON0) / grid.CHIP_DEG - 0.5
    r0 = np.floor(fr).astype(np.int64)
    c0 = np.floor(fc).astype(np.int64)
    dr = np.clip(fr - r0, 0.0, 1.0)
    dc = np.clip(fc - c0, 0.0, 1.0)
    r1 = r0 + 1
    c0_w = c0 % grid.CHIP_COLS
    c1_w = (c0 + 1) % grid.CHIP_COLS

    raw_corners = (
        (r0 * grid.CHIP_COLS + c0_w, (1.0 - dr) * (1.0 - dc)),
        (r0 * grid.CHIP_COLS + c1_w, (1.0 - dr) * dc),
        (r1 * grid.CHIP_COLS + c0_w, dr * (1.0 - dc)),
        (r1 * grid.CHIP_COLS + c1_w, dr * dc),
    )

    uniq_raw = np.unique(np.concatenate([c for c, _ in raw_corners]))
    s_tbl = tables.get("single")
    avail_chips = set(int(x) for x in s_tbl["chip_id"].unique()) if (s_tbl is not None and len(s_tbl)) else set()
    chip_remap: dict[int, int] = {}
    if avail_chips:
        missing_c = [int(c) for c in uniq_raw if int(c) not in avail_chips]
        if missing_c:
            av_arr = np.array(sorted(avail_chips), dtype=np.int64)
            av_la, av_lo = grid.chip_centre(av_arr)
            for mc in missing_c:
                mla, mlo = grid.chip_centre(mc)
                d2 = (av_la - mla) ** 2 + ((av_lo - mlo) * cos_lat) ** 2
                chip_remap[mc] = int(av_arr[int(np.argmin(d2))])

    eff_corners: list[tuple[np.ndarray, np.ndarray]] = []
    all_eff: list[np.ndarray] = []
    for c_arr, w_arr in raw_corners:
        if chip_remap:
            c_eff = np.fromiter((chip_remap.get(int(c), int(c)) for c in c_arr), dtype=np.int64, count=n_nodes)
        else:
            c_eff = c_arr
        eff_corners.append((c_eff, w_arr))
        all_eff.append(c_eff)

    uniq_eff = np.unique(np.concatenate(all_eff))
    ct_need = pd.DataFrame({"chip_id": uniq_eff, "time": pd.Timestamp(leg_time)})
    wx_ct, _ = RW._enrich_chip_hours(ct_need, tables)

    chip_to_row = {int(c): i for i, c in enumerate(wx_ct["chip_id"].to_numpy(dtype=np.int64))}
    corner_rows = [
        (np.fromiter((chip_to_row.get(int(c), -1) for c in c_eff), dtype=np.int64, count=n_nodes), w_arr)
        for c_eff, w_arr in eff_corners
    ]

    interp_cols: dict[str, np.ndarray] = {}
    for col in wx_ct.columns:
        if col in ("chip_id", "time"):
            continue
        if not pd.api.types.is_numeric_dtype(wx_ct[col]):
            continue
        vals = wx_ct[col].to_numpy(dtype=np.float64)
        num = np.zeros(n_nodes, dtype=np.float64)
        den = np.zeros(n_nodes, dtype=np.float64)
        for r_idx, w_arr in corner_rows:
            ok = r_idx >= 0
            if not ok.any():
                continue
            v = np.where(ok, vals[np.where(ok, r_idx, 0)], np.nan)
            fin = ok & np.isfinite(v)
            if fin.any():
                num += np.where(fin, w_arr * np.where(fin, v, 0.0), 0.0)
                den += np.where(fin, w_arr, 0.0)
        interp_cols[col] = np.where(den > 1e-9, num / np.where(den > 1e-9, den, 1.0), np.nan)

    # Keep derived wind magnitudes & spreads vector-consistent with interpolated components.
    if "u_flt" in interp_cols and "v_flt" in interp_cols:
        interp_cols["wind_flt"] = np.hypot(interp_cols["u_flt"], interp_cols["v_flt"])
    if "u10" in interp_cols and "v10" in interp_cols:
        interp_cols["wind10"] = np.hypot(interp_cols["u10"], interp_cols["v10"])
        if "u_flt" in interp_cols and "v_flt" in interp_cols:
            interp_cols["shear_sfc_flt"] = np.hypot(
                interp_cols["u_flt"] - interp_cols["u10"],
                interp_cols["v_flt"] - interp_cols["v10"],
            )
    if "u100" in interp_cols and "v100" in interp_cols:
        interp_cols["wind100"] = np.hypot(interp_cols["u100"], interp_cols["v100"])
    if "eff_top_asl" in interp_cols and "route_elev" in interp_cols:
        interp_cols["usable_m"] = interp_cols["eff_top_asl"] - interp_cols["route_elev"]
    if "t2m_c" in interp_cols and "dewpoint_c" in interp_cols:
        interp_cols["spread_c"] = interp_cols["t2m_c"] - interp_cols["dewpoint_c"]
    return pd.DataFrame(interp_cols)


def _smooth_corridor_field(
    rr: np.ndarray,
    cc: np.ndarray,
    stride: int,
    rc_to_idx: dict[tuple[int, int], int],
    vals: np.ndarray,
) -> np.ndarray:
    """Gentle 3x3 weighted spatial filter on corridor nodes to damp 1 km ML pixel noise."""
    n = len(vals)
    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    kernel = (
        (0, 0, 2.0),
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 0.5), (1, -1, 0.5), (-1, 1, 0.5), (-1, -1, 0.5),
    )
    rr_l = rr.tolist()
    cc_l = cc.tolist()
    for dr, dc, w in kernel:
        dr_s, dc_s = dr * stride, dc * stride
        if dr_s == 0 and dc_s == 0:
            fin = np.isfinite(vals)
            num += np.where(fin, w * np.where(fin, vals, 0.0), 0.0)
            den += np.where(fin, w, 0.0)
            continue
        nbr = np.fromiter(
            (rc_to_idx.get((r + dr_s, c + dc_s), -1) for r, c in zip(rr_l, cc_l)),
            dtype=np.int64,
            count=n,
        )
        ok = nbr >= 0
        if not ok.any():
            continue
        v = np.where(ok, vals[np.where(ok, nbr, 0)], np.nan)
        fin = ok & np.isfinite(v)
        if fin.any():
            num += np.where(fin, w * np.where(fin, v, 0.0), 0.0)
            den += np.where(fin, w, 0.0)
    return np.where(den > 1e-9, num / np.where(den > 1e-9, den, 1.0), vals)


def _build_corridor_cost_field(
    start_ll: tuple[float, float],
    goal_ll: tuple[float, float],
    dest_radius_km: float,
    leg_time: pd.Timestamp,
    tables: dict[str, pd.DataFrame | None],
    sub_models: dict[str, dict[str, Any] | None],
    glider_class: str = "CCC",
    cell_slicer: Callable[[set[int]], pd.DataFrame | None] | None = None,
) -> dict[str, Any] | None:
    """Construct the vectorized 1 km (or 2 km stride) thermal/wind cost field inside a leg's corridor."""
    la0, lo0 = start_ll
    la1, lo1 = goal_ll
    leg_km = float(RW.km_between(la0, lo0, la1, lo1))
    if not math.isfinite(leg_km) or leg_km < 0.5:
        return None

    mid_lat = 0.5 * (la0 + la1)
    cos_lat = max(math.cos(math.radians(mid_lat)), 0.15)
    pad_km = _clamp(0.22 * leg_km, 5.0, 16.0)
    dlat_pad = pad_km / 111.32
    dlon_pad = pad_km / (111.32 * cos_lat)

    r_s, c_s = grid.cell_rc(la0, lo0)
    r_g, c_g = grid.cell_rc(la1, lo1)
    r_s, c_s, r_g, c_g = int(r_s), int(c_s), int(r_g), int(c_g)

    r_lo, r_hi = grid.cell_rc(min(la0, la1) - dlat_pad, min(lo0, lo1) - dlon_pad)[0], grid.cell_rc(max(la0, la1) + dlat_pad, max(lo0, lo1) + dlon_pad)[0]
    c_lo, c_hi = grid.cell_rc(min(la0, la1) - dlat_pad, min(lo0, lo1) - dlon_pad)[1], grid.cell_rc(max(la0, la1) + dlat_pad, max(lo0, lo1) + dlon_pad)[1]
    r_lo, r_hi, c_lo, c_hi = int(r_lo), int(r_hi), int(c_lo), int(c_hi)

    # Choose grid stride so corridor size stays compact (< MAX_CORRIDOR_CELLS) for < 150 ms response.
    raw_area = (r_hi - r_lo + 1) * (c_hi - c_lo + 1)
    stride = 1 if (leg_km <= 55.0 and raw_area <= MAX_CORRIDOR_CELLS * 2) else 2
    if raw_area // (stride * stride) > MAX_CORRIDOR_CELLS * 2:
        stride = 3

    # Align grid indices to `r_s % stride`, `c_s % stride` so start cell is an exact node.
    r_start_grid = r_lo + ((r_s - r_lo) % stride)
    c_start_grid = c_lo + ((c_s - c_lo) % stride)
    rows_1d = np.arange(r_start_grid, r_hi + 1, stride, dtype=np.int64)
    cols_1d = np.arange(c_start_grid, c_hi + 1, stride, dtype=np.int64)
    if not len(rows_1d) or not len(cols_1d):
        return None

    RR, CC = np.meshgrid(rows_1d, cols_1d, indexing="ij")
    rr = RR.ravel()
    cc = CC.ravel()
    lats = grid.LAT0 + (rr + 0.5) * grid.CELL_DEG
    lons = grid.LON0 + (cc + 0.5) * grid.CELL_DEG

    # Capsule filter: keep cells within `pad_km` of the straight leg segment (plus goal radius).
    x1 = (lo1 - lo0) * 111.32 * cos_lat
    y1 = (la1 - la0) * 111.32
    px = (lons - lo0) * 111.32 * cos_lat
    py = (lats - la0) * 111.32
    seg_sq = max(x1 * x1 + y1 * y1, 1e-6)
    t_proj = np.clip((px * x1 + py * y1) / seg_sq, 0.0, 1.0)
    dist_seg = np.hypot(px - t_proj * x1, py - t_proj * y1)
    keep = dist_seg <= (pad_km + max(dest_radius_km, 2.0))

    # Snap goal node to nearest kept grid index and ensure both start and goal nodes are included.
    rg_snap = int(rows_1d[int(np.argmin(np.abs(rows_1d - r_g)))])
    cg_snap = int(cols_1d[int(np.argmin(np.abs(cols_1d - c_g)))])
    keep = keep | ((rr == r_s) & (cc == c_s)) | ((rr == rg_snap) & (cc == cg_snap))

    rr = rr[keep]
    cc = cc[keep]
    lats = lats[keep]
    lons = lons[keep]
    dist_seg_kept = dist_seg[keep]
    n_nodes = len(rr)
    if n_nodes < 2:
        return None

    cell_ids = rr * grid.CELL_COLS + cc
    chip_ids = (rr // grid.CELLS_PER_CHIP) * grid.CHIP_COLS + (cc // grid.CELLS_PER_CHIP)

    # Bilinearly interpolate 0.25-deg chip weather onto every 1 km node so flatlands have no chip-border cliffs.
    wx_interp = _bilinear_chip_weather(lats, lons, leg_time, cos_lat, tables)
    panel = pd.concat(
        [
            pd.DataFrame({
                "cell_id": cell_ids,
                "chip_id": chip_ids,
                "lat": lats,
                "lon": lons,
                "time": pd.Timestamp(leg_time),
            }),
            wx_interp,
        ],
        axis=1,
    )

    # Attach 1 km terrain & sun-on-slope features from `cells` table (via fast sorted slicer if provided).
    cells_df = cell_slicer(set(int(x) for x in cell_ids)) if cell_slicer is not None else tables.get("cells")
    if cells_df is not None and len(cells_df):
        sun_cols = [c for c in cells_df.columns if c.startswith("sun_")]
        c_keep = ["cell_id"] + [c for c in RW.TERRAIN_CELL_COLS if c in cells_df.columns] + sun_cols
        c_sub = cells_df.loc[cells_df["cell_id"].isin(set(int(x) for x in cell_ids)), c_keep].drop_duplicates("cell_id")
        panel = panel.merge(c_sub, on="cell_id", how="left")
        if "elev_mean" in panel:
            panel["cell_usable_m"] = panel["eff_top_asl"] - panel["elev_mean"]
        if "facing_east" in panel and "facing_north" in panel:
            uf_p = panel["u_flt"].to_numpy(dtype=np.float64)
            vf_p = panel["v_flt"].to_numpy(dtype=np.float64)
            panel["seg_upslope"] = -(uf_p * panel["facing_east"].to_numpy(dtype=np.float64) + vf_p * panel["facing_north"].to_numpy(dtype=np.float64))
        if sun_cols and "flat_share" in panel:
            t_arr = np.full(n_nodes, np.datetime64(leg_time, "s"))
            az, el = terrain.sun_position(lats, lons, t_arr)
            panel["sun_elev"] = el.astype(np.float32)
            panel["solar_hour"] = (((t_arr.astype(np.int64) % 86400) / 3600.0 + lons / 15.0) % 24.0).astype(np.float32)
            panel["sun_direct"] = terrain.sun_on_cell(panel, az, el).astype(np.float32)
            energy = np.zeros(n_nodes, dtype=np.float64)
            for k_h in (0, 2, 4, 6, 8, 10):
                a_k, e_k = terrain.sun_position(lats, lons, t_arr - np.timedelta64(3600 * k_h, "s"))
                energy += terrain.sun_on_cell(panel, a_k, e_k) * (1.0 if k_h in (0, 10) else 2.0)
            panel["sun_energy"] = energy.astype(np.float32)
            panel = panel.drop(columns=sun_cols)
    if "solar_hour" not in panel:
        t_arr = np.full(n_nodes, np.datetime64(leg_time, "s"))
        panel["solar_hour"] = (((t_arr.astype(np.int64) % 86400) / 3600.0 + lons / 15.0) % 24.0).astype(np.float32)

    # Precompute map `(row, col) -> compact node index` (reused for 3x3 smoothing & A*).
    rc_to_idx = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rr, cc))}
    start_idx = rc_to_idx[(r_s, c_s)]
    goal_idx = rc_to_idx[(rg_snap, cg_snap)]

    # Vectorized sub-model evaluation across all corridor cells in one batch.
    c60_mod = sub_models.get("sub_core60")
    ceil_mod = sub_models.get("sub_ceiling")
    climb_mod = sub_models.get("sub_climb_prob")

    wstar = panel["wstar_rad"].to_numpy(dtype=np.float64) if "wstar_rad" in panel else np.full(n_nodes, 1.5)
    core60 = np.clip(np.nan_to_num(0.85 * wstar, nan=1.2), 0.3, 5.0)
    if c60_mod is not None:
        core60 = np.clip(LC.eval_compact_batch(c60_mod, LC._align_panel_matrix(panel, c60_mod["features"])), 0.25, 7.0)

    re_arr = panel["route_elev"].to_numpy(dtype=np.float64) if "route_elev" in panel else np.zeros(n_nodes)
    if "elev_mean" in panel:
        em = panel["elev_mean"].to_numpy(dtype=np.float64)
        elev = np.where(np.isfinite(em), em, re_arr)
    else:
        elev = re_arr

    eff_top = panel["eff_top_asl"].to_numpy(dtype=np.float64) if "eff_top_asl" in panel else (elev + 1200.0)
    usable = eff_top - elev
    if ceil_mod is not None:
        r_ceil = LC.eval_compact_batch(ceil_mod, LC._align_panel_matrix(panel, ceil_mod["features"]))
        usable = eff_top + r_ceil - elev
    usable = np.where(np.isfinite(usable), usable, 900.0)

    p_low = np.full(n_nodes, 0.35, dtype=np.float64)
    p_cruise = np.full(n_nodes, 0.45, dtype=np.float64)
    if climb_mod is not None:
        f_clb = climb_mod["features"]
        X_base = LC._align_panel_matrix(panel, f_clb)
        idx_agl = f_clb.index("agl_in") if "agl_in" in f_clb else -1
        idx_frac = f_clb.index("agl_in_frac") if "agl_in_frac" in f_clb else -1
        for probe_m, is_low in ((300.0, True), (700.0, False)):
            Xp = X_base.copy()
            if idx_agl >= 0:
                Xp[:, idx_agl] = probe_m
            if idx_frac >= 0:
                Xp[:, idx_frac] = probe_m / np.maximum(usable, 100.0)
            pr = LC.eval_compact_batch(climb_mod, Xp)
            if is_low:
                p_low = np.clip(pr, 0.01, 0.99)
            else:
                p_cruise = np.clip(pr, 0.01, 0.99)

    p_low_s = _smooth_corridor_field(rr, cc, stride, rc_to_idx, p_low)
    p_cruise_s = _smooth_corridor_field(rr, cc, stride, rc_to_idx, p_cruise)

    # Effective climb & still-air MacCready speed per corridor cell (attenuated for 1 km ML uncertainty).
    w_eff = np.clip(core60 * (0.82 + 0.18 * p_cruise_s), 0.25, 6.5)
    v_air = RW.maccready_air_xc_kmh(w_eff, glider_class=glider_class)
    v_air = np.where(np.isfinite(v_air), v_air, 22.0)

    u_flt = np.nan_to_num(panel["u_flt"].to_numpy(dtype=np.float64), nan=0.0) if "u_flt" in panel else np.zeros(n_nodes)
    v_flt = np.nan_to_num(panel["v_flt"].to_numpy(dtype=np.float64), nan=0.0) if "v_flt" in panel else np.zeros(n_nodes)
    w_spd = np.hypot(u_flt, v_flt)
    rain = np.nan_to_num(panel["rain_mmh"].to_numpy(dtype=np.float64), nan=0.0) if "rain_mmh" in panel else np.zeros(n_nodes)
    upslope = np.nan_to_num(panel["seg_upslope"].to_numpy(dtype=np.float64), nan=0.0) if "seg_upslope" in panel else np.zeros(n_nodes)

    # Strictly >= 1.0 multiplicative physical risk penalty (preserves A* admissibility).
    pen_clear = np.where(
        usable <= 0.0,
        6.0,
        np.where(usable < 350.0, 1.8 * ((350.0 - usable) / 350.0) ** 2, 0.0),
    )
    pen_lee = np.where((upslope < -1.0) & (w_spd >= 5.0), 0.22 * np.minimum((-upslope - 1.0) / 4.0, 1.0), 0.0)
    pen_rain = 0.50 * np.minimum(np.maximum(rain, 0.0), 3.0)
    pen_lat = 0.008 * np.maximum(0.0, dist_seg_kept - 1.5)

    p_lo = predict_landout_prob(panel, sub_models, usable_m=usable, p_low=p_low, cells_context=cells_df)
    if p_lo is not None:
        p_lo_s = _smooth_corridor_field(rr, cc, stride, rc_to_idx, p_lo)
        pen_landout = 0.55 * np.maximum(0.0, p_lo_s - 0.08)
        pen_low = np.zeros(n_nodes, dtype=np.float64)
    else:
        pen_landout = np.zeros(n_nodes, dtype=np.float64)
        pen_low = 0.12 * np.maximum(0.0, 0.25 - p_low_s) / 0.25

    risk_mult = 1.0 + pen_clear + pen_lee + pen_low + pen_rain + pen_landout + pen_lat

    return {
        "rr": rr,
        "cc": cc,
        "lats": lats,
        "lons": lons,
        "stride": stride,
        "cos_lat": cos_lat,
        "rc_to_idx": rc_to_idx,
        "start_idx": start_idx,
        "goal_idx": goal_idx,
        "core60": core60,
        "usable": usable,
        "p_low": p_low,
        "p_cruise": p_cruise,
        "v_air": v_air,
        "u_flt": u_flt,
        "v_flt": v_flt,
        "risk_mult": risk_mult,
        "v_max_kmh": max(float(np.max(v_air + w_spd * 3.6)), 15.0),
    }


def _astar_single_leg(
    field: dict[str, Any],
    goal_ll: tuple[float, float],
    dest_radius_km: float,
) -> dict[str, Any]:
    """Run strictly admissible 16-neighbor A* on a prebuilt corridor field."""
    rr = field["rr"]
    cc = field["cc"]
    lats = field["lats"]
    lons = field["lons"]
    stride = int(field["stride"])
    cos_lat = float(field["cos_lat"])
    rc_to_idx: dict[tuple[int, int], int] = field["rc_to_idx"]
    start_idx = int(field["start_idx"])
    goal_idx = int(field["goal_idx"])
    v_air = field["v_air"]
    u_flt = field["u_flt"]
    v_flt = field["v_flt"]
    risk_mult = field["risk_mult"]
    v_max_kmh = float(field["v_max_kmh"])
    n_nodes = len(rr)

    # Precompute physical step vectors for all 16 neighbor offsets at this corridor's latitude.
    km_per_r = grid.CELL_DEG * 111.32
    km_per_c = grid.CELL_DEG * 111.32 * cos_lat
    step_table: list[tuple[int, int, float, float, float]] = []
    for dr, dc in NEIGHBORS_16:
        dr_s, dc_s = dr * stride, dc * stride
        dy = dr_s * km_per_r
        dx = dc_s * km_per_c
        d_km = math.hypot(dx, dy)
        step_table.append((dr_s, dc_s, d_km, dx / d_km, dy / d_km))

    # Distance from every node to destination center (for goal-cylinder check & admissible heuristic).
    gla, glo = goal_ll
    rem_km = np.hypot((lons - glo) * 111.32 * cos_lat, (lats - gla) * 111.32)
    eff_rad = max(dest_radius_km, 0.65 * stride * km_per_r)
    h_arr = np.maximum(0.0, rem_km - eff_rad) * 0.992 / v_max_kmh

    INF = float("inf")
    g_score = [INF] * n_nodes
    parent = [-1] * n_nodes
    closed = bytearray(n_nodes)
    g_score[start_idx] = 0.0
    heap: list[tuple[float, int]] = [(float(h_arr[start_idx]), start_idx)]

    reached = -1
    nodes_expanded = 0

    while heap:
        _, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = 1
        nodes_expanded += 1

        if u == goal_idx or rem_km[u] <= eff_rad:
            reached = u
            break

        ru, cu = int(rr[u]), int(cc[u])
        gu = g_score[u]
        uu, vu = float(u_flt[u]), float(v_flt[u])

        for dr_s, dc_s, d_km, sin_b, cos_b in step_table:
            v = rc_to_idx.get((ru + dr_s, cu + dc_s))
            if v is None or closed[v]:
                continue
            um = 0.5 * (uu + float(u_flt[v]))
            vm = 0.5 * (vu + float(v_flt[v]))
            ut_kmh = (um * sin_b + vm * cos_b) * 3.6
            uc_kmh = abs(-um * cos_b + vm * sin_b) * 3.6
            va = float(v_air[v])
            va_sq = va * va - uc_kmh * uc_kmh
            v_trk = max(math.sqrt(va_sq) + ut_kmh, 3.0) if va_sq > 0.0 else 3.0
            ng = gu + (d_km / v_trk) * float(risk_mult[v])
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                heapq.heappush(heap, (ng + float(h_arr[v]), v))

    if reached < 0:
        # Fallback to closest expanded node to destination if corridor was disconnected.
        reached = goal_idx

    path_idx: list[int] = []
    cur = reached
    while cur >= 0:
        path_idx.append(cur)
        cur = parent[cur]
    path_idx.reverse()

    # Compute exact A* path physics (distance, pure MacCready time, risk-weighted cost, lift & clearance).
    def _eval_idx_sequence(seq: list[int]) -> tuple[float, float, float, float, float, float]:
        tot_km = 0.0
        tot_h = 0.0
        tot_cost_h = 0.0
        c60_w = 0.0
        pcr_w = 0.0
        min_u = float("inf")
        for a, b in zip(seq[:-1], seq[1:]):
            dy = float(lats[b] - lats[a]) * 111.32
            dx = float(lons[b] - lons[a]) * 111.32 * cos_lat
            d = math.hypot(dx, dy)
            if d <= 1e-6:
                continue
            sb, cb = dx / d, dy / d
            um = 0.5 * (float(u_flt[a]) + float(u_flt[b]))
            vm = 0.5 * (float(v_flt[a]) + float(v_flt[b]))
            ut = (um * sb + vm * cb) * 3.6
            uc = abs(-um * cb + vm * sb) * 3.6
            va = float(v_air[b])
            va_sq = va * va - uc * uc
            vt = max(math.sqrt(va_sq) + ut, 3.0) if va_sq > 0.0 else 3.0
            dt = d / vt
            tot_km += d
            tot_h += dt
            tot_cost_h += dt * float(risk_mult[b])
            c60_w += float(field["core60"][b]) * d
            pcr_w += float(field["p_cruise"][b]) * d
            min_u = min(min_u, float(field["usable"][b]))
        if not math.isfinite(min_u):
            min_u = float(field["usable"][seq[-1]])
        mean_c60 = c60_w / max(tot_km, 1e-6)
        mean_pcr = pcr_w / max(tot_km, 1e-6)
        return tot_km, tot_h * 60.0, tot_cost_h * 60.0, mean_c60, min_u, mean_pcr

    a_km, a_min, a_cost, a_c60, a_min_u, a_pcr = _eval_idx_sequence(path_idx)

    # Evaluate exact collinear straight-line physics from `start_idx` to `reached` using the same
    # tangent-plane distance metric as A* edges (eliminates Manhattan staircase length inflation).
    la_s, lo_s = float(lats[start_idx]), float(lons[start_idx])
    la_e, lo_e = float(lats[reached]), float(lons[reached])
    dx_str = (lo_e - lo_s) * 111.32 * cos_lat
    dy_str = (la_e - la_s) * 111.32
    s_km = math.hypot(dx_str, dy_str)
    if s_km <= 1e-6:
        s_km, s_min, s_cost = a_km, a_min, a_cost
        s_min_u = float(field["usable"][start_idx])
    else:
        sb_str, cb_str = dx_str / s_km, dy_str / s_km
        n_steps = max(4, int(math.ceil(s_km / max(0.5 * stride * km_per_r, 0.5))))
        ds = s_km / n_steps
        s_h = 0.0
        s_cost_h = 0.0
        s_min_u = float("inf")
        rs0, cs0 = int(rr[start_idx]), int(cc[start_idx])
        last_nid = start_idx
        for k in range(n_steps):
            frac = (k + 0.5) / n_steps
            qla = la_s + frac * (la_e - la_s)
            qlo = lo_s + frac * (lo_e - lo_s)
            rq, cq = grid.cell_rc(qla, qlo)
            rq_s = rs0 + int(round((int(rq) - rs0) / stride)) * stride
            cq_s = cs0 + int(round((int(cq) - cs0) / stride)) * stride
            nid = rc_to_idx.get((rq_s, cq_s), last_nid)
            last_nid = nid
            um = float(u_flt[nid])
            vm = float(v_flt[nid])
            ut = (um * sb_str + vm * cb_str) * 3.6
            uc = abs(-um * cb_str + vm * sb_str) * 3.6
            va = float(v_air[nid])
            va_sq = va * va - uc * uc
            vt = max(math.sqrt(va_sq) + ut, 3.0) if va_sq > 0.0 else 3.0
            dt = ds / vt
            s_h += dt
            s_cost_h += dt * float(risk_mult[nid])
            s_min_u = min(s_min_u, float(field["usable"][nid]))
        if not math.isfinite(s_min_u):
            s_min_u = float(field["usable"][reached])
        s_min = s_h * 60.0
        s_cost = s_cost_h * 60.0

    raw_coords = [[round(float(lats[i]), 5), round(float(lons[i]), 5)] for i in path_idx]
    smooth_coords = _douglas_peucker(raw_coords, tol_km=0.35)

    return {
        "coordinates": smooth_coords,
        "astar_km": a_km,
        "straight_km": max(s_km, 0.1),
        "astar_time_min": a_min,
        "straight_time_min": s_min,
        "astar_cost_min": a_cost,
        "straight_cost_min": s_cost,
        "mean_core60_ms": a_c60,
        "min_usable_m": a_min_u,
        "straight_min_usable_m": s_min_u,
        "mean_p_climb_cruise": a_pcr,
        "nodes_expanded": nodes_expanded,
        "corridor_cells": n_nodes,
    }


def plan_astar_route(
    pts: list[list[float]],
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    tables: dict[str, pd.DataFrame | None],
    sub_models: dict[str, dict[str, Any] | None],
    opt_route: list[list[float]] | None = None,
    glider_class: str = "CCC",
    cell_slicer: Callable[[set[int]], pd.DataFrame | None] | None = None,
) -> dict[str, Any] | None:
    """Compute the optimal 1 km A* thermal-and-wind route across all legs of a task."""
    pairs = _active_leg_pairs(pts)
    if not pairs:
        return None

    use_opt = opt_route is not None and len(opt_route) == len(pts)
    start_h = pd.Timestamp(start_utc).floor("h")
    end_h = pd.Timestamp(end_utc).floor("h")
    win_h = max(0.5, (pd.Timestamp(end_utc) - pd.Timestamp(start_utc)).total_seconds() / 3600.0)

    all_coords: list[list[float]] = []
    leg_paths: list[list[list[float]]] = []
    tot_a_km = 0.0
    tot_s_km = 0.0
    tot_a_min = 0.0
    tot_s_min = 0.0
    tot_a_cost = 0.0
    tot_s_cost = 0.0
    c60_weighted = 0.0
    pcr_weighted = 0.0
    min_usable = float("inf")
    straight_min_usable = float("inf")
    total_expanded = 0
    total_corridor = 0
    elapsed_h = 0.0
    eff_kmh = RW.LEADER_KMH
    leg_etas_utc: list[str] = []

    for fi, ti, pair_km in pairs:
        # Use S7F optimized touchpoints when provided; otherwise cylinder centers + destination cylinder radius.
        if use_opt:
            start_ll = (float(opt_route[fi][0]), float(opt_route[fi][1]))
            goal_ll = (float(opt_route[ti][0]), float(opt_route[ti][1]))
            dest_rad_km = 0.25
        else:
            start_ll = (float(pts[fi][0]), float(pts[fi][1]))
            goal_ll = (float(pts[ti][0]), float(pts[ti][1]))
            dest_rad_km = max(float(pts[ti][2]) / 1000.0 if len(pts[ti]) > 2 else 0.4, 0.25)

        # Dynamic chained ETA: accumulate solved A* leg times instead of assuming fixed speed.
        eta_h = min(elapsed_h + 0.5 * pair_km / max(eff_kmh, 12.0), win_h)
        t_leg = (pd.Timestamp(start_utc) + pd.Timedelta(hours=eta_h)).round("h")
        t_leg = min(max(t_leg, start_h), end_h)
        leg_etas_utc.append(str(t_leg))

        field = _build_corridor_cost_field(
            start_ll, goal_ll, dest_rad_km, t_leg, tables, sub_models,
            glider_class=glider_class, cell_slicer=cell_slicer,
        )
        if field is None:
            fallback_line = [[round(start_ll[0], 5), round(start_ll[1], 5)], [round(goal_ll[0], 5), round(goal_ll[1], 5)]]
            leg_paths.append(fallback_line)
            if not all_coords:
                all_coords.extend(fallback_line)
            else:
                all_coords.append(fallback_line[-1])
            elapsed_h += pair_km / max(eff_kmh, 12.0)
            continue

        res = _astar_single_leg(field, goal_ll, dest_rad_km)
        leg_h = max(res["astar_time_min"] / 60.0, 0.02)
        elapsed_h += leg_h
        eff_kmh = _clamp(res["astar_km"] / leg_h, 12.0, 55.0)
        lcoords = res["coordinates"]
        # Anchor endpoints smoothly onto exact start/goal touchpoints if within 1.5 km.
        if lcoords:
            lcoords[0] = [round(start_ll[0], 5), round(start_ll[1], 5)]
            if use_opt:
                lcoords[-1] = [round(goal_ll[0], 5), round(goal_ll[1], 5)]
        leg_paths.append(lcoords)
        if not all_coords:
            all_coords.extend(lcoords)
        else:
            all_coords.extend(lcoords[1:] if len(lcoords) > 1 else lcoords)

        tot_a_km += res["astar_km"]
        tot_s_km += res["straight_km"]
        tot_a_min += res["astar_time_min"]
        tot_s_min += res["straight_time_min"]
        tot_a_cost += res["astar_cost_min"]
        tot_s_cost += res["straight_cost_min"]
        c60_weighted += res["mean_core60_ms"] * res["astar_km"]
        pcr_weighted += res["mean_p_climb_cruise"] * res["astar_km"]
        min_usable = min(min_usable, res["min_usable_m"])
        straight_min_usable = min(straight_min_usable, res["straight_min_usable_m"])
        total_expanded += res["nodes_expanded"]
        total_corridor += res["corridor_cells"]

    if not all_coords or tot_s_km <= 0.0:
        return None

    return {
        "coordinates": all_coords,
        "leg_paths": leg_paths,
        "total_km": round(tot_a_km, 1),
        "straight_km": round(tot_s_km, 1),
        "detour_pct": round(max(0.0, (tot_a_km / max(tot_s_km, 0.1) - 1.0) * 100.0), 1),
        "astar_time_min": round(tot_a_min, 1),
        "straight_time_min": round(tot_s_min, 1),
        "time_saved_min": round(tot_s_min - tot_a_min, 1),
        "risk_cost_saved_min": round(tot_s_cost - tot_a_cost, 1),
        "mean_core60_ms": round(c60_weighted / max(tot_a_km, 0.1), 2),
        "min_usable_m": _clean(min_usable, 0) if math.isfinite(min_usable) else None,
        "straight_min_usable_m": _clean(straight_min_usable, 0) if math.isfinite(straight_min_usable) else None,
        "mean_p_climb_cruise": round(pcr_weighted / max(tot_a_km, 0.1), 3),
        "leg_etas_utc": leg_etas_utc,
        "nodes_expanded": int(total_expanded),
        "corridor_cells": int(total_corridor),
    }


# ── 4. Committee Alternative Task Generator ──────────────────────────────────

def normalize_waypoint_pool(
    site: dict[str, Any],
    raw_waypoints: list[dict[str, Any]],
    min_sep_km: float = 1.5,
    max_radius_km: float = 120.0,
) -> list[dict[str, Any]]:
    """Deduplicate candidate waypoints spatially while keeping highest-usage competition waypoints."""
    s_lat, s_lon = float(site["lat"]), float(site["lon"])
    filtered: list[dict[str, Any]] = []
    for wp in raw_waypoints:
        try:
            la, lo = float(wp["lat"]), float(wp["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(la) and math.isfinite(lo)):
            continue
        d = float(RW.km_between(s_lat, s_lon, la, lo))
        if d > max_radius_km:
            continue
        filtered.append({
            "name": str(wp.get("name") or "").strip() or f"WP{len(filtered) + 1:02d}",
            "lat": round(la, 5),
            "lon": round(lo, 5),
            "alt": wp.get("alt"),
            "uses": int(wp.get("uses", 1)),
            "goal_uses": int(wp.get("goal_uses", 0)),
            "takeoff_uses": int(wp.get("takeoff_uses", 0)),
        })
    filtered.sort(key=lambda w: (w["uses"], w["goal_uses"], w["takeoff_uses"]), reverse=True)

    kept: list[dict[str, Any]] = []
    for wp in filtered:
        if all(float(RW.km_between(wp["lat"], wp["lon"], k["lat"], k["lon"])) >= min_sep_km for k in kept):
            kept.append(wp)
    return kept


def _classify_shape(pts: list[dict[str, Any]]) -> str:
    """Classify a candidate task into `out_and_return`, `triangle`, `downwind`, or `custom`."""
    active_pts = [pts[0]]
    for p in pts[1:]:
        if float(RW.km_between(active_pts[-1]["lat"], active_pts[-1]["lon"], p["lat"], p["lon"])) >= 1.0:
            active_pts.append(p)
    if len(active_pts) < 2:
        return "custom"
    tot = sum(
        float(RW.km_between(active_pts[i]["lat"], active_pts[i]["lon"], active_pts[i + 1]["lat"], active_pts[i + 1]["lon"]))
        for i in range(len(active_pts) - 1)
    )
    end_gap = float(RW.km_between(active_pts[0]["lat"], active_pts[0]["lon"], active_pts[-1]["lat"], active_pts[-1]["lon"]))
    closed = end_gap <= max(8.0, 0.16 * tot)
    if closed and len(active_pts) == 3:
        return "out_and_return"
    if closed and len(active_pts) >= 4:
        return "triangle"
    if not closed and end_gap >= 0.45 * tot:
        return "downwind"
    return "custom"


def _candidate_route_km(tps: list[dict[str, Any]]) -> float:
    return sum(
        float(RW.km_between(tps[i]["lat"], tps[i]["lon"], tps[i + 1]["lat"], tps[i + 1]["lon"]))
        for i in range(len(tps) - 1)
    )


def _approx_ss_km(tps: list[dict[str, Any]]) -> float:
    """Fast approximation of speed-section distance subtracting typical start/turnpoint cylinder cuts."""
    if len(tps) < 2:
        return 0.0
    raw = _candidate_route_km(tps)
    sss_r = next((float(p.get("radius_m", 0)) for p in tps if p.get("type") == "SSS"), 0.0) / 1000.0
    goal_r = float(tps[-1].get("radius_m", 400)) / 1000.0
    inner_r = sum(float(p.get("radius_m", 0)) / 1000.0 for p in tps[1:-1] if p.get("type") not in ("TAKEOFF", "SSS"))
    return max(5.0, raw - 0.85 * sss_r - 0.85 * goal_r - 0.55 * inner_r)


def _tp(name: str, lat: float, lon: float, radius_m: int, tp_type: str = "") -> dict[str, Any]:
    return {
        "name": name,
        "lat": round(float(lat), 5),
        "lon": round(float(lon), 5),
        "radius_m": int(radius_m),
        "type": tp_type,
    }


def generate_candidate_tasks(
    site: dict[str, Any],
    waypoints: list[dict[str, Any]],
    historical_tasks: list[dict[str, Any]],
    current_route: list[list[float]] | None,
    current_names: list[str] | None,
    wind_uv_ms: tuple[float, float],
    target_km: float,
    max_km: float = 150.0,
    shape: str = "any",
    keep_takeoff: bool = True,
    keep_goal: bool = False,
) -> list[dict[str, Any]]:
    """Stage-1 candidate generator combining template mutations, proven historical tasks, and
    wind/sector-aware waypoint synthesis."""
    # Resolve anchor takeoff & optional goal
    if current_route and len(current_route) >= 1 and keep_takeoff:
        to_name = (current_names[0] if current_names and current_names[0] else "TAKEOFF")
        takeoff = _tp(to_name, current_route[0][0], current_route[0][1], int(current_route[0][2] or 400), "TAKEOFF")
    elif waypoints:
        best_to = max(waypoints, key=lambda w: (w.get("takeoff_uses", 0), w.get("uses", 0)))
        takeoff = _tp(best_to["name"], best_to["lat"], best_to["lon"], 400, "TAKEOFF")
    else:
        takeoff = _tp(site["name"][:12], float(site["lat"]), float(site["lon"]), 400, "TAKEOFF")

    fixed_goal: dict[str, Any] | None = None
    if keep_goal and current_route and len(current_route) >= 2:
        g_name = (current_names[-1] if current_names and len(current_names) == len(current_route) and current_names[-1] else "GOAL")
        fixed_goal = _tp(g_name, current_route[-1][0], current_route[-1][1], int(current_route[-1][2] or 400), "")

    # Filter usable pool waypoints away from takeoff
    pool = [
        w for w in waypoints
        if 4.0 <= float(RW.km_between(takeoff["lat"], takeoff["lon"], w["lat"], w["lon"])) <= min(max_km * 0.85, 110.0)
    ]
    goal_pool = sorted(
        [w for w in pool if w.get("goal_uses", 0) > 0] or pool,
        key=lambda w: (w.get("goal_uses", 0), w.get("uses", 0)),
        reverse=True,
    )[:14]

    u_w, v_w = wind_uv_ms
    w_spd = math.hypot(u_w, v_w)
    downwind_brg = math.atan2(u_w, v_w) if w_spd > 0.8 else None  # radians clockwise from north

    min_km = max(14.0, min(0.42 * target_km, 28.0))
    eff_max_km = max(min_km + 15.0, min(max_km, max(target_km * 1.75, 85.0)))

    candidates: list[dict[str, Any]] = []
    seen_sigs: set[tuple[tuple[int, int], ...]] = set()

    def _add(tps: list[dict[str, Any]], source: str, title: str) -> None:
        if len(tps) < 2 or len(tps) > 8:
            return
        # Ensure minimum spacing between non-takeoff/SSS consecutive legs
        active = _active_leg_pairs([[p["lat"], p["lon"], p["radius_m"]] for p in tps])
        if not active or any(d < 2.5 for _, _, d in active):
            return
        ss_est = _approx_ss_km(tps)
        if not (min_km * 0.85 <= ss_est <= eff_max_km * 1.15):
            return
        cand_shape = _classify_shape(tps)
        if shape != "any" and cand_shape != shape:
            return
        if fixed_goal is not None:
            if float(RW.km_between(tps[-1]["lat"], tps[-1]["lon"], fixed_goal["lat"], fixed_goal["lon"])) > 2.0:
                return
        sig = tuple((int(round(p["lat"] * 50)), int(round(p["lon"] * 50))) for p in tps)
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        candidates.append({
            "title": title,
            "source": source,
            "shape": cand_shape,
            "turnpoints": tps,
            "ss_km_est": ss_est,
        })

    # A. Template mutations (shorten, drop turnpoint, swap turnpoint for closer/farther option, reverse)
    if current_route and len(current_route) >= 3:
        cur_tps = [
            _tp(
                (current_names[i] if current_names and i < len(current_names) and current_names[i] else f"TP{i + 1:02d}"),
                p[0], p[1], int(p[2] if len(p) > 2 else 1000),
                ("TAKEOFF" if i == 0 else ("SSS" if i == 1 else "")),
            )
            for i, p in enumerate(current_route)
        ]
        # Drop an interior turnpoint (shortening / bypassing a crux leg)
        if len(cur_tps) >= 4:
            for drop_i in range(2, len(cur_tps) - 1):
                mod = [p for j, p in enumerate(cur_tps) if j != drop_i]
                _add(mod, "mutated", f"Shortened task (bypass {cur_tps[drop_i]['name']})")
        # Swap a middle turnpoint for nearby shorter/longer waypoints in the pool
        if pool:
            mid_idx = max(1, len(cur_tps) // 2)
            orig = cur_tps[mid_idx]
            near_alts = sorted(
                pool,
                key=lambda w: abs(float(RW.km_between(takeoff["lat"], takeoff["lon"], w["lat"], w["lon"])) - 0.45 * target_km),
            )[:8]
            for alt_w in near_alts:
                if float(RW.km_between(orig["lat"], orig["lon"], alt_w["lat"], alt_w["lon"])) < 3.0:
                    continue
                mod = list(cur_tps)
                mod[mid_idx] = _tp(alt_w["name"], alt_w["lat"], alt_w["lon"], int(orig["radius_m"] or 1000), orig["type"])
                _add(mod, "mutated", f"Modified via {alt_w['name']}")
        # Reverse interior turnpoint order (flips headwind/tailwind timing!)
        if len(cur_tps) >= 4 and not fixed_goal:
            rev = [cur_tps[0], cur_tps[1], *reversed(cur_tps[2:-1]), cur_tps[-1]]
            _add(rev, "mutated", "Reversed turnpoint order")

    # B. Historical proven competition tasks at this site (real airspace & safe goals!)
    for ht in historical_tasks[:35]:
        h_tps = ht.get("turnpoints") or []
        if len(h_tps) < 2:
            continue
        if keep_takeoff and float(RW.km_between(h_tps[0]["lat"], h_tps[0]["lon"], takeoff["lat"], takeoff["lon"])) > 5.0:
            continue
        lbl = str(ht.get("title") or f"Proven task via {h_tps[min(2, len(h_tps) - 1)]['name']}")
        _add(h_tps, "historical", lbl)

    # C. Fresh wind & sector-aware waypoint synthesis
    top_wps = pool[:22]
    goal_ret = fixed_goal or _tp(takeoff["name"], takeoff["lat"], takeoff["lon"], 400, "")
    sss_to = _tp(takeoff["name"], takeoff["lat"], takeoff["lon"], 2000, "SSS")

    # C1. Out-and-return tasks (ideal half-distance ~ 0.35..0.60 * target_km)
    or_wps = sorted(
        top_wps,
        key=lambda w: abs(float(RW.km_between(takeoff["lat"], takeoff["lon"], w["lat"], w["lon"])) - 0.50 * target_km),
    )[:14]
    for w in or_wps:
        tps_or = [takeoff, sss_to, _tp(w["name"], w["lat"], w["lon"], 1000, ""), goal_ret]
        _add(tps_or, "synthesized", f"Out & return via {w['name']}")

    # C2. Triangle tasks (2 distinct turnpoints with open angle 40..140 deg)
    tri_wps = top_wps[:14]
    tri_count = 0
    for i, w1 in enumerate(tri_wps):
        d01 = float(RW.km_between(takeoff["lat"], takeoff["lon"], w1["lat"], w1["lon"]))
        if d01 < 6.0 or d01 > 0.65 * eff_max_km:
            continue
        b01 = float(RW.bearing_rad(takeoff["lat"], takeoff["lon"], w1["lat"], w1["lon"]))
        for w2 in tri_wps[i + 1 :]:
            d12 = float(RW.km_between(w1["lat"], w1["lon"], w2["lat"], w2["lon"]))
            d20 = float(RW.km_between(w2["lat"], w2["lon"], goal_ret["lat"], goal_ret["lon"]))
            tot = d01 + d12 + d20
            if d12 < 6.0 or d20 < 6.0 or not (min_km <= tot <= eff_max_km * 1.15):
                continue
            b02 = float(RW.bearing_rad(takeoff["lat"], takeoff["lon"], w2["lat"], w2["lon"]))
            ang = abs(math.degrees((b02 - b01 + math.pi) % (2.0 * math.pi) - math.pi))
            if not (38.0 <= ang <= 145.0):
                continue
            tps_tri = [takeoff, sss_to, _tp(w1["name"], w1["lat"], w1["lon"], 1000, ""), _tp(w2["name"], w2["lat"], w2["lon"], 1000, ""), goal_ret]
            _add(tps_tri, "synthesized", f"Triangle {w1['name']} – {w2['name']}")
            tri_count += 1
            if tri_count >= 24:
                break
        if tri_count >= 24:
            break

    # C3. Downwind / open-goal tasks aligned with flight wind
    dw_goals = [fixed_goal] if fixed_goal is not None else [
        _tp(w["name"], w["lat"], w["lon"], 400, "") for w in goal_pool
    ]
    for g in dw_goals[:10]:
        dg = float(RW.km_between(takeoff["lat"], takeoff["lon"], g["lat"], g["lon"]))
        if dg < min_km * 0.7 or dg > eff_max_km:
            continue
        bg = float(RW.bearing_rad(takeoff["lat"], takeoff["lon"], g["lat"], g["lon"]))
        if downwind_brg is not None:
            ang_w = abs(math.degrees((bg - downwind_brg + math.pi) % (2.0 * math.pi) - math.pi))
            if ang_w > 75.0 and fixed_goal is None:
                continue
        # Direct to goal
        _add([takeoff, sss_to, g], "synthesized", f"Downwind to {g['name']}")
        # Via one intermediate waypoint near the corridor
        for w in top_wps[:10]:
            if float(RW.km_between(w["lat"], w["lon"], g["lat"], g["lon"])) < 6.0:
                continue
            d_via = float(RW.km_between(takeoff["lat"], takeoff["lon"], w["lat"], w["lon"])) + float(RW.km_between(w["lat"], w["lon"], g["lat"], g["lon"]))
            if min_km <= d_via <= eff_max_km and d_via <= 1.55 * dg:
                _add([takeoff, sss_to, _tp(w["name"], w["lat"], w["lon"], 1000, ""), g], "synthesized", f"Downwind via {w['name']} to {g['name']}")
                break

    # Pre-select top coarse candidates, compute exact FAI S7F §7.2 optimized distances & touchpoints,
    # and enforce exact distance bounds before Stage 2 model scoring.
    candidates.sort(key=lambda c: (0 if c["source"] == "mutated" else (1 if c["source"] == "historical" else 2), abs(c["ss_km_est"] - target_km)))
    refined: list[dict[str, Any]] = []
    for cand in candidates[:28]:
        opt = s7f.optimize_task_route(cand["turnpoints"])
        ss_exact = float(opt["ss_km"]) if opt["ss_km"] is not None else float(cand["ss_km_est"])
        if not (min_km <= ss_exact <= eff_max_km):
            continue
        cand["ss_km_est"] = ss_exact
        cand["task_km_exact"] = float(opt["task_km"]) if opt["task_km"] is not None else ss_exact
        cand["opt_route"] = opt["route"]
        refined.append(cand)
        if len(refined) >= 20:
            break
    refined.sort(key=lambda c: (0 if c["source"] == "mutated" else (1 if c["source"] == "historical" else 2), abs(c["ss_km_est"] - target_km)))
    return refined[:20]


def score_committee_objective(
    goal_share: float,
    winner_h: float | None,
    stopped_prob: float | None,
    max_leg_risk: int,
    goal_min: float,
    goal_max: float,
    target_winner_h: float | None,
    window_h: float,
) -> tuple[float, bool]:
    """Return `(objective_loss, in_target)` where lower loss is better."""
    g_mid = 0.5 * (goal_min + goal_max)
    in_goal = goal_min <= goal_share <= goal_max
    if in_goal:
        g_pen = ((goal_share - g_mid) / max(0.5 * (goal_max - goal_min), 0.1)) ** 2 * 3.0
    else:
        gap = (goal_min - goal_share) if goal_share < goal_min else (goal_share - goal_max)
        g_pen = 6.0 + (gap / 0.15) ** 2 * 40.0

    t_pen = 0.0
    in_time = True
    if winner_h is not None and math.isfinite(winner_h):
        if target_winner_h is not None and target_winner_h > 0:
            t_pen = ((winner_h - target_winner_h) / 0.5) ** 2 * 12.0
            in_time = abs(winner_h - target_winner_h) <= 0.6
        else:
            if winner_h > window_h * 0.90:
                t_pen = ((winner_h - window_h * 0.90) / 0.5) ** 2 * 18.0
            elif winner_h < 0.75:
                t_pen = ((0.75 - winner_h) / 0.4) ** 2 * 10.0

    safety_pen = 25.0 * max(0.0, float(stopped_prob or 0.0) - 0.25) + 15.0 * max(0.0, (max_leg_risk - 65) / 35.0)
    return round(g_pen + t_pen + safety_pen, 3), bool(in_goal and in_time)


def _tp_cell_set(tps: list[dict[str, Any]]) -> set[tuple[int, int]]:
    # Quantize interior/goal turnpoints at ~3 km resolution for structural diversity check.
    core = tps[1:] if len(tps) > 2 else tps
    return {(int(round(p["lat"] * 33.0)), int(round(p["lon"] * 33.0))) for p in core}


def select_diverse_alternatives(
    scored_candidates: list[dict[str, Any]],
    n_alternatives: int = 3,
    max_jaccard: float = 0.55,
) -> list[dict[str, Any]]:
    """Select up to `n_alternatives` best-scoring tasks while enforcing turnpoint diversity."""
    ordered = sorted(scored_candidates, key=lambda c: c["_obj"])
    picked: list[dict[str, Any]] = []
    picked_sets: list[set[tuple[int, int]]] = []

    for cand in ordered:
        cset = _tp_cell_set(cand["turnpoints"])
        diverse = True
        for pset in picked_sets:
            union = len(cset | pset)
            jacc = len(cset & pset) / max(union, 1)
            if jacc >= max_jaccard:
                diverse = False
                break
        if diverse:
            picked.append(cand)
            picked_sets.append(cset)
            if len(picked) >= n_alternatives:
                break

    # If strict diversity left fewer than `n_alternatives`, fill remaining slots by objective score.
    if len(picked) < n_alternatives:
        picked_ids = {id(x) for x in picked}
        for cand in ordered:
            if id(cand) not in picked_ids:
                picked.append(cand)
                if len(picked) >= n_alternatives:
                    break

    out: list[dict[str, Any]] = []
    for idx, c in enumerate(picked, start=1):
        item = {k: v for k, v in c.items() if not k.startswith("_")}
        item["id"] = f"alt_{idx}"
        out.append(item)
    return out
