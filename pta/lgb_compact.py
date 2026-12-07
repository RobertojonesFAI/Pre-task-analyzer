"""Pure-Python / NumPy compact tree serializer and batch evaluator for Task Model v2.

Converts LightGBM boosters (from `booster.dump_model()`, LightGBM `.txt` model files, or
scikit-learn `HistGradientBoosting*` fallback estimators used in local unit tests) into the
compact nested-array JSON format shared with the browser (`web/src/scripts/tasks.ts`):

    leaf  -> float
    split -> [feature_idx, threshold, nan_goes_left (1/0), left_subtree, right_subtree]

Evaluates both single rows and 2D batches in pure NumPy without requiring `lightgbm`,
`scikit-learn`, or `scipy` on the prediction API server.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pta import route_weather as RW

THERMAL_SUB_FEATURES = [
    "pred_core60_lead_mean", "pred_core60_lead_min", "pred_core60_pack_mean", "pred_core60_pack_min",
    "pred_usable_lead_mean", "pred_usable_lead_min", "pred_usable_lead_p10", "pred_usable_pack_min",
    "pred_p_climb_low_mean", "pred_p_climb_low_min_leg",
    "pred_p_climb_cruise_mean", "pred_p_climb_cruise_min_leg",
    "mc_sub_speed_lead_kmh", "mc_sub_time_lead_h", "mc_sub_margin_lead_h", "mc_sub_margin_pack_h",
    "mc_sub_unflyable_share",
    "mc_sub_margin_ccc_h", "mc_sub_margin_end_h", "mc_sub_margin_enc_h",
]

SLIM_THERMAL_SUB_FEATURES = [
    "pred_core60_lead_mean", "pred_core60_lead_min", "pred_core60_pack_mean",
    "pred_usable_lead_mean", "pred_usable_lead_min",
    "pred_p_climb_low_mean",
    "mc_sub_speed_lead_kmh", "mc_sub_margin_lead_h", "mc_sub_margin_pack_h", "mc_sub_unflyable_share",
]

GLIDER_VBAR_MS = {"CCC": 63.0 / 3.6, "EN-D": 58.0 / 3.6, "EN-C": 53.0 / 3.6, "EN-B": 48.0 / 3.6, "EN-A": 44.0 / 3.6}

PILOT_ANON_COLS = [
    "glider_class",
    "rating_before", "tasks_before", "rating_vs_field_mean", "rating_vs_top10", "rating_pct_in_field",
    "pilot_prev_tasks", "pilot_prev_goal_rate", "pilot_prev_speed_ratio", "pilot_prev_site_tasks",
    "glider_class_ord", "is_ccc", "is_en_d", "is_en_c_low", "harness_code", "glider_vs_field_ccc",
]

PILOT_FEATURES = [
    "rating_before", "tasks_before", "rating_vs_field_mean", "rating_vs_top10", "rating_pct_in_field",
    "pilot_prev_tasks", "pilot_prev_goal_rate", "pilot_prev_speed_ratio", "pilot_prev_site_tasks",
    "glider_class_ord", "is_ccc", "is_en_d", "is_en_c_low", "harness_code", "glider_vs_field_ccc",
    "pilot_mc_margin_h", "pilot_headwind_penetration",
]


# ── Serialization (Booster / .txt / sklearn HistGradientBoosting -> JSON) ────


def compact_from_booster(booster: Any, feats: list[str] | None = None, sigmoid: bool | None = None) -> dict[str, Any]:
    """Convert a `lightgbm.Booster` into compact nested-array JSON."""
    dump = booster.dump_model()
    model_feats = list(dump.get("feature_names") or feats or [])
    target_feats = list(feats) if feats is not None else model_feats
    idx_map = {i: (target_feats.index(f) if f in target_feats else i) for i, f in enumerate(model_feats)}

    obj = str(dump.get("objective") or "")
    use_sigmoid = bool(obj.startswith("binary")) if sigmoid is None else bool(sigmoid)

    def _node(n: dict[str, Any]) -> Any:
        if "leaf_value" in n:
            return round(float(n["leaf_value"]), 6)
        missing = n.get("missing_type", "None")
        nan_left = bool(n.get("default_left", True)) if missing in ("NaN", "Zero") else (0.0 <= float(n["threshold"]))
        sf = idx_map.get(int(n["split_feature"]), int(n["split_feature"]))
        return [sf, round(float(n["threshold"]), 6), int(nan_left), _node(n["left_child"]), _node(n["right_child"])]

    out: dict[str, Any] = {
        "features": target_feats,
        "trees": [_node(t["tree_structure"]) for t in dump["tree_info"]],
    }
    if use_sigmoid:
        out["sigmoid"] = True
    return out


def compact_from_txt(path: Path, feats: list[str] | None = None, sigmoid: bool | None = None) -> dict[str, Any]:
    """Convert a LightGBM `.txt` booster file into compact nested-array JSON (with pure-Python fallback)."""
    try:
        import lightgbm as lgb

        return compact_from_booster(lgb.Booster(model_file=str(path)), feats=feats, sigmoid=sigmoid)
    except ImportError:
        pass

    text = path.read_text(encoding="utf-8")
    model_feats: list[str] = []
    obj_str = ""
    trees_raw: list[dict[str, list[str]]] = []
    cur: dict[str, list[str]] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("feature_names="):
            model_feats = line.split("=", 1)[1].split()
        elif line.startswith("objective="):
            obj_str = line.split("=", 1)[1]
        elif line.startswith("Tree="):
            if cur is not None:
                trees_raw.append(cur)
            cur = {}
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v.split()
    if cur is not None:
        trees_raw.append(cur)

    target_feats = list(feats) if feats is not None else model_feats
    idx_map = {i: (target_feats.index(f) if f in target_feats else i) for i, f in enumerate(model_feats)}
    use_sigmoid = bool(obj_str.startswith("binary")) if sigmoid is None else bool(sigmoid)

    def _build_tree(td: dict[str, list[str]]) -> Any:
        leaf_vals = [float(x) for x in td.get("leaf_value", [])]
        if "split_feature" not in td or not td["split_feature"]:
            return round(leaf_vals[0], 6) if leaf_vals else 0.0
        split_feat = [int(x) for x in td["split_feature"]]
        thresholds = [float(x) for x in td["threshold"]]
        dec_types = [int(x) for x in td.get("decision_type", ["2"] * len(split_feat))]
        left_c = [int(x) for x in td["left_child"]]
        right_c = [int(x) for x in td["right_child"]]

        def _rec(node_idx: int) -> Any:
            if node_idx < 0:
                return round(leaf_vals[~node_idx], 6)
            dt = dec_types[node_idx]
            miss_type = (dt >> 2) & 3
            default_left = bool(dt & 2)
            thr = thresholds[node_idx]
            nan_left = default_left if miss_type in (1, 2) else (0.0 <= thr)
            sf = idx_map.get(split_feat[node_idx], split_feat[node_idx])
            left_sub = _rec(left_c[node_idx])
            right_sub = _rec(right_c[node_idx])
            return [sf, round(thr, 6), int(nan_left), left_sub, right_sub]

        return _rec(0)

    out: dict[str, Any] = {
        "features": target_feats,
        "trees": [_build_tree(td) for td in trees_raw],
    }
    if use_sigmoid:
        out["sigmoid"] = True
    return out


def compact_from_estimator(est: Any, feats: list[str], sigmoid: bool | None = None) -> dict[str, Any]:
    """Convert a fitted `LGBM*` or sklearn `HistGradientBoosting*` estimator to compact JSON."""
    if hasattr(est, "booster_"):
        return compact_from_booster(est.booster_, feats=feats, sigmoid=sigmoid)

    # scikit-learn HistGradientBoostingRegressor / HistGradientBoostingClassifier fallback
    predictors = getattr(est, "_predictors", None)
    if predictors is None:
        raise TypeError(f"Unsupported estimator for compact tree export: {type(est)!r}")

    is_clf = hasattr(est, "predict_proba")
    use_sigmoid = is_clf if sigmoid is None else bool(sigmoid)
    baseline = float(np.asarray(est._baseline_prediction).ravel()[0])

    def _sklearn_tree(nodes: np.ndarray, add_bias: float = 0.0) -> Any:
        def _rec(idx: int) -> Any:
            nd = nodes[idx]
            if int(nd["is_leaf"]):
                return round(float(nd["value"]) + add_bias, 6)
            f_idx = int(nd["feature_idx"])
            thr = float(nd["num_threshold"])
            nan_left = int(nd["missing_go_to_left"])
            return [f_idx, round(thr, 6), nan_left, _rec(int(nd["left"])), _rec(int(nd["right"]))]

        return _rec(0)

    trees = []
    for i, iter_preds in enumerate(predictors):
        bias_i = baseline if i == 0 else 0.0
        trees.append(_sklearn_tree(iter_preds[0].nodes, add_bias=bias_i))
    if not trees:
        trees.append(round(baseline, 6))

    out: dict[str, Any] = {"features": list(feats), "trees": trees}
    if use_sigmoid:
        out["sigmoid"] = True
    return out


# ── Pure-Python & Vectorized NumPy Evaluation ────────────────────────────────


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def eval_compact_one(model_dict: dict[str, Any], x: list[float | None] | np.ndarray) -> float:
    """Evaluate compact trees on one feature vector `x` aligned with `model_dict['features']`."""
    s = float(model_dict.get("bias", 0.0))
    for node in model_dict["trees"]:
        cur = node
        while isinstance(cur, list):
            f, thr, nan_left, left, right = cur
            v = x[f]
            is_na = v is None or (isinstance(v, (float, np.floating)) and math.isnan(float(v)))
            cur = (left if nan_left else right) if is_na else (left if float(v) <= thr else right)
        s += float(cur)
    return _sigmoid_scalar(s) if model_dict.get("sigmoid") else s


def eval_compact_batch(model_dict: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Vectorized 2D batch evaluation of compact trees on `X` (`shape = (n_rows, n_features)`)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    out = np.full(n, float(model_dict.get("bias", 0.0)), dtype=np.float64)
    all_idx = np.arange(n, dtype=np.int32)

    def _walk(node: Any, rows: np.ndarray, acc: np.ndarray) -> None:
        if not isinstance(node, list):
            acc[rows] += float(node)
            return
        f, thr, nan_left, left, right = node
        vals = arr[rows, f]
        na = np.isnan(vals)
        go_left = np.where(na, bool(nan_left), vals <= thr)
        if go_left.all():
            _walk(left, rows, acc)
        elif not go_left.any():
            _walk(right, rows, acc)
        else:
            _walk(left, rows[go_left], acc)
            _walk(right, rows[~go_left], acc)

    for tree in model_dict["trees"]:
        _walk(tree, all_idx, out)

    if model_dict.get("sigmoid"):
        clipped = np.clip(out, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    return out


# ── Sub-Model & Pilot Bundle Compact Inference (Exact v2-slim Parity) ────────


def _align_panel_matrix(df: pd.DataFrame, feats: list[str]) -> np.ndarray:
    cols = []
    n = len(df)
    for c in feats:
        if c in df:
            cols.append(df[c].to_numpy(dtype=np.float64, copy=True))
        elif c == "chip_elev_mean" and "route_elev" in df:
            cols.append(df["route_elev"].to_numpy(dtype=np.float64, copy=True))
        elif c == "chip_elev_std" and "elev_std" in df:
            cols.append(df["elev_std"].to_numpy(dtype=np.float64, copy=True))
        elif c == "chip_relief_5km" and "relief_5km" in df:
            cols.append(df["relief_5km"].to_numpy(dtype=np.float64, copy=True))
        else:
            cols.append(np.full(n, np.nan, dtype=np.float64))
    return np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)


def predict_sub_features_compact(
    sub_models: dict[str, dict[str, Any] | None],
    lead_panel: pd.DataFrame,
    pack_panel: pd.DataFrame,
    task_keys: pd.Index,
    task_window_h: dict[str, float],
    return_segment_preds: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Pure-NumPy counterpart of `ThermalSubBundle.predict_task_features`.

    When `return_segment_preds=True`, also returns per-segment NumPy arrays
    (`c60_lead`, `c60_pack`, `u_lead`, `u_pack`, `p_low_lead`, `p_cruise_lead`) for leg diagnostics.
    """
    out = pd.DataFrame(index=pd.Index(task_keys, name="task_key"))

    def _wmean(df_p: pd.DataFrame, vals: np.ndarray) -> pd.Series:
        v = np.asarray(vals, dtype=np.float64)
        w = np.where(np.isfinite(v), df_p["seg_km"].to_numpy(dtype=np.float64), 0.0)
        tmp = pd.DataFrame({"task_key": df_p["task_key"].to_numpy(), "vw": np.where(np.isfinite(v), v * w, 0.0), "w": w})
        g_t = tmp.groupby("task_key", sort=False).sum()
        return g_t["vw"] / g_t["w"].where(g_t["w"] > 0.0)

    c60_mod = sub_models.get("sub_core60")
    ceil_mod = sub_models.get("sub_ceiling")
    climb_mod = sub_models.get("sub_climb_prob")

    c60_lead = np.clip(0.85 * lead_panel["wstar_rad"].to_numpy(dtype=np.float64), 0.3, 5.0) if len(lead_panel) else np.empty(0)
    c60_pack = np.clip(0.85 * pack_panel["wstar_rad"].to_numpy(dtype=np.float64), 0.3, 5.0) if len(pack_panel) else np.empty(0)
    if c60_mod is not None and len(lead_panel):
        f_c60 = c60_mod["features"]
        c60_lead = np.clip(eval_compact_batch(c60_mod, _align_panel_matrix(lead_panel, f_c60)), 0.25, 7.0)
        c60_pack = np.clip(eval_compact_batch(c60_mod, _align_panel_matrix(pack_panel, f_c60)), 0.25, 7.0)
        out["pred_core60_lead_mean"] = _wmean(lead_panel, c60_lead)
        out["pred_core60_lead_min"] = pd.Series(c60_lead, index=lead_panel.index).groupby(lead_panel["task_key"]).min()
        out["pred_core60_pack_mean"] = _wmean(pack_panel, c60_pack)
        out["pred_core60_pack_min"] = pd.Series(c60_pack, index=pack_panel.index).groupby(pack_panel["task_key"]).min()

    if "cell_usable_m" in lead_panel and len(lead_panel):
        cu_l = lead_panel["cell_usable_m"].to_numpy(dtype=np.float64)
        u_lead = np.where(np.isfinite(cu_l), cu_l, lead_panel["usable_m"].to_numpy(dtype=np.float64))
    else:
        u_lead = lead_panel["usable_m"].to_numpy(dtype=np.float64) if len(lead_panel) else np.empty(0)
    if "cell_usable_m" in pack_panel and len(pack_panel):
        cu_p = pack_panel["cell_usable_m"].to_numpy(dtype=np.float64)
        u_pack = np.where(np.isfinite(cu_p), cu_p, pack_panel["usable_m"].to_numpy(dtype=np.float64))
    else:
        u_pack = pack_panel["usable_m"].to_numpy(dtype=np.float64) if len(pack_panel) else np.empty(0)
    if ceil_mod is not None and len(lead_panel):
        f_ceil = ceil_mod["features"]
        r_lead = eval_compact_batch(ceil_mod, _align_panel_matrix(lead_panel, f_ceil))
        r_pack = eval_compact_batch(ceil_mod, _align_panel_matrix(pack_panel, f_ceil))
        re_l = lead_panel["route_elev"].to_numpy(dtype=np.float64)
        re_p = pack_panel["route_elev"].to_numpy(dtype=np.float64)
        elev_l = np.where(np.isfinite(lead_panel["elev_mean"].to_numpy(dtype=np.float64)), lead_panel["elev_mean"].to_numpy(dtype=np.float64), re_l) if "elev_mean" in lead_panel else re_l
        elev_p = np.where(np.isfinite(pack_panel["elev_mean"].to_numpy(dtype=np.float64)), pack_panel["elev_mean"].to_numpy(dtype=np.float64), re_p) if "elev_mean" in pack_panel else re_p
        u_lead = lead_panel["eff_top_asl"].to_numpy(dtype=np.float64) + r_lead - elev_l
        u_pack = pack_panel["eff_top_asl"].to_numpy(dtype=np.float64) + r_pack - elev_p
        s_ul = pd.Series(u_lead, index=lead_panel.index)
        s_up = pd.Series(u_pack, index=pack_panel.index)
        out["pred_usable_lead_mean"] = _wmean(lead_panel, u_lead)
        out["pred_usable_lead_min"] = s_ul.groupby(lead_panel["task_key"]).min()
        out["pred_usable_lead_p10"] = s_ul.groupby(lead_panel["task_key"]).quantile(0.10)
        out["pred_usable_pack_min"] = s_up.groupby(pack_panel["task_key"]).min()

    p_low_lead = np.full(len(lead_panel), np.nan, dtype=np.float64)
    p_cruise_lead = np.full(len(lead_panel), np.nan, dtype=np.float64)
    if climb_mod is not None and len(lead_panel):
        f_clb = climb_mod["features"]
        X_base = _align_panel_matrix(lead_panel, f_clb)
        idx_agl = f_clb.index("agl_in") if "agl_in" in f_clb else -1
        idx_frac = f_clb.index("agl_in_frac") if "agl_in_frac" in f_clb else -1
        for probe_m, tag in ((300.0, "low"), (700.0, "cruise")):
            Xp = X_base.copy()
            if idx_agl >= 0:
                Xp[:, idx_agl] = probe_m
            if idx_frac >= 0:
                Xp[:, idx_frac] = probe_m / np.maximum(u_lead, 100.0)
            probs = eval_compact_batch(climb_mod, Xp)
            if tag == "low":
                p_low_lead = probs
            else:
                p_cruise_lead = probs
            out[f"pred_p_climb_{tag}_mean"] = _wmean(lead_panel, probs)
            tmp = pd.DataFrame({
                "task_key": lead_panel["task_key"].to_numpy(),
                "leg_idx": lead_panel["leg_idx"].to_numpy(),
                "p": probs,
            })
            leg_p = tmp.groupby(["task_key", "leg_idx"], sort=False)["p"].mean().reset_index()
            out[f"pred_p_climb_{tag}_min_leg"] = leg_p.groupby("task_key")["p"].min()

    if len(lead_panel):
        tl = lead_panel["seg_tail"].to_numpy(dtype=np.float64)
        cl = lead_panel["seg_cross"].to_numpy(dtype=np.float64)
        tp = pack_panel["seg_tail"].to_numpy(dtype=np.float64)
        cp = pack_panel["seg_cross"].to_numpy(dtype=np.float64)
        mc_ccc = RW.maccready_task_summary(lead_panel, c60_lead, tl, cl, u_lead, task_window_h, "CCC", "mc_sub")
        mc_end = RW.maccready_task_summary(lead_panel, c60_lead, tl, cl, u_lead, task_window_h, "EN-D", "mc_end")
        mc_enc = RW.maccready_task_summary(pack_panel, c60_pack, tp, cp, u_pack, task_window_h, "EN-C", "mc_enc")
        out["mc_sub_speed_lead_kmh"] = mc_ccc["mc_sub_speed_kmh"]
        out["mc_sub_time_lead_h"] = mc_ccc["mc_sub_time_h"]
        out["mc_sub_margin_lead_h"] = mc_ccc["mc_sub_margin_h"]
        out["mc_sub_margin_pack_h"] = mc_enc["mc_enc_margin_h"]
        out["mc_sub_unflyable_share"] = mc_ccc["mc_sub_unflyable_share"]
        out["mc_sub_margin_ccc_h"] = mc_ccc["mc_sub_margin_h"]
        out["mc_sub_margin_end_h"] = mc_end["mc_end_margin_h"]
        out["mc_sub_margin_enc_h"] = mc_enc["mc_enc_margin_h"]

    for c in THERMAL_SUB_FEATURES:
        if c not in out:
            out[c] = np.nan
    res_df = out[THERMAL_SUB_FEATURES]
    if return_segment_preds:
        return res_df, {
            "c60_lead": c60_lead,
            "c60_pack": c60_pack,
            "u_lead": u_lead,
            "u_pack": u_pack,
            "p_low_lead": p_low_lead,
            "p_cruise_lead": p_cruise_lead,
        }
    return res_df


def predict_pilot_goal_compact(
    pilot_goal_model: dict[str, Any] | None,
    calibration_knots: dict[str, list[float]] | None,
    pilot_rows: pd.DataFrame | None,
    task_row: dict[str, float | None],
    task_feat_cols: list[str],
) -> float | None:
    """Pure-NumPy counterpart of `PilotModelBundle.predict` returning aggregated `pilot_goal_share`."""
    if pilot_goal_model is None or pilot_rows is None or not len(pilot_rows):
        return None
    feats = pilot_goal_model.get("features") or []
    if not feats:
        return None

    m = pilot_rows.copy()
    for c in task_feat_cols:
        if c not in m.columns:
            val = task_row.get(c)
            m[c] = np.nan if val is None else float(val)

    gc = m["glider_class"].fillna("") if "glider_class" in m else pd.Series("", index=m.index)

    def _tval(*names: str) -> float:
        for nm in names:
            v = task_row.get(nm)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                return float(v)
        return float("nan")

    ccc_m = _tval("mc_sub_margin_ccc_h", "mc_sub_margin_lead_h", "mc_rad_margin_lead_h")
    end_m = _tval("mc_sub_margin_end_h")
    if math.isnan(end_m):
        end_m = ccc_m
    enc_m = _tval("mc_sub_margin_enc_h", "mc_sub_margin_pack_h", "mc_rad_margin_pack_h")
    if math.isnan(enc_m):
        enc_m = ccc_m

    if not (math.isnan(ccc_m) and math.isnan(end_m) and math.isnan(enc_m)):
        m["pilot_mc_margin_h"] = np.where(gc == "CCC", ccc_m, np.where(gc == "EN-D", end_m, enc_m))
    else:
        m["pilot_mc_margin_h"] = np.nan

    vbar = gc.map(GLIDER_VBAR_MS).fillna(GLIDER_VBAR_MS["EN-D"]).to_numpy(dtype=np.float64)
    tail_v = _tval("tail_lead_min_leg", "v1_tailwind_100", "tailwind_100", "tail_lead_mean")
    m["pilot_headwind_penetration"] = vbar + tail_v if not math.isnan(tail_v) else np.nan

    n = len(m)
    X = np.column_stack([
        (m[c].to_numpy(dtype=np.float64) if c in m.columns else np.full(n, np.nan, dtype=np.float64))
        for c in feats
    ])
    p_raw = eval_compact_batch(pilot_goal_model, X)
    if calibration_knots and calibration_knots.get("x") and calibration_knots.get("y"):
        xk = np.asarray(calibration_knots["x"], dtype=np.float64)
        yk = np.asarray(calibration_knots["y"], dtype=np.float64)
        p_cal = np.interp(p_raw, xk, yk)
    else:
        p_cal = p_raw
    return float(np.mean(np.clip(p_cal, 0.0, 1.0)))


def predict_gaggle_and_arrivals(
    gaggle_bundle: dict[str, Any] | None,
    feature_row: dict[str, Any],
    pred_winner_h: float | None,
    pred_goal_share: float | None,
) -> dict[str, Any] | None:
    """Evaluate compact `gaggle_v1` trees (expected gaggle size, spacing, solo share, and
    monotonic goal arrival-time curve `winner / p25 / median / p75 / p90`) in pure NumPy."""
    if not isinstance(gaggle_bundle, dict) or pred_winner_h is None or not math.isfinite(float(pred_winner_h)):
        return None
    g_mods = gaggle_bundle.get("gaggle_models") or {}
    a_mods = gaggle_bundle.get("arrival_models") or {}
    if not g_mods and not a_mods:
        return None

    row = dict(feature_row)
    win_h = max(0.15, float(pred_winner_h))
    row["pred_winner_h"] = win_h
    if pred_goal_share is not None and math.isfinite(float(pred_goal_share)):
        row["pred_goal_share"] = float(pred_goal_share)

    def _eval(mod: dict[str, Any] | None) -> float | None:
        if not isinstance(mod, dict) or not mod.get("features"):
            return None
        vec = [row.get(f) for f in mod["features"]]
        val = float(eval_compact_one(mod, vec))
        return val if math.isfinite(val) else None

    launched_v = float(row.get("launched") or 80.0)
    lead_g = _eval(g_mods.get("lead_gaggle_size"))
    med_g = _eval(g_mods.get("gaggle_size_med"))
    nn_d = _eval(g_mods.get("nn_dist_km"))
    solo_s = _eval(g_mods.get("solo_share"))

    if lead_g is not None:
        lead_g = max(1.0, min(launched_v, lead_g))
        row["pred_lead_gaggle_size"] = lead_g
    if med_g is not None:
        med_g = max(1.0, min(launched_v, med_g))
        row["pred_gaggle_size_med"] = med_g
    if nn_d is not None:
        nn_d = max(0.15, min(25.0, nn_d))
        row["pred_nn_dist_km"] = nn_d
    if solo_s is not None:
        solo_s = max(0.0, min(1.0, solo_s))
        row["pred_solo_share"] = solo_s

    # Enforce strict non-crossing monotonicity across predicted arrival gaps (minutes behind winner).
    dt_vals: dict[str, float] = {}
    prev_dt = 0.0
    for key in ("dt_p25_min", "dt_p50_min", "dt_p75_min", "dt_p90_min"):
        v = _eval(a_mods.get(key))
        if v is not None:
            v = max(prev_dt, min(240.0, v))
            dt_vals[key] = v
            prev_dt = v

    arrival_h: dict[str, float] = {"winner": round(win_h, 3)}
    for label, key in (("p25", "dt_p25_min"), ("median", "dt_p50_min"), ("p75", "dt_p75_min"), ("p90", "dt_p90_min")):
        if key in dt_vals:
            arrival_h[label] = round(win_h + dt_vals[key] / 60.0, 3)

    return {
        "lead_gaggle_size": round(lead_g, 1) if lead_g is not None else None,
        "gaggle_size_med": round(med_g, 1) if med_g is not None else None,
        "nn_dist_km": round(nn_d, 2) if nn_d is not None else None,
        "solo_share": round(solo_s, 3) if solo_s is not None else None,
        "arrival_h": arrival_h,
        "gap_min": {k.replace("dt_", "").replace("_min", ""): round(v, 1) for k, v in dt_vals.items()},
    }
