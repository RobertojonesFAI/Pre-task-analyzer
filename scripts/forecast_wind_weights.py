#!/usr/bin/env python3
"""Verify Open-Meteo historical forecasts against pilot-measured winds from IGC tracks and derive
empirical blend weights for the forecast models.

Reads the pooled pilot wind measurements built by notebook 11 (models/wind_check/groups.parquet:
median u, v per site, chip, hour and height band from at least 3 thermals and 2 flights), fetches
matching archived forecasts from Open-Meteo's Historical Forecast API, interpolates each model's
wind profile (10 m, 100 m and 925/850/700/600/500 hPa) to the exact altitude of each group, and:

  1. Scores every global and regional model per height band alongside ERA5 on identical rows.
  2. Compares the core global models head-to-head on their common date intersection with
     event-clustered bootstrap 95% confidence intervals, and checks each regional model inside
     its domain.
  3. Fits global, regional and site-shrunk model weights on the middle + free-air bands (above
     400 m AGL or above local crests) and validates them against equal-weight mean and median
     blends using 5-fold grouped cross-validation by competition (event_key, zero leakage).
  4. Exports forecast_weights.json (and copies it to DB/web_data/) for weighted blending in the API.

Downloads are resumable and cached per model in DB/weather/hist_forecast/. Safe to stop and rerun.

    python3 scripts/forecast_wind_weights.py /content/drive/MyDrive/IGCS/database
    python3 scripts/forecast_wind_weights.py /content/drive/MyDrive/IGCS/database --skip-download
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import ipaddress
import json
import math
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pta import grid  # noqa: E402

HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LEVELS = [925, 850, 700, 600, 500]
CALM_MS = 3.0
MAX_WINDOW_DAYS = 14       # Open-Meteo's time weight is max(1, D/14), so 1..14 inclusive days cost the same
MERGE_GAP_DAYS = MAX_WINDOW_DAYS - 1  # merge any dates within one 14-day inclusive window at zero extra weight
BATCH_CHIPS = 8            # chips per multi-coordinate request sharing a window
CHECKPOINT_EVERY = 20      # flush parquet cache to Drive every N batches
HTTP_TIMEOUT_S = 35
LOCAL_HTTP_TIMEOUT_S = 120
SHRINKAGE_K = 20.0         # Empirical Bayes shrinkage toward parent (region/global) skill
BOOTSTRAP_ITERS = 1000
WEIGHT_BANDS = ("free air", "middle")

# Archived Open-Meteo models matching api/forecast.py model ids.
# Note: historical ECMWF IFS upper-air winds live in ecmwf_ifs025 (ecmwf_ifs 9 km has no pressure levels).
MODELS: list[dict[str, Any]] = [
    {"id": "ecmwf_ifs",  "name": "ECMWF IFS",  "slug": "ecmwf_ifs025",              "region": "global",   "bbox": None,                         "wind100": "100m"},
    {"id": "gfs",        "name": "GFS",        "slug": "gfs_global",                "region": "global",   "bbox": None,                         "wind100": "100m"},
    {"id": "icon",       "name": "ICON",       "slug": "icon_global",               "region": "global",   "bbox": None,                         "wind100": "100m"},
    {"id": "gem",        "name": "GEM",        "slug": "gem_global",                "region": "global",   "bbox": None,                         "wind100": "80_120"},
    {"id": "ecmwf_aifs", "name": "ECMWF AIFS", "slug": "ecmwf_aifs025_single",      "region": "global",   "bbox": None,                         "wind100": "100m"},
    {"id": "icon_eu",    "name": "ICON-EU",    "slug": "icon_eu",                   "region": "regional", "bbox": (30.0, 70.0, -23.0, 44.5),    "wind100": "100m"},
    {"id": "icon_d2",    "name": "ICON-D2",    "slug": "icon_d2",                   "region": "regional", "bbox": (43.5, 57.5, -3.5, 20.0),     "wind100": "100m"},
    {"id": "arome",      "name": "AROME",      "slug": "meteofrance_arome_france",  "region": "regional", "bbox": (38.0, 55.0, -11.5, 15.5),    "wind100": "100m"},
    {"id": "hrdps",      "name": "HRDPS",      "slug": "gem_hrdps_continental",     "region": "regional", "bbox": (36.0, 68.0, -148.0, -48.0),  "wind100": "80_120"},
    {"id": "rrfs",       "name": "RRFS",       "slug": "ncep_rrfs_conus",           "region": "regional", "bbox": (22.0, 52.0, -133.0, -62.0),  "wind100": "100m"},
]
MODEL_BY_ID = {m["id"]: m for m in MODELS}
CORE_GLOBALS = ["ecmwf_ifs", "gfs", "icon", "gem"]

CACHE_COLS = (
    ["chip_id", "hour", "u10", "v10", "u100", "v100"]
    + [f"{v}_{p}" for p in LEVELS for v in ("u", "v", "z")]
)


# ── HTTP client (IPv4-preferred, gzip, 429 backoff) ──────────────────────────

_SSL_CTX = ssl.create_default_context()


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        last_err: Exception | None = None
        infos = socket.getaddrinfo(self.host, self.port, 0, socket.SOCK_STREAM)
        v4 = [r for r in infos if r[0] == socket.AF_INET]
        ordered = v4 + [r for r in infos if r[0] != socket.AF_INET]
        for af, socktype, proto, _, sa in ordered:
            sock = None
            try:
                sock = socket.socket(af, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    sock.settimeout(self.timeout)
                sock.connect(sa)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    sock.close()
        if last_err is not None:
            raise last_err


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_IPv4HTTPSConnection, req, context=_SSL_CTX)


_OPENER = urllib.request.build_opener(_IPv4HTTPSHandler)


class QuotaExceeded(RuntimeError):
    """Raised when Open-Meteo reports an hourly or daily API quota limit so progress is saved cleanly."""


DailyQuotaExceeded = QuotaExceeded


def _extract_error_reason(body: str) -> str:
    try:
        obj = json.loads(body)
        if isinstance(obj, dict) and obj.get("reason"):
            return str(obj["reason"])
    except Exception:
        pass
    return body.strip()[:200] or "Too Many Requests"


def is_local_api_url(url: str) -> bool:
    """Return True when `url` points at a local or LAN self-hosted Open-Meteo server."""
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def _http_get_json(
    params: dict[str, Any],
    base_url: str = HIST_FORECAST_URL,
    timeout: float = HTTP_TIMEOUT_S,
) -> Any:
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "pre-task-analyzer-hist/1"})
    local = is_local_api_url(base_url)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw.startswith(b"\x1f\x8b"):
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw_err = exc.read()
            if (exc.headers and exc.headers.get("Content-Encoding", "").lower() == "gzip") or raw_err.startswith(b"\x1f\x8b"):
                try:
                    raw_err = gzip.decompress(raw_err)
                except Exception:
                    pass
            body = raw_err.decode("utf-8", errors="replace")
            if exc.code == 429:
                reason = _extract_error_reason(body)
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                retry_s: float | None = None
                if retry_hdr:
                    try:
                        retry_s = float(retry_hdr)
                    except ValueError:
                        retry_s = None
                low = reason.lower()
                if "daily" in low or "hourly" in low or (retry_s is not None and retry_s > 90.0):
                    extra = f" (Retry-After={retry_hdr}s)" if retry_hdr else ""
                    raise QuotaExceeded(f"{reason}{extra}") from exc
                if "minute" in low:
                    delay = min(65.0, max(30.0, retry_s)) if retry_s is not None else min(65.0, 35.0 + 15.0 * attempt)
                else:
                    delay = min(65.0, max(3.0, retry_s)) if retry_s is not None else min(60.0, 3.0 * (2 ** attempt))
                print(f"    429 ({reason[:120]}), waiting {delay:.1f}s...", flush=True)
                time.sleep(delay)
                last_err = exc
                continue
            if exc.code == 400:
                raise RuntimeError(f"HTTP 400: {body[:180]}") from exc
            last_err = exc
            time.sleep(min(10.0 if local else 20.0, 1.5 * (attempt + 1)))
        except urllib.error.URLError as exc:
            if local and isinstance(exc.reason, ConnectionRefusedError):
                raise RuntimeError(
                    f"Cannot connect to local Open-Meteo server at {base_url}. "
                    f"Start it first with scripts/local_openmeteo.py --start."
                ) from exc
            last_err = exc
            time.sleep(min(10.0 if local else 15.0, 1.5 * (attempt + 1)))
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0 if local else 15.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Open-Meteo request failed after retries: {last_err}")


# ── Helpers: regions, bboxes, wind math ──────────────────────────────────────

def in_bbox(lat: float, lon: float, bbox: tuple[float, float, float, float] | None) -> bool:
    if bbox is None:
        return True
    s, n, w, e = bbox
    return s <= lat <= n and w <= lon <= e


def region_of(lat: float, lon: float) -> str:
    if 34.0 <= lat <= 72.0 and -15.0 <= lon <= 45.0:
        return "europe"
    if 15.0 <= lat <= 72.0 and -168.0 <= lon <= -50.0:
        return "north_america"
    if -56.0 <= lat < 15.0 and -90.0 <= lon <= -32.0:
        return "south_america"
    return "rest_of_world"


def _wind_uv(speed: np.ndarray, direction_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(direction_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def _to_arr(values: list[Any] | None, n: int) -> np.ndarray:
    if not values or len(values) != n:
        return np.full(n, np.nan, dtype=np.float64)
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


def _vars_for_model(spec: dict[str, Any]) -> list[str]:
    v = ["wind_speed_10m", "wind_direction_10m"]
    if spec["wind100"] == "100m":
        v += ["wind_speed_100m", "wind_direction_100m"]
    else:
        v += ["wind_speed_80m", "wind_direction_80m", "wind_speed_120m", "wind_direction_120m"]
    for p in LEVELS:
        v += [f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"geopotential_height_{p}hPa"]
    return v


# ── Step 1: Load groups.parquet + attach event_key, region, ground_m ─────────

def load_groups(db: Path, from_year: int, max_sites: int | None = None, min_chip_groups: int = 1) -> pd.DataFrame:
    gp = db / "models" / "wind_check" / "groups.parquet"
    if not gp.exists():
        raise SystemExit(f"Missing {gp}. Run notebook 11 (wind_check.py) first.")
    g = pd.read_parquet(gp)
    g["hour"] = pd.to_datetime(g["hour"]).astype("datetime64[ns]")
    g["date"] = g["hour"].dt.strftime("%Y-%m-%d")
    g = g[g["hour"].dt.year >= from_year].copy()

    sites = pd.read_parquet(db / "sites.parquet", columns=["site_id", "name", "country", "lat", "lon"])
    g = g.merge(sites, on="site_id", how="left")
    g["region"] = [region_of(la, lo) for la, lo in zip(g["lat"].fillna(0.0), g["lon"].fillna(0.0))]

    # Link each group to its competition (event_key) for strict grouped CV.
    # Shift UTC hour by approximate solar offset (lon / 15 h) so western/eastern tasks that cross
    # 00:00 UTC still land on the task's local flying date instead of splitting into two event keys.
    g["local_date"] = (g["hour"] + pd.to_timedelta(g["lon"].fillna(0.0) / 15.0, unit="h")).dt.strftime("%Y-%m-%d")
    tasks = pd.read_parquet(db / "tasks.parquet", columns=["event_key", "date"])
    ev_sites = pd.read_parquet(db / "event_sites.parquet", columns=["event_key", "site_id"])
    te = tasks.merge(ev_sites, on="event_key", how="inner").dropna(subset=["date", "site_id"])
    te["date"] = pd.to_datetime(te["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    te = te.dropna(subset=["date"]).drop_duplicates(["site_id", "date"])
    g = g.merge(
        te[["site_id", "date", "event_key"]].rename(columns={"date": "local_date"}),
        on=["site_id", "local_date"],
        how="left",
    )
    if g["event_key"].isna().any():
        utc_ev = g[["site_id", "date"]].merge(te[["site_id", "date", "event_key"]], on=["site_id", "date"], how="left")["event_key"]
        g["event_key"] = g["event_key"].fillna(utc_ev)
    fallback_ev = g["site_id"].astype(str) + ":" + g["local_date"].str.slice(0, 7)
    g["event_key"] = g["event_key"].fillna(fallback_ev)

    static_p = db / "weather" / "era5_static.parquet"
    if static_p.exists():
        st = pd.read_parquet(static_p, columns=["chip_id", "ground_m"]).drop_duplicates("chip_id")
        g = g.merge(st, on="chip_id", how="left")
    else:
        g["ground_m"] = np.nan
    if g["ground_m"].isna().any() and (db / "cells.parquet").exists():
        cells = pd.read_parquet(db / "cells.parquet", columns=["chip_id", "elev_mean"])
        cell_ground = cells.groupby("chip_id")["elev_mean"].mean()
        g["ground_m"] = g["ground_m"].fillna(g["chip_id"].map(cell_ground))
    if g["ground_m"].isna().any():
        g["ground_m"] = g["ground_m"].fillna(g["h_asl"] - g["agl"])

    if max_sites is not None and max_sites > 0:
        top_sites = g.groupby("site_id").size().sort_values(ascending=False).head(max_sites).index
        g = g[g["site_id"].isin(top_sites)].copy()

    if min_chip_groups > 1:
        counts = g.groupby("chip_id").size()
        keep_chips = counts[counts >= min_chip_groups].index
        g = g[g["chip_id"].isin(keep_chips)].copy()

    return g.reset_index(drop=True)


# ── Step 2: Resumable Historical Forecast downloader ─────────────────────────

def _merge_date_windows(dates: list[date]) -> list[tuple[date, date]]:
    """Collapse a sorted list of dates into contiguous [start, end] windows of at most MAX_WINDOW_DAYS inclusive days."""
    if not dates:
        return []
    ds = sorted(set(dates))
    max_span = MAX_WINDOW_DAYS - 1
    windows: list[tuple[date, date]] = []
    w_start = w_end = ds[0]
    for d in ds[1:]:
        if (d - w_end).days <= MERGE_GAP_DAYS and (d - w_start).days <= max_span:
            w_end = d
        else:
            windows.append((w_start, w_end))
            w_start = w_end = d
    windows.append((w_start, w_end))
    return windows


def _parse_covered_intervals(done_keys: set[str]) -> dict[int, list[tuple[date, date]]]:
    """Parse 'chip_id|start|end' done_keys into per-chip covered date intervals so prior caches
    remain valid even when windowing parameters change."""
    covered: dict[int, list[tuple[date, date]]] = {}
    for key in done_keys:
        parts = key.split("|")
        if len(parts) != 3:
            continue
        try:
            cid = int(parts[0])
            d0 = date.fromisoformat(parts[1])
            d1 = date.fromisoformat(parts[2])
        except ValueError:
            continue
        covered.setdefault(cid, []).append((d0, d1))
    return covered


def _is_date_covered(d: date, intervals: list[tuple[date, date]]) -> bool:
    return any(d0 <= d <= d1 for d0, d1 in intervals)


def _plan_batches(g_sub: pd.DataFrame, done_keys: set[str], batch_chips: int = BATCH_CHIPS) -> list[tuple[str, str, list[int]]]:
    """Build compact (start_iso, end_iso, [chip_ids]) download batches for uncovered (chip, date) pairs.

    Avoids both cross-year chip Cartesian products and re-fetching dates already covered by wider
    intervals in done_keys.
    """
    covered = _parse_covered_intervals(done_keys)
    # Deduplicate on (chip_id, date) first so neighboring sites never double-fetch the same chip-day.
    pairs = g_sub[["site_id", "chip_id", "date"]].drop_duplicates(["chip_id", "date"]).copy()
    pairs["d_obj"] = [date.fromisoformat(s) for s in pairs["date"]]
    keep = [
        not _is_date_covered(d_obj, covered.get(int(cid), ()))
        for cid, d_obj in zip(pairs["chip_id"], pairs["d_obj"])
    ]
    uncovered = pairs[keep]
    if not len(uncovered):
        return []

    by_window: dict[tuple[str, str], set[int]] = {}
    for _, grp in uncovered.groupby("site_id"):
        dates = grp["d_obj"].tolist()
        for w0, w1 in _merge_date_windows(dates):
            in_win = grp[(grp["d_obj"] >= w0) & (grp["d_obj"] <= w1)]
            if not len(in_win):
                continue
            s0 = str(in_win["d_obj"].min())
            s1 = str(in_win["d_obj"].max())
            chips = [int(c) for c in in_win["chip_id"].unique()]
            by_window.setdefault((s0, s1), set()).update(chips)

    step = max(1, int(batch_chips))
    batches: list[tuple[str, str, list[int]]] = []
    for (s0, s1), chip_set in sorted(by_window.items()):
        c_list = sorted(chip_set)
        for i in range(0, len(c_list), step):
            batches.append((s0, s1, c_list[i : i + step]))
    return batches


def _parse_batch_response(
    items: list[dict[str, Any]],
    chips: list[int],
    spec: dict[str, Any],
    needed_hours: dict[int, set[pd.Timestamp]],
) -> pd.DataFrame:
    frames = []
    for cid, item in zip(chips, items):
        hourly = item.get("hourly") or {}
        times_str = hourly.get("time") or []
        if not times_str:
            continue
        n = len(times_str)
        times = pd.to_datetime(times_str).astype("datetime64[ns]")
        want = needed_hours.get(cid)
        if want:
            keep_mask = times.isin(want)
            if not keep_mask.any():
                continue
        else:
            keep_mask = np.ones(n, dtype=bool)

        u10, v10 = _wind_uv(_to_arr(hourly.get("wind_speed_10m"), n), _to_arr(hourly.get("wind_direction_10m"), n))
        if spec["wind100"] == "100m":
            u100, v100 = _wind_uv(_to_arr(hourly.get("wind_speed_100m"), n), _to_arr(hourly.get("wind_direction_100m"), n))
        else:
            u80, v80 = _wind_uv(_to_arr(hourly.get("wind_speed_80m"), n), _to_arr(hourly.get("wind_direction_80m"), n))
            u120, v120 = _wind_uv(_to_arr(hourly.get("wind_speed_120m"), n), _to_arr(hourly.get("wind_direction_120m"), n))
            u100 = 0.5 * (u80 + u120)
            v100 = 0.5 * (v80 + v120)

        cols: dict[str, Any] = {
            "chip_id": np.full(int(keep_mask.sum()), cid, dtype=np.int64),
            "hour": times[keep_mask],
            "u10": u10[keep_mask].astype(np.float32),
            "v10": v10[keep_mask].astype(np.float32),
            "u100": u100[keep_mask].astype(np.float32),
            "v100": v100[keep_mask].astype(np.float32),
        }
        for p in LEVELS:
            up, vp = _wind_uv(_to_arr(hourly.get(f"wind_speed_{p}hPa"), n), _to_arr(hourly.get(f"wind_direction_{p}hPa"), n))
            zp = _to_arr(hourly.get(f"geopotential_height_{p}hPa"), n)
            cols[f"u_{p}"] = up[keep_mask].astype(np.float32)
            cols[f"v_{p}"] = vp[keep_mask].astype(np.float32)
            cols[f"z_{p}"] = zp[keep_mask].astype(np.float32)

        df = pd.DataFrame(cols)
        # Drop rows where every wind column is NaN (before a model's archive start date).
        wind_cols = ["u10", "u100"] + [f"u_{p}" for p in LEVELS]
        df = df[df[wind_cols].notna().any(axis=1)]
        if len(df):
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CACHE_COLS)


def _save_cache(cache_path: Path, done_path: Path, existing: pd.DataFrame, new_frames: list[pd.DataFrame], done_keys: set[str]) -> pd.DataFrame:
    if new_frames:
        parts = [existing] + new_frames if len(existing) else new_frames
        combined = pd.concat(parts, ignore_index=True).drop_duplicates(["chip_id", "hour"], keep="last")
        tmp = cache_path.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp, index=False)
        tmp.replace(cache_path)
    else:
        combined = existing
    done_tmp = done_path.with_suffix(".json.tmp")
    done_tmp.write_text(json.dumps(sorted(done_keys)), encoding="utf-8")
    done_tmp.replace(done_path)
    return combined


def download_model_history(
    g: pd.DataFrame,
    spec: dict[str, Any],
    cache_dir: Path,
    pause: float,
    api_url: str = HIST_FORECAST_URL,
    timeout: float | None = None,
    batch_chips: int = BATCH_CHIPS,
) -> pd.DataFrame:
    """Download and cache historical forecast wind profiles for one model over all eligible groups."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    mid = spec["id"]
    cache_path = cache_dir / f"{mid}.parquet"
    done_path = cache_dir / f"{mid}_fetched.json"
    req_timeout = float(timeout) if timeout is not None else float(LOCAL_HTTP_TIMEOUT_S if is_local_api_url(api_url) else HTTP_TIMEOUT_S)

    existing = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=CACHE_COLS)
    if len(existing):
        existing["hour"] = pd.to_datetime(existing["hour"]).astype("datetime64[ns]")
    done_keys: set[str] = set(json.loads(done_path.read_text(encoding="utf-8"))) if done_path.exists() else set()

    # Filter groups to chips inside this model's domain.
    chip_centres = {int(c): grid.chip_centre(int(c)) for c in g["chip_id"].unique()}
    valid_chips = {c for c, (la, lo) in chip_centres.items() if in_bbox(la, lo, spec["bbox"])}
    g_sub = g[g["chip_id"].isin(valid_chips)]
    if not len(g_sub):
        print(f"  {mid:12s}: 0 groups inside domain", flush=True)
        return existing

    needed_hours: dict[int, set[pd.Timestamp]] = {
        int(cid): set(grp["hour"]) for cid, grp in g_sub.groupby("chip_id")
    }
    batches = _plan_batches(g_sub, done_keys, batch_chips=batch_chips)
    if not batches:
        print(f"  {mid:12s}: cache complete ({len(existing):,} chip-hours)", flush=True)
        return existing

    print(f"  {mid:12s} ({spec['slug']}): fetching {len(batches)} batches ({g_sub['chip_id'].nunique()} chips, {len(g_sub):,} groups)...", flush=True)
    req_vars = ",".join(_vars_for_model(spec))
    new_frames: list[pd.DataFrame] = []
    quota_hit = False
    quota_msg = ""
    consecutive_429 = 0
    n_err = 0

    for idx, (s0, s1, chips) in enumerate(batches, 1):
        lats = ",".join(f"{chip_centres[c][0]:.4f}" for c in chips)
        lons = ",".join(f"{chip_centres[c][1]:.4f}" for c in chips)
        try:
            data = _http_get_json({
                "latitude": lats,
                "longitude": lons,
                "start_date": s0,
                "end_date": s1,
                "hourly": req_vars,
                "models": spec["slug"],
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            }, base_url=api_url, timeout=req_timeout)
            consecutive_429 = 0
            items = data if isinstance(data, list) else [data]
            if len(items) == len(chips):
                df = _parse_batch_response(items, chips, spec, needed_hours)
                if len(df):
                    new_frames.append(df)
                for c in chips:
                    done_keys.add(f"{c}|{s0}|{s1}")
        except QuotaExceeded as exc:
            print(f"    Open-Meteo quota reached at batch {idx}/{len(batches)}: {exc}", flush=True)
            quota_hit = True
            quota_msg = str(exc)
            break
        except Exception as exc:
            if "429" in str(exc):
                consecutive_429 += 1
                if consecutive_429 >= 2:
                    quota_msg = f"repeated HTTP 429 rate limits at batch {idx}/{len(batches)}"
                    print(f"    Open-Meteo {quota_msg}; pausing cleanly.", flush=True)
                    quota_hit = True
                    break
            if "HTTP 400" in str(exc) and len(chips) > 1:
                # A single edge chip outside a regional grid can cause HTTP 400 for the whole batch;
                # retry chip-by-chip so valid chips in this batch are kept.
                for c in chips:
                    try:
                        la, lo = chip_centres[c]
                        d1 = _http_get_json({
                            "latitude": f"{la:.4f}",
                            "longitude": f"{lo:.4f}",
                            "start_date": s0,
                            "end_date": s1,
                            "hourly": req_vars,
                            "models": spec["slug"],
                            "wind_speed_unit": "ms",
                            "timezone": "UTC",
                        }, base_url=api_url, timeout=req_timeout)
                        consecutive_429 = 0
                        df1 = _parse_batch_response([d1] if isinstance(d1, dict) else d1, [c], spec, needed_hours)
                        if len(df1):
                            new_frames.append(df1)
                        done_keys.add(f"{c}|{s0}|{s1}")
                    except QuotaExceeded as qexc:
                        print(f"    Open-Meteo quota reached during single-chip retry: {qexc}", flush=True)
                        quota_hit = True
                        quota_msg = str(qexc)
                        break
                    except Exception as exc1:
                        n_err += 1
                        if "HTTP 400" in str(exc1):
                            done_keys.add(f"{c}|{s0}|{s1}")
                        if "429" in str(exc1):
                            consecutive_429 += 1
                            if consecutive_429 >= 2:
                                quota_hit = True
                                quota_msg = "repeated HTTP 429 during single-chip retry"
                                break
                        if n_err <= 5:
                            print(f"    chip {c} ({s0}..{s1}) skipped: {exc1}", flush=True)
                    if pause > 0:
                        time.sleep(pause)
                if quota_hit:
                    break
            else:
                n_err += 1
                if "HTTP 400" in str(exc):
                    # Mark single out-of-domain chip as attempted so reruns do not stall on it.
                    for c in chips:
                        done_keys.add(f"{c}|{s0}|{s1}")
                if n_err <= 5:
                    print(f"    batch {idx} ({s0}..{s1}, {len(chips)} chips) skipped: {exc}", flush=True)

        if idx % CHECKPOINT_EVERY == 0 or idx == len(batches):
            existing = _save_cache(cache_path, done_path, existing, new_frames, done_keys)
            new_frames = []
            print(f"    {mid:12s}: {idx}/{len(batches)} batches saved ({len(existing):,} chip-hours)", flush=True)
        if pause > 0:
            time.sleep(pause)

    if new_frames or quota_hit:
        existing = _save_cache(cache_path, done_path, existing, new_frames, done_keys)
    if quota_hit:
        raise QuotaExceeded(f"Saved progress for {mid} ({quota_msg}). Re-run this cell once the hourly/daily quota resets.")
    return existing


def _hour_key(cid: int, ts: pd.Timestamp) -> str:
    return f"{int(cid)}|{pd.Timestamp(ts).strftime('%Y-%m-%dT%H')}"


def _find_missing_wind_rows(
    targets: pd.DataFrame,
    existing: pd.DataFrame,
    empty_hours: set[str],
    bad_windows: set[str],
    bbox: tuple[float, float, float, float] | None = None,
    min_date: str | None = None,
) -> pd.DataFrame:
    """Return target `(site_id, chip_id, hour, date)` rows missing from `existing` and not already
    verified as upstream-null (`empty_hours`) or HTTP-400 out-of-grid (`bad_windows`)."""
    cols = ["site_id", "chip_id", "hour", "date"]
    if not len(targets):
        return pd.DataFrame(columns=cols)
    sub = targets[cols].drop_duplicates(["chip_id", "hour"]).copy()
    sub["hour"] = pd.to_datetime(sub["hour"]).astype("datetime64[ns]")
    sub["date"] = sub["hour"].dt.strftime("%Y-%m-%d")

    chip_centres = {int(c): grid.chip_centre(int(c)) for c in sub["chip_id"].unique()}
    valid_chips = {c for c, (la, lo) in chip_centres.items() if in_bbox(la, lo, bbox)}
    sub = sub[sub["chip_id"].isin(valid_chips)]
    if min_date:
        sub = sub[sub["date"] >= min_date]
    if not len(sub):
        return pd.DataFrame(columns=cols)

    have_pairs = (
        set(zip(existing["chip_id"].astype(int), pd.to_datetime(existing["hour"]).astype("datetime64[ns]")))
        if len(existing) else set()
    )
    bad_cov = _parse_covered_intervals(bad_windows)
    keep = []
    for cid, hr, d_str in zip(sub["chip_id"], sub["hour"], sub["date"]):
        cid_i = int(cid)
        ts = pd.Timestamp(hr)
        if (cid_i, ts) in have_pairs:
            keep.append(False)
            continue
        if _hour_key(cid_i, ts) in empty_hours:
            keep.append(False)
            continue
        if _is_date_covered(date.fromisoformat(d_str), bad_cov.get(cid_i, ())):
            keep.append(False)
            continue
        keep.append(True)
    return sub.loc[keep].reset_index(drop=True)


def _save_hour_backfill_state(
    cache_path: Path,
    empty_path: Path,
    bad_path: Path,
    existing: pd.DataFrame,
    new_frames: list[pd.DataFrame],
    empty_hours: set[str],
    bad_windows: set[str],
) -> pd.DataFrame:
    """Persist updated wind parquet + verified empty-hour / bad-window sets without touching `_fetched.json`."""
    if new_frames:
        parts = [existing] + new_frames if len(existing) else new_frames
        combined = pd.concat(parts, ignore_index=True).drop_duplicates(["chip_id", "hour"], keep="last")
        tmp = cache_path.with_suffix(".parquet.tmp")
        combined.to_parquet(tmp, index=False)
        tmp.replace(cache_path)
    else:
        combined = existing
    for path_j, vals in ((empty_path, empty_hours), (bad_path, bad_windows)):
        tmp_j = path_j.with_suffix(".json.tmp")
        tmp_j.write_text(json.dumps(sorted(vals)), encoding="utf-8")
        tmp_j.replace(path_j)
    return combined


def download_missing_wind_hours(
    targets: pd.DataFrame,
    spec: dict[str, Any],
    cache_dir: Path,
    pause: float,
    api_url: str = HIST_FORECAST_URL,
    timeout: float | None = None,
    batch_chips: int = BATCH_CHIPS,
    workers: int = 1,
    min_date: str | None = None,
) -> pd.DataFrame:
    """Idempotent hour-level wind backfill for route chip-hours missing from `<model>.parquet`.

    Checks exact `(chip_id, hour)` presence in `<model>.parquet` (ignoring date-level `_fetched.json`
    from notebook 14) and records any upstream-null `(chip_id, hour)` in `<model>_empty_hours.json`
    so reruns immediately converge to 0 batches.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    mid = spec["id"]
    cache_path = cache_dir / f"{mid}.parquet"
    empty_path = cache_dir / f"{mid}_empty_hours.json"
    bad_path = cache_dir / f"{mid}_bad_windows.json"

    local_api = is_local_api_url(api_url)
    req_timeout = float(timeout) if timeout is not None else float(LOCAL_HTTP_TIMEOUT_S if local_api else HTTP_TIMEOUT_S)
    eff_workers = max(1, int(workers))
    if eff_workers > 1 and not local_api:
        print(f"  {mid:12s}: clamping --workers {eff_workers} -> 1 for public Open-Meteo endpoint", flush=True)
        eff_workers = 1

    existing = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=CACHE_COLS)
    if len(existing):
        existing["hour"] = pd.to_datetime(existing["hour"]).astype("datetime64[ns]")
    empty_hours: set[str] = set(json.loads(empty_path.read_text(encoding="utf-8"))) if empty_path.exists() else set()
    bad_windows: set[str] = set(json.loads(bad_path.read_text(encoding="utf-8"))) if bad_path.exists() else set()

    missing_rows = _find_missing_wind_rows(
        targets, existing, empty_hours, bad_windows, bbox=spec["bbox"], min_date=min_date,
    )
    if not len(missing_rows):
        print(f"  {mid:12s}: route wind cache complete ({len(existing):,} chip-hours)", flush=True)
        return existing

    needed_hours: dict[int, set[pd.Timestamp]] = {
        int(cid): set(pd.to_datetime(grp["hour"]).astype("datetime64[ns]"))
        for cid, grp in missing_rows.groupby("chip_id")
    }
    batches = _plan_batches(missing_rows, bad_windows, batch_chips=batch_chips)
    if not batches:
        return existing

    chip_centres = {int(c): grid.chip_centre(int(c)) for c in missing_rows["chip_id"].unique()}
    req_vars = ",".join(_vars_for_model(spec))
    since_tag = f", >={min_date}" if min_date else ""
    mode_tag = f", local w={eff_workers}" if local_api else ""
    print(
        f"  {mid:12s} ({spec['slug']}): backfilling {len(batches)} batches "
        f"({missing_rows['chip_id'].nunique()} chips, {len(missing_rows):,} missing chip-hours{since_tag}{mode_tag})...",
        flush=True,
    )

    def _null_hours_for_chip(cid_one: int, s0_s: str, s1_s: str, df_chip: pd.DataFrame) -> set[str]:
        w_lo = pd.Timestamp(s0_s)
        w_hi = pd.Timestamp(s1_s) + pd.Timedelta(hours=23)
        req_in_win = {h for h in needed_hours.get(cid_one, set()) if w_lo <= h <= w_hi}
        got_in_win = set(pd.to_datetime(df_chip["hour"]).astype("datetime64[ns]")) if len(df_chip) else set()
        return {_hour_key(cid_one, h) for h in (req_in_win - got_in_win)}

    def _fetch_one(batch_item: tuple[int, str, str, list[int]]) -> dict[str, Any]:
        idx_b, s0, s1, chips = batch_item
        lats = ",".join(f"{chip_centres[c][0]:.4f}" for c in chips)
        lons = ",".join(f"{chip_centres[c][1]:.4f}" for c in chips)
        frames_out: list[pd.DataFrame] = []
        null_out: set[str] = set()
        bad_out: set[str] = set()
        errs_out: list[str] = []
        saw_429 = False
        try:
            data = _http_get_json({
                "latitude": lats, "longitude": lons,
                "start_date": s0, "end_date": s1,
                "hourly": req_vars, "models": spec["slug"],
                "wind_speed_unit": "ms", "timezone": "UTC",
            }, base_url=api_url, timeout=req_timeout)
            items = data if isinstance(data, list) else [data]
            if len(items) == len(chips):
                for c, it in zip(chips, items):
                    df_c = _parse_batch_response([it], [c], spec, needed_hours)
                    if len(df_c):
                        frames_out.append(df_c)
                    null_out.update(_null_hours_for_chip(c, s0, s1, df_c))
            return {"idx": idx_b, "frames": frames_out, "nulls": null_out, "bad": bad_out, "errs": errs_out, "quota": None, "saw_429": False}
        except QuotaExceeded as exc:
            return {"idx": idx_b, "frames": frames_out, "nulls": null_out, "bad": bad_out, "errs": errs_out, "quota": str(exc), "saw_429": True}
        except Exception as exc:
            if "429" in str(exc):
                saw_429 = True
            if "HTTP 400" in str(exc) and len(chips) > 1:
                for c in chips:
                    try:
                        la, lo = chip_centres[c]
                        d1 = _http_get_json({
                            "latitude": f"{la:.4f}", "longitude": f"{lo:.4f}",
                            "start_date": s0, "end_date": s1,
                            "hourly": req_vars, "models": spec["slug"],
                            "wind_speed_unit": "ms", "timezone": "UTC",
                        }, base_url=api_url, timeout=req_timeout)
                        it1 = d1[0] if isinstance(d1, list) and d1 else d1
                        df1 = _parse_batch_response([it1], [c], spec, needed_hours)
                        if len(df1):
                            frames_out.append(df1)
                        null_out.update(_null_hours_for_chip(c, s0, s1, df1))
                    except QuotaExceeded as qexc:
                        return {"idx": idx_b, "frames": frames_out, "nulls": null_out, "bad": bad_out, "errs": errs_out, "quota": str(qexc), "saw_429": True}
                    except Exception as exc1:
                        if "HTTP 400" in str(exc1):
                            bad_out.add(f"{c}|{s0}|{s1}")
                        errs_out.append(f"chip {c} ({s0}..{s1}) skipped: {exc1}")
                    if pause > 0:
                        time.sleep(pause)
                return {"idx": idx_b, "frames": frames_out, "nulls": null_out, "bad": bad_out, "errs": errs_out, "quota": None, "saw_429": saw_429}
            if "HTTP 400" in str(exc):
                for c in chips:
                    bad_out.add(f"{c}|{s0}|{s1}")
            errs_out.append(f"batch {idx_b} ({s0}..{s1}) skipped: {exc}")
            return {"idx": idx_b, "frames": frames_out, "nulls": null_out, "bad": bad_out, "errs": errs_out, "quota": None, "saw_429": saw_429}

    new_frames: list[pd.DataFrame] = []
    quota_hit = False
    quota_msg = ""
    consecutive_429 = 0
    n_err = 0

    def _consume(res: dict[str, Any], done_count: int) -> bool:
        nonlocal existing, new_frames, quota_hit, quota_msg, consecutive_429, n_err
        if res["frames"]:
            new_frames.extend(res["frames"])
        empty_hours.update(res["nulls"])
        bad_windows.update(res["bad"])
        for em in res["errs"]:
            n_err += 1
            if n_err <= 5:
                print(f"    {em}", flush=True)
        if res["quota"]:
            quota_hit = True
            quota_msg = res["quota"]
            return True
        if res["saw_429"]:
            consecutive_429 += 1
            if consecutive_429 >= 2:
                quota_hit = True
                quota_msg = f"repeated HTTP 429 at batch {res['idx']}/{len(batches)}"
                return True
        else:
            consecutive_429 = 0
        if done_count % CHECKPOINT_EVERY == 0 or done_count == len(batches):
            existing = _save_hour_backfill_state(
                cache_path, empty_path, bad_path, existing, new_frames, empty_hours, bad_windows,
            )
            new_frames = []
            print(f"    {mid:12s}: {done_count}/{len(batches)} batches saved ({len(existing):,} chip-hours)", flush=True)
        return False

    indexed_batches = [(i, s0, s1, ch) for i, (s0, s1, ch) in enumerate(batches, 1)]
    if eff_workers == 1:
        for item in indexed_batches:
            res = _fetch_one(item)
            if _consume(res, item[0]):
                break
            if pause > 0:
                time.sleep(pause)
    else:
        done_count = 0
        max_in_flight = eff_workers * 2
        it_b = iter(indexed_batches)
        in_flight = set()
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            for _ in range(min(max_in_flight, len(indexed_batches))):
                nxt = next(it_b, None)
                if nxt is not None:
                    in_flight.add(pool.submit(_fetch_one, nxt))
            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                stop_now = False
                for fut in done_futs:
                    done_count += 1
                    if _consume(fut.result(), done_count):
                        stop_now = True
                if stop_now:
                    for fut in in_flight:
                        fut.cancel()
                    break
                while len(in_flight) < max_in_flight:
                    nxt = next(it_b, None)
                    if nxt is None:
                        break
                    in_flight.add(pool.submit(_fetch_one, nxt))

    if new_frames or quota_hit or empty_hours or bad_windows:
        existing = _save_hour_backfill_state(
            cache_path, empty_path, bad_path, existing, new_frames, empty_hours, bad_windows,
        )
    if quota_hit:
        raise QuotaExceeded(f"Saved wind backfill progress for {mid} ({quota_msg}). Re-run after quota reset.")
    return existing


# ── Step 3: Vertical interpolation to each group's exact h_asl ───────────────

def interpolate_model_wind(g: pd.DataFrame, wx: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a model's (u, v) wind profile to each group's altitude h_asl (m ASL),
    matching scripts/wind_check.py (10 m, 100 m, and pressure levels > ground + 150 m)."""
    if not len(wx):
        return np.full(len(g), np.nan), np.full(len(g), np.nan)
    wx = wx.drop_duplicates(["chip_id", "hour"])
    m = g[["chip_id", "hour", "ground_m", "h_asl"]].merge(wx, on=["chip_id", "hour"], how="left")

    ground = m["ground_m"].to_numpy(float)
    H = [ground + 10.0, ground + 100.0]
    U = [m["u10"].to_numpy(float), m["u100"].to_numpy(float)]
    V = [m["v10"].to_numpy(float), m["v100"].to_numpy(float)]
    for p in LEVELS:
        z = m[f"z_{p}"].to_numpy(float)
        z = np.where(z > ground + 150.0, z, np.nan)
        H.append(z)
        U.append(m[f"u_{p}"].to_numpy(float))
        V.append(m[f"v_{p}"].to_numpy(float))

    H_mat, U_mat, V_mat = np.column_stack(H), np.column_stack(U), np.column_stack(V)
    h_asl = m["h_asl"].to_numpy(float)
    out_u = np.full(len(g), np.nan, dtype=np.float64)
    out_v = np.full(len(g), np.nan, dtype=np.float64)
    for i in range(len(g)):
        if math.isnan(h_asl[i]):
            continue
        ok = ~(np.isnan(H_mat[i]) | np.isnan(U_mat[i]) | np.isnan(V_mat[i]))
        if ok.sum() < 2:
            continue
        hh = H_mat[i][ok]
        order = np.argsort(hh)
        hh = hh[order]
        out_u[i] = float(np.interp(h_asl[i], hh, U_mat[i][ok][order]))
        out_v[i] = float(np.interp(h_asl[i], hh, V_mat[i][ok][order]))
    return out_u, out_v


# ── Step 4: Metrics & event-clustered bootstrap CIs ──────────────────────────

def wind_metrics(pu: np.ndarray, pv: np.ndarray, mu: np.ndarray, mv: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(pu) & np.isfinite(pv) & np.isfinite(mu) & np.isfinite(mv)
    if not ok.any():
        return {"groups": 0}
    pu, pv, mu, mv = pu[ok], pv[ok], mu[ok], mv[ok]
    err_sq = (pu - mu) ** 2 + (pv - mv) ** 2
    vec_err = np.sqrt(err_sq)
    pspd = np.hypot(pu, pv)
    mspd = np.hypot(mu, mv)
    pdir = (np.degrees(np.arctan2(-pu, -pv)) + 360.0) % 360.0
    mdir = (np.degrees(np.arctan2(-mu, -mv)) + 360.0) % 360.0
    derr = np.abs((pdir - mdir + 180.0) % 360.0 - 180.0)
    windy = mspd >= CALM_MS
    corr = float(np.corrcoef(pspd, mspd)[0, 1]) if len(pspd) > 2 and np.std(pspd) > 0 and np.std(mspd) > 0 else None
    return {
        "groups": int(len(vec_err)),
        "vector_rmse_ms": float(np.sqrt(np.mean(err_sq))),
        "vector_mae_ms": float(np.mean(vec_err)),
        "vector_median_ms": float(np.median(vec_err)),
        "speed_bias_ms": float(np.median(pspd - mspd)),
        "speed_corr": corr,
        "dir_error_deg": float(np.median(derr[windy])) if windy.any() else None,
        "dir_within_30": float(np.mean(derr[windy] <= 30.0)) if windy.any() else None,
    }


def cluster_bootstrap_ci(
    events: np.ndarray,
    values: np.ndarray,
    stat_fn,
    n_iter: int = BOOTSTRAP_ITERS,
    seed: int = 42,
) -> tuple[float, float]:
    """95% CI by resampling whole competitions (event_key clusters) with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(events, return_inverse=True)
    if len(uniq) < 3:
        v = float(stat_fn(values))
        return v, v
    by_ev = [values[inv == i] for i in range(len(uniq))]
    stats = np.empty(n_iter, dtype=np.float64)
    for b in range(n_iter):
        picks = rng.integers(0, len(uniq), size=len(uniq))
        sample = np.concatenate([by_ev[p] for p in picks])
        stats[b] = stat_fn(sample)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


# ── Step 5: Relative skill weights & leakage-free grouped CV ─────────────────

def _fit_relative_skill(df: pd.DataFrame, model_ids: list[str]) -> dict[str, tuple[float, int]]:
    """Return {model_id: (rel_rmse_vs_era5, n_groups)} on df.
    Dividing by ERA5 RMSE on the exact same rows normalizes differences in archive dates/sites."""
    pu, pv = df["pilot_u"].to_numpy(float), df["pilot_v"].to_numpy(float)
    eu, ev = df["model_u"].to_numpy(float), df["model_v"].to_numpy(float)
    era5_sq = (pu - eu) ** 2 + (pv - ev) ** 2
    out: dict[str, tuple[float, int]] = {}
    for mid in model_ids:
        u_col, v_col = f"{mid}_u", f"{mid}_v"
        if u_col not in df:
            continue
        mu, mv = df[u_col].to_numpy(float), df[v_col].to_numpy(float)
        ok = np.isfinite(pu) & np.isfinite(pv) & np.isfinite(mu) & np.isfinite(mv) & np.isfinite(era5_sq)
        n = int(ok.sum())
        if n < 5:
            continue
        m_rmse = float(np.sqrt(np.mean((pu[ok] - mu[ok]) ** 2 + (pv[ok] - mv[ok]) ** 2)))
        e_rmse = float(np.sqrt(np.mean(era5_sq[ok])))
        rel = m_rmse / max(e_rmse, 0.25)
        out[mid] = (rel, n)
    return out


def _skill_to_weights(rel_skills: dict[str, float], beta: float) -> dict[str, float]:
    """Convert relative RMSE map {model: rel_rmse} to normalized positive weights via softmax(-beta * rel)."""
    if not rel_skills:
        return {}
    vals = np.array(list(rel_skills.values()), dtype=np.float64)
    shifted = -beta * (vals - vals.min())
    raw = np.exp(np.clip(shifted, -20.0, 0.0))
    raw /= raw.sum()
    return {m: float(w) for m, w in zip(rel_skills.keys(), raw)}


def fit_hierarchy(train_df: pd.DataFrame, model_ids: list[str], beta: float, shrink_k: float = SHRINKAGE_K) -> dict[str, Any]:
    """Fit global, regional, and site-shrunk weights strictly on train_df."""
    g_raw = _fit_relative_skill(train_df, model_ids)
    # Neutral fallback (median relative RMSE) for models with too few historical observations.
    default_rel = float(np.median([v[0] for v in g_raw.values()])) if g_raw else 1.2
    global_rel = {mid: g_raw[mid][0] if mid in g_raw else default_rel for mid in model_ids}
    global_w = _skill_to_weights(global_rel, beta)

    region_rel: dict[str, dict[str, float]] = {}
    region_w: dict[str, dict[str, float]] = {}
    for reg, grp in train_df.groupby("region"):
        r_raw = _fit_relative_skill(grp, model_ids)
        shrunk = {}
        for mid in model_ids:
            if mid in r_raw:
                rel_r, n_r = r_raw[mid]
                shrunk[mid] = (n_r * rel_r + shrink_k * global_rel[mid]) / (n_r + shrink_k)
            else:
                shrunk[mid] = global_rel[mid]
        region_rel[str(reg)] = shrunk
        region_w[str(reg)] = _skill_to_weights(shrunk, beta)

    site_w: dict[str, dict[str, Any]] = {}
    for sid, grp in train_df.groupby("site_id"):
        n_ev = int(grp["event_key"].nunique())
        if len(grp) < 10 or n_ev < 2:
            continue
        reg = str(grp["region"].iloc[0])
        parent_rel = region_rel.get(reg, global_rel)
        s_raw = _fit_relative_skill(grp, model_ids)
        if not s_raw:
            continue
        shrunk = {}
        for mid in model_ids:
            if mid in s_raw:
                rel_s, n_s = s_raw[mid]
                shrunk[mid] = (n_s * rel_s + shrink_k * parent_rel[mid]) / (n_s + shrink_k)
            else:
                shrunk[mid] = parent_rel[mid]
        site_w[str(sid)] = {
            "weights": {k: round(v, 4) for k, v in _skill_to_weights(shrunk, beta).items()},
            "n_groups": int(len(grp)),
            "n_events": n_ev,
            "region": reg,
        }

    return {
        "beta": beta,
        "shrinkage_k": shrink_k,
        "global_rel_rmse": {k: round(v, 4) for k, v in global_rel.items()},
        "global": {k: round(v, 4) for k, v in global_w.items()},
        "by_region": {r: {k: round(v, 4) for k, v in wm.items()} for r, wm in region_w.items()},
        "by_site": site_w,
    }


def predict_blend_uv(df: pd.DataFrame, model_ids: list[str], mode: str, weights_spec: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Combine available model wind vectors row by row under the chosen blend strategy."""
    u_cols = [f"{m}_u" for m in model_ids if f"{m}_u" in df]
    v_cols = [f"{m}_v" for m in model_ids if f"{m}_v" in df]
    active_ids = [m for m in model_ids if f"{m}_u" in df]
    U = df[u_cols].to_numpy(float)
    V = df[v_cols].to_numpy(float)
    valid = np.isfinite(U) & np.isfinite(V)

    if mode == "equal_mean":
        cnt = valid.sum(axis=1)
        out_u = np.where(cnt > 0, np.where(valid, U, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        out_v = np.where(cnt > 0, np.where(valid, V, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan)
        return out_u, out_v

    if mode == "median":
        with np.errstate(all="ignore"):
            return np.nanmedian(U, axis=1), np.nanmedian(V, axis=1)

    assert weights_spec is not None
    n = len(df)
    W = np.zeros_like(U)
    g_w = weights_spec["global"]
    r_w = weights_spec["by_region"]
    s_w = weights_spec["by_site"]
    regs = df["region"].astype(str).to_numpy()
    sids = df["site_id"].astype(str).to_numpy()

    for i in range(n):
        if mode == "site_weighted" and sids[i] in s_w:
            wm = s_w[sids[i]]["weights"]
        elif mode in ("region_weighted", "site_weighted") and regs[i] in r_w:
            wm = r_w[regs[i]]
        else:
            wm = g_w
        for j, mid in enumerate(active_ids):
            if valid[i, j]:
                W[i, j] = wm.get(mid, 0.0)

    w_sum = W.sum(axis=1)
    out_u = np.where(w_sum > 0, (np.where(valid, U, 0.0) * W).sum(axis=1) / np.maximum(w_sum, 1e-9), np.nan)
    out_v = np.where(w_sum > 0, (np.where(valid, V, 0.0) * W).sum(axis=1) / np.maximum(w_sum, 1e-9), np.nan)
    return out_u, out_v


def run_grouped_cv(df: pd.DataFrame, model_ids: list[str], k_folds: int = 5) -> dict[str, Any]:
    """5-fold grouped CV by competition (event_key) comparing unweighted vs weighted blends."""
    # Keep rows with at least 2 forecast models available so blending is meaningful.
    u_cols = [f"{m}_u" for m in model_ids if f"{m}_u" in df]
    d = df[df["band"].isin(WEIGHT_BANDS)].copy()
    d = d[d[u_cols].notna().sum(axis=1) >= 2].reset_index(drop=True)
    n_events = int(d["event_key"].nunique())
    if n_events < 3 or len(d) < 20:
        return {"error": f"too few matched events ({n_events}) or groups ({len(d)}) for grouped CV"}

    n_splits = min(k_folds, n_events)
    gkf = GroupKFold(n_splits=n_splits)
    betas = [1.0, 2.0, 4.0, 6.0, 8.0]

    # Select best global temperature beta strictly inside each training fold.
    oof: dict[str, tuple[np.ndarray, np.ndarray]] = {
        name: (np.full(len(d), np.nan), np.full(len(d), np.nan))
        for name in ("best_single", "equal_mean", "median", "global_weighted", "region_weighted", "site_weighted")
    }
    chosen_betas: list[float] = []

    for tr_idx, te_idx in gkf.split(d, groups=d["event_key"]):
        tr, te = d.iloc[tr_idx], d.iloc[te_idx]
        # Pick best single full-coverage model on train fold (lowest relative RMSE with >= 80% coverage,
        # falling back to >= 20% coverage if archives are sparse).
        tr_rel = _fit_relative_skill(tr, model_ids)
        eligible = {m: v[0] for m, v in tr_rel.items() if v[1] >= 0.8 * len(tr)}
        if not eligible:
            eligible = {m: v[0] for m, v in tr_rel.items() if v[1] >= 0.2 * len(tr)}
        best_mid = min(eligible, key=eligible.get) if eligible else model_ids[0]
        oof["best_single"][0][te_idx] = te[f"{best_mid}_u"].to_numpy(float)
        oof["best_single"][1][te_idx] = te[f"{best_mid}_v"].to_numpy(float)

        # Tune beta on inner 3-fold split of train fold (zero test-fold leakage).
        inner_events = int(tr["event_key"].nunique())
        best_beta = 4.0
        if inner_events >= 3:
            inner_gkf = GroupKFold(n_splits=min(3, inner_events))
            best_inner = float("inf")
            for b in betas:
                errs = []
                for itr, iva in inner_gkf.split(tr, groups=tr["event_key"]):
                    spec_in = fit_hierarchy(tr.iloc[itr], model_ids, beta=b)
                    va = tr.iloc[iva]
                    bu, bv = predict_blend_uv(va, model_ids, "global_weighted", spec_in)
                    sq = (va["pilot_u"].to_numpy(float) - bu) ** 2 + (va["pilot_v"].to_numpy(float) - bv) ** 2
                    errs.append(sq[np.isfinite(sq)])
                if errs:
                    rmse = float(np.sqrt(np.mean(np.concatenate(errs))))
                    if rmse < best_inner:
                        best_inner, best_beta = rmse, b
        chosen_betas.append(best_beta)

        spec = fit_hierarchy(tr, model_ids, beta=best_beta)
        for mode in ("equal_mean", "median", "global_weighted", "region_weighted", "site_weighted"):
            pu_hat, pv_hat = predict_blend_uv(te, model_ids, mode, spec)
            oof[mode][0][te_idx] = pu_hat
            oof[mode][1][te_idx] = pv_hat

    pu, pv = d["pilot_u"].to_numpy(float), d["pilot_v"].to_numpy(float)
    evs = d["event_key"].astype(str).to_numpy()
    results: dict[str, Any] = {
        "n_groups": int(len(d)),
        "n_events": n_events,
        "n_sites": int(d["site_id"].nunique()),
        "n_folds": n_splits,
        "chosen_betas": chosen_betas,
        "median_beta": float(np.median(chosen_betas)),
        "strategies": {},
    }

    eq_sq = (pu - oof["equal_mean"][0]) ** 2 + (pv - oof["equal_mean"][1]) ** 2
    for name, (mu, mv) in oof.items():
        m = wind_metrics(pu, pv, mu, mv)
        sq = (pu - mu) ** 2 + (pv - mv) ** 2
        ok = np.isfinite(sq)
        if not ok.any():
            results["strategies"][name] = m
            continue
        lo, hi = cluster_bootstrap_ci(evs[ok], sq[ok], lambda x: float(np.sqrt(np.mean(x))))
        m["vector_rmse_ci95"] = [round(lo, 3), round(hi, 3)]
        if name != "equal_mean":
            both = ok & np.isfinite(eq_sq)
            if both.any():
                diff_lo, diff_hi = cluster_bootstrap_ci(
                    evs[both],
                    np.column_stack([sq[both], eq_sq[both]]),
                    lambda x: float(np.sqrt(np.mean(x[:, 0])) - np.sqrt(np.mean(x[:, 1]))),
                )
                delta = float(np.sqrt(np.mean(sq[both]))) - float(np.sqrt(np.mean(eq_sq[both])))
                m["delta_rmse_vs_equal_ms"] = round(delta, 4)
                m["delta_rmse_ci95"] = [round(diff_lo, 4), round(diff_hi, 4)]
        results["strategies"][name] = m

    # ERA5 reanalysis reference on the exact same CV groups
    eu, ev = d["model_u"].to_numpy(float), d["model_v"].to_numpy(float)
    era_m = wind_metrics(pu, pv, eu, ev)
    era_sq = (pu - eu) ** 2 + (pv - ev) ** 2
    era_ok = np.isfinite(era_sq)
    if era_ok.any():
        lo, hi = cluster_bootstrap_ci(evs[era_ok], era_sq[era_ok], lambda x: float(np.sqrt(np.mean(x))))
        era_m["vector_rmse_ci95"] = [round(lo, 3), round(hi, 3)]
    results["strategies"]["era5_reanalysis"] = era_m
    return results


# ── Main CLI ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, help="database folder (e.g. /content/drive/MyDrive/IGCS/database)")
    parser.add_argument("--out", type=Path, help="output folder (default DB/models/forecast_wind_weights)")
    parser.add_argument("--from-year", type=int, default=2022, help="earliest year to query (default 2022)")
    parser.add_argument("--models", type=str, default="all", help="comma-separated model ids or 'all'")
    parser.add_argument("--api-url", type=str, default=HIST_FORECAST_URL, help=f"forecast API endpoint (default {HIST_FORECAST_URL})")
    parser.add_argument("--timeout", type=float, default=None, help="HTTP timeout in seconds (default 35 remote, 120 local)")
    parser.add_argument("--batch-chips", type=int, default=BATCH_CHIPS, help=f"chips per multi-coordinate request (default {BATCH_CHIPS})")
    parser.add_argument("--pause", type=float, default=None, help="seconds between requests (default 0.4 remote, 0.0 local)")
    parser.add_argument("--max-sites", type=int, default=None, help="limit to top N sites by group count (smoke test)")
    parser.add_argument("--min-chip-groups", type=int, default=1, help="drop chips with fewer than N groups (default 1)")
    parser.add_argument("--download-only", action="store_true", help="only download/update caches for --models; skip scoring")
    parser.add_argument("--skip-download", action="store_true", help="score using already cached parquets only")
    args = parser.parse_args()
    local_api = is_local_api_url(args.api_url)
    pause_s = float(args.pause) if args.pause is not None else (0.0 if local_api else 0.4)

    out = args.out or (args.db / "models" / "forecast_wind_weights")
    cache_dir = args.db / "weather" / "hist_forecast"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    selected = MODELS if args.models == "all" else [MODEL_BY_ID[m.strip()] for m in args.models.split(",") if m.strip() in MODEL_BY_ID]
    if not selected:
        raise SystemExit(f"No valid models in --models={args.models!r}. Valid: {list(MODEL_BY_ID)}")

    g = load_groups(args.db, from_year=args.from_year, max_sites=args.max_sites, min_chip_groups=args.min_chip_groups)
    print(
        f"Loaded {len(g):,} wind groups since {args.from_year} across {g['site_id'].nunique()} sites "
        f"and {g['event_key'].nunique()} competitions "
        f"(free air: {(g['band'] == 'free air').sum():,}, middle: {(g['band'] == 'middle').sum():,}, "
        f"near ground: {(g['band'] == 'near the ground').sum():,})",
        flush=True,
    )

    # 1. Download (resumable) and interpolate each model to each group's exact altitude.
    model_tables: dict[str, pd.DataFrame] = {}
    quota_stopped = False
    for spec in selected:
        mid = spec["id"]
        cache_p = cache_dir / f"{mid}.parquet"
        if args.skip_download or quota_stopped:
            wx = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=CACHE_COLS)
            if len(wx):
                wx["hour"] = pd.to_datetime(wx["hour"]).astype("datetime64[ns]")
        else:
            try:
                wx = download_model_history(
                    g, spec, cache_dir, pause=pause_s,
                    api_url=args.api_url, timeout=args.timeout, batch_chips=args.batch_chips,
                )
            except QuotaExceeded as exc:
                print(
                    f"\n[PAUSED] {exc}\n"
                    f"         All downloaded batches are saved in {cache_dir}.\n"
                    + (
                        "         Re-run this cell once Open-Meteo's hourly/daily quota resets.\n"
                        if args.download_only
                        else "         Scoring models cached so far; re-run later to finish remaining batches.\n"
                    ),
                    flush=True,
                )
                quota_stopped = True
                wx = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=CACHE_COLS)
                if len(wx):
                    wx["hour"] = pd.to_datetime(wx["hour"]).astype("datetime64[ns]")
        model_tables[mid] = wx
        if args.download_only:
            continue
        u, v = interpolate_model_wind(g, wx)
        g[f"{mid}_u"] = u.astype(np.float32)
        g[f"{mid}_v"] = v.astype(np.float32)
        g[f"{mid}_err"] = np.hypot(g["pilot_u"] - u, g["pilot_v"] - v).astype(np.float32)

    if args.download_only:
        print("\nCache summary:")
        for spec in selected:
            mid = spec["id"]
            wx = model_tables[mid]
            print(f"  {mid:12s}: {len(wx):,} cached chip-hours" + (" (paused at quota)" if quota_stopped else " (done)"))
        return

    g.to_parquet(out / "matched_groups.parquet", index=False)

    # 2. Per-model scores by height band (paired with ERA5 on the exact same rows).
    score_rows = []
    pu_all, pv_all = g["pilot_u"].to_numpy(float), g["pilot_v"].to_numpy(float)
    eu_all, ev_all = g["model_u"].to_numpy(float), g["model_v"].to_numpy(float)
    band_defs = [("near the ground", ["near the ground"]), ("middle", ["middle"]), ("free air", ["free air"]), ("free+middle", list(WEIGHT_BANDS))]
    active_ids = [s["id"] for s in selected if g[f"{s['id']}_u"].notna().any()]
    if not active_ids:
        print("\nNo cached historical forecast rows matched any wind groups yet. Re-run when API quota resets.")
        return

    for spec in selected:
        mid = spec["id"]
        mu_all, mv_all = g[f"{mid}_u"].to_numpy(float), g[f"{mid}_v"].to_numpy(float)
        for bname, blist in band_defs:
            mask = g["band"].isin(blist).to_numpy() & np.isfinite(mu_all) & np.isfinite(mv_all)
            if not mask.any():
                continue
            sub = g[mask]
            m = wind_metrics(pu_all[mask], pv_all[mask], mu_all[mask], mv_all[mask])
            e = wind_metrics(pu_all[mask], pv_all[mask], eu_all[mask], ev_all[mask])
            score_rows.append({
                "model": mid,
                "name": spec["name"],
                "region": spec["region"],
                "band": bname,
                "events": int(sub["event_key"].nunique()),
                "sites": int(sub["site_id"].nunique()),
                "first_date": str(sub["date"].min()),
                "last_date": str(sub["date"].max()),
                **m,
                "era5_rmse_ms": e.get("vector_rmse_ms"),
                "era5_median_ms": e.get("vector_median_ms"),
                "rel_rmse_vs_era5": m["vector_rmse_ms"] / max(e["vector_rmse_ms"], 0.25) if e.get("vector_rmse_ms") else None,
            })

    scores_df = pd.DataFrame(score_rows)
    scores_df.to_csv(out / "model_scores.csv", index=False)

    print("\n=== Model accuracy vs IGC pilot winds (free air + middle, paired with ERA5 on same rows) ===")
    fm = scores_df[scores_df["band"] == "free+middle"].sort_values("rel_rmse_vs_era5")
    if len(fm):
        cols = ["model", "groups", "events", "first_date", "vector_rmse_ms", "vector_median_ms", "era5_rmse_ms", "rel_rmse_vs_era5", "dir_error_deg", "dir_within_30"]
        print(fm[cols].round(3).to_string(index=False))

    # 3. Head-to-head on common global intersection with event-cluster bootstrap 95% CIs.
    common_summary: dict[str, Any] = {}
    core_present = [m for m in CORE_GLOBALS if m in active_ids]
    if len(core_present) >= 2:
        d_fm = g[g["band"].isin(WEIGHT_BANDS)].copy()
        common_mask = np.ones(len(d_fm), dtype=bool)
        for m in core_present:
            common_mask &= d_fm[f"{m}_u"].notna().to_numpy()
        dc = d_fm[common_mask]
        if len(dc) >= 20:
            pu_c, pv_c = dc["pilot_u"].to_numpy(float), dc["pilot_v"].to_numpy(float)
            evs_c = dc["event_key"].astype(str).to_numpy()
            print(f"\n=== Common intersection of {core_present} (free+middle: {len(dc):,} groups, {dc['event_key'].nunique()} events) ===")
            c_rows = []
            for m in [*core_present, "era5"]:
                mu = dc["model_u"].to_numpy(float) if m == "era5" else dc[f"{m}_u"].to_numpy(float)
                mv = dc["model_v"].to_numpy(float) if m == "era5" else dc[f"{m}_v"].to_numpy(float)
                met = wind_metrics(pu_c, pv_c, mu, mv)
                sq = (pu_c - mu) ** 2 + (pv_c - mv) ** 2
                lo, hi = cluster_bootstrap_ci(evs_c, sq, lambda x: float(np.sqrt(np.mean(x))))
                met["rmse_ci95"] = [round(lo, 3), round(hi, 3)]
                common_summary[m] = met
                c_rows.append({"model": m, "rmse": round(met["vector_rmse_ms"], 3), "ci95": f"[{lo:.2f}, {hi:.2f}]",
                               "median": round(met["vector_median_ms"], 3), "dir_deg": round(met["dir_error_deg"], 1) if met["dir_error_deg"] else None,
                               "within_30": f"{met['dir_within_30']:.1%}" if met["dir_within_30"] else "-"})
            print(pd.DataFrame(c_rows).to_string(index=False))

    # 4. Per-site breakdown (free+middle)
    site_rows = []
    d_fm = g[g["band"].isin(WEIGHT_BANDS)]
    for (sid, sname, country, reg), grp in d_fm.groupby(["site_id", "name", "country", "region"], dropna=False):
        for mid in active_ids:
            ok = grp[f"{mid}_u"].notna().to_numpy()
            if ok.sum() < 10:
                continue
            sub = grp[ok]
            m = wind_metrics(sub["pilot_u"].to_numpy(float), sub["pilot_v"].to_numpy(float),
                             sub[f"{mid}_u"].to_numpy(float), sub[f"{mid}_v"].to_numpy(float))
            site_rows.append({"site_id": sid, "name": sname, "country": country, "region": reg,
                              "model": mid, "events": int(sub["event_key"].nunique()), **m})
    by_site_cols = [
        "site_id", "name", "country", "region", "model", "events", "groups",
        "vector_rmse_ms", "vector_mae_ms", "vector_median_ms", "speed_bias_ms",
        "speed_corr", "dir_error_deg", "dir_within_30",
    ]
    by_site_df = pd.DataFrame(site_rows) if site_rows else pd.DataFrame(columns=by_site_cols)
    by_site_df.to_csv(out / "by_site.csv", index=False)

    # 5. Grouped 5-fold CV by competition (event_key) for blend strategies
    cv_res = run_grouped_cv(g, active_ids, k_folds=5)
    cv_res["common_global"] = common_summary
    cv_res["incomplete_download"] = quota_stopped
    (out / "cv_comparison.json").write_text(json.dumps(cv_res, indent=2), encoding="utf-8")

    print("\n=== Grouped 5-fold CV (competitions held out, free+middle) ===")
    if "strategies" in cv_res:
        srows = []
        for name, met in cv_res["strategies"].items():
            if not met.get("groups"):
                continue
            srows.append({
                "strategy": name,
                "rmse_ms": round(met["vector_rmse_ms"], 3),
                "ci95": met.get("vector_rmse_ci95"),
                "delta_vs_equal": met.get("delta_rmse_vs_equal_ms"),
                "median_ms": round(met["vector_median_ms"], 3),
                "dir_deg": round(met["dir_error_deg"], 1) if met.get("dir_error_deg") else None,
                "within_30": f"{met['dir_within_30']:.1%}" if met.get("dir_within_30") else "-",
            })
        print(pd.DataFrame(srows).to_string(index=False))
    else:
        print(" ", cv_res)

    # 6. Final fit of empirical weights on all events using CV-selected beta, export JSON
    best_beta = float(cv_res.get("median_beta", 4.0))
    final_weights = fit_hierarchy(d_fm, active_ids, beta=best_beta, shrink_k=SHRINKAGE_K)
    payload = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "from_year": args.from_year,
        "bands_used": list(WEIGHT_BANDS),
        "incomplete_download": quota_stopped,
        "n_groups": int(len(d_fm)),
        "n_events": int(d_fm["event_key"].nunique()),
        "n_sites": int(d_fm["site_id"].nunique()),
        **final_weights,
        "cv_summary": {
            k: {m: v for m, v in met.items() if m in ("vector_rmse_ms", "vector_median_ms", "dir_error_deg", "dir_within_30", "delta_rmse_vs_equal_ms", "delta_rmse_ci95")}
            for k, met in cv_res.get("strategies", {}).items()
        },
    }
    weights_txt = json.dumps(payload, indent=2)
    (out / "forecast_weights.json").write_text(weights_txt, encoding="utf-8")
    web_dir = args.db / "web_data"
    published_web = False
    if web_dir.exists() and not quota_stopped:
        (web_dir / "forecast_weights.json").write_text(weights_txt, encoding="utf-8")
        published_web = True

    print("\nFinal global weights (relative wind skill vs IGC thermals):")
    for mid, w in sorted(payload["global"].items(), key=lambda kv: -kv[1]):
        rel = payload["global_rel_rmse"].get(mid)
        print(f"  {mid:12s}: weight={w:.3f}  (rel RMSE vs ERA5={rel:.3f})")
    msg = f"\nSaved outputs to {out}"
    if published_web:
        msg += f" and {web_dir / 'forecast_weights.json'}"
    elif quota_stopped:
        msg += " (did not overwrite web_data/forecast_weights.json because download paused at daily quota)"
    print(msg)


if __name__ == "__main__":
    main()
