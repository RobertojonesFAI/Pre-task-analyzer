"""Live CIVL Comps (`civlcomps.org`) competition catalog, participant roster parser, and
anonymous pilot Elo field builder for Pre-task Analyzer.

Privacy contract:
  - Plain-text pilot names parsed from public `civlcomps.org` participant tables are hashed in
    memory (`SHA-256(normalized_name:country)[:16]`) for fallback matching when a pilot lacks a
    CIVL ID link, and immediately discarded. Names are never stored on disk, logged, or returned
    by any API endpoint.
"""

from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import json
import math
import re
import time
import unicodedata
from typing import Any
from urllib.parse import urlparse
import urllib.request

import numpy as np
import pandas as pd

from pta import route_weather as RW
from scripts import gliders as GL

CIVL_HOST = "civlcomps.org"
EVENTS_URL = "https://civlcomps.org/events"
USER_AGENT = "Pre-task-Analyzer/2.0 (+https://pta.xcmeteo.com)"

EVENTS_CACHE_TTL_S = 6 * 3600.0
ROSTER_CACHE_TTL_S = 2 * 3600.0

_EVENTS_CACHE: dict[str, Any] = {"fetched_at": 0.0, "events": []}
_ROSTER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

GLIDER_ORD = {"CCC": 5.0, "EN-D": 4.0, "EN-C": 3.0, "EN-B": 2.0, "EN-A": 1.0}

# Fallback priors used when `api_bundle.json` predates `field_priors` export.
DEFAULT_FIELD_PRIORS: dict[str, Any] = {
    "by_class": {
        "CCC": {"rating": 1930.0, "prev_goal_rate": 0.61, "prev_speed_ratio": 0.90, "harness_code": 2.0},
        "EN-D": {"rating": 1730.0, "prev_goal_rate": 0.46, "prev_speed_ratio": 0.84, "harness_code": 1.5},
        "EN-C": {"rating": 1545.0, "prev_goal_rate": 0.35, "prev_speed_ratio": 0.78, "harness_code": 1.0},
        "EN-B": {"rating": 1390.0, "prev_goal_rate": 0.19, "prev_speed_ratio": 0.70, "harness_code": 1.0},
        "EN-A": {"rating": 1280.0, "prev_goal_rate": 0.08, "prev_speed_ratio": 0.62, "harness_code": 0.0},
    },
    "wprs_to_elo": {
        "rank": [1, 10, 30, 80, 200, 500, 1000, 2000, 4000, 8000],
        "elo": [2280.0, 2140.0, 2040.0, 1940.0, 1825.0, 1700.0, 1595.0, 1495.0, 1405.0, 1320.0],
    },
    "glider_classes": {},
    "presets": {
        "pwc": {
            "id": "pwc",
            "label": "PWC / World Cup",
            "launched": 125,
            "rating_mean": 1995.0,
            "rating_std": 125.0,
            "class_shares": {"CCC": 0.92, "EN-D": 0.08, "EN-C": 0.0, "EN-B": 0.0, "EN-A": 0.0},
        },
        "cat1": {
            "id": "cat1",
            "label": "FAI Cat 1 / Nationals",
            "launched": 115,
            "rating_mean": 1820.0,
            "rating_std": 190.0,
            "class_shares": {"CCC": 0.58, "EN-D": 0.30, "EN-C": 0.10, "EN-B": 0.02, "EN-A": 0.0},
        },
        "cat2_open": {
            "id": "cat2_open",
            "label": "FAI Cat 2 Open",
            "launched": 78,
            "rating_mean": 1625.0,
            "rating_std": 185.0,
            "class_shares": {"CCC": 0.18, "EN-D": 0.36, "EN-C": 0.34, "EN-B": 0.12, "EN-A": 0.0},
        },
        "sport_enc": {
            "id": "sport_enc",
            "label": "Sport / Serial (EN-C & EN-B)",
            "launched": 52,
            "rating_mean": 1490.0,
            "rating_std": 140.0,
            "class_shares": {"CCC": 0.0, "EN-D": 0.10, "EN-C": 0.58, "EN-B": 0.30, "EN-A": 0.02},
        },
    },
}

_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{2,120}$")
_PROFILE_ID_RE = re.compile(r"(?:profile_id=|/pilot/)(\d+)")
_CANCELLED_STATUSES = {"cancelled", "canceled", "withdrawn", "rejected", "deleted", "declined", "disqualified"}


# ── Anonymous Pilot Identity Hashing & Equipment Classification ──────────────

def normalize_pilot_name(name: Any) -> str:
    """Fold accents, punctuation, and case into a canonical token-sorted name string."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    toks = sorted(re.findall(r"[a-z]+", s))
    return " ".join(toks)


def hash_pilot_identity(name: Any, nat: Any = "") -> str:
    """One-way 16-hex SHA-256 hash of `(normalized_name, IOC_country)` — never stores plain names."""
    nn = normalize_pilot_name(name)
    if not nn:
        return ""
    cc = re.sub(r"[^A-Z]", "", str(nat or "").upper())[:3]
    return hashlib.sha256(f"{nn}:{cc}".encode("utf-8")).hexdigest()[:16]


def classify_harness_code(harness_str: Any, glider_str: Any = "") -> float:
    """Map harness string (or glider/harness combo) to numeric aerodynamic code (0/1/2)."""
    raw = str(harness_str or "").strip()
    if not raw and isinstance(glider_str, str):
        raw = GL.harness_key(glider_str)
    if not raw:
        return 0.0
    k = raw.lower()
    if any(tok in k for tok in ("sub", "fairing", "xr", "xrated", "genierace", "enzo", "diva", "race", "comp")):
        return 2.0
    return 1.0


def classify_glider_class(
    glider_str: Any,
    glider_classes: dict[str, str] | None = None,
    default: str | None = "EN-C",
) -> str | None:
    """Classify a raw glider name (`Ozone Zeno 2`, `Gin Boomerang 12`, etc.) into `CCC`..`EN-A`.

    Returns `default` (`"EN-C"` by default, or `None` when callers want to fall back to historical
    `usual_glider_class` / Elo prior) when the string is empty or manufacturer-only (e.g. `"Ozone"`).
    """
    if not isinstance(glider_str, str) or not glider_str.strip():
        return default
    # Check explicit class tags in string first (e.g. "CCC", "EN-D", "EN-C")
    up = glider_str.upper()
    if "CCC" in up:
        return "CCC"
    if re.search(r"\bEN[-\s]?D\b", up):
        return "EN-D"
    if re.search(r"\bEN[-\s]?C\b", up):
        return "EN-C"
    if re.search(r"\bEN[-\s]?B\b", up):
        return "EN-B"
    if re.search(r"\bEN[-\s]?A\b", up):
        return "EN-A"

    gk = GL.key(glider_str)
    if gk:
        if glider_classes and gk in glider_classes:
            return glider_classes[gk]
        fam = GL.family(gk)
        if glider_classes and fam in glider_classes:
            return glider_classes[fam]
        cur = GL.CURATED.get(fam) or GL.CURATED.get(gk)
        if cur:
            return cur
        # Common modern competition / XC wings (including frequent CIVL Comps spellings)
        extra_curated = {
            "enzo": "CCC", "boom": "CCC", "boomerang": "CCC", "xone": "CCC", "icepeak": "CCC",
            "iceapeak": "CCC", "evox": "CCC", "guru": "CCC", "magus": "CCC",
            "zeno": "EN-D", "meru": "EN-D", "zeolite": "EN-D", "trango": "EN-D", "diva": "EN-D",
            "klimber": "EN-D", "spectre": "EN-D", "leopard": "EN-D", "sublim": "EN-D",
            "vortex": "EN-D", "omega": "EN-D", "peak": "EN-D", "king": "EN-D", "poison": "EN-D",
            "hero": "EN-D", "xalps": "EN-D",
            "photon": "EN-C", "lyght": "EN-C", "volt": "EN-C", "bonanza": "EN-C", "cure": "EN-C",
            "artik": "EN-C", "savage": "EN-C", "mint": "EN-C", "codex": "EN-C", "alpina": "EN-C",
            "delta": "EN-C", "gto": "EN-C", "camino": "EN-C", "sigma": "EN-C", "verve": "EN-C",
            "lynx": "EN-C", "queen": "EN-C", "spice": "EN-C", "scirocco": "EN-C", "fantom": "EN-C",
            "swift": "EN-B", "explorer": "EN-B", "ikuma": "EN-B", "rook": "EN-B", "chili": "EN-B",
            "maestro": "EN-B", "step": "EN-B", "base": "EN-B", "rush": "EN-B", "geo": "EN-B",
            "mentor": "EN-B", "iota": "EN-B", "epsilon": "EN-B", "calypso": "EN-B", "hook": "EN-B",
            "apollo": "EN-B", "appolo": "EN-B", "summit": "EN-B", "cumeo": "EN-B", "nyos": "EN-B",
            "knight": "EN-B", "tequila": "EN-B", "arriba": "EN-B", "buzz": "EN-B",
            "moxie": "EN-A", "alpha": "EN-A", "koyot": "EN-A", "mojo": "EN-A", "bolero": "EN-A",
        }
        for tok, cls in extra_curated.items():
            if gk.startswith(tok) or fam.startswith(tok) or tok in gk:
                return cls
    return default


def _infer_glider_class_from_elo(rating: float, harness_code: float = 1.0) -> str:
    """Fallback wing-class inference when an event strips wing models down to brand-only strings."""
    if rating >= 1860.0 or (rating >= 1790.0 and harness_code >= 2.0):
        return "CCC"
    if rating >= 1660.0:
        return "EN-D"
    if rating >= 1460.0:
        return "EN-C"
    return "EN-B"


def wprs_rank_to_elo(rank: float | int | None, wprs_curve: dict[str, list[float]] | None = None) -> float | None:
    """Convert a live FAI WPRS world rank (`1..10000`) to an estimated Elo via log-rank interpolation."""
    if rank is None:
        return None
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(r) or r < 1.0:
        return None
    curve = wprs_curve or DEFAULT_FIELD_PRIORS["wprs_to_elo"]
    ranks = np.asarray(curve.get("rank") or DEFAULT_FIELD_PRIORS["wprs_to_elo"]["rank"], dtype=np.float64)
    elos = np.asarray(curve.get("elo") or DEFAULT_FIELD_PRIORS["wprs_to_elo"]["elo"], dtype=np.float64)
    if len(ranks) < 2 or len(ranks) != len(elos):
        return None
    return float(np.interp(math.log10(r), np.log10(ranks), elos))


# ── Safe URL Normalization & HTTP Fetching ───────────────────────────────────

def normalize_event_slug(slug_or_url: str) -> str:
    """Validate and extract the CIVL Comps event slug, rejecting arbitrary non-CIVL URLs."""
    raw = str(slug_or_url or "").strip()
    if not raw:
        raise ValueError("CIVL Comps event slug or URL is required")
    if "://" in raw or raw.lower().startswith("civlcomps.org"):
        url = raw if "://" in raw else f"https://{raw}"
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host not in (CIVL_HOST, f"www.{CIVL_HOST}"):
            raise ValueError(f"Only {CIVL_HOST} event URLs are allowed")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2 or parts[0].lower() != "event":
            raise ValueError("Expected URL like https://civlcomps.org/event/<slug>")
        slug = parts[1]
    else:
        if "/" in raw or "\\" in raw:
            raise ValueError(f"Invalid CIVL Comps event slug: {raw!r}")
        slug = raw
    if ".." in slug or slug.startswith(".") or not _SLUG_RE.match(slug):
        raise ValueError(f"Invalid CIVL Comps event slug: {slug!r}")
    return slug


def _http_get_text(url: str, headers: dict[str, str] | None = None, timeout_s: float = 15.0) -> str:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


# ── Event Catalog (`civlcomps.org/events`) ───────────────────────────────────

def _parse_event_item(item: dict[str, Any]) -> dict[str, Any] | None:
    link = str(item.get("eventLink") or "").strip()
    if not link:
        return None
    try:
        slug = normalize_event_slug(link)
    except ValueError:
        return None
    lat_v = item.get("latitude")
    lon_v = item.get("longitude")
    try:
        lat = float(lat_v) if lat_v not in (None, "") else None
        lon = float(lon_v) if lon_v not in (None, "") else None
        if lat is not None and not math.isfinite(lat):
            lat = None
        if lon is not None and not math.isfinite(lon):
            lon = None
    except (TypeError, ValueError):
        lat, lon = None, None
    try:
        n_part = int(item.get("participantsCount") or 0)
    except (TypeError, ValueError):
        n_part = 0
    return {
        "id": item.get("id"),
        "slug": slug,
        "title": str(item.get("eventTitle") or slug).strip(),
        "url": f"https://{CIVL_HOST}/event/{slug}",
        "discipline": str(item.get("primaryDiscipline") or "").strip(),
        "fai_category": str(item.get("faiCategory") or item.get("faiSanctioning") or "").strip(),
        "date_from": str(item.get("dateFrom") or "").strip(),
        "date_to": str(item.get("dateTo") or "").strip(),
        "start": str(item.get("start") or "")[:10],
        "end": str(item.get("end") or "")[:10],
        "country": str(item.get("countryIso3") or "").upper(),
        "city": str(item.get("cityTitle") or "").strip(),
        "lat": lat,
        "lon": lon,
        "participants_count": n_part,
    }


def list_pg_events(
    near_lat: float | None = None,
    near_lon: float | None = None,
    max_pages: int = 3,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch and cache active/upcoming `paragliding-xc` events from `civlcomps.org/events`."""
    now = time.time()
    if force_refresh or not _EVENTS_CACHE["events"] or (now - float(_EVENTS_CACHE["fetched_at"])) > EVENTS_CACHE_TTL_S:
        raw_events: list[dict[str, Any]] = []
        seen_slugs: set[str] = set()
        pages_total = 1
        for page in range(max_pages):
            if page >= pages_total:
                break
            url = f"{EVENTS_URL}?search%5Bpage%5D={page}"
            txt = _http_get_text(
                url,
                headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
            )
            payload = json.loads(txt)
            pages_total = max(1, int(payload.get("pagesCount") or 1))
            for item in payload.get("events") or []:
                disc = str(item.get("primaryDiscipline") or "").lower()
                if disc != "paragliding-xc":
                    continue
                parsed = _parse_event_item(item)
                if parsed and parsed["slug"] not in seen_slugs:
                    seen_slugs.add(parsed["slug"])
                    raw_events.append(parsed)
        _EVENTS_CACHE["events"] = raw_events
        _EVENTS_CACHE["fetched_at"] = now

    out: list[dict[str, Any]] = []
    for ev in _EVENTS_CACHE["events"]:
        row = dict(ev)
        if near_lat is not None and near_lon is not None and ev["lat"] is not None and ev["lon"] is not None:
            row["dist_km"] = round(float(RW.km_between(near_lat, near_lon, ev["lat"], ev["lon"])), 1)
        else:
            row["dist_km"] = None
        out.append(row)

    if near_lat is not None and near_lon is not None:
        # Surface competitions within 250 km of the selected site first, then chronological upcoming.
        out.sort(key=lambda e: (
            0 if (e["dist_km"] is not None and e["dist_km"] <= 250.0) else 1,
            e["dist_km"] if (e["dist_km"] is not None and e["dist_km"] <= 250.0) else 99999.0,
            e.get("start") or "9999-99-99",
            -int(e.get("participants_count") or 0),
        ))
    else:
        out.sort(key=lambda e: (e.get("start") or "9999-99-99", -int(e.get("participants_count") or 0)))
    return out


# ── Participants Table HTML Parser (Zero Plain-Text PII Retained) ────────────

class _ParticipantsTableParser(HTMLParser):
    """Lightweight stdlib HTML parser for `civlcomps.org/event/<slug>/participants`."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_h1 = False
        self._in_title = False
        self._title_buf: list[str] = []
        self._h1_buf: list[str] = []
        self._in_thead = False
        self._in_tbody = False
        self._in_tr = False
        self._cell_tag: str | None = None
        self._cell_text: list[str] = []
        self._cell_hrefs: list[str] = []
        self._row_cells: list[tuple[str, list[str]]] = []
        self.headers: list[str] = []
        self.rows: list[list[tuple[str, list[str]]]] = []
        self._found_main_table = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_d = dict(attrs)
        if t == "title":
            self._in_title = True
        elif t == "h1":
            self._in_h1 = True
        elif t == "thead" and not self._found_main_table:
            self._in_thead = True
        elif t == "tbody" and not self._found_main_table:
            self._in_tbody = True
        elif t == "tr" and (self._in_thead or self._in_tbody):
            self._in_tr = True
            self._row_cells = []
        elif t in ("th", "td") and self._in_tr:
            self._cell_tag = t
            self._cell_text = []
            self._cell_hrefs = []
        elif t == "a" and self._cell_tag is not None:
            href = attr_d.get("href")
            if href:
                self._cell_hrefs.append(href)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "h1":
            self._in_h1 = False
        elif t in ("th", "td") and self._cell_tag == t:
            txt = re.sub(r"\s+", " ", "".join(self._cell_text)).strip()
            self._row_cells.append((txt, list(self._cell_hrefs)))
            self._cell_tag = None
        elif t == "tr" and self._in_tr:
            self._in_tr = False
            if self._in_thead and self._row_cells and not self.headers:
                hdrs = [c[0].lower() for c in self._row_cells]
                if any("glider" in h for h in hdrs) and any("name" in h or "status" in h for h in hdrs):
                    self.headers = hdrs
            elif self._in_tbody and self._row_cells:
                self.rows.append(list(self._row_cells))
        elif t == "thead":
            self._in_thead = False
        elif t == "tbody":
            if self._in_tbody and self.rows and self.headers:
                self._found_main_table = True
            self._in_tbody = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)
        if self._in_h1:
            self._h1_buf.append(data)
        if self._cell_tag is not None:
            self._cell_text.append(data)

    def event_title(self) -> str:
        h1 = re.sub(r"\s+", " ", "".join(self._h1_buf)).strip()
        tt = re.sub(r"\s+", " ", "".join(self._title_buf)).strip()
        tt = re.sub(r"\s*[-|]\s*(Participants|CIVL.*)\s*$", "", tt, flags=re.I).strip()
        return h1 or tt


def parse_participants_html(html_text: str, slug: str = "") -> dict[str, Any]:
    """Parse public CIVL Comps participants HTML into strictly anonymous pilot entries."""
    parser = _ParticipantsTableParser()
    parser.feed(html_text)
    hdrs = parser.headers

    def _col(names: tuple[str, ...], fallback: int) -> int:
        for i, h in enumerate(hdrs):
            if any(h == n or n in h for n in names):
                return i
        return fallback

    idx_name = _col(("name", "pilot"), 1)
    idx_nat = _col(("country", "nat"), 3)
    idx_glider = _col(("glider", "wing"), 4)
    idx_harness = _col(("harness",), 5)
    idx_rank = _col(("rank", "wprs"), 7)
    idx_status = _col(("status",), 9)

    entries: list[dict[str, Any]] = []
    for row in parser.rows:
        if len(row) < 4:
            continue

        def _cell(i: int) -> tuple[str, list[str]]:
            return row[i] if 0 <= i < len(row) else ("", [])

        name_txt, name_hrefs = _cell(idx_name)
        nat_txt, _ = _cell(idx_nat)
        glider_txt, _ = _cell(idx_glider)
        harness_txt, _ = _cell(idx_harness)
        rank_txt, rank_hrefs = _cell(idx_rank)
        status_txt, _ = _cell(idx_status)

        # Extract numeric CIVL ID from profile_id link (never store plain name).
        civl_id: int | None = None
        for href in rank_hrefs + name_hrefs:
            m = _PROFILE_ID_RE.search(href)
            if m:
                civl_id = int(m.group(1))
                break

        nat = re.sub(r"[^A-Z]", "", nat_txt.upper())[:3]
        n_hash = hash_pilot_identity(name_txt, nat)
        if civl_id is None and not n_hash:
            continue

        m_rank = re.search(r"\b(\d{1,5})\b", rank_txt)
        wprs_rank = int(m_rank.group(1)) if m_rank else None
        status_norm = status_txt.strip().lower()

        entries.append({
            "civl_id": civl_id,
            "name_hash": n_hash,
            "nat": nat,
            "glider_raw": glider_txt.strip(),
            "harness_raw": harness_txt.strip(),
            "wprs_rank": wprs_rank,
            "status": status_norm,
        })

    # Prefer explicitly confirmed pilots; fall back to non-cancelled registrations early before comp start.
    confirmed = [e for e in entries if "confirm" in e["status"]]
    active = [e for e in entries if not any(bad in e["status"] for bad in _CANCELLED_STATUSES)]
    if len(confirmed) >= 5:
        selected = confirmed
        roster_mode = "confirmed"
    elif len(active) >= 1:
        selected = active
        roster_mode = "registered_active"
    else:
        selected = entries
        roster_mode = "all_listed"

    return {
        "slug": slug,
        "title": parser.event_title() or slug,
        "url": f"https://{CIVL_HOST}/event/{slug}" if slug else "",
        "total_listed": len(entries),
        "confirmed_count": len(confirmed),
        "selected_count": len(selected),
        "roster_mode": roster_mode,
        "pilots": selected,
    }


def fetch_event_participants(slug_or_url: str, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch, parse, and cache anonymous participant roster for a CIVL Comps event."""
    slug = normalize_event_slug(slug_or_url)
    now = time.time()
    cached = _ROSTER_CACHE.get(slug)
    if not force_refresh and cached is not None and (now - cached[0]) <= ROSTER_CACHE_TTL_S:
        return cached[1]
    url = f"https://{CIVL_HOST}/event/{slug}/participants"
    html_text = _http_get_text(url)
    parsed = parse_participants_html(html_text, slug=slug)
    # Enrich with cached event metadata (dates, city, country, lat/lon) when available.
    for ev in _EVENTS_CACHE.get("events") or []:
        if ev.get("slug") == slug:
            parsed["title"] = ev.get("title") or parsed["title"]
            parsed["city"] = ev.get("city") or ""
            parsed["country"] = ev.get("country") or ""
            parsed["start"] = ev.get("start") or ""
            parsed["end"] = ev.get("end") or ""
            parsed["fai_category"] = ev.get("fai_category") or ""
            parsed["lat"] = ev.get("lat")
            parsed["lon"] = ev.get("lon")
            break
    _ROSTER_CACHE[slug] = (now, parsed)
    return parsed


# ── Live Pilot Field Construction (CIVL Comps Roster & Level Presets) ────────

def index_elo_table(elo_df: pd.DataFrame | None) -> dict[str, dict[Any, dict[str, Any]]]:
    """Build O(1) lookup maps keyed by `civl_id` (int) and `name_hash` (str) from `pilot_elo_index.parquet`."""
    by_civl: dict[int, dict[str, Any]] = {}
    by_hash: dict[str, dict[str, Any]] = {}
    if elo_df is None or not len(elo_df):
        return {"by_civl": by_civl, "by_hash": by_hash}

    for r in elo_df.itertuples(index=False):
        rec = {
            "rating": float(r.rating) if pd.notna(getattr(r, "rating", np.nan)) else 1500.0,
            "tasks": int(getattr(r, "tasks", 0) or 0),
            "prev_goal_rate": float(r.prev_goal_rate) if pd.notna(getattr(r, "prev_goal_rate", np.nan)) else 0.45,
            "prev_speed_ratio": float(r.prev_speed_ratio) if pd.notna(getattr(r, "prev_speed_ratio", np.nan)) else float("nan"),
            "usual_glider_class": str(getattr(r, "usual_glider_class", "") or ""),
        }
        cid = getattr(r, "civl_id", None)
        if cid is not None and pd.notna(cid) and int(cid) > 0:
            by_civl[int(cid)] = rec
        nh = str(getattr(r, "name_hash", "") or "").strip()
        if nh:
            by_hash[nh] = rec
    return {"by_civl": by_civl, "by_hash": by_hash}


def _tier_label(field_top10: float, ccc_share: float) -> str:
    if field_top10 >= 2050.0 or ccc_share >= 0.75:
        return "PWC / World Class"
    if field_top10 >= 1880.0 or ccc_share >= 0.40:
        return "FAI Cat 1 / Strong Open"
    if field_top10 >= 1700.0 or ccc_share >= 0.12:
        return "FAI Cat 2 Open"
    return "Sport / Regional"


def _finalize_field_bundle(
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    """Convert resolved anonymous pilot records into `(task_overrides, pilot_rows_df, summary)`."""
    if not rows:
        raise ValueError("Cannot build pilot field from an empty roster")

    df = pd.DataFrame(rows)
    n = len(df)
    R = df["rating_before"].to_numpy(dtype=np.float64)
    top = np.sort(R)[::-1]
    field_top10 = float(top[: min(10, n)].mean())
    field_top30 = float(top[: min(30, n)].mean())
    field_mean = float(np.mean(R))
    field_median = float(np.median(R))
    field_iqr = float(np.quantile(R, 0.75) - np.quantile(R, 0.25)) if n >= 4 else 0.0
    n_rated = int((df["tasks_before"] > 0).sum())

    cls_counts = df["glider_class"].value_counts()
    class_shares = {
        cls: round(float(cls_counts.get(cls, 0) / n), 3)
        for cls in ("CCC", "EN-D", "EN-C", "EN-B", "EN-A")
    }
    ccc_share = float(cls_counts.get("CCC", 0) / n)
    en_d_share = float(cls_counts.get("EN-D", 0) / n)
    en_c_share = float(cls_counts.get("EN-C", 0) / n)
    en_b_share = float(cls_counts.get("EN-B", 0) / n)

    df["rating_vs_field_mean"] = (df["rating_before"] - field_mean).astype(np.float32)
    df["rating_vs_top10"] = (df["rating_before"] - field_top10).astype(np.float32)
    df["rating_pct_in_field"] = df["rating_before"].rank(pct=True).astype(np.float32)
    df["glider_class_ord"] = df["glider_class"].map(GLIDER_ORD).fillna(3.0).astype(np.float32)
    df["is_ccc"] = (df["glider_class"] == "CCC").astype(np.float32)
    df["is_en_d"] = (df["glider_class"] == "EN-D").astype(np.float32)
    df["is_en_c_low"] = df["glider_class"].isin(["EN-C", "EN-B", "EN-A"]).astype(np.float32)
    df["glider_vs_field_ccc"] = (df["is_ccc"] - ccc_share).astype(np.float32)
    df["pilot_prev_site_tasks"] = np.float32(0.0)

    keep_cols = [
        "glider_class",
        "rating_before", "tasks_before", "rating_vs_field_mean", "rating_vs_top10", "rating_pct_in_field",
        "pilot_prev_tasks", "pilot_prev_goal_rate", "pilot_prev_speed_ratio", "pilot_prev_site_tasks",
        "glider_class_ord", "is_ccc", "is_en_d", "is_en_c_low", "harness_code", "glider_vs_field_ccc",
    ]
    for c in keep_cols:
        if c != "glider_class":
            df[c] = df[c].astype(np.float32)
    pilot_rows = df[keep_cols].copy()

    task_overrides = {
        "launched": float(n),
        "n_rated": float(max(n_rated, int(round(0.6 * n)))),
        "field_top10": field_top10,
        "field_top30": field_top30,
        "field_mean": field_mean,
        "field_median": field_median,
        "field_iqr": field_iqr,
        "ccc_share": ccc_share,
        "en_d_share": en_d_share,
        "en_c_share": en_c_share,
        "en_b_share": en_b_share,
    }
    summary = {
        **meta,
        "pilots": n,
        "field_top10": round(field_top10, 0),
        "field_top30": round(field_top30, 0),
        "field_mean": round(field_mean, 0),
        "field_median": round(field_median, 0),
        "field_iqr": round(field_iqr, 0),
        "class_shares": class_shares,
        "tier_label": _tier_label(field_top10, ccc_share),
    }
    return task_overrides, pilot_rows, summary


def build_field_from_roster(
    roster: dict[str, Any],
    elo_lookup: dict[str, dict[Any, dict[str, Any]]] | None = None,
    priors: dict[str, Any] | None = None,
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    """Resolve an anonymous CIVL Comps roster against `pilot_elo_index` + WPRS + class priors."""
    pr = priors or DEFAULT_FIELD_PRIORS
    by_class = pr.get("by_class") or DEFAULT_FIELD_PRIORS["by_class"]
    wprs_curve = pr.get("wprs_to_elo") or DEFAULT_FIELD_PRIORS["wprs_to_elo"]
    glider_classes = pr.get("glider_classes") or {}
    by_civl = (elo_lookup or {}).get("by_civl") or {}
    by_hash = (elo_lookup or {}).get("by_hash") or {}

    rows: list[dict[str, Any]] = []
    elo_matched = 0
    wprs_est = 0
    prior_only = 0

    for p in roster.get("pilots") or []:
        cid = p.get("civl_id")
        nh = p.get("name_hash") or ""
        rec = by_civl.get(int(cid)) if cid is not None else None
        if rec is None and nh:
            rec = by_hash.get(nh)

        g_raw = p.get("glider_raw") or ""
        h_code = classify_harness_code(p.get("harness_raw"), g_raw)
        g_cls = classify_glider_class(g_raw, glider_classes=glider_classes, default=None)
        if g_cls is None and rec and rec.get("usual_glider_class") in GLIDER_ORD:
            g_cls = str(rec["usual_glider_class"])

        w_elo = None if rec is not None else wprs_rank_to_elo(p.get("wprs_rank"), wprs_curve=wprs_curve)
        if g_cls is None:
            if rec is not None:
                g_cls = _infer_glider_class_from_elo(float(rec["rating"]), h_code)
            elif w_elo is not None:
                g_cls = _infer_glider_class_from_elo(float(w_elo), h_code)
            else:
                g_cls = "EN-C"

        cp = by_class.get(g_cls) or DEFAULT_FIELD_PRIORS["by_class"].get(g_cls) or DEFAULT_FIELD_PRIORS["by_class"]["EN-C"]
        if h_code == 0.0:
            h_code = float(cp.get("harness_code", 1.0))

        if rec is not None:
            elo_matched += 1
            rating = float(rec["rating"])
            tasks = float(rec["tasks"])
            p_goal = float(rec["prev_goal_rate"])
            p_sr = float(rec["prev_speed_ratio"]) if math.isfinite(float(rec["prev_speed_ratio"])) else float(cp["prev_speed_ratio"])
        elif w_elo is not None:
            wprs_est += 1
            rating = float(w_elo)
            tasks = 6.0
            # Smoothly adjust expected goal rate & speed ratio from WPRS-estimated Elo relative to class median.
            delta = (rating - float(cp["rating"])) / 400.0
            p_goal = float(min(0.92, max(0.08, float(cp["prev_goal_rate"]) + 0.18 * delta)))
            p_sr = float(min(1.02, max(0.58, float(cp["prev_speed_ratio"]) + 0.08 * delta)))
        else:
            prior_only += 1
            rating = float(cp["rating"])
            tasks = 0.0
            p_goal = float(cp["prev_goal_rate"])
            p_sr = float(cp["prev_speed_ratio"])

        rows.append({
            "glider_class": g_cls,
            "rating_before": rating,
            "tasks_before": tasks,
            "pilot_prev_tasks": tasks,
            "pilot_prev_goal_rate": p_goal,
            "pilot_prev_speed_ratio": p_sr,
            "harness_code": h_code,
        })

    meta = {
        "source": "civlcomps",
        "slug": roster.get("slug") or "",
        "title": roster.get("title") or roster.get("slug") or "CIVL Comps event",
        "url": roster.get("url") or "",
        "city": roster.get("city") or "",
        "country": roster.get("country") or "",
        "start": roster.get("start") or "",
        "end": roster.get("end") or "",
        "roster_mode": roster.get("roster_mode") or "confirmed",
        "total_listed": int(roster.get("total_listed") or len(rows)),
        "confirmed_count": int(roster.get("confirmed_count") or 0),
        "elo_matched": elo_matched,
        "wprs_estimated": wprs_est,
        "class_prior_only": prior_only,
    }
    return _finalize_field_bundle(rows, meta)


def build_field_from_preset(
    preset_id: str,
    priors: dict[str, Any] | None = None,
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    """Build a deterministic canonical anonymous competition field for a preset level."""
    pr = priors or DEFAULT_FIELD_PRIORS
    presets = pr.get("presets") or DEFAULT_FIELD_PRIORS["presets"]
    key = str(preset_id or "cat2_open").strip().lower()
    spec = presets.get(key) or DEFAULT_FIELD_PRIORS["presets"].get(key)
    if spec is None:
        raise ValueError(f"Unknown field preset: {preset_id!r}")

    by_class = pr.get("by_class") or DEFAULT_FIELD_PRIORS["by_class"]
    n = max(10, int(spec.get("launched") or 75))
    mean_r = float(spec.get("rating_mean") or 1625.0)
    std_r = max(40.0, float(spec.get("rating_std") or 175.0))
    shares = spec.get("class_shares") or {"CCC": 0.2, "EN-D": 0.35, "EN-C": 0.35, "EN-B": 0.1, "EN-A": 0.0}

    # Deterministic inverse-normal grid for clean, repeatable rating quantiles (zero RNG jitter).
    probs = (np.arange(n, dtype=np.float64) + 0.5) / n
    # Rational approximation to normal quantile (Beasley-Springer-Moro / Abramowitz-Stegun)
    z = np.array([_norm_ppf(float(p)) for p in probs], dtype=np.float64)
    ratings = np.sort(np.clip(mean_r + std_r * z, 1050.0, 2320.0))[::-1]

    # Assign glider classes from highest Elo downward matching target class shares.
    ordered_classes: list[str] = []
    for cls in ("CCC", "EN-D", "EN-C", "EN-B", "EN-A"):
        cnt = int(round(float(shares.get(cls, 0.0)) * n))
        ordered_classes.extend([cls] * cnt)
    while len(ordered_classes) < n:
        ordered_classes.append("EN-C")
    ordered_classes = ordered_classes[:n]

    rows: list[dict[str, Any]] = []
    for r_val, cls in zip(ratings, ordered_classes):
        cp = by_class.get(cls) or DEFAULT_FIELD_PRIORS["by_class"][cls]
        delta = (float(r_val) - float(cp["rating"])) / 400.0
        rows.append({
            "glider_class": cls,
            "rating_before": float(r_val),
            "tasks_before": 15.0,
            "pilot_prev_tasks": 15.0,
            "pilot_prev_goal_rate": float(min(0.92, max(0.08, float(cp["prev_goal_rate"]) + 0.18 * delta))),
            "pilot_prev_speed_ratio": float(min(1.02, max(0.58, float(cp["prev_speed_ratio"]) + 0.08 * delta))),
            "harness_code": float(cp.get("harness_code", 1.0)),
        })

    meta = {
        "source": "preset",
        "preset": key,
        "title": str(spec.get("label") or key),
        "elo_matched": n,
        "wprs_estimated": 0,
        "class_prior_only": 0,
    }
    return _finalize_field_bundle(rows, meta)


def _norm_ppf(p: float) -> float:
    """Fast, accurate inverse standard normal CDF (Acklam's rational approximation)."""
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )
