"""Unit and end-to-end tests for live CIVL Comps competition roster fetching, anonymous pilot
Elo lookup, empirical gaggle/spacing extraction, and goal arrival-time distribution prediction."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from api import app as app_mod, civlcomps as CC  # noqa: E402
from pta import lgb_compact as LC  # noqa: E402
import build_gaggle_dynamics as BGD  # noqa: E402
import export_task_v2_web as EX2  # noqa: E402
from test_task_v2 import _build_synthetic_db  # noqa: E402


MOCK_PARTICIPANTS_HTML = """
<!DOCTYPE html>
<html>
<head><title>Alpine Open 2026 - Participants</title></head>
<body>
<h1>Alpine Open 2026</h1>
<table>
  <thead>
    <tr>
      <th>#</th><th>Name</th><th>N</th><th>Country</th><th>Glider</th>
      <th>Harness</th><th>Sponsor</th><th>Rank</th><th>Ranking date</th><th>Status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1</td><td>Alice Example</td><td>101</td><td>FRA</td><td>Ozone Enzo 3 MS</td>
      <td>Ozone Submarine</td><td></td>
      <td><a href="https://civlcomps.org/ranking/paragliding-xc/pilots?ranking_id=1963&amp;profile_id=11111">12</a></td>
      <td>Dec 1, 2026</td><td>Confirmed</td>
    </tr>
    <tr>
      <td>2</td><td>Bob Unlinked</td><td>102</td><td>ESP</td><td>Ozone Zeno 2 ML</td>
      <td>Gin Genie Race 5</td><td></td>
      <td><a href="https://civlcomps.org/ranking/paragliding-xc/pilots?ranking_id=1963">280</a></td>
      <td>Dec 1, 2026</td><td>Confirmed</td>
    </tr>
    <tr>
      <td>3</td><td>Carlos Rookie</td><td>103</td><td>MEX</td><td>Ozone Photon M</td>
      <td>Supair Delight 4</td><td></td>
      <td></td><td></td><td>Confirmed</td>
    </tr>
    <tr>
      <td>4</td><td>Diana NameMatch</td><td>104</td><td>SUI</td><td>Niviuk Icepeak X-One</td>
      <td>Submarine</td><td></td>
      <td></td><td></td><td>Confirmed</td>
    </tr>
    <tr>
      <td>5</td><td>Eric WorldCup</td><td>105</td><td>ITA</td><td>Gin Boomerang 12</td>
      <td>X-Rated 7</td><td></td>
      <td><a href="https://civlcomps.org/ranking/paragliding-xc/pilots?ranking_id=1963&amp;profile_id=55555">45</a></td>
      <td>Dec 1, 2026</td><td>Confirmed</td>
    </tr>
    <tr>
      <td>6</td><td>Frank Cancelled</td><td>106</td><td>GER</td><td>Nova Mentor 7</td>
      <td></td><td></td>
      <td><a href="https://civlcomps.org/ranking/paragliding-xc/pilots?ranking_id=1963&amp;profile_id=99999">500</a></td>
      <td>Dec 1, 2026</td><td>Cancelled</td>
    </tr>
  </tbody>
</table>
</body>
</html>
"""


# ── 1. CIVL Comps Parser, SSRF Protection & Zero-PII Guarantee ───────────────

def test_civlcomps_parser_ssrf_and_zero_pii(monkeypatch: pytest.MonkeyPatch):
    assert CC.normalize_event_slug("alpine-open-2026") == "alpine-open-2026"
    assert CC.normalize_event_slug("https://civlcomps.org/event/alpine-open-2026/participants") == "alpine-open-2026"
    with pytest.raises(ValueError):
        CC.normalize_event_slug("https://evil.example.com/event/alpine-open-2026")
    with pytest.raises(ValueError):
        CC.normalize_event_slug("../secret")

    parsed = CC.parse_participants_html(MOCK_PARTICIPANTS_HTML, slug="alpine-open-2026")
    assert parsed["title"] == "Alpine Open 2026"
    assert parsed["total_listed"] == 6
    assert parsed["confirmed_count"] == 5
    assert parsed["selected_count"] == 5  # excluded Cancelled pilot
    assert parsed["roster_mode"] == "confirmed"

    # Zero plain-text pilot names anywhere in the parsed roster.
    serialized = json.dumps(parsed)
    for forbidden in ("Alice", "Bob", "Carlos", "Diana", "Eric", "Frank"):
        assert forbidden not in serialized

    # Verify CIVL Comps brand-only glider fallback & common real-world wing spellings.
    assert CC.classify_glider_class("Niviuk Iceapeak X-one") == "CCC"
    assert CC.classify_glider_class("Ozone ozone - zenoii") == "EN-D"
    assert CC.classify_glider_class("GIN GTO 3") == "EN-C"
    assert CC.classify_glider_class("Ozone", default=None) is None

    # Verify CIVL ID extraction and fallback hierarchy (civl_id -> name_hash -> WPRS -> class prior).
    elo_df = pd.DataFrame([
        {
            "civl_id": 11111, "name_hash": "0000000000000000", "rating": 2120.0, "tasks": 45,
            "prev_goal_rate": 0.78, "prev_speed_ratio": 0.96, "usual_glider_class": "CCC",
        },
        {
            "civl_id": -1, "name_hash": CC.hash_pilot_identity("Diana NameMatch", "SUI"),
            "rating": 1980.0, "tasks": 22, "prev_goal_rate": 0.68, "prev_speed_ratio": 0.91,
            "usual_glider_class": "CCC",
        },
    ])
    elo_lookup = CC.index_elo_table(elo_df)
    overrides, pilot_rows, summary = CC.build_field_from_roster(parsed, elo_lookup=elo_lookup)

    assert len(pilot_rows) == 5
    assert summary["elo_matched"] == 2          # Alice (civl_id) + Diana (name_hash)
    assert summary["wprs_estimated"] == 2       # Bob (WPRS 280) + Eric (WPRS 45)
    assert summary["class_prior_only"] == 1     # Carlos (EN-C Photon prior)
    assert overrides["ccc_share"] == pytest.approx(0.6, abs=0.01)  # Enzo 3, X-One, Boomerang 12
    assert overrides["en_d_share"] == pytest.approx(0.2, abs=0.01) # Zeno 2
    assert overrides["en_c_share"] == pytest.approx(0.2, abs=0.01) # Photon
    assert overrides["field_top10"] > 1800.0
    for forbidden in ("Alice", "Bob", "Carlos", "Diana", "Eric", "Frank"):
        assert forbidden not in json.dumps(summary)

    # Verify event list filtering (`paragliding-xc` only) & proximity sorting.
    mock_events_json = json.dumps({
        "totalCount": 3,
        "loadedCount": 3,
        "pagesCount": 1,
        "events": [
            {
                "id": 1, "eventTitle": "Far Event", "eventLink": "https://civlcomps.org/event/far-xc-2026",
                "primaryDiscipline": "paragliding-xc", "latitude": "-20.0", "longitude": "-40.0",
                "dateFrom": "Dec 10", "start": "2026-12-10", "countryIso3": "bra", "participantsCount": 120,
            },
            {
                "id": 2, "eventTitle": "Hike & Fly Ignored", "eventLink": "https://civlcomps.org/event/hf-2026",
                "primaryDiscipline": "paragliding-hike-fly", "latitude": "45.05", "longitude": "6.02",
                "dateFrom": "Dec 9", "start": "2026-12-09", "countryIso3": "fra", "participantsCount": 60,
            },
            {
                "id": 3, "eventTitle": "Nearby Alps Open", "eventLink": "https://civlcomps.org/event/alps-xc-2026",
                "primaryDiscipline": "paragliding-xc", "latitude": "45.10", "longitude": "6.08",
                "dateFrom": "Dec 15", "start": "2026-12-15", "countryIso3": "fra", "participantsCount": 90,
            },
        ],
    })
    CC._EVENTS_CACHE["events"] = []
    CC._EVENTS_CACHE["fetched_at"] = 0.0
    monkeypatch.setattr(CC, "_http_get_text", lambda url, headers=None, timeout_s=15.0: mock_events_json)
    evs = CC.list_pg_events(near_lat=45.0, near_lon=6.0, force_refresh=True)
    assert [e["slug"] for e in evs] == ["alps-xc-2026", "far-xc-2026"]
    assert evs[0]["dist_km"] is not None and evs[0]["dist_km"] < 20.0


# ── 2. Field Presets Ordering & Gaggle Extraction Physics ────────────────────

def test_field_presets_and_gaggle_tight_vs_dispersed(tmp_path: Path):
    ov_pwc, pr_pwc, sum_pwc = CC.build_field_from_preset("pwc")
    ov_sport, pr_sport, sum_sport = CC.build_field_from_preset("sport_enc")
    assert ov_pwc["field_top10"] > ov_sport["field_top10"] + 350.0
    assert ov_pwc["ccc_share"] > 0.8 and ov_sport["ccc_share"] == 0.0
    assert len(pr_pwc) == 125 and len(pr_sport) == 52
    assert sum_pwc["tier_label"] == "PWC / World Class"

    # Synthesize two 5 s fix files: tight 16-pilot PWC gaggle (~0.4 km spacing) vs dispersed 16-pilot field (~4.5 km).
    def _write_fixes(path: Path, spread_deg: float):
        rows = []
        rng = np.random.default_rng(7)
        for p in range(16):
            off_la = (p // 4 - 1.5) * spread_deg
            off_lo = (p % 4 - 1.5) * spread_deg
            for t in range(43200, 46800, 60):
                frac = (t - 43200) / 3600.0
                rows.append({
                    "track_id": f"tr_{p}",
                    "t": t,
                    "lat": 45.0 + 0.25 * frac + off_la + rng.normal(0, 0.0005),
                    "lon": 6.0 + off_lo + rng.normal(0, 0.0005),
                    "alt": 1800.0 + (p % 3) * 40.0,
                })
        pd.DataFrame(rows).to_parquet(path, index=False)

    p_tight = tmp_path / "tight.parquet"
    p_disp = tmp_path / "disp.parquet"
    _write_fixes(p_tight, 0.004)  # ~0.44 km grid -> single cohesive gaggle
    _write_fixes(p_disp, 0.045)   # ~5.0 km grid -> mostly solo pilots

    m_tight = BGD.extract_single_task_gaggle(p_tight, top10_track_ids={f"tr_{i}" for i in range(10)})
    m_disp = BGD.extract_single_task_gaggle(p_disp, top10_track_ids={f"tr_{i}" for i in range(10)})
    assert m_tight is not None and m_disp is not None
    assert m_tight["lead_gaggle_size_med"] >= 12.0
    assert m_disp["lead_gaggle_size_med"] <= 2.0
    assert m_tight["nn_dist_km_med"] < 0.8
    assert m_disp["nn_dist_km_med"] > 3.0
    assert m_tight["solo_share"] < 0.05
    assert m_disp["solo_share"] > 0.85


# ── 3. End-to-End Gaggle Model + Elo Export + Live API Integration ───────────

def test_gaggle_model_elo_export_and_api_live_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "db"
    _build_synthetic_db(db)

    # Add synthetic `pilot_ratings.parquet` and `pilots.parquet` with CIVL IDs & names to verify zero-PII Elo export.
    rat = pd.read_parquet(db / "ratings.parquet")
    pr = rat.groupby("pilot_key", as_index=False).agg(rating=("rating_before", "last"), tasks=("tasks_before", "max"))
    pr["tasks"] = pr["tasks"].astype(int) + 1
    pr.to_parquet(db / "pilot_ratings.parquet", index=False)
    pilots_rows = [
        {"pilot_key": pk, "civl_id": 20000 + i, "name": f"Pilot Private {i}", "nat": "FRA", "n_results": 10}
        for i, pk in enumerate(pr["pilot_key"].astype(str))
    ]
    pd.DataFrame(pilots_rows).to_parquet(db / "pilots.parquet", index=False)

    # Create synthetic `flights.parquet` + `fixes/` across all valid tasks with realistic spread vs Elo.
    tasks = pd.read_parquet(db / "tasks.parquet")
    res = pd.read_parquet(db / "results.parquet")
    tf = pd.read_parquet(db / "task_fields.parquet")
    t_info = tasks.merge(tf[["task_key", "field_top10"]], on="task_key", how="left")
    (db / "fixes").mkdir(parents=True, exist_ok=True)
    fl_rows = []
    for r in t_info[~t_info["stopped"]].itertuples(index=False):
        tk = str(r.task_key)
        g_res = res[res["task_key"] == tk]
        spread = 0.005 if float(getattr(r, "field_top10", 1600.0) or 1600.0) >= 1650.0 else 0.025
        fix_rows = []
        for idx, rr in enumerate(g_res.itertuples(index=False)):
            tid = f"{tk}_f{idx}"
            fl_rows.append({"track_id": tid, "task_key": tk, "result_id": rr.result_id, "error": None, "same_flight_as": None})
            off_la = (idx % 4 - 1.5) * spread
            off_lo = (idx // 4 - 1.5) * spread
            for t in range(43200, 45600, 60):
                frac = (t - 43200) / 2400.0
                fix_rows.append({"track_id": tid, "t": t, "lat": 45.0 + 0.2 * frac + off_la, "lon": 6.0 + off_lo, "alt": 1600.0})
        if fix_rows:
            pd.DataFrame(fix_rows).to_parquet(db / "fixes" / f"{tk.replace(':', '_')}.parquet", index=False)
    pd.DataFrame(fl_rows).to_parquet(db / "flights.parquet", index=False)

    # Train Task v2 + export bundle & anonymous `pilot_elo_index.parquet`.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "task_model_v2.py"), str(db), "--folds", "4", "--thermal-rows", "500"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"task_model_v2 failed:\n{proc.stderr}"

    web_dir = db / "web_data"
    web_dir.mkdir(parents=True, exist_ok=True)
    sites_df = pd.read_parquet(db / "sites.parquet")
    (web_dir / "sites.json").write_text(
        json.dumps([
            {"id": r.site_id, "name": r.name, "country": r.country, "lat": float(r.lat), "lon": float(r.lon)}
            for r in sites_df.itertuples(index=False)
        ]),
        encoding="utf-8",
    )
    exp_sum = EX2.export_all(db)
    assert exp_sum["elo_index_pilots"] > 0

    elo_p = db / "models" / "task_v2" / "pilot_elo_index.parquet"
    assert elo_p.exists()
    elo_out = pd.read_parquet(elo_p)
    assert "name" not in elo_out.columns and "pilot_key" not in elo_out.columns
    assert "Pilot Private" not in elo_out.to_string()

    # Train Gaggle & Arrival Dynamics model (`scripts/build_gaggle_dynamics.py`).
    g_metrics = BGD.build_and_train_gaggle_arrivals(db, n_folds=3, n_rounds=40, seed=7)
    assert g_metrics["tasks_with_gaggle"] >= 10
    assert (db / "gaggle_task_stats.parquet").exists()
    assert (db / "models" / "gaggle_arrivals" / "compact_gaggle_v1.json").exists()

    # Load into FastAPI app and verify `/health`, `/civlcomps/*`, and `POST /predict` with live fields.
    app_mod.load_from(db, web_dir)
    h = app_mod.health()
    assert h["elo_index_pilots"] > 0
    assert h["gaggle_v1_loaded"] is True

    CC._ROSTER_CACHE.clear()
    monkeypatch.setattr(CC, "_http_get_text", lambda url, headers=None, timeout_s=15.0: MOCK_PARTICIPANTS_HTML)
    ev_sum = app_mod.civlcomps_event_field("alpine-open-2026")
    assert ev_sum["pilots"] == 5
    assert "Alice" not in json.dumps(ev_sum)

    s1_cards = json.loads((web_dir / "tasks" / "s1.json").read_text(encoding="utf-8"))
    card0 = next(c for c in s1_cards["tasks"] if len(c["route"]) >= 2 and c["pred_kmh"] is not None)
    tpl_route = [[p[0], p[1], p[2]] for p in card0["route"]]

    res_civl = app_mod.predict(app_mod.Request(
        site="s1",
        template=card0["key"],
        route=tpl_route,
        include_astar=False,
        ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
        field=app_mod.FieldSpec(source="civlcomps", event="alpine-open-2026"),
    ))
    assert res_civl["field_summary"] is not None
    assert res_civl["field_summary"]["source"] == "civlcomps"
    assert res_civl["field_summary"]["pilots"] == 5
    assert res_civl["gaggle_arrivals"] is not None
    arr = res_civl["gaggle_arrivals"]["arrival_h"]
    assert arr["winner"] <= arr.get("p25", arr["winner"]) <= arr.get("median", arr["winner"]) <= arr.get("p75", arr["winner"])

    res_pwc = app_mod.predict(app_mod.Request(
        site="s1", template=card0["key"], route=tpl_route, include_astar=False, ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
        field=app_mod.FieldSpec(source="preset", preset="pwc"),
    ))
    res_sport = app_mod.predict(app_mod.Request(
        site="s1", template=card0["key"], route=tpl_route, include_astar=False, ss_km=card0["km"],
        weather=app_mod.WeatherSpec(source="era5"),
        field=app_mod.FieldSpec(source="preset", preset="sport_enc"),
    ))
    assert res_pwc["field_summary"]["field_top10"] > res_sport["field_summary"]["field_top10"]
    assert res_pwc["gaggle_arrivals"] is not None and res_sport["gaggle_arrivals"] is not None
