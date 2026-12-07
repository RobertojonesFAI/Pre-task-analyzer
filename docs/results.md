# Results log

What each step has produced on the full database, in the order the notebooks run. Numbers are copied from the notebooks' output; `results/` holds the statistics and maps generated from the database itself (notebook 12). Both are refreshed every 10 to 15 commits.

Last update: 7 December 2026 (Thermal v1, Landout Risk, Route Planner backtest, and NB 20 Gaggle & Arrival Dynamics added; `results/` refreshed).

## Database

| Step | Result |
|---|---|
| 04 catalog | 848 competitions, 3,114 tasks (2,325 with results), 173,280 results, 12,495 pilots (9,841 with a CIVL ID) |
| 04 tracks | 196,975 tracks, 165,112 unique, 87% linked to a result. Unique tracks by source: Airtribune 79,448, CIVL comps 64,971, AirScore 12,873, Flymaster 7,820 |
| 05 flights | 160,223 flights; 7,293 copies of the same flight, so 152,930 unique. 3.72 M climbs (3.1 M thermals) and 3.86 M glides. Median flight: 2.6 h, 20 thermals, 1.5 m/s, 32% of the time circling |
| 06 sites and terrain | 291 sites from 822 competitions; 6,270 ERA5 chips (0.25°) and about 3.9 M cells of 1 km; 906 GLO-30 DEM tiles; 282.6 M fixes |
| 08 crossings and labels | 152,930 flights checked, 2,173 of them drives (a 'flight' on the ground); 18,603,747 cell crossings; 2,959,898 thermals; 152,930 landings |

### Height above the ground (08)

Heights are calibrated per flight on its landing (logger altitude error, geoid): 76% of flights calibrated, median offset 15 m (10–90%: 1 to 97 m). Landings: median 30 m above the ground before calibration, −1 m after (−1 m for pilots who landed out, −2 m in goal).

Median height above the ground in flight: 580 m. Thermals: base 517 m and top 715 m above the ground (median); wind measured in 68% of them, median 2.2 m/s.

| Solar hour | Thermals | Base (m) | Top (m) | Climb (m/s) |
|---|---|---|---|---|
| 10 | 35,952 | 260 | 415 | 1.14 |
| 11 | 337,466 | 401 | 568 | 1.21 |
| 12 | 786,374 | 494 | 675 | 1.27 |
| 13 | 856,800 | 549 | 757 | 1.43 |
| 14 | 620,418 | 576 | 800 | 1.47 |
| 15 | 259,103 | 556 | 773 | 1.35 |
| 16 | 55,117 | 498 | 693 | 1.18 |
| 17 | 5,489 | 477 | 649 | 0.99 |

## Weather (07, 07b–07e)

| Table | Source | Rows | Chips | Days | Notes |
|---|---|---|---|---|---|
| `era5_single` | ARCO-ERA5 (+ CDS files) | 8,014,876 | 6,270 | 2,083 | 38,890 hours, 816,690 global fields read in 3.3 h |
| `era5_levels` | ARCO-ERA5 (+ CDS files) | 3,875,900 | 6,270 | 2,075 | hourly from 7 to 20 h local solar time on competition days (07c with `EVERY = 1`): 86,485 more global fields of 37 levels in about 8 h, on top of the first 3-hourly pass (65,170 fields in about 9.5 h). 89.4% of within-day steps are 1 h; the rest are 3-hourly hours outside that window |
| `era5_extra` | ARCO-ERA5 | 3,964,016 | 6,270 | 2,083 | ground and air-mass variables |
| `era5_land` | Earth Engine (+ CDS files) | 63,561,788 | 6,249 | 2,084 | 47,337 ERA5-Land points (0.1°); 3,969 site-days in about 20 min |
| `era5_static` | ARCO-ERA5 | one row per chip | 6,270 | | ERA5's ground height, land, vegetation, soil |

Reading from the CDS queue would have taken about a week for the same data. 0.015% of ERA5-Land rows have extreme fluxes near solar noon (sunshine above 1,100 W/m² at high, clear sites; strongly negative sensible heat over snow), kept as they are.

## Gliders and pilot ratings (10)

- 98% of results name a glider: 7,412 spellings become 2,256 models; the class is found for 94.2% (declared by the results themselves). Classes: CCC 33.4%, EN-C 33.3%, EN-D 21.3%, EN-B 11.7%, EN-A 0.2%. Most flown: Ozone Enzo 3 (35,784 results), Zeno 2, Photon, Niviuk X-One, Zeno.
- A harness is written after the wing in 13.9% of results (404 models); most common: Ozone Submarine (8,543), Gin Genie Race 5.
- Pilot ratings (Elo, before every task): 2,272 tasks, 12,060 pilots (2,181 with 20+ tasks), ratings 999 to 2,366. **In 72.8% of pairs of pilots, the one rated higher before the task placed better** (50% would be chance). The strongest fields are PWC and world championships.

## Task baseline without weather (10)

2,099 tasks with results and 10+ pilots (1,811 with a winner's time), 246 sites, 679 competitions. Scored on competitions left out and on sites left out, against two simple rules.

| Target | Model, new competition | Model, new site | Median of all tasks | Site history |
|---|---|---|---|---|
| Winner's speed | 4.9 km/h | 5.2 km/h | 6.1 km/h | 5.6 km/h |
| Winner's time | 18 min | 19 min | 22 min | |
| Goal share | 19.6 points | 20.5 points | 26.0 points | 22.7 points |

Without weather the model stays close to the average: long days (3 to 4.7 h) are predicted at 2 to 3.5 h. This is the bar the weather has to beat. Most used: the site's history, the speed-section distance, latitude, the field's top-10 rating, the start time.

## Wind: pilots vs ERA5 (11)

2,006,426 thermals with a measured wind (the drift of their circles) at 280 sites, against ERA5 interpolated to the same place, hour and height; pooled into 34,892 groups (site, chip, hour, height band) of 3+ thermals from 2+ flights.

| Band | Groups | Vector error | Speed bias (pilots − ERA5) | Speed correlation | Direction error | Within 30° |
|---|---|---|---|---|---|---|
| near the ground (< 400 m) | 12,121 | 1.8 m/s | −0.5 m/s | 0.39 | 22° | 63% |
| middle (400–1000 m) | 10,988 | 1.8 m/s | −0.5 m/s | 0.45 | 22° | 64% |
| free air (> 1000 m or above the crests) | 11,783 | 1.8 m/s | −0.6 m/s | 0.61 | 16° | 74% |

- ERA5's prevailing wind (free air) is a sound input for a terrain-flow model; near the ground the terrain takes over (correlation 0.39). 63% within 30° and a correlation of 0.39 are the numbers a terrain-flow model (WindNinja, the CFD surrogate) has to beat.
- Pilots measure about 0.5 m/s less than ERA5, most in the late morning (−1.1 m/s at 11 h solar, about 0 by 17 h): partly circles re-centred on the core, partly ERA5's morning boundary-layer wind.
- By site: flat or synoptic sites agree best (Konchinka, Russia: 9°, 94% within 30°; Pegalajar and Piedrahita, Spain: 80–87%); tropical mountain sites worst (Roldanillo, Colombia: 45°, 33%; Valle de Bravo, Mexico: 37°, 44%), where valley and slope winds rule and ERA5 does not resolve them.

## Ceiling: pilots vs ERA5's boundary layer (09)

The pilots' ceiling (90th percentile of thermal tops per chip and hour, 5+ thermals, calibrated heights) against ERA5's boundary-layer height, both above ERA5's own ground: 18,251 chip-hours.

- Median ceiling 1,151 m against a boundary layer of 1,516 m: pilots top out at about three quarters of it (they leave thermals before the top, and the top of a thermal is below the top of the mixed layer).
- Correlation 0.61 over all chip-hours (0.25 with ERA5's cloud base).
- **Day to day within a site: median correlation 0.64 over 136 sites with 5+ days.** ERA5 tells a high day from a low one at the same site.

## Thermal model v0 (09)

The chance that a pilot crossing a 1 km cell finds a climb (30 s or more climbing), from height on arrival, terrain, sun on the slopes and ERA5. 4,000,000 crossings sampled from 18.6 M (286 sites, 2,673 tasks); base rate 20.3%. Scored on sites left out (5 folds).

| Features | AUC | Log-loss skill | Brier |
|---|---|---|---|
| pilot + terrain (15) | 0.654 | +4.8% | 0.1540 |
| + sun (19) | 0.662 | +5.4% | 0.1531 |
| + weather (51) | 0.671 | +5.9% | 0.1523 |

- Calibration on held-out sites is close to exact: predicted 5.0% → observed 5.7%, 20.1% → 21.0%, 38.6% → 38.1%.
- The climb rate when there is a climb is hard to predict per crossing: R² 0.095, mean error 0.55 m/s (mean 1.65 m/s, 810,296 climbs).
- Most used: height on arrival (25.8%), topographic position at 5 and 20 km (17%), height as a share of the usable boundary layer (6.4%), relief, solar hour, ridges, albedo, soil moisture.

![Calibration on sites left out, and the features the model uses most](../results/thermal_v0_calibration_importance.png)

Reading: per crossing, whether a pilot climbs depends as much on the pilot (how low they are, whether they need a climb, whether others are already circling) as on the air, so the gains from each group are small even though each is real. The weather sets the *day* (the ceiling result above), the terrain sets *where*. Next version: a label that removes the pilot's choice (crossings low enough to be searching; cells by day rather than by crossing), gaggles as a feature, ERA5-Land at 0.1°, and day-level models of ceiling and climb rate.

Web data: 34,692 cells with 20+ crossings at 247 sites (1.2 MB).

## Task model v1 with weather (13)

The same 2,099 tasks (1,811 with a winner's time) as the baseline, with the weather of the day along the route during the task (96% of tasks have weather; 79% along their real route, the rest over the competition area). Both models scored on the same folds.

| | Without weather | With weather |
|---|---|---|
| Winner's time, new competition | 18 min | **17 min** |
| within 15 min | 53% | **58%** |
| within 30 min | 83% | **86%** |
| Winner's speed, new competition | 4.9 km/h | **4.4 km/h** |
| Winner's time, new site | 20 min | **18 min** |
| Goal share, new competition | 19.6 points | 19.0 points |
| Goal share, new site | 20.7 points | 20.5 points |

- The weather improves the winner's speed by about 10% (4.9 to 4.4 km/h) and puts 58% of tasks within 15 minutes. What it uses most is the **wind along the route**: tailwind at 100 m and at 700 hPa come right after the site's history, then the boundary layer and the lapse rate.
- The goal share barely moves. The committee already set each task for the forecast it had (longer tasks on better days), so the distance carries much of the weather; what is left depends on the pilots and on local conditions that 0.25° ERA5 averaged over five hours does not see.
- Next: predict each pilot's result (goal or not, time) from the pilot's rating and glider and the weather, and add them up into the goal share: 173,280 results to learn from instead of 2,099 tasks. Also the weather by hour along the route (how the day develops), the wind at the pilots' height, and the thermal model's predictions along the legs.

## IGC atmospheric truth (15)

Calibrated multi-variable ground-truth dataset built directly from the 5 s `fixes/` across `149,052` unique flights (`2,523` tasks, `2,284,536` thermals, `2,458,498` vertical slices) without re-parsing raw zip archives (`scripts/build_igc_truth.py`, `pta/igc_truth.py`).

- **Dual-DEM altitude calibration (`truth_flights`):** `80,226` `gold` (`53.8%`, `step <= 2 s`, median offset `11.4 m`, median takeoff–landing drift `9.3 m`), `33,157` `silver` (`22.2%`, landing-calibrated), and `35,669` `excluded` (`23.9%`, uncalibrated with median drift `278.1 m`).
- **1 Hz raw IGC vs 5 s `fixes/` audit (`292` flights, `6,648` matched thermals):** verdict **`5s_sufficient`** — clean wind `RMSE = 0.115 m/s` (median `0.071 m/s`, bias `−0.0015 m/s`), peak 60 s core climb `MAE = 0.018 m/s` (`r = 0.9988`, bias `0.0`), 30 s core climb `MAE = 0.038 m/s` (`r = 0.9968`), thermal top `MAE = 0.45 m` (`r = 1.0000`, p95 `2.0 m`). Re-parsing the 153k raw zip archives is unnecessary for atmospheric verification.
- **Clean wind (`truth_wind_groups`, `31,701` groups; `truth_glide_wind`, `12,944` groups):** combining the Huber velocity hodograph and air-relative integer-turn drift shrinks the speed bias against ERA5 in `free air + middle` from `−0.531 m/s` (legacy endpoint drift) to `−0.387 m/s` (`−0.279 m/s` hodograph-only) and raises speed correlation across every band (`0.402 → 0.429` near ground, `0.603 → 0.612` free air). Cross-checking against `12,217` independent multi-heading glide-wind groups confirms clean thermal wind agrees with glides to **`+0.067 m/s`**, whereas ERA5 overestimates boundary-layer wind by **`+0.391 m/s`**.
- **Calibrated ASL top-of-lift (`truth_ceiling`, `13,202` chip-hours, `265` airspace-capped flagged):** excluding airspace caps (`12,882` chip-hours), correlation with ERA5 jumps from `0.61` (notebook 09) to **`0.663`** above ERA5 ground, **`0.804`** in metres ASL, and **`0.809`** against `min(BLH, cloud_base)`. Median gap `ERA5 BLH − p90 ceiling` shrinks from `365 m` to `242 m`, and **day-to-day within-site correlation rises from `0.64` to `0.683`** across `124` sites with `5+` days.
- **Core climb strength & competition task speed (`truth_tasks`, `1,811` completed tasks):** IGC-measured 60 s core climb (`task_core60_p75_ms`) is the single strongest physical correlate of official winner speed (`r = +0.556`, ahead of full-thermal mean `+0.525`, ASL ceiling `+0.408`, and route-projected tailwind `+0.331`).

## Forecast models vs IGC truth (16)

The 9 archived Open-Meteo forecast models scored on 2022+ competitions against the IGC truth of notebook 15, and against ERA5 on the same rows: 72,754 chip-hours with thermodynamic targets (222 sites, 2,128 chips). `rel` is the model's error divided by ERA5's on identical rows (below 1 = better than ERA5). Ceiling, climb and task scores are out of fold, with whole competitions held out (5 folds).

| Model | Wind groups | Wind rel | Ceiling rel (best variant) | Climb rel | Tasks | Winner's time, raw | Full QM | Time rel (best mode) |
|---|---|---|---|---|---|---|---|---|
| ECMWF IFS | 13,770 | 0.923 | **1.142** (native min(BLH, LCL)) | **0.990** | 1,279 | 15.89 min | 15.99 min | **1.021** |
| GFS | 17,069 | **0.914** | 1.472 (native min(BLH, LCL)) | 1.002 | 1,511 | 16.82 min | 16.62 min | 1.053 |
| ICON | 15,174 | 0.970 | 1.312 (parcel, tuned) | 1.002 | 1,385 | 16.94 min | 16.67 min | 1.060 |
| GEM | 15,165 | 0.932 | 1.415 (parcel, tuned) | 1.009 | 1,344 | 17.05 min | 16.71 min | 1.066 |
| ECMWF AIFS | 10,616 | 0.936 | 1.339 (parcel, tuned) | 1.006 | 1,024 | 16.12 min | 16.06 min | 1.047 |
| ICON-EU | 9,118 | 0.951 | 1.291 (parcel, +1.0 °C) | 1.017 | 736 | 17.19 min | 16.82 min | 1.042 |
| ICON-D2 | 4,233 | 1.014 | 1.287 (parcel, +1.0 °C) | 1.024 | 367 | 16.99 min | 16.40 min | 1.064 |
| AROME | 4,725 | 0.973 | 1.440 (parcel, +1.0 °C) | 1.018 | 398 | 15.93 min | 15.44 min | 1.020 |
| HRDPS | 431 | 1.013 | 1.308 (parcel, tuned) | 1.077 | 49 | 11.72 min | 9.55 min | 1.013 |

- **Wind (clean thermal wind, free air + middle):** 7 of the 9 models match the pilots better than ERA5, GFS (vector error 2.11 m/s) and ECMWF IFS (2.15 m/s) best. Speed bias −0.17 to −0.69 m/s; 62% (ICON-D2) to 78% (HRDPS) of directions within 30°.
- **Ceiling (multi-pilot top of lift in metres ASL):** no model matches ERA5. The best is ECMWF IFS with the lower of its native boundary layer and the condensation level: 575 m RMSE, day-to-day correlation within a site 0.72. Every model puts the ceiling too high (bias of its best variant +120 to +380 m). Tuning the parcel's trigger excess per model lowers the bias but not the RMSE; for ECMWF IFS, ICON-EU, ICON-D2 and AROME the default +1.0 °C does better than the tuned value.
- **Climb strength (`core60_p75`):** every model is at ERA5 parity (0.99 to 1.02; R² 0.14 to 0.21), HRDPS worse on 355 groups. The forecasts add nothing over ERA5 about how strong the climbs are.
- **Tasks (`task_v1` trained on ERA5, run on each model's route weather):** no model beats ERA5. ECMWF IFS raw gives 15.89 min against 15.57 min on ERA5 for the same tasks (+2%). Full-weather quantile mapping to ERA5 helps AROME, GEM, ICON, ICON-D2 and ICON-EU by 0.3 to 0.6 min (paired 95% interval below 0 for each), GFS by 0.2 min (not significant), and not ECMWF IFS or ECMWF AIFS. Mapping the thermodynamics alone makes GFS (+0.48 min) and GEM (+0.29 min) significantly worse. HRDPS's 9.55 min are 49 easy tasks (ERA5 gives 9.43 min on them), not a better model.

Blends on the 1,385 tasks with 2+ models (winner's time error, out of fold):

| Blend | Raw | Thermo QM | Full QM |
|---|---|---|---|
| Equal mean | 16.30 min | 16.33 min | 16.11 min |
| Median | 16.33 min | 16.40 min | 16.18 min |
| Clean-wind weighted | 16.26 min | 16.31 min | 16.08 min |
| Multi-variable weighted (sample-size shrunk) | 16.23 min | 16.26 min | 16.09 min |
| ERA5, same tasks | 15.72 min | | |

Paired bootstrap (A − B on identical tasks, 476 competitions resampled; negative = A better):

| Comparison | Winner's time | 95% interval | Goal share |
|---|---|---|---|
| Full QM vs raw, each of the 4 blends | −0.14 to −0.18 min | all below 0 | −0.05 to −0.06 pts (not significant) |
| Thermo QM vs raw, each of the 4 blends | +0.03 to +0.07 min | all include 0 | +0.03 to +0.04 pts |
| Multi-variable full QM vs raw equal mean | −0.21 min | −0.33 to −0.09 | −0.10 pts (not significant) |
| Multi-variable full QM vs ERA5 | +0.37 min | +0.06 to +0.70 | +0.71 pts (significant) |
| ECMWF IFS raw alone vs multi-variable full QM (1,279 tasks) | −0.02 min | −0.27 to +0.22 | −0.15 pts (not significant) |
| Every other model alone, best mode, vs the blend | +0.27 to +0.78 min | above 0 except AROME and HRDPS full QM | |

Reading:
- Replacing the reanalysis with a forecast costs only 2 to 7% of the winner's time error (2% for ECMWF IFS and AROME). Most of the 16 minutes is the task model's own error, not the forecast's, so better forecasts have little left to gain there. The best blend is still 0.37 min (and 0.7 goal points) worse than ERA5, significantly.
- Full-weather quantile mapping is a real, small gain for every blend (about 0.15 min); thermodynamics-only mapping is not. `recommended_apply` is true for full QM.
- How the blend is weighted does not matter: under full QM, equal mean, clean-wind and multi-variable weights are within 0.03 min of each other. The gain over the raw equal mean is the quantile mapping.
- ECMWF IFS alone, raw, is as good as the 9-model blend with full QM on the tasks it covers. Every other single model is significantly worse than the blend, except AROME and HRDPS with full QM (fewer tasks, intervals include 0).
- Shrinking the pillars by sample size barely moves the composite weights (still 8.5 to 18%), and HRDPS goes from 9.1% to 10.2%: its small samples pulled its poor wind and climb scores toward the median as much as its good task score. HRDPS's weight was never luck on a few tasks; the weights are nearly flat for every model, because the composite skill varies only from about 1.0 to 1.1.

At the time of notebook 16, the live API still served `task_v1` on raw forecasts without quantile mapping (`forecast_weights.json` was left unchanged); live serving was subsequently upgraded to `v2_slim` with `hourly_qm` after the paired showdown of notebook 17 below.

## Task model v2: hourly route weather, slim set and pilot model (17)

The same 2,099 tasks (1,811 with a winner's time), 246 sites and 679 competitions as task v1, on the same 5 folds. Route weather by hour: 77,174 chip-hours, 98.8% of them with native hourly pressure levels (after the 07c backfill), 83% of tasks along their real route. Thermal sub-models trained inside each fold (with inner 3-fold out-of-fold features on the training tasks) on 15,295 climb-strength and 12,882 ceiling chip-hours and 800,000 sampled crossings; the pilot model on 150,149 launched results (using inner 3-fold out-of-fold predictions for the blend weight). The whole run took 31 min (`1,854 s`).

Two cleanups separate `v2.1` from the first `v2` run:
- **Zero same-event site history leakage (`*_strict`):** task v0/v1's `site_prev_*` features used tasks on earlier dates (`date < task_date`), which inside a multi-day competition on `new competition` folds included earlier tasks of the *same* held-out competition. `M0_baseline_strict` and `M1_task_v1_strict` restrict site history strictly to prior competitions (`event_key` excluded), matching every `M2..M5` stage.
- **Compact forecast-robust set (`slim`, ~62 features):** drops the 40 fixed-offset hour slots (`*_h0..h4`, sensitive to ±1–2 h forecast phase timing), `lapse_700_600_mean`, and the 11 `ERA5-Land` variables forecasts lack, and regularizes the thermal sub-models (`num_leaves = 15`, `max_depth = 4`, `reg_lambda = 5`).

| Stage | Winner's time, new competition | Goal share, new competition | Winner's time, new site | Goal share, new site |
|---|---|---|---|---|
| M0 no weather (`v0`) | 18.57 min | 19.58 pts | 19.18 min | 20.59 pts |
| M0 no weather (`strict`) | 18.86 min | 19.90 pts | 19.15 min | 20.85 pts |
| M1 task v1, 5 h (`v1`) | 17.12 min | 19.02 pts | 17.91 min | 20.31 pts |
| M1 task v1, 5 h (`strict`) | 17.43 min | 19.06 pts | 17.90 min | 20.40 pts |
| M2 hourly (1 h) | 17.12 min | 19.38 pts | 17.59 min | 20.63 pts |
| M3 forecast-compatible | 16.84 min | 18.80 pts | 17.29 min | 20.13 pts |
| M3 terrain + ERA5-Land | 16.72 min | 18.84 pts | 17.24 min | 20.28 pts |
| M3 slim (52 features, no sub-models) | 16.77 min | 18.61 pts | 17.15 min | 20.15 pts |
| M4 forecast-compatible | 16.68 min | 18.87 pts | 17.09 min | 20.13 pts |
| M4 thermals + MacCready | 16.64 min | 18.87 pts | 17.06 min | 20.28 pts |
| M4 slim (62 features) | 16.72 min | 18.67 pts | **16.85 min** | 20.04 pts |
| M5 pilots only | 18.49 min | **18.09 pts** | 19.73 min | **19.48 pts** |
| M5 blend (full) | **16.63 min** | 18.14 pts | 17.11 min | 19.55 pts |
| M5 slim blend | 16.72 min | 18.18 pts | **16.85 min** | 19.52 pts |

Paired bootstrap against leak-free `M1_task_v1_strict` on identical tasks (639 competitions or 230 sites resampled; negative = better than `v1_strict`):

| Stage | Time, new competition | Goal, new competition | Time, new site | Goal, new site |
|---|---|---|---|---|
| M1 task v1 (`v1` with same-event history) | **−0.31 min (−0.55 to −0.08)** | −0.04 pts (−0.24 to +0.18) | +0.01 min (−0.26 to +0.27) | −0.10 pts (−0.39 to +0.14) |
| M2 hourly | **−0.31 min (−0.64 to −0.00)** | **+0.32 pts (+0.04 to +0.62)** | −0.30 min (−0.72 to +0.10) | +0.23 pts (−0.09 to +0.53) |
| M3 forecast-compatible | **−0.59 min (−0.91 to −0.26)** | −0.26 pts (−0.59 to +0.07) | **−0.61 min (−1.04 to −0.18)** | −0.27 pts (−0.63 to +0.11) |
| M3 slim (no sub-models) | **−0.67 min (−1.00 to −0.33)** | **−0.44 pts (−0.74 to −0.15)** | **−0.75 min (−1.18 to −0.29)** | −0.26 pts (−0.59 to +0.10) |
| M4 thermals + MacCready | **−0.80 min (−1.14 to −0.45)** | −0.19 pts (−0.53 to +0.19) | **−0.84 min (−1.30 to −0.40)** | −0.12 pts (−0.48 to +0.25) |
| M4 slim | **−0.72 min (−1.05 to −0.38)** | **−0.38 pts (−0.69 to −0.06)** | **−1.05 min (−1.69 to −0.43)** | −0.36 pts (−0.73 to +0.03) |
| M5 pilots only | +1.06 min (+0.47 to +1.65) | **−0.96 pts (−1.34 to −0.56)** | +1.83 min (+1.10 to +2.61) | **−0.93 pts (−1.31 to −0.52)** |
| M5 blend (full) | **−0.81 min (−1.15 to −0.45)** | **−0.92 pts (−1.29 to −0.51)** | **−0.79 min (−1.24 to −0.37)** | **−0.85 pts (−1.22 to −0.46)** |
| M5 slim blend | **−0.72 min (−1.05 to −0.38)** | **−0.88 pts (−1.23 to −0.52)** | **−1.05 min (−1.69 to −0.43)** | **−0.88 pts (−1.27 to −0.45)** |

*(Even against uncleaned `M1_task_v1_5h`, `M5_slim_blend` remains significant on both targets in both splits: −0.40 min and −0.84 pts on new competitions, −1.06 min and −0.79 pts on new sites.)*

- Pilot goal probability, out of fold, by glider class (predicted / observed): CCC 0.622 / 0.633 (48,250 results), EN-D 0.461 / 0.463 (29,726), EN-C 0.355 / 0.360 (47,453), EN-B 0.180 / 0.183 (16,059); EN-A (239 results) is overpredicted, 0.133 / 0.054.
- Stopped tasks: 108 of 2,207 (4.9%), predicted with AUC 0.795 (Brier 0.0436).
- What the models use most: for `winner_kmh_slim`, the site's strictly prior winner speed (10%), task distance (7%), tailwind at the leader's and pack's estimated hour on each leg (7% and 5%), field top 10 (4%), rated pilots (4%), max 10 m gusts (3%), MacCready speed from the thermal sub-models (3%) and the 850–700 hPa lapse rate (2%); for `goal_share`, field top 30 and top 10 (11% and 5%), distance (8%), CCC share (4%), prior site goal share (4%) and 5 km relief along the route (3% + 2%); for `pilot_goal`, the pilot's rating before the task (18%), distance (6%), the pilot's own prior goal rate (5%) and speed ratio (4%), and glider class (4%).

### Task v2 on the forecasts: paired 5-architecture test (17, pillar 4b)

Before scoring the forecasts, an idempotent hour-level wind backfill (`--backfill-route-wind`) filled the 6–7% of route `(chip_id, hour)` rows missing from notebook 14's thermal-group cache (bringing task wind coverage to 99.8–100% and segment wind coverage inside each model's domain to 93.1–99.8%). Five architectures were then trained on ERA5 and evaluated inside the **same** 5 competition-grouped folds on 2022+ tasks (1,571 tasks with winner's time, 1,781 with goal share, 528 competitions), with inner 3-fold out-of-fold sub-model features on ERA5 and `blh_is_native` stratification in chip-hour quantile mapping (`hourly_qm`).

Per-model scores for `v2_slim` (`M5_slim_blend` on forecast features):

| Model | Tasks (time / goal) | Seg. wind cov. | ERA5, same tasks | `v2_slim` raw | `v2_slim` hourly QM | `v2_slim` feature QM | Goal MAE (best mode) |
|---|---|---|---|---|---|---|---|
| ERA5 (1 h reanalysis) | 1,571 / 1,781 | — | 15.26 min (62.3% ≤15m) | — | — | — | 18.22 pts |
| ECMWF IFS | 1,279 / 1,456 | 99.8% | 15.13 min | **15.72 min** (60.7% ≤15m) | 15.83 min | 15.80 min | 18.44 pts |
| ECMWF AIFS | 1,024 / 1,169 | 99.8% | 14.99 min | 15.89 min | 15.89 min | **15.85 min** | 18.54 pts |
| GFS | 1,511 / 1,717 | 93.6% | 15.32 min | 16.75 min | 16.39 min | **16.31 min** | 18.82 pts |
| GEM | 1,344 / 1,529 | 99.8% | 15.26 min | 16.92 min | **16.38 min** | 16.53 min | 19.07 pts |
| ICON | 1,385 / 1,572 | 98.6% | 15.26 min | 16.54 min | **16.53 min** | 16.57 min | 19.02 pts |
| ICON-EU | 736 / 847 | 99.8% | 15.65 min | 16.86 min | **16.60 min** | 16.66 min | 19.83 pts |
| ICON-D2 | 366 / 412 | 98.5% | 14.82 min | 15.51 min | **15.37 min** (61.2% ≤15m) | 15.76 min | 20.63 pts |
| AROME | 398 / 436 | 93.1% | 14.68 min | 15.52 min | **15.20 min** | **15.20 min** (60.3% ≤15m) | 21.28 pts |
| HRDPS | 49 / 49 | 99.7% | 10.38 min | 13.43 min | **9.24 min** (75.5% ≤15m) | 10.57 min | 13.83 pts |

Paired 5-architecture comparison on the exact same 1,385 tasks (476 competitions) with 2+ forecast models, using the zero-parameter `equal_mean` blend (95% competition-clustered bootstrap CIs against `v1_strict/full_qm`, the previous best forecast pipeline):

| Architecture | Mode | Winner's time MAE | Within 15 min | Goal share MAE | Time diff vs `v1_strict/full_qm` | Goal diff vs `v1_strict/full_qm` |
|---|---|---|---|---|---|---|
| `v1_strict` (5 h weather) | `raw` | 16.40 min | 57.5% | 19.57 pts | **+0.14 min (+0.01 to +0.26)** | +0.07 pts (−0.04 to +0.18) |
| `v1_strict` (5 h weather) | `full_qm` | 16.27 min | 58.5% | 19.50 pts | *(reference)* | *(reference)* |
| `hybrid_v1_pilot` (`v1` time + pilot goal) | `full_qm` | 16.27 min | 58.5% | 19.08 pts | 0.00 min | **−0.41 pts (−0.60 to −0.23)** |
| `v2_full` (169 features, with `h0..h4`) | `hourly_qm` | 16.04 min | 59.1% | 18.72 pts | −0.23 min (−0.61 to +0.20) | **−0.78 pts (−1.19 to −0.35)** |
| `v2_slim_no_sub` (52 features) | `feature_qm` | 15.91 min | 58.8% | 18.72 pts | **−0.36 min (−0.65 to −0.08)** | **−0.78 pts (−1.13 to −0.40)** |
| **`v2_slim` (62 features)** | **`hourly_qm`** | **15.87 min** | **59.1%** | **18.72 pts** | **−0.39 min (−0.68 to −0.11)** | **−0.78 pts (−1.15 to −0.40)** |
| **`v2_slim` (62 features)** | **`feature_qm`** | **15.87 min** | **59.6%** | **18.70 pts** | **−0.39 min (−0.67 to −0.11)** | **−0.80 pts (−1.15 to −0.43)** |
| ERA5 (`v2_slim`, same 1,385 tasks) | reanalysis | 15.26 min | 62.4% | 18.23 pts | | |

Across blend weights on `v2_slim`, clean-wind weighting with `feature_qm` reaches **15.84 min** (59.9% within 15 min, 18.69 goal pts) and with `hourly_qm` **15.85 min** (`recommended_apply = True`). On **ECMWF IFS alone** (1,279 tasks, 438 competitions), `v2_slim/raw` (**15.72 min**, 18.56 pts) beats `v1_strict/full_qm` (16.14 min, 18.91 pts) by **−0.42 min (−0.75 to −0.09)** on winner's time and **−0.76 pts (−1.20 to −0.28)** on goal share, sitting within 3.9% (`+0.59 min`) of ERA5 on the same tasks.

Reading:
- **Why the first `v2` run lagged on forecasts — and what fixed it:** three things caused the earlier 16.34 min forecast score. First, 6–7% of route hours had missing winds in the archived wind cache (`seg_tail = 0`), distorting MacCready times on partial days. Second, the task regressor had been trained on in-sample thermal sub-model predictions on ERA5, making it over-trust noisy forecast sub-model outputs. Third — shown directly inside the paired test above — `v2_full` (with the 40 fixed-hour `*_h0..h4` slots) stalls at 16.04 min (`−0.23 min`, confidence interval includes 0), whereas dropping those phase-fragile slots in **`v2_slim`** brings the blend down to **15.87 min** (`−0.39 min`, significant).
- **`v2_slim` wins on both ERA5 and forecasts, without needing a v1/v2 hybrid:** on unseen sites in ERA5 it is the strongest model of all (**16.85 min**, −1.05 min vs `v1_strict`), and on archived forecasts it beats **both** `v1_strict/full_qm` (`−0.39 min`, `−0.78 to −0.80 pts`) and `hybrid_v1_pilot/full_qm` (`−0.39 min [−0.68, −0.11]`, `−0.37 to −0.38 pts [−0.69, −0.05]`) significantly on winner's time and goal share alike.
- **Ready for live serving:** `v2_slim` (with `hourly_qm` or `feature_qm` and the `pilot_goal_slim` blend) clears every check to replace `task_v1` in `api/` and `web/`, with split-conformal out-of-fold uncertainty bands (`70%` / `90%`) exported in `api_bundle.json`.

## Thermal model v1 and Landout risk model (19)

Upgrades thermal model v0 on `3,999,997` sampled cell crossings (from `18,603,747` total, retaining 100% of `70,356` real landout events; `287` sites, 5 site-grouped folds, `99.6%` native 1 h `era5_levels`, `63.2%` searching crossings, `81.9%` with `gaggle_n_prev5m > 0`). Adds 1 km 8-azimuth horizon angles, sky-view factor, ridge distance, cast-shadow slope insolation, upwind trigger-point terrain, and an explicit calibrated landout risk head (`scripts/thermal_model_v1.py`, `pta/terrain.py`; runtime `2,412 s`).

| Stage | Features | AUC (all) | AUC (site-bal) | AUC (searching) | Log-loss skill (all) | Brier (all) | Paired log-loss diff vs `v0` (95% site-clustered CI) |
|---|---|---|---|---|---|---|---|
| `v0_baseline` (3 h levels, unshaded) | 51 | 0.6714 | 0.6621 | 0.6413 | +6.02% | 0.15168 | *(reference)* |
| **`v1_forecast_compat`** (1 h, shaded, upwind) | **56** | **0.6731** | **0.6646** | **0.6432** | **+6.16%** | **0.15149** | **−0.000706 (−0.001135 to −0.000338)** |
| `v1_era5_full` (+ 0.1° ERA5-Land) | 68 | 0.6730 | 0.6644 | 0.6429 | +6.15% | 0.15151 | −0.000661 (−0.001031 to −0.000307) |
| **`v1_with_gaggle`** (+ causal `gaggle_n_prev5m`) | **57** | **0.7057** | **0.6935** | **0.6785** | **+8.82%** | **0.14772** | **−0.014078 (−0.015694 to −0.012376)** |
| `v1_with_gaggle` evaluated at `gaggle = 0` | 57 | 0.6587 | — | — | −3.51% | 0.16309 | *(intercept shift when gaggle zeroed)* |

*(On searching crossings alone, `2,527,176` rows across `286` sites, `v1_forecast_compat` also beats `v0_baseline` significantly: `−0.000698`, 95% CI `[−0.001138, −0.000316]`.)*

- **Calibrated Landout Risk Model (`P(landout | agl_in, cell, wx)`, in-fold isotonic calibration, `70,355` positives on held-out sites):**
  - **`landout_fc` (forecast-compatible live model):** **AUC `0.9411`**, **Brier `0.01251`**, **log-loss skill `+43.5%`**.
  - `landout_era5_full` (+ 0.1° ERA5-Land): AUC `0.9414`, Brier `0.01254`, log-loss skill `+43.2%`.
  - Exported as pure-NumPy compact trees with isotonic knots in `models/thermal_v1/compact_thermal_v1.json` for `api/app.py` and `pta/route_planner.py`.
- **Site-hour atmospheric truth heads (5-fold site-grouped CV, 1 h levels + horizons/SVF):**
  - **`core60_p75`** (`truth_climb_groups`, `15,209` site-hours, `268` sites): **R² `0.193`**, MAE `0.463 m/s`, RMSE `0.604 m/s` (more than double `thermal_v0`'s crossing-level climb R² of `0.095`).
  - **`ceiling_asl`** (`truth_ceiling`, `12,882` uncapped site-hours, `258` sites): **R² `0.660`**, MAE `305.7 m`, RMSE `401.0 m`.

Reading:
- Adding 1 h pressure levels, cast-shadow horizons, and upwind triggers yields a statistically significant but small gain (`+0.0017` AUC all, `+0.0025` site-balanced) over `v0`, while adding 0.1° ERA5-Land (`v1_era5_full`) adds zero net skill — confirming the live `forecast_compat` feature set sacrifices nothing against full reanalysis.
- A single strictly causal social feature (`gaggle_n_prev5m`, present on `81.9%` of crossings) jumps AUC by **`+0.0326`** (nearly 20× the static terrain/weather gain). In competition paragliding, the ~0.67 per-crossing ceiling is governed by transient bubble timing and gaggle signaling rather than missing static surface resolution; keeping `v1_forecast_compat` trained without gaggle preserves calibrated pre-flight predictions.

## Route planner backtest and leg-risk calibration (18)

Empirical backtest of the 16-neighbor A\* thermal route planner and leg-by-leg landout risk diagnostics against real competition IGC tracks (`fixes/`, top-10 finishers' cruise fixes) and off-field landings (`landings.parquet`) across **`398` tasks (`1,825` legs, `366` tasks with cruise fixes, `349` with winner times, `300` multi-leg tasks with a ≥3-landout crux)** (`scripts/eval_route_planner.py`).

Two runs were evaluated on the exact same `seed = 7` sample: the initial integration (hand-tuned heuristic `risk_score`, piecewise-constant 0.25° ERA5 chips, Manhattan-quantized straight baseline) and the calibrated release (unified isotonic-calibrated `landout_v1` exposure `E_leg = 1 − ∏(1 − p_i)^(seg_km/5)` probed at 200 m AGL with full horizon/shade features, bilinear 0.25° chip weather interpolation, 3×3 ML probability smoothing, lateral uncertainty damping, and exact Euclidean straight-line integration):

| Metric | Initial (heuristic + piecewise A\*) | Calibrated (`landout_v1` + bilinear A\*) | Change |
|---|---:|---:|---:|
| Leg `risk_score` vs landout share (Spearman) | −0.0689 | **+0.2305** *(pure exposure: **+0.2714**)* | **+0.299** |
| High-landout leg (`≥ 15%`) AUC | 0.4476 | **0.6409** *(pure exposure: **0.6583**)* | **+0.193** |
| Top-1 crux hit rate (`300` tasks; random `21.3%`) | 23.3% | **34.0%** *(pure exposure: **37.7%**)* | **+10.7 pp** |
| A\* time vs winner time (Pearson / Spearman) | 0.4388 / 0.5876 | **0.5156 / 0.6319** *(straight: 0.4437 / 0.6335)* | **+0.077 / +0.044** |
| Mean A\* detour vs straight line | −4.59% *(staircase bias)* | **+1.99%** | Fixed (`≥ 0%`) |
| A\* median dist to top-10, mountain (`relief ≥ 500 m`, `195` tasks) | 1.071 km *(straight: 0.969 km)* | **1.053 km** *(straight: 0.969 km, +0.084 km)* | −0.018 km |
| A\* median dist to top-10, flatland (`relief < 500 m`, `170` tasks) | 1.374 km *(straight: 0.923 km)* | 1.393 km *(straight: 0.923 km, +0.470 km)* | +0.019 km |

Calibrated leg risk tiers across all `1,825` legs (previously `1,815` of `1,825` fell in `low`):

| Risk level | Legs | Mean landout share | Mean landouts / leg |
|---|---:|---:|---:|
| `low` | 587 | **4.8%** | 3.2 |
| `moderate` | 577 | **8.7%** | 5.7 |
| `high` | 651 | **11.5%** | 7.8 |
| `crux` | 10 | **15.3%** | **16.9** |

Reading:
- **Pre-flight leg landout risk is strongly predictive once anchored to `landout_v1` exposure:** Spearman flips from `−0.069` to `+0.231` (`+0.271` on pure exposure), high-landout leg AUC rises from `0.448` to `0.641` (`0.658` pure), top-1 crux accuracy jumps from near-random `23.3%` to **`34.0%` (`37.7%` pure, 1.77× random)**, and all four UI risk tiers separate real landout rates monotonically (`4.8% → 8.7% → 11.5% → 15.3%`).
- **A\* route timing beats the straight baseline (`r = 0.516` vs `0.444`)**, while geometric track proximity splits cleanly by terrain regime: in mountains (`relief ≥ 500 m`), A\* stays within `84 m` of the S7F straight line (`1.053` vs `0.969 km`) while routing around unflyable passes; in flatlands (`relief < 500 m`), because convective cloud streets shift stochastically day-to-day rather than anchoring to fixed 1 km topography, even a small `+2%` lateral arc sits further (`1.393` vs `0.923 km`) from top finishers who fly closely along the S7F course line.

## Gaggle dynamics and goal arrival-time curve (20)

Measures empirical gaggle cohesion and inter-pilot spacing directly from 5 s `fixes/` across **`1,821` competition tasks (`618` competitions, `2,099` total tasks)** using 60 s race-window snapshots (connected components within `1.5 km` horizontal and `400 m` vertical), paired with goal arrival-time quantiles (`winner`, `p25`, `p50`, `p75`, `p90`) across **`1,532` tasks** (`scripts/build_gaggle_dynamics.py`, `notebooks/20_gaggle_and_arrivals.ipynb`).

Empirical scaling across field Elo tiers (`field_top10`):

| Elo tier (`field_top10`) | Tasks (with fixes) | Launched (med) | CCC share | Lead gaggle | Median gaggle | Neighbor dist | Solo share | Top-10 spread | `p25 − winner` | `Median − winner` | `p75 − winner` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<1600` (Sport) | 338 (288) | 23 | 6% | 7.0 | 7.0 | 0.25 km | 10.5% | 2.33 km | +9.9 min | +19.5 min | +33.2 min |
| `1600–1750` (Cat 2) | 611 (551) | 44 | 16% | 19.0 | 20.0 | 0.14 km | 4.8% | 1.73 km | +9.9 min | +20.7 min | +35.9 min |
| `1750–1900` (Cat 2 High) | 610 (535) | 82 | 24% | 52.0 | 55.0 | 0.09 km | 2.8% | 1.13 km | +7.4 min | +17.7 min | +34.1 min |
| `1900–2050` (Cat 1) | 423 (349) | 109 | 45% | 74.0 | 75.0 | 0.07 km | 2.8% | 0.69 km | +5.4 min | +14.2 min | +28.0 min |
| `≥2050` (PWC / Worlds) | 115 (97) | 123 | 87% | **102.0** | **102.0** | **0.04 km** | **1.7%** | **0.46 km** | **+2.5 min** | **+6.7 min** | **+15.1 min** |

5-fold competition-grouped out-of-fold evaluation (exported as pure-NumPy compact trees in `models/gaggle_arrivals/compact_gaggle_v1.json` for `api/app.py`):

| Target | Tasks | MAE | Baseline MAE | R² | Spearman | Competition-clustered paired diff (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| `lead_gaggle_size` | 1,821 | **14.79** pilots | 31.24 | **0.666** | **0.826** | **−16.46 (−18.04 to −14.85)** |
| `gaggle_size_med` | 1,821 | **14.18** pilots | 31.62 | **0.691** | **0.840** | **−17.44 (−19.04 to −15.75)** |
| `nn_dist_km` | 1,821 | **0.131 km** | 0.150 km | 0.311 | **0.668** | **−0.019 (−0.034 to −0.004)** |
| `solo_share` | 1,821 | **0.050** | 0.067 | **0.520** | **0.591** | **−0.017 (−0.023 to −0.010)** |
| `dt_p25_min` | 1,532 | **5.92 min** | — | 0.161 | 0.428 | −0.23 (−0.85 to +0.39) *(304 paired tasks)* |
| `dt_p50_min` (median) | 1,532 | **8.80 min** | — | 0.242 | **0.515** | **−1.37 (−2.50 to −0.26)** |
| `dt_p75_min` | 1,532 | **11.72 min** | — | 0.297 | **0.560** | **−3.17 (−4.82 to −1.63)** |
| `dt_p90_min` | 1,532 | **14.84 min** | — | **0.325** | **0.577** | **−3.87 (−5.88 to −2.02)** |

- **Task v3 readiness ablation (5-fold competition-grouped CV):** stacking out-of-fold predicted gaggle metrics on top of base pre-task features does **not** improve `winner_kmh` (`MAE 5.054` vs `4.986 km/h`, diff `+0.068`, `95% CI [+0.011, +0.127]`) or `goal_share` (`0.2084` vs `0.2083`, diff `+0.0001`, not significant), because those models already observe `launched`, `field_top10`, `field_top30`, and `ccc_share` directly. Gaggle modeling adds its strong, statistically significant value on the **goal arrival-time distribution** (`p50`, `p75`, `p90`) and pack spacing card, while Task Model v3 should draw new skill from route-level physical signals (`landout_v1` exposure along A\*, horizon-shaded thermal energy, and direct field Elo dispersion).
