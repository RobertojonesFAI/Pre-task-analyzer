# Results log

What each step has produced on the full database, in the order the notebooks run. Numbers are copied from the notebooks' output; `results/` holds the statistics and maps generated from the database itself (notebook 12). Both are refreshed every 10 to 15 commits.

Last update: 30 November 2026 (hourly pressure levels and 17 added).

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

The live API blends raw forecasts (median or mean) and does not apply quantile mapping yet; `forecast_weights.json` was not changed.

## Task model v2: hourly route weather and pilot model (17)

The same 2,099 tasks (1,811 with a winner's time), 246 sites and 679 competitions as task v1, on the same 5 folds. Route weather by hour: 77,174 chip-hours, 98.8% of them with native hourly pressure levels (after the 07c backfill), 83% of tasks along their real route. Thermal sub-models trained inside each fold on 15,295 climb-strength and 12,882 ceiling chip-hours and 800,000 sampled crossings; the pilot model on 150,149 launched results. The whole run took 50 min.

Each stage adds to the one before: M0 no weather, M1 task v1 (weather averaged over 5 h), M2 the weather by hour along the route with the wind at flight height on each leg at its estimated hour, M3 1 km route terrain and ERA5-Land (`forecast_compat`: without the ERA5-Land variables a forecast does not have), M4 the thermal sub-models with MacCready speed, M5 each pilot's goal and speed added up into the task (`pilot_agg`) and blended with M4 in each fold (`blend`).

| Stage | Winner's time, new competition | Goal share, new competition | Winner's time, new site | Goal share, new site |
|---|---|---|---|---|
| M0 no weather | 18.57 min | 19.58 pts | 19.18 min | 20.59 pts |
| M1 task v1 (5 h) | 17.12 min | 19.02 pts | 17.91 min | 20.31 pts |
| M2 hourly (1 h) | 17.10 min | 19.39 pts | 17.52 min | 20.66 pts |
| M3 forecast-compatible | 16.76 min | 18.82 pts | 17.37 min | 20.18 pts |
| M3 terrain + ERA5-Land | 16.77 min | 18.93 pts | 17.28 min | 20.10 pts |
| M4 forecast-compatible | **16.58 min** | 18.86 pts | 17.17 min | 20.13 pts |
| M4 thermals + MacCready | 16.65 min | 18.90 pts | **17.11 min** | 20.29 pts |
| M5 pilots only | 18.55 min | **18.11 pts** | 19.61 min | **19.48 pts** |
| M5 blend | 16.63 min | **18.11 pts** | 17.15 min | **19.48 pts** |

Paired bootstrap against task v1 on identical tasks (639 competitions or 230 sites resampled; negative = better than v1):

| Stage | Time, new competition | Goal, new competition | Time, new site | Goal, new site |
|---|---|---|---|---|
| M2 hourly | −0.02 min (−0.38 to +0.34) | **+0.38 pts (+0.07 to +0.70)** | −0.40 min (−0.81 to +0.01) | **+0.35 pts (+0.01 to +0.74)** |
| M3 forecast-compatible | −0.36 min (−0.73 to +0.00) | −0.20 pts (−0.55 to +0.15) | **−0.55 min (−1.02 to −0.11)** | −0.12 pts (−0.51 to +0.29) |
| M4 forecast-compatible | **−0.54 min (−0.90 to −0.18)** | −0.16 pts (−0.52 to +0.21) | **−0.74 min (−1.23 to −0.28)** | −0.18 pts (−0.53 to +0.22) |
| M4 thermals + MacCready | **−0.47 min (−0.86 to −0.07)** | −0.12 pts (−0.48 to +0.25) | **−0.80 min (−1.28 to −0.35)** | −0.01 pts (−0.40 to +0.42) |
| M5 pilots only | +1.42 min (+0.84 to +2.01) | **−0.91 pts (−1.28 to −0.52)** | +1.70 min (+1.01 to +2.51) | **−0.83 pts (−1.25 to −0.37)** |
| M5 blend | **−0.49 min (−0.87 to −0.09)** | **−0.91 pts (−1.28 to −0.52)** | **−0.76 min (−1.24 to −0.33)** | **−0.83 pts (−1.25 to −0.37)** |

- Pilot goal probability, out of fold, by glider class (predicted / observed): CCC 0.621 / 0.633 (48,250 results), EN-D 0.462 / 0.463, EN-C 0.356 / 0.360, EN-B 0.181 / 0.183; EN-A (239 results) is overpredicted, 0.131 / 0.054.
- Stopped tasks: 108 of 2,207 (4.9%), predicted with AUC 0.80 (Brier 0.044).
- What the models use most: for the winner's speed, the site's previous winner speed (10%), the task distance, the tailwind at the leader's and the pack's estimated hour on each leg (5% and 4%), the field's strength and the MacCready speed from the thermal sub-models; for the goal share, the field's strength (top 30 and top 10), the distance, the share of CCC gliders and the relief along the route; for each pilot's goal, the pilot's rating before the task (18%), the distance and the pilot's own past goal rate and speed.

### Task v2 on the forecasts (17, pillar 4b)

Task v2 trained on ERA5 inside each fold and run on each archived forecast model's hourly route weather, raw or with two quantile maps fitted on the training folds: chip-hour maps of every variable, keeping the wind direction (`hourly_qm`), and maps of the task-level features (`feature_qm`). Winner's time error, out of fold; the last two columns are task v1 on the same model's tasks (notebook 16).

| Model | Tasks | ERA5, same tasks | v2 raw | v2 hourly QM | v2 feature QM | v1 raw | v1 full QM |
|---|---|---|---|---|---|---|---|
| ECMWF IFS | 1,279 | 15.35 min | 16.44 min | 16.58 min | 16.40 min | 15.89 min | 15.99 min |
| GFS | 1,511 | 15.59 min | 17.48 min | 17.02 min | 16.85 min | 16.82 min | 16.62 min |
| ICON | 1,385 | 15.49 min | 17.08 min | 16.99 min | 17.05 min | 16.94 min | 16.67 min |
| GEM | 1,344 | 15.48 min | 17.35 min | 16.84 min | 17.00 min | 17.05 min | 16.71 min |
| ECMWF AIFS | 1,024 | 15.31 min | 16.58 min | 16.61 min | 16.54 min | 16.12 min | 16.06 min |
| ICON-EU | 736 | 16.09 min | 17.58 min | 17.38 min | 17.28 min | 17.19 min | 16.82 min |
| ICON-D2 | 366 | 15.12 min | 15.87 min | 15.81 min | 15.86 min | 16.99 min | 16.40 min |
| AROME | 398 | 15.08 min | 15.62 min | 15.24 min | 15.34 min | 15.93 min | 15.44 min |
| HRDPS | 49 | 9.89 min | 13.01 min | 9.90 min | 11.91 min | 11.72 min | 9.55 min |

Blends on the 1,385 tasks with 2+ models:

| Blend | v2 raw | v2 hourly QM | v2 feature QM | v1 raw | v1 full QM |
|---|---|---|---|---|---|
| Equal mean | 16.48 min | 16.37 min | 16.34 min | 16.30 min | 16.11 min |
| Median | 16.51 min | 16.45 min | 16.37 min | 16.33 min | 16.18 min |
| Clean-wind weighted | 16.47 min | 16.35 min | **16.31 min** | 16.26 min | 16.08 min |
| Multi-variable weighted | 16.47 min | 16.40 min | 16.35 min | 16.23 min | 16.09 min |
| ERA5, same tasks | 15.49 min | | | 15.72 min | |

Paired bootstrap (476 competitions resampled): feature QM against the same blend raw gains 0.12 to 0.16 min for each of the 4 blends (95% intervals all below 0; goal share unchanged), and hourly QM 0.07 to 0.11 min (intervals all include 0), so `feature_qm` is the recommended mode. The best blend, clean-wind weighted with feature QM, is 0.81 min (0.37 to 1.26) and 0.68 goal points (significant) worse than ERA5.

Reading:
- On ERA5, task v2 is better than v1 on both targets, significantly but modestly: 0.5 min (3%) on the winner's time and 0.9 points (5%) on the goal share for new competitions, 0.8 min and 0.8 points for new sites.
- The time gain comes from the thermal sub-models with MacCready speed and from the wind at each leg's estimated hour (the tailwinds are the most used weather features). The hourly slots alone (M2) add nothing to the time for new competitions and make the goal share significantly worse (+0.4 points). Terrain and ERA5-Land add nothing over the forecast-compatible features: M4 forecast-compatible is as good as the full M4.
- The goal share gain is all the pilot model's: 0.9 points, where none of the weather stages moves it significantly past v1. Alone it is poor at the winner's time (+1.4 min), so the blend takes the time from M4 and the goal share from the pilots. Its goal probability is calibrated within 1.2 points for every glider class but EN-A.
- Whether the native hourly pressure levels helped was not tested on its own (that needs the same run on the 3-hourly table); the flat M2 suggests the gain over interpolating every 3 h is small.
- **On the forecasts, v2 loses its lead.** Replacing ERA5 with a forecast costs v2 0.8 to 1.0 min (v1: 0.4 to 0.6 min), and on the same 1,385 tasks every v2 blend (16.31 to 16.51 min) is about 0.2 min worse than the matching v1 blend in notebook 16 (16.08 to 16.33 min), although v2 on ERA5 is 0.23 min better (15.49 against 15.72). ECMWF IFS raw goes from 15.89 min with v1 to 16.44 with v2. Only the regional AROME and ICON-D2 do better with v2. These two runs are not a paired test, so the size of the difference is not established, but its direction holds for every global model and ICON-EU. A likely reason: v2 relies on the details that forecasts get least right, the hour-by-hour wind at each leg and the thermals, so its features shift more between ERA5 and a forecast.
- For the live planner, which runs on forecasts, v2 is not yet shown to beat v1 with full QM on the winner's time. Before it goes into the API: score v1 and v2 on the same forecast inputs, paired, in one run, and try v2's goal share (the pilot model) with v1's winner's time.
