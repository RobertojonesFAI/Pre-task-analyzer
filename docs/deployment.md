# Deployment

How the analyzer is served in production and what remains planned for higher availability.

## Live pieces

| Piece | Where | What it does |
|---|---|---|
| Web app (`web/`) | Cloudflare Pages (`pta.xcmeteo.com`, Astro + MapLibre) | Site explorer (200 m thermal hotspots, 1 km cells, 2D/3D relief), past tasks with browser-side `v2_slim` what-if predictions, task editor (turnpoints, cylinders, S7F distances, `.xctsk`/`.cup`/`.wpt`/GPX/QR import & export), A* thermal route, leg risk diagnostics and alternative tasks |
| API (`api/`) | Home server (Dell OptiPlex 7040: Intel i5-6500T, 4 cores, 16 GB RAM, SSD, Windows 11 Pro, `api/start.ps1`) reached through a Cloudflare Tunnel (`api.xcmeteo.com`) | Evaluates a task with the same Python code and compact `v2_slim` models used in training (`api_bundle.json`, `pilot_fields.parquet`, 1 h ERA5, 1 km `cells.parquet`, live Open-Meteo with `hourly_qm`): goal share, winner time, stop risk, difficulty, crux legs, 16-neighbor A* route and committee alternative tasks |

The tunnel is an outgoing connection from the server, so no router ports are opened and the home IP is not exposed. The API returns small JSON responses; static site data (`web/public/data/`) is deployed with the Pages build.

## Planned hardening

| Piece | Where | What it adds |
|---|---|---|
| Fallback API | Cloudflare Containers, same image, asleep unless needed | Takes over when the home tunnel does not answer (power or internet cut at home) |
| Worker in front | Cloudflare Workers | Routes `/api` to the tunnel or the fallback and caches evaluated tasks |
| Storage | R2 (models, precomputed hourly maps, self-hosted GLO-30 terrain tiles) and D1 (sites, waypoints, saved tasks) | Removes local disk coupling and enables live hourly thermal/landout tiles |
| Daily forecast cron | Home server or Worker cron | Precomputes hourly site thermal/landout grids before committees meet |
| Access | Cloudflare Access / xcmeteo.com sign-in | Optional access control for task committees and organisers |

## Cost

Cloudflare Pages and Tunnel run on the free tier today; adding Cloudflare Containers and R2 beyond the free tier requires the Workers Paid plan ($5/month, billed only while the fallback container runs).

## Forecast versus reanalysis

The models are trained on hourly ERA5 reanalysis and calibrated for live forecasts via chip-hour monotone quantile mapping (`hourly_qm`, preserving wind direction) verified out of fold on 2022+ archived Open-Meteo forecasts (notebook 17).

## Privacy

Only maps, models, anonymous numeric pilot vectors and aggregate numbers are published. Pilot names and individual tracks stay in the private Drive folder.
