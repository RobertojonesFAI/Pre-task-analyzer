# Web page

A static site (Astro + MapLibre GL) with a map of the competition sites and, per site:

- where pilots circled in thermals, at about 200 m: every thermal of the competition flights snapped to a square mosaic grid of ~200 m cells with 7 discrete terracotta steps (relative to the site's busiest cells), subtle per-step borders and a high-contrast outline with each cell's thermals, flights, mean climb and median top on hover (`scripts/export_hotspots.py`);
- the relief: a hillshade, and a 3D view (the "3D" button; tilt and turn with the right mouse button or two fingers) with the thermals, the cells and the task draped on the terrain. Elevations from the free [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) on AWS Open Data;
- the 1 km cells pilots crossed, drawn in the same discrete mosaic grid style, coloured by how often they found a climb there (observed) or by what the thermal model predicts; hovering a cell highlights it and shows its crossings, both shares and the mean climb rate;
- the site's past tasks: the route on the map, the weather along it, and the winner's time and goal share the task model predicted without having seen that competition, next to what happened;
- "what if": change a task's distance or start time and see the prediction move. The task model runs in the browser (`task_model.json`, LightGBM trees as nested arrays), so the site needs no server;
- the task planner (below) inside a mouse- and keyboard-resizable side panel (`280–680 px`, double-click to reset, saved in `localStorage`).

## Task planner

Every site opens directly with the task planner (and any past task card loads that day's task into it):

- turnpoints with a name, a type (takeoff, start of speed section, turnpoint, end of speed section, goal) and a cylinder radius; a start gate, a deadline and a goal cylinder or line. Start from the task as it was set, or click the map: on a waypoint the site's competitions used (the dots) or anywhere. Turnpoints can be dragged, reordered and inserted;
- the optimized task and speed-section distances of FAI Sporting Code S7F §7.2, on the WGS84 ellipsoid (the shortest route from launch touching every cylinder in order, from three starting configurations). On the 22 reference tasks of [pyxctsk](https://github.com/simonsteiner/pyxctsk) it agrees with that library to within a metre;
- import: XCTrack and SeeYou Navigator tasks (`.xctsk`, `.cup`, `.wpt`, GPX, and dense QR codes decoded locally with ZXing-C++ WebAssembly via `Scan QR` live auto-detecting camera, `Upload QR image` screenshot/photo upload, pasting a screenshot with `Cmd/Ctrl+V`, dragging and dropping an image/file onto the planner, or pasting `XCTSK:`/`XCTSKZ:` text). Waypoint files add their waypoints to the map to build a task from;
- export: an XCTrack QR code, `.xctsk`, SeeYou `.cup` (waypoints and task), Flymaster and CompeGPS `.wpt`, GPX;
- **live pilot field & Elo selector:** score the task for the past day's field, an active/upcoming **`civlcomps.org` competition** (selected from the site-sorted dropdown or pasted by URL, matched anonymously via CIVL ID / SHA-256 identity hash against `pilot_elo_index.parquet` with live WPRS and wing-class fallback), or 4 built-in level presets (`PWC`, `FAI Cat 1`, `FAI Cat 2 Open`, `Sport EN-C/B`);
- **with the API (`api/`):** live predictions from `v2_slim` across up to 10 Open-Meteo global/regional forecast models (individual model or Mean/Median blend with `hourly_qm` and calibrated out-of-fold uncertainty bands) or a past day's ERA5 weather, plus expected **gaggle size/spacing and goal arrival-time curve (`Winner / 25% / Median / 75% / 90%`)** flagged against the task deadline, the **1 km A\* thermal route** and **leg-by-leg `landout_v1` risk / crux table** (click any leg to zoom), task difficulty (`0–100`), and **2–3 alternative tasks** matching the committee's goal-% and duration targets.

The formats and the distances are in `src/scripts/xctask.ts` (no DOM, so it can be tested in Node); the editor is `src/scripts/planner.ts`. The waypoints and each task's settings come from `scripts/export_waypoints.py`:

```bash
python scripts/export_waypoints.py --db "G:/My Drive/IGCS/database" --web web/public/data
```

It reads `tasks/` in the web data, so run it after copying the exported data, and again whenever notebook 13 rewrites the tasks.

The thermal hotspots come from `scripts/export_hotspots.py` (a cell is published when thermals from at least two flights went up there; places and aggregates only):

```bash
python scripts/export_hotspots.py --db "G:/My Drive/IGCS/database" --web web/public/data
```

The page reads its data at runtime from `public/data/`, written by `scripts/export_web.py` (last step of notebook 09) and `scripts/task_model.py` (notebook 13), both into `database/web_data/` in Drive. That folder is not in git. It holds places and aggregates only, never pilot names or tracks.

`public/graph/index.html` is a static page, served at `/graph/`: the interactive graph of the project's code and docs linked from [docs/architecture.md](../docs/architecture.md). It loads vis-network from unpkg.

The basemap is OpenFreeMap's Positron style (free, no key). If it cannot load, the data still shows on a plain background.

## Run it locally

```bash
cd web
npm install
# copy the exported data, e.g. from Google Drive for desktop on Windows:
#   robocopy "G:\My Drive\IGCS\database\web_data" public\data /E
python ../scripts/export_waypoints.py --db "G:/My Drive/IGCS/database" --web public/data
python ../scripts/export_hotspots.py --db "G:/My Drive/IGCS/database" --web public/data
npm run dev          # http://localhost:4321
```

When `public/data/` is not present locally, `npm run dev` automatically proxies `/data` from `https://pta.xcmeteo.com` (override with `DATA_ORIGIN=...`, or set `DATA_ORIGIN=` to disable), so UI changes can be previewed with real site data before deploying. Production builds (`npm run build`) are unaffected.

## Publish on Cloudflare Pages

```bash
npm run build                                   # writes dist/ (with public/data copied in)
npx wrangler pages deploy dist --project-name pre-task-analyzer
```

The first `wrangler` run opens the browser to sign in to Cloudflare and creates the project; later runs only upload. A site can be opened directly on a site with its id in the address: `/#s785575`.
