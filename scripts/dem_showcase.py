#!/usr/bin/env python3
"""Copernicus GLO-30 (30 m) terrain showcase and compact sample exporter.

Downloads only the required 1° x 1° Copernicus GLO-30 tiles into a temporary cache
(outside git), writes cropped 1 arc-second GeoTIFF samples (~1 MB/site) under
data/dem_samples/, and renders 2D/3D relief + 1 km model-cell showcase figures
into results/ for three contrasting flying sites:

  - Valle de Bravo, Mexico  (volcanic highlands & Lake Avandaro)
  - Annecy, France          (limestone pre-Alps & glacial trough)
  - King Mountain, Idaho    (Basin-and-Range fault scarp & Big Lost River Valley)

Can also regenerate every figure offline from data/dem_samples/ (--from-samples).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pta import grid, terrain  # noqa: E402

HALO_SAMPLE_CELLS = 3  # 0.03 deg (~3.3 km): exact halo for 300 m pixel TPI + 5x5 cell filters
NODATA_VAL = -9999.0


@dataclass(frozen=True)
class Landmark:
    name: str
    lat: float
    lon: float
    kind: str  # "launch", "lz", "peak", "water"
    dx_pt: float = 5.0
    dy_pt: float = 4.0
    ha: str = "left"


@dataclass(frozen=True)
class SiteSpec:
    slug: str
    title: str
    subtitle: str
    south: float
    north: float
    west: float
    east: float
    season_date: str
    utc_offset_h: float
    cam_elev: float
    cam_azim: float
    exag_3d: float
    contour_step_m: int
    water_max_elev_m: float | None
    landmarks: tuple[Landmark, ...]


SITES: tuple[SiteSpec, ...] = (
    SiteSpec(
        slug="valle_de_bravo",
        title="Valle de Bravo, Mexico",
        subtitle="Volcanic plateau, mesa canyons & Lake Avandaro (10 comps, 3,705 flights)",
        south=18.995,
        north=19.255,
        west=-100.245,
        east=-99.985,
        season_date="2026-01-25",
        utc_offset_h=-6.0,
        cam_elev=27.0,
        cam_azim=-132.0,
        exag_3d=2.2,
        contour_step_m=200,
        water_max_elev_m=1850.0,
        landmarks=(
            Landmark("El Penon", 19.0615, -100.0905, "launch", dx_pt=6, dy_pt=4, ha="left"),
            Landmark("Monte Alto", 19.1669, -100.1253, "launch", dx_pt=6, dy_pt=4, ha="left"),
            Landmark("Lake Avandaro", 19.1880, -100.1550, "water", dx_pt=-6, dy_pt=5, ha="right"),
            Landmark("Cerro Gordo", 19.1105, -100.1330, "peak", dx_pt=-6, dy_pt=-8, ha="right"),
        ),
    ),
    SiteSpec(
        slug="annecy",
        title="Annecy, French Alps",
        subtitle="Glacial trough lake, limestone cliffs & pre-Alpine ridges",
        south=45.725,
        north=45.965,
        west=6.045,
        east=6.385,
        season_date="2026-07-01",
        utc_offset_h=2.0,
        cam_elev=29.0,
        cam_azim=-132.0,
        exag_3d=1.8,
        contour_step_m=250,
        water_max_elev_m=500.0,
        landmarks=(
            Landmark("Col de la Forclaz", 45.8141, 6.2453, "launch", dx_pt=6, dy_pt=-8, ha="left"),
            Landmark("Planfait", 45.8548, 6.2230, "launch", dx_pt=6, dy_pt=5, ha="left"),
            Landmark("La Tournette (2351 m)", 45.8272, 6.2864, "peak", dx_pt=0, dy_pt=8, ha="center"),
            Landmark("Semnoz", 45.7920, 6.1050, "peak", dx_pt=6, dy_pt=4, ha="left"),
            Landmark("Lake Annecy", 45.8580, 6.1680, "water", dx_pt=-5, dy_pt=5, ha="right"),
        ),
    ),
    SiteSpec(
        slug="king_mountain",
        title="King Mountain, Idaho",
        subtitle="Lost River Range fault scarp & Big Lost River Valley (Moore, ID)",
        south=43.645,
        north=43.885,
        west=-113.465,
        east=-113.125,
        season_date="2026-07-15",
        utc_offset_h=-6.0,
        cam_elev=25.0,
        cam_azim=-152.0,
        exag_3d=2.0,
        contour_step_m=250,
        water_max_elev_m=None,
        landmarks=(
            Landmark("Upper Launch", 43.7687, -113.2891, "launch", dx_pt=6, dy_pt=5, ha="left"),
            Landmark("Glider Park LZ", 43.7631, -113.3439, "lz", dx_pt=-6, dy_pt=5, ha="right"),
            Landmark("King Mtn Crest", 43.7880, -113.2420, "peak", dx_pt=6, dy_pt=4, ha="left"),
            Landmark("Moore", 43.7355, -113.3665, "lz", dx_pt=-6, dy_pt=-8, ha="right"),
        ),
    ),
)


# ── Tile fetching & compact GeoTIFF sample reader/writer ─────────────────────


def ensure_s3_tiles(sites: tuple[SiteSpec, ...], cache_dir: Path) -> None:
    """Download required 1x1 deg Copernicus GLO-30 tiles into cache_dir."""
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed: set[tuple[int, int]] = set()
    halo = terrain.HALO_CELLS * grid.CELL_DEG
    for s in sites:
        for cid in grid.chips_in_box(s.south, s.north, s.west, s.east):
            cs, cn, cw, ce = terrain.chip_window(cid)
            needed.update(terrain.tiles_for_box(cs, cn, cw, ce))
        needed.update(terrain.tiles_for_box(s.south - halo, s.north + halo, s.west - halo, s.east + halo))

    session = requests.Session()
    for la, lo in sorted(needed):
        name = terrain.tile_name(la, lo)
        out = cache_dir / f"{name}.tif"
        if out.exists() and out.stat().st_size > 0:
            continue
        url = terrain.URL.format(name=name)
        print(f"  Fetching {name}.tif ...", flush=True)
        with session.get(url, stream=True, timeout=120) as r:
            if r.status_code == 404:
                continue
            r.raise_for_status()
            tmp = out.with_suffix(".tif.tmp")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(out)


def sample_bounds(site: SiteSpec) -> tuple[float, float, float, float]:
    h = HALO_SAMPLE_CELLS * grid.CELL_DEG
    return (
        round(site.south - h, 6),
        round(site.north + h, 6),
        round(site.west - h, 6),
        round(site.east + h, 6),
    )


def write_sample_geotiff(path: Path, z: np.ndarray, south: float, north: float, west: float, east: float) -> None:
    """Write a cropped 1 arc-sec GeoTIFF quantized to 1/8 m (exact binary float) + DEFLATE."""
    import rasterio
    from rasterio.transform import from_bounds

    path.parent.mkdir(parents=True, exist_ok=True)
    zq = np.where(np.isfinite(z), np.round(z * 8.0) / 8.0, NODATA_VAL).astype(np.float32)
    transform = from_bounds(west, south, east, north, zq.shape[1], zq.shape[0])
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=zq.shape[0],
        width=zq.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NODATA_VAL,
        compress="deflate",
        predictor=3,
        zlevel=9,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(zq, 1)
        dst.update_tags(
            SOURCE="Copernicus DEM GLO-30 (1 arc-second)",
            ATTRIBUTION="Copernicus DEM (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018",
            VERTICAL_QUANTIZATION_M="0.125",
        )


class SampleDEM:
    """Reads 1 arc-second windows directly from a cropped sample GeoTIFF."""

    def __init__(self, tif_path: Path):
        import rasterio

        with rasterio.open(tif_path) as src:
            z = src.read(1).astype(np.float32)
            if src.nodata is not None:
                z[z == src.nodata] = np.nan
            self._z = z
            self._tr = src.transform

    def window(self, south: float, north: float, west: float, east: float):
        r0, r1 = round(south * terrain.PX_PER_DEG), round(north * terrain.PX_PER_DEG)
        c0, c1 = round(west * terrain.PX_PER_DEG), round(east * terrain.PX_PER_DEG)
        lat = (r1 - np.arange(r1 - r0) - 0.5) / terrain.PX_PER_DEG
        lon = (c0 + np.arange(c1 - c0) + 0.5) / terrain.PX_PER_DEG
        tr = self._tr
        src_r = np.clip(np.floor((tr.f - lat) / -tr.e).astype(int), 0, self._z.shape[0] - 1)
        src_c = np.clip(np.floor((lon - tr.c) / tr.a).astype(int), 0, self._z.shape[1] - 1)
        return self._z[np.ix_(src_r, src_c)].copy(), lat, lon

    def sample(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        tr = self._tr
        r = np.clip(np.floor((tr.f - lat) / -tr.e).astype(int), 0, self._z.shape[0] - 1)
        c = np.clip(np.floor((lon - tr.c) / tr.a).astype(int), 0, self._z.shape[1] - 1)
        return self._z[r, c]


# ── Cell-grid extraction (exact pta.terrain formulas) ────────────────────────


def extract_window_cells(dem, site: SiteSpec) -> dict[str, np.ndarray]:
    """Compute 0.01 deg (~1 km) cell features over the site's display box using pta.terrain math."""
    h_cells = HALO_SAMPLE_CELLS
    h_deg = h_cells * grid.CELL_DEG
    z, lat, lon = dem.window(site.south - h_deg, site.north + h_deg, site.west - h_deg, site.east + h_deg)
    nodata = np.isnan(z)
    z = np.where(nodata, 0.0, z)

    dy = terrain.M_PER_DEG / terrain.PX_PER_DEG
    dx = dy * np.cos(np.radians(lat))[:, None]
    gy_rows, gx = np.gradient(z)
    g_north = -gy_rows / dy
    g_east = gx / dx
    grad = np.hypot(g_east, g_north)
    slope = np.degrees(np.arctan(grad))
    norm = np.sqrt(grad**2 + 1.0)
    n_east, n_north = -g_east / norm, -g_north / norm
    aspect = np.degrees(np.arctan2(n_east, n_north)) % 360.0
    smooth = ndimage.uniform_filter(z, 3)
    lap = ndimage.laplace(smooth) / dy**2
    tpi_px = z - ndimage.uniform_filter(z, 21)

    B = terrain._blocks
    zb = B(z)
    raw = {
        "elev_mean": zb.mean(-1),
        "elev_min": zb.min(-1),
        "elev_max": zb.max(-1),
        "elev_std": zb.std(-1),
        "slope_mean": B(slope).mean(-1),
        "slope_p90": np.percentile(B(slope), 90, axis=-1),
        "steep_share": (B(slope) > 25).mean(-1),
        "facing_east": B(n_east).mean(-1),
        "facing_north": B(n_north).mean(-1),
        "curvature": B(lap).mean(-1),
        "ridge_share": (B(tpi_px) > terrain.RIDGE_M).mean(-1),
        "valley_share": (B(tpi_px) < -terrain.RIDGE_M).mean(-1),
        "flat_share": (B(slope) < terrain.SLOPE_CLASSES[0][0]).mean(-1),
    }
    sector = (((aspect + 22.5) % 360.0) // 45.0).astype(np.int8)
    sb = B(sector)
    for k, (lo, hi, _) in enumerate(terrain.SLOPE_CLASSES):
        in_class = B((slope >= lo) & (slope < hi))
        for a, name in enumerate(terrain.ASPECTS):
            raw[f"sun_{name}_{k + 1}"] = (in_class & (sb == a)).mean(-1)

    em = raw["elev_mean"]
    raw["tpi_5km"] = em - ndimage.uniform_filter(em, 5, mode="nearest")
    raw["relief_5km"] = (
        ndimage.maximum_filter(raw["elev_max"], 5, mode="nearest")
        - ndimage.minimum_filter(raw["elev_min"], 5, mode="nearest")
    )

    n_rows = round((site.north - site.south) / grid.CELL_DEG)
    n_cols = round((site.east - site.west) / grid.CELL_DEG)
    sliced = {k: np.asarray(v[h_cells : h_cells + n_rows, h_cells : h_cells + n_cols], np.float32) for k, v in raw.items()}

    # Cell centres (rows run north to south, matching dem.window)
    cell_lats = site.north - (np.arange(n_rows) + 0.5) * grid.CELL_DEG
    cell_lons = site.west + (np.arange(n_cols) + 0.5) * grid.CELL_DEG
    clat_2d, clon_2d = np.meshgrid(cell_lats, cell_lons, indexing="ij")
    sliced["lat"] = clat_2d.astype(np.float32)
    sliced["lon"] = clon_2d.astype(np.float32)

    # Morning (09:00 local solar) & Afternoon (15:00 local solar) direct sun on slopes
    flat_cells = {k: v.ravel() for k, v in sliced.items()}
    base_day = np.datetime64(f"{site.season_date}T00:00:00")
    solar_offset_h = 0.5 * (site.west + site.east) / 15.0
    for tag, solar_h in (("morning", 9.0), ("afternoon", 15.0)):
        utc_s = round((solar_h - solar_offset_h) * 3600)
        when = np.full(clat_2d.size, base_day + np.timedelta64(utc_s, "s"))
        az, el = terrain.sun_position(flat_cells["lat"], flat_cells["lon"], when)
        sliced[f"sun_{tag}"] = terrain.sun_on_cell(flat_cells, az, el).reshape(n_rows, n_cols).astype(np.float32)
        sliced[f"solar_az_{tag}"] = np.float32(np.median(az))
        sliced[f"solar_el_{tag}"] = np.float32(np.median(el))

    sliced["sun_shift"] = sliced["sun_afternoon"] - sliced["sun_morning"]
    return sliced


def verify_against_chip_cells(full_dem: terrain.DEM, site: SiteSpec, win_cells: dict[str, np.ndarray]) -> float:
    """Verify that extract_window_cells agrees with pta.terrain.chip_cells across overlapping chips."""
    chips = grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6)
    by_cell: dict[int, tuple[float, float, float]] = {}
    for cid in chips:
        cc = terrain.chip_cells(cid, full_dem)
        if cc is None:
            continue
        for i, cell_id_val in enumerate(cc["cell_id"]):
            by_cell[int(cell_id_val)] = (
                float(cc["elev_mean"][i]),
                float(cc["ridge_share"][i]),
                float(cc["tpi_5km"][i]),
            )
    cids = grid.cell_id(win_cells["lat"].ravel(), win_cells["lon"].ravel())
    diffs = []
    for idx, cid_val in enumerate(cids):
        ref = by_cell.get(int(cid_val))
        if ref is not None:
            diffs.append(abs(float(win_cells["tpi_5km"].ravel()[idx]) - ref[2]))
    return max(diffs) if diffs else 0.0


# ── Shaded relief, water mask & 3D block diagram rendering ───────────────────


def detect_water_mask(z: np.ndarray, lat: np.ndarray, max_elev_m: float | None) -> np.ndarray:
    """Detect hydro-flattened lakes (> 0.8 km2 of near-zero gradient below max_elev_m)."""
    if max_elev_m is None:
        return np.zeros(z.shape, dtype=bool)
    dy = terrain.M_PER_DEG / terrain.PX_PER_DEG
    dx = dy * np.cos(np.radians(lat))[:, None]
    gy, gx = np.gradient(np.where(np.isnan(z), 0.0, z))
    slope_deg = np.degrees(np.arctan(np.hypot(gx / dx, -gy / dy)))
    cand = (slope_deg < 0.18) & (z <= max_elev_m) & np.isfinite(z)
    cand = ndimage.binary_opening(cand, structure=np.ones((3, 3)))
    lbl, n_lbl = ndimage.label(cand)
    if n_lbl == 0:
        return np.zeros(z.shape, dtype=bool)
    px_area_km2 = (dy * float(np.median(dx))) / 1e6
    min_px = max(int(round(0.8 / px_area_km2)), 400)
    sizes = np.bincount(lbl.ravel())
    keep = np.isin(lbl, np.flatnonzero(sizes >= min_px)) & (lbl > 0)
    return ndimage.binary_closing(keep, structure=np.ones((3, 3)))


def render_relief_rgb(z: np.ndarray, lat: np.ndarray, water_mask: np.ndarray) -> np.ndarray:
    """Multidirectional hillshade blended with subtle natural hypsometric tint -> float32 RGB [0, 1]."""
    from matplotlib.colors import LinearSegmentedColormap

    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    dy = terrain.M_PER_DEG / terrain.PX_PER_DEG
    dx = dy * np.cos(np.radians(lat))[:, None]
    gy_rows, gx = np.gradient(ndimage.gaussian_filter(zf, sigma=0.55))
    dz_dn = -gy_rows / dy
    dz_de = gx / dx

    z_exag = 1.35
    nx, ny, nz = -z_exag * dz_de, -z_exag * dz_dn, np.ones_like(zf)
    inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    nx, ny, nz = nx * inv_norm, ny * inv_norm, nz * inv_norm

    lights = [(315.0, 42.0, 0.52), (270.0, 38.0, 0.20), (355.0, 45.0, 0.16), (225.0, 35.0, 0.12)]
    shade = np.zeros_like(zf, dtype=np.float32)
    for az_deg, alt_deg, weight in lights:
        az, alt = math.radians(az_deg), math.radians(alt_deg)
        lx = math.cos(alt) * math.sin(az)
        ly = math.cos(alt) * math.cos(az)
        lz = math.sin(alt)
        cos_i = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        shade += weight * cos_i

    hypso_cmap = LinearSegmentedColormap.from_list(
        "pta_hypso",
        [
            (0.00, "#d7dec8"),
            (0.22, "#e5e3cc"),
            (0.48, "#e2d4b5"),
            (0.72, "#cdb294"),
            (0.90, "#b89c82"),
            (1.00, "#f2efe9"),
        ],
    )
    lo, hi = np.nanpercentile(zf, [2.0, 99.2])
    zn = np.clip((zf - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    base_rgb = hypso_cmap(zn)[..., :3].astype(np.float32)

    # Soft-light / multiply hillshade blend for high relief contrast without clipping highlights
    lum = np.clip(0.30 + 0.88 * shade, 0.18, 1.12)[..., None]
    rgb = np.clip(base_rgb * lum + 0.08 * (shade[..., None] - 0.5), 0.0, 1.0)

    if water_mask.any():
        water_fill = np.array([0.655, 0.792, 0.882], dtype=np.float32)  # #a7cae1
        shore_edge = ndimage.binary_dilation(water_mask, structure=np.ones((3, 3))) & ~water_mask
        rgb[water_mask] = water_fill
        rgb[shore_edge] = np.array([0.420, 0.576, 0.694], dtype=np.float32)
    return rgb


def draw_era5_Overlay(ax, site: SiteSpec, label_chips: bool = True) -> None:
    """Draw 0.25 deg ERA5 chip boundaries inside the site window."""
    chips = grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6)
    seen_lat, seen_lon = set(), set()
    for cid in chips:
        s, n, w, e = grid.chip_bounds(cid)
        for edge_lat in (s, n):
            if site.south + 0.004 < edge_lat < site.north - 0.004 and round(edge_lat, 4) not in seen_lat:
                seen_lat.add(round(edge_lat, 4))
                ax.axhline(edge_lat, color="#1d4f99", linestyle=(0, (5, 3)), linewidth=1.05, alpha=0.82, zorder=4)
        for edge_lon in (w, e):
            if site.west + 0.004 < edge_lon < site.east - 0.004 and round(edge_lon, 4) not in seen_lon:
                seen_lon.add(round(edge_lon, 4))
                ax.axvline(edge_lon, color="#1d4f99", linestyle=(0, (5, 3)), linewidth=1.05, alpha=0.82, zorder=4)
    if label_chips:
        ax.text(
            0.985,
            0.025,
            "dashed: ERA5 0.25° chip grid",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            color="#123566",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffffd8", "edgecolor": "none"},
            zorder=7,
        )


def draw_landmarks_2d(ax, site: SiteSpec, show_labels: bool = True, launches_only: bool = False) -> None:
    import matplotlib.patheffects as pe

    stroke = [pe.withStroke(linewidth=2.4, foreground="white")]
    for lm in site.landmarks:
        if launches_only and lm.kind != "launch":
            continue
        if not (site.south <= lm.lat <= site.north and site.west <= lm.lon <= site.east):
            continue
        if lm.kind == "launch":
            ax.scatter([lm.lon], [lm.lat], marker="^", s=54, color="#cf5222", edgecolor="white", linewidth=0.9, zorder=8)
        elif lm.kind == "lz":
            ax.scatter([lm.lon], [lm.lat], marker="o", s=34, color="#1d4f99", edgecolor="white", linewidth=0.9, zorder=8)
        elif lm.kind == "peak":
            ax.scatter([lm.lon], [lm.lat], marker="D", s=24, color="#3b3a36", edgecolor="white", linewidth=0.8, zorder=8)
        if show_labels:
            col = "#8f2d0c" if lm.kind == "launch" else ("#265077" if lm.kind in ("water", "lz") else "#2b2a27")
            weight = "bold" if lm.kind == "launch" else "normal"
            style = "italic" if lm.kind == "water" else "normal"
            ax.annotate(
                lm.name,
                xy=(lm.lon, lm.lat),
                xytext=(lm.dx_pt, lm.dy_pt),
                textcoords="offset points",
                ha=lm.ha,
                va="center",
                fontsize=7.6,
                fontweight=weight,
                fontstyle=style,
                color=col,
                path_effects=stroke,
                zorder=9,
            )


def draw_scalebar(ax, site: SiteSpec, km: float = 5.0) -> None:
    mid_lat = 0.5 * (site.south + site.north)
    dlon = km / (111.32 * math.cos(math.radians(mid_lat)))
    x0 = site.west + 0.055 * (site.east - site.west)
    y0 = site.south + 0.055 * (site.north - site.south)
    ax.plot([x0, x0 + dlon], [y0, y0], color="#1f1e1b", linewidth=2.4, solid_capstyle="butt", zorder=9)
    ax.plot([x0, x0 + dlon], [y0, y0], color="white", linewidth=4.2, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + 0.5 * dlon,
        y0 + 0.014 * (site.north - site.south),
        f"{km:.0f} km",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color="#1f1e1b",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ffffffcc", "edgecolor": "none"},
        zorder=9,
    )


def format_latlon_ax(ax, site: SiteSpec, show_ticks: bool = True) -> None:
    mid_lat = 0.5 * (site.south + site.north)
    ax.set_xlim(site.west, site.east)
    ax.set_ylim(site.south, site.north)
    ax.set_aspect(1.0 / math.cos(math.radians(mid_lat)))
    for spine in ax.spines.values():
        spine.set_edgecolor("#b8b6ad")
        spine.set_linewidth(0.7)
    if show_ticks:
        ax.tick_params(labelsize=7.2, colors="#57564f", length=2.5)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_3d_block(ax3d, z: np.ndarray, lat: np.ndarray, lon: np.ndarray, rgb: np.ndarray, site: SiteSpec, dem) -> None:
    """Render a true-metric 3D cartographic block diagram with precomputed hillshade RGB and pedestal walls."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    target_n = 280
    sr = max(1, z.shape[0] // target_n)
    sc = max(1, z.shape[1] // target_n)
    z3 = np.where(np.isfinite(z[::sr, ::sc]), z[::sr, ::sc], np.nanmedian(z)) / 1000.0  # km
    rgb3 = rgb[::sr, ::sc]
    lat3 = lat[::sr]
    lon3 = lon[::sc]

    mid_lat = 0.5 * (site.south + site.north)
    cos_lat = math.cos(math.radians(mid_lat))
    x_km = (lon3 - site.west) * 111.32 * cos_lat
    y_km = (lat3 - site.south) * 111.32
    X, Y = np.meshgrid(x_km, y_km)

    # Cell facecolors = average of 4 corner RGBs
    fc = 0.25 * (rgb3[:-1, :-1] + rgb3[1:, :-1] + rgb3[:-1, 1:] + rgb3[1:, 1:])
    alpha = np.ones((*fc.shape[:2], 1), dtype=np.float32)
    rgba = np.concatenate([fc, alpha], axis=-1)

    ax3d.plot_surface(
        X,
        Y,
        z3,
        facecolors=rgba,
        rstride=1,
        cstride=1,
        shade=False,
        antialiased=True,
        linewidth=0,
        zorder=2,
    )

    # Front-facing pedestal apron walls only (prevents Matplotlib 3D z-order silhouette artifacts)
    z_min = float(np.min(z3))
    z_max = float(np.max(z3))
    z_base = z_min - max(0.12 * (z_max - z_min), 0.10)
    az_rad = math.radians(site.cam_azim)
    edges = []
    if math.sin(az_rad) < 0:
        edges.append((X[-1, :], Y[-1, :], z3[-1, :], "#cbc7bc"))  # south edge (y = 0)
    else:
        edges.append((X[0, :], Y[0, :], z3[0, :], "#cbc7bc"))     # north edge (y = max)
    if math.cos(az_rad) < 0:
        edges.append((X[:, 0], Y[:, 0], z3[:, 0], "#bebaaeff"))   # west edge (x = 0)
    else:
        edges.append((X[:, -1], Y[:, -1], z3[:, -1], "#bebaaeff"))  # east edge (x = max)
    polys = []
    pcols = []
    for ex, ey, ez, col in edges:
        verts = list(zip(ex, ey, ez)) + [(ex[-1], ey[-1], z_base), (ex[0], ey[0], z_base)]
        polys.append(verts)
        pcols.append(col[:7])
    wall = Poly3DCollection(polys, facecolors=pcols, edgecolors="#8e8b82", linewidths=0.4, zorder=3)
    ax3d.add_collection3d(wall)

    # Mark launches on the 3D surface with vertical pins
    import matplotlib.patheffects as pe

    stroke = [pe.withStroke(linewidth=2.2, foreground="white")]
    base_pin_h = 0.14 * max(z_max - z_min, 0.6)
    launch_idx = 0
    for lm in site.landmarks:
        if lm.kind != "launch":
            continue
        pin_h = base_pin_h * (1.0 + 0.28 * (launch_idx % 2))
        launch_idx += 1
        lx = (lm.lon - site.west) * 111.32 * cos_lat
        ly = (lm.lat - site.south) * 111.32
        lz = float(dem.sample([lm.lat], [lm.lon])[0]) / 1000.0
        if not np.isfinite(lz):
            continue
        ax3d.plot([lx, lx], [ly, ly], [lz, lz + pin_h], color="white", linewidth=2.2, zorder=10)
        ax3d.plot([lx, lx], [ly, ly], [lz, lz + pin_h], color="#cf5222", linewidth=1.2, zorder=11)
        ax3d.scatter([lx], [ly], [lz + pin_h], marker="v", s=38, color="#cf5222", edgecolor="white", linewidth=0.7, depthshade=False, zorder=12)
        ax3d.text(
            lx,
            ly,
            lz + pin_h * 1.22,
            lm.name,
            fontsize=7.2,
            fontweight="bold",
            color="#8f2d0c",
            ha="center",
            va="bottom",
            path_effects=stroke,
            zorder=13,
        )

    x_span = float(x_km[-1] - x_km[0])
    y_span = float(y_km[0] - y_km[-1])
    z_span = max((z_max - z_base) * site.exag_3d, 2.2)
    ax3d.set_xlim(0, x_span)
    ax3d.set_ylim(0, y_span)
    ax3d.set_zlim(z_base, z_max + base_pin_h * 1.9)
    ax3d.set_box_aspect((x_span, y_span, z_span), zoom=1.30)
    ax3d.view_init(elev=site.cam_elev, azim=site.cam_azim)
    ax3d.set_axis_off()


# ── Figure builders ──────────────────────────────────────────────────────────


def make_cmaps():
    from matplotlib.colors import LinearSegmentedColormap

    tpi_cmap = LinearSegmentedColormap.from_list(
        "pta_tpi",
        ["#1d4f99", "#5c8fd6", "#f3f2ef", "#eb7a44", "#9e2f0e"],
    )
    ridge_cmap = LinearSegmentedColormap.from_list(
        "pta_ridge",
        ["#f4f2ec", "#fbd3bd", "#f39c6b", "#eb6834", "#cf5222", "#7d2408"],
    )
    sun_cmap = LinearSegmentedColormap.from_list(
        "pta_sun",
        ["#1b2845", "#335c81", "#659157", "#e6be53", "#eb6834", "#fff1a8"],
    )
    shift_cmap = LinearSegmentedColormap.from_list(
        "pta_shift",
        ["#16427d", "#5b8fd4", "#f3f2ef", "#ef854c", "#a3320c"],
    )
    return tpi_cmap, ridge_cmap, sun_cmap, shift_cmap


def save_compact_png(fig, out_path: Path) -> None:
    """Save figure and apply high-quality 256-colour PNG quantization + zlib optimization."""
    import io
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    pal = img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    pal.save(out_path, format="PNG", optimize=True)


def render_site_sheet(
    site: SiteSpec,
    z: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    rgb: np.ndarray,
    cells: dict[str, np.ndarray],
    dem,
    out_path: Path,
) -> None:
    """Render a detailed 2x3 inspection sheet for one site."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tpi_cmap, ridge_cmap, sun_cmap, _ = make_cmaps()
    fig = plt.figure(figsize=(14.2, 9.0), dpi=155, facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, bottom=0.06, top=0.895, wspace=0.17, hspace=0.25)

    extent = [site.west, site.east, site.south, site.north]

    # 1. 30 m Shaded Relief + Contours + ERA5 Grid
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb, extent=extent, origin="upper", interpolation="bilinear")
    levels = np.arange(
        math.ceil(float(np.nanmin(z)) / site.contour_step_m) * site.contour_step_m,
        float(np.nanmax(z)),
        site.contour_step_m,
    )
    if len(levels) > 0:
        ax1.contour(lon, lat, z, levels=levels, colors="#3a3832", linewidths=0.32, alpha=0.42, zorder=3)
    draw_era5_Overlay(ax1, site, label_chips=True)
    draw_landmarks_2d(ax1, site, show_labels=True)
    draw_scalebar(ax1, site, km=5.0)
    format_latlon_ax(ax1, site, show_ticks=True)
    z_lo, z_hi = round(float(np.nanmin(z))), round(float(np.nanmax(z)))
    ax1.set_title(f"30 m GLO-30 relief ({z_lo:,}–{z_hi:,} m)", fontsize=10, fontweight="bold", loc="left", color="#1f1e1b")

    # 2. 3D Block Diagram
    ax2 = fig.add_subplot(gs[0, 1], projection="3d", facecolor="white")
    draw_3d_block(ax2, z, lat, lon, rgb, site, dem)
    ax2.set_title(
        f"3D surface block ({site.exag_3d:.1f}x vertical, az {site.cam_azim:.0f}°)",
        fontsize=10,
        fontweight="bold",
        loc="left",
        color="#1f1e1b",
        pad=2,
    )

    # Helper to draw a 1 km cell panel with subtle 30 m relief context + colorbar
    def cell_panel(spec_slot, data, cmap, vmin, vmax, title, unit):
        ax = fig.add_subplot(spec_slot)
        ax.imshow(rgb, extent=extent, origin="upper", alpha=0.20, interpolation="bilinear")
        im = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=0.88,
            interpolation="nearest",
        )
        draw_era5_Overlay(ax, site, label_chips=False)
        draw_landmarks_2d(ax, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax, site, show_ticks=True)
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left", color="#1f1e1b")
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
        cb.ax.tick_params(labelsize=7.2, colors="#57564f")
        if unit:
            cb.set_label(unit, fontsize=7.5, color="#57564f")
        return ax

    # 3. 1 km TPI (5 km neighbourhood)
    tpi_lim = max(round(float(np.nanpercentile(np.abs(cells["tpi_5km"]), 98)), -1), 150.0)
    cell_panel(gs[0, 2], cells["tpi_5km"], tpi_cmap, -tpi_lim, tpi_lim, "1 km cell TPI (5 km neighbourhood)", "m")

    # 4. 1 km Sub-grid Ridge Share (300 m TPI > +15 m)
    r_max = max(round(float(np.nanpercentile(100.0 * cells["ridge_share"], 99)), 0), 25.0)
    cell_panel(gs[1, 0], 100.0 * cells["ridge_share"], ridge_cmap, 0.0, r_max, "1 km sub-grid ridge share (300 m)", "%")

    # 5 & 6. Morning vs Afternoon Direct Sun on Slopes (symmetric local solar hours)
    az_m, el_m = float(cells["solar_az_morning"]), float(cells["solar_el_morning"])
    az_a, el_a = float(cells["solar_az_afternoon"]), float(cells["solar_el_afternoon"])
    cell_panel(
        gs[1, 1],
        cells["sun_morning"],
        sun_cmap,
        0.10,
        0.95,
        f"1 km slope sun — 09:00 solar (az {az_m:.0f}°, el {el_m:.0f}°)",
        "relative",
    )
    cell_panel(
        gs[1, 2],
        cells["sun_afternoon"],
        sun_cmap,
        0.10,
        0.95,
        f"1 km slope sun — 15:00 solar (az {az_a:.0f}°, el {el_a:.0f}°)",
        "relative",
    )

    fig.suptitle(
        f"{site.title} — Copernicus GLO-30 DEM (30 m) to 1 km model cells",
        x=0.045,
        y=0.965,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        color="#181715",
    )
    fig.text(
        0.045,
        0.932,
        f"{site.subtitle}  |  Solar date: {site.season_date} (local solar time)  |  Triangles mark launches; dashed blue lines mark 0.25° ERA5 chips",
        ha="left",
        fontsize=8.8,
        color="#57564f",
    )
    save_compact_png(fig, out_path)
    plt.close(fig)


def render_overview(bundle: list[tuple[SiteSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, object]], out_path: Path) -> None:
    """Render the 3-site x 4-column overview figure embedded in README.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tpi_cmap, _, _, shift_cmap = make_cmaps()
    fig = plt.figure(figsize=(14.4, 10.6), dpi=155, facecolor="white")
    gs = fig.add_gridspec(3, 4, left=0.04, right=0.98, bottom=0.04, top=0.90, wspace=0.14, hspace=0.22)

    col_titles = [
        "30 m GLO-30 relief & ERA5 chips",
        "3D terrain block diagram",
        "1 km cell TPI (5 km ridges/basins)",
        "1 km slope sun shift (15:00 − 09:00 solar)",
    ]

    for row_idx, (site, z, lat, lon, rgb, cells, dem) in enumerate(bundle):
        extent = [site.west, site.east, site.south, site.north]
        z_lo, z_hi = round(float(np.nanmin(z))), round(float(np.nanmax(z)))

        # Col 0: 30 m Relief
        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(rgb, extent=extent, origin="upper", interpolation="bilinear")
        draw_era5_Overlay(ax0, site, label_chips=(row_idx == 0))
        draw_landmarks_2d(ax0, site, show_labels=True)
        draw_scalebar(ax0, site, km=5.0)
        format_latlon_ax(ax0, site, show_ticks=False)
        ax0.set_ylabel(f"{site.title}\n({z_lo:,}–{z_hi:,} m)", fontsize=9.2, fontweight="bold", color="#1f1e1b", labelpad=8)
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=8)

        # Col 1: 3D Block
        ax1 = fig.add_subplot(gs[row_idx, 1], projection="3d", facecolor="white")
        draw_3d_block(ax1, z, lat, lon, rgb, site, dem)
        if row_idx == 0:
            ax1.set_title(col_titles[1], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=4)

        # Col 2: 1 km TPI_5km
        ax2 = fig.add_subplot(gs[row_idx, 2])
        tpi_lim = max(round(float(np.nanpercentile(np.abs(cells["tpi_5km"]), 98)), -1), 150.0)
        ax2.imshow(rgb, extent=extent, origin="upper", alpha=0.18, interpolation="bilinear")
        im2 = ax2.imshow(
            cells["tpi_5km"],
            extent=extent,
            origin="upper",
            cmap=tpi_cmap,
            vmin=-tpi_lim,
            vmax=tpi_lim,
            alpha=0.88,
            interpolation="nearest",
        )
        draw_era5_Overlay(ax2, site, label_chips=False)
        draw_landmarks_2d(ax2, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax2, site, show_ticks=False)
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.042, pad=0.02)
        cb2.ax.tick_params(labelsize=6.8, colors="#57564f")
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=8)

        # Col 3: Afternoon - Morning slope sunlight shift
        ax3 = fig.add_subplot(gs[row_idx, 3])
        sh_lim = max(round(float(np.nanpercentile(np.abs(cells["sun_shift"]), 98)), 2), 0.18)
        ax3.imshow(rgb, extent=extent, origin="upper", alpha=0.18, interpolation="bilinear")
        im3 = ax3.imshow(
            cells["sun_shift"],
            extent=extent,
            origin="upper",
            cmap=shift_cmap,
            vmin=-sh_lim,
            vmax=sh_lim,
            alpha=0.88,
            interpolation="nearest",
        )
        draw_era5_Overlay(ax3, site, label_chips=False)
        draw_landmarks_2d(ax3, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax3, site, show_ticks=False)
        cb3 = fig.colorbar(im3, ax=ax3, fraction=0.042, pad=0.02)
        cb3.ax.tick_params(labelsize=6.8, colors="#57564f")
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=8)

    fig.suptitle(
        "From 30 m Copernicus GLO-30 terrain to 1 km model cells and 0.25° ERA5 chips",
        x=0.04,
        y=0.962,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        color="#181715",
    )
    fig.text(
        0.04,
        0.932,
        "Valle de Bravo (Mexico), Annecy (French Alps) and King Mountain (Idaho): 30 m relief, 3D surface, 5 km topographic position, and morning-to-afternoon slope heating",
        ha="left",
        fontsize=8.8,
        color="#57564f",
    )
    save_compact_png(fig, out_path)
    plt.close(fig)


# ── Markdown docs (results/DEM.md & data/dem_samples/README.md) ──────────────


def write_samples_readme(samples_dir: Path, summaries: list[dict]) -> None:
    lines = [
        "# Copernicus GLO-30 DEM samples",
        "",
        "Compact 1 arc-second (~30 m) GeoTIFF crops around three flying sites, used by",
        "`scripts/dem_showcase.py --from-samples` so the terrain pipeline and figures in",
        "`results/` can be inspected or regenerated without downloading full 1° x 1° tiles.",
        "",
        "| File | Site | Bounds (`S, N, W, E`, incl. 0.03° halo) | Pixels (`H x W`) | Elevation (m) | Size |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        b = s["sample_bounds"]
        lines.append(
            f"| `{s['tif_name']}` | {s['title']} | `{b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f}, {b[3]:.2f}` | "
            f"`{s['sample_shape'][0]} x {s['sample_shape'][1]}` | "
            f"{s['elev_min_m']:,}–{s['elev_max_m']:,} m | {s['tif_mb']:.2f} MB |"
        )
    lines += [
        "",
        "## Format and loading",
        "",
        "- **CRS:** `EPSG:4326` (WGS84 geographic, pixel edges on exact arc-seconds, matching `pta/terrain.py`).",
        "- **Encoding:** `float32` metres above sea level quantized to `0.125 m` (`1/8 m`) with `DEFLATE` (`PREDICTOR=3`), `nodata = -9999.0`.",
        "- **Halo:** each file includes a `0.03°` (3-cell) margin outside the display window so 300 m pixel TPI and 5 x 5 cell neighbourhood filters (`tpi_5km`, `relief_5km`) have no edge artifacts.",
        "",
        "```python",
        "import rasterio",
        "",
        "with rasterio.open('data/dem_samples/annecy.tif') as src:",
        "    z = src.read(1)  # float32 elevation in metres",
        "```",
        "",
        "Regenerate the figures in `results/` offline from these crops:",
        "",
        "```bash",
        "python3 scripts/dem_showcase.py --from-samples",
        "```",
        "",
        "## Attribution",
        "",
        "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018",
        "provided under COPERNICUS by the European Union and ESA; accessed from the public AWS Open Data mirror",
        "(`s3://copernicus-dem-30m`).",
        "",
    ]
    (samples_dir / "README.md").write_text("\n".join(lines))


def write_results_dem_md(out_dir: Path, summaries: list[dict]) -> None:
    lines = [
        "# Terrain showcase (Copernicus GLO-30)",
        "",
        "Generated by `scripts/dem_showcase.py` from 1 arc-second (~30 m) Copernicus GLO-30 elevation data",
        "(cropped GeoTIFF samples in [`../data/dem_samples/`](../data/dem_samples/)).",
        "",
        "Every site in the database is split into `0.25°` weather chips aligned with ERA5 (~27 km) and `0.01°`",
        "(~1 km) terrain cells inside them (`pta/grid.py`, `pta/terrain.py`). From the `36 x 36` DEM pixels inside",
        "each 1 km cell — plus a halo around the chip — `pta/terrain.py` extracts elevation, slope, 8-sector aspect",
        "shares across three slope classes, 300 m local ridge and valley shares, 5 km topographic position (`tpi_5km`)",
        "and relief, and direct sunlight on the cell's slopes (`sun_on_cell`) at each hour of the day.",
        "",
        "![Overview of Valle de Bravo, Annecy and King Mountain](dem_overview.png)",
        "",
        "## Summary of extracted 1 km cell features",
        "",
        "| Site | Window (`km`) | 1 km cells | ERA5 chips touched | Elevation (`min–max`) | Max 5 km relief | 95th pct `slope_p90` | Max 300 m `ridge_share` |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['title']}** | {s['span_ns_km']:.1f} x {s['span_ew_km']:.1f} | {s['n_cells']:,} | "
            f"{s['n_chips']} | {s['elev_min_m']:,}–{s['elev_max_m']:,} m | {s['max_relief_5km_m']:,} m | "
            f"{s['p95_slope_p90_deg']:.1f}° | {s['max_ridge_share_pct']:.0f}% |"
        )
    lines.append("")
    for s in summaries:
        lines += [
            f"## {s['title']}",
            "",
            f"{s['subtitle']}. Sample raster: [`../data/dem_samples/{s['tif_name']}`](../data/dem_samples/{s['tif_name']}).",
            "",
            f"![{s['title']} 30 m DEM and 1 km cell features](dem_{s['slug']}.png)",
            "",
        ]
    lines += [
        "---",
        "",
        "*Elevation source: Copernicus DEM GLO-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018,",
        "provided under COPERNICUS by the European Union and ESA.*",
        "",
    ]
    (out_dir / "DEM.md").write_text("\n".join(lines))


# ── CLI entrypoint ───────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tile-cache",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pta_glo30",
        help="folder outside the repo for full 1x1 deg GLO-30 tiles (default: /tmp/pta_glo30)",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("data/dem_samples"),
        help="folder for compact cropped GeoTIFF samples (default: data/dem_samples)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="output folder for showcase PNGs and DEM.md (default: results)",
    )
    parser.add_argument(
        "--from-samples",
        action="store_true",
        help="read directly from --samples-dir without network downloads",
    )
    args = parser.parse_args()

    full_dem = None
    if not args.from_samples:
        ensure_s3_tiles(SITES, args.tile_cache)
        full_dem = terrain.DEM(args.tile_cache)

    bundle = []
    summaries = []

    for site in SITES:
        tif_path = args.samples_dir / f"{site.slug}.tif"
        s_b, n_b, w_b, e_b = sample_bounds(site)
        if not args.from_samples:
            assert full_dem is not None
            z_sample, _, _ = full_dem.window(s_b, n_b, w_b, e_b)
            write_sample_geotiff(tif_path, z_sample, s_b, n_b, w_b, e_b)
            dem_src = full_dem
            sample_shape = z_sample.shape
        else:
            if not tif_path.exists():
                raise FileNotFoundError(f"Missing sample GeoTIFF: {tif_path}")
            dem_src = SampleDEM(tif_path)
            sample_shape = dem_src._z.shape

        z, lat, lon = dem_src.window(site.south, site.north, site.west, site.east)
        water = detect_water_mask(z, lat, site.water_max_elev_m)
        rgb = render_relief_rgb(z, lat, water)
        cells = extract_window_cells(dem_src, site)

        if full_dem is not None:
            max_diff = verify_against_chip_cells(full_dem, site, cells)
            if max_diff > 1e-2:
                raise RuntimeError(f"Cell feature parity mismatch on {site.slug}: max |diff|={max_diff:.4f}")

        site_png = args.out / f"dem_{site.slug}.png"
        render_site_sheet(site, z, lat, lon, rgb, cells, dem_src, site_png)
        bundle.append((site, z, lat, lon, rgb, cells, dem_src))

        mid_lat = 0.5 * (site.south + site.north)
        span_ns = (site.north - site.south) * 111.32
        span_ew = (site.east - site.west) * 111.32 * math.cos(math.radians(mid_lat))
        n_chips = len(grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6))
        summaries.append(
            {
                "slug": site.slug,
                "title": site.title,
                "subtitle": site.subtitle,
                "tif_name": tif_path.name,
                "tif_mb": tif_path.stat().st_size / 1e6 if tif_path.exists() else 0.0,
                "sample_bounds": [s_b, n_b, w_b, e_b],
                "sample_shape": list(sample_shape),
                "span_ns_km": round(span_ns, 1),
                "span_ew_km": round(span_ew, 1),
                "n_cells": int(cells["elev_mean"].size),
                "n_chips": n_chips,
                "elev_min_m": round(float(np.nanmin(z))),
                "elev_max_m": round(float(np.nanmax(z))),
                "max_relief_5km_m": round(float(np.nanmax(cells["relief_5km"]))),
                "p95_slope_p90_deg": round(float(np.nanpercentile(cells["slope_p90"], 95)), 1),
                "max_ridge_share_pct": round(float(100.0 * np.nanmax(cells["ridge_share"])), 1),
            }
        )
        print(
            f"  {site.slug:16s}  sample={summaries[-1]['tif_mb']:.2f} MB  "
            f"elev={summaries[-1]['elev_min_m']}..{summaries[-1]['elev_max_m']} m  "
            f"sheet={site_png.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )

    overview_png = args.out / "dem_overview.png"
    render_overview(bundle, overview_png)
    print(f"  {'dem_overview.png':16s}  {overview_png.stat().st_size / 1e6:.2f} MB", flush=True)

    if not args.from_samples:
        write_samples_readme(args.samples_dir, summaries)
        (args.samples_dir / "manifest.json").write_text(json.dumps(summaries, indent=2) + "\n")
    write_results_dem_md(args.out, summaries)


if __name__ == "__main__":
    main()
