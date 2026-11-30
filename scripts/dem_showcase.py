#!/usr/bin/env python3
"""Copernicus GLO-30 (30 m) HD terrain showcase and compact sample exporter.

Downloads only the required 1° x 1° Copernicus GLO-30 tiles into a temporary cache
(outside git), writes cropped 1 arc-second GeoTIFF samples (~1.5 MB/site) under
data/dem_samples/, and renders native 30 m 2D/3D relief, topographic position,
crest prominence, and ray-marched cast-shadow slope insolation figures (24-bit HD PNGs)
into results/ for three contrasting flying sites:

  - Valle de Bravo, Mexico  (volcanic highlands & Lake Avandaro)
  - Annecy, France          (limestone pre-Alps & glacial trough)
  - King Mountain, Idaho    (Basin-and-Range fault scarp & Big Lost River Valley)

Can also regenerate every figure offline from data/dem_samples/ (--from-samples).
"""

from __future__ import annotations

import argparse
import io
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

HALO_SAMPLE_CELLS = 5  # 0.05 deg (~5.6 km): full margin for 2.5 km TPI + low-angle mountain cast shadows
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


# ── Native 30 m terrain layers & ray-marched mountain cast shadows ───────────


def _bilinear_sample_2d(arr: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation on a 2D float32 array."""
    h, w = arr.shape
    rc = np.clip(r, 0.0, h - 1.0001)
    cc = np.clip(c, 0.0, w - 1.0001)
    r0 = rc.astype(np.int32)
    c0 = cc.astype(np.int32)
    fr = (rc - r0).astype(np.float32)
    fc = (cc - c0).astype(np.float32)
    v00 = arr[r0, c0]
    v01 = arr[r0, c0 + 1]
    v10 = arr[r0 + 1, c0]
    v11 = arr[r0 + 1, c0 + 1]
    return (1.0 - fr) * ((1.0 - fc) * v00 + fc * v01) + fr * ((1.0 - fc) * v10 + fc * v11)


def slope_sun_30m_with_shadows(
    z_h: np.ndarray,
    hp: int,
    n_rows: int,
    n_cols: int,
    dy: float,
    dx_med: float,
    n_east: np.ndarray,
    n_north: np.ndarray,
    n_up: np.ndarray,
    az_deg: float,
    el_deg: float,
) -> np.ndarray:
    """Compute 30 m direct solar irradiance cos(i) masked by ray-marched cast terrain shadows."""
    if el_deg <= 0.0:
        return np.zeros((n_rows, n_cols), dtype=np.float32)

    az = math.radians(az_deg)
    el = math.radians(el_deg)
    s_east = math.cos(el) * math.sin(az)
    s_north = math.cos(el) * math.cos(az)
    s_up = math.sin(el)

    cos_i = np.clip(
        n_east * s_east + n_north * s_north + n_up * s_up,
        0.0,
        1.0,
    ).astype(np.float32)

    # Ray-march from every display pixel toward the sun across the haloed 30 m DEM
    z_disp = z_h[hp : hp + n_rows, hp : hp + n_cols]
    z_max = float(np.max(z_h))
    tan_el = math.tan(el)
    max_dist_m = min((z_max - float(np.min(z_disp))) / max(tan_el, 0.12) + 90.0, hp * min(dy, dx_med) * 0.98)

    # Step schedule: fine 22 m steps near the pixel (sharp local crags), 40 m steps farther out
    d_near = np.arange(25.0, min(1400.0, max_dist_m), 25.0, dtype=np.float32)
    d_far = np.arange(1400.0, max_dist_m + 1.0, 42.0, dtype=np.float32) if max_dist_m > 1400.0 else np.empty(0, np.float32)
    dists = np.concatenate([d_near, d_far])

    rr_base, cc_base = np.meshgrid(
        np.arange(hp, hp + n_rows, dtype=np.float32),
        np.arange(hp, hp + n_cols, dtype=np.float32),
        indexing="ij",
    )
    dr_per_m = -math.cos(az) / dy       # north = -row
    dc_per_m = math.sin(az) / dx_med    # east = +col

    max_horizon_tan = np.full((n_rows, n_cols), -1e3, dtype=np.float32)
    for d in dists:
        z_remote = _bilinear_sample_2d(z_h, rr_base + d * dr_per_m, cc_base + d * dc_per_m)
        slope_tan = (z_remote - z_disp) / d
        np.maximum(max_horizon_tan, slope_tan, out=max_horizon_tan)

    # Soft penumbra across the ~0.53 deg solar disc + subtle DEM smoothing tolerance
    penumbra = 0.014
    t = np.clip((tan_el - max_horizon_tan + 0.5 * penumbra) / penumbra, 0.0, 1.0)
    sunlit = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return sunlit * cos_i


def extract_30m_layers(dem, site: SiteSpec) -> dict[str, np.ndarray | float]:
    """Compute full 1 arc-sec (~30 m) continuous terrain & cast-shadow solar layers."""
    h_deg = HALO_SAMPLE_CELLS * grid.CELL_DEG
    hp = HALO_SAMPLE_CELLS * terrain.PX_PER_CELL
    z_h, lat_h, lon_h = dem.window(site.south - h_deg, site.north + h_deg, site.west - h_deg, site.east + h_deg)
    z_h = np.where(np.isfinite(z_h), z_h, np.nanmedian(z_h)).astype(np.float32)

    n_rows = round((site.north - site.south) * terrain.PX_PER_DEG)
    n_cols = round((site.east - site.west) * terrain.PX_PER_DEG)
    mid_lat = 0.5 * (site.south + site.north)
    mid_lon = 0.5 * (site.west + site.east)

    dy = terrain.M_PER_DEG / terrain.PX_PER_DEG
    dx_row = (dy * np.cos(np.radians(lat_h))[:, None]).astype(np.float32)
    dx_med = float(dy * math.cos(math.radians(mid_lat)))

    # 30 m surface gradients & normals
    z_smooth = ndimage.gaussian_filter(z_h, sigma=0.45)
    gy_rows, gx = np.gradient(z_smooth)
    g_north = -gy_rows / dy
    g_east = gx / dx_row
    inv_norm = 1.0 / np.sqrt(g_east * g_east + g_north * g_north + 1.0)
    n_east_h = (-g_east * inv_norm).astype(np.float32)
    n_north_h = (-g_north * inv_norm).astype(np.float32)
    n_up_h = inv_norm.astype(np.float32)
    slope_deg_h = np.degrees(np.arctan(np.hypot(g_east, g_north))).astype(np.float32)

    # Multidirectional 30 m hillshade intensity [0, 1] for crisp swisstopo-style luminance modulation
    exag = 1.35
    nx, ny = -exag * g_east, -exag * g_north
    inorm_s = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    nx, ny, nz = nx * inorm_s, ny * inorm_s, inorm_s
    lights = [(315.0, 42.0, 0.52), (270.0, 38.0, 0.20), (355.0, 45.0, 0.16), (225.0, 35.0, 0.12)]
    shade_h = np.zeros_like(z_h, dtype=np.float32)
    for az_d, alt_d, w in lights:
        az_r, alt_r = math.radians(az_d), math.radians(alt_d)
        cos_l = np.clip(
            nx * (math.cos(alt_r) * math.sin(az_r))
            + ny * (math.cos(alt_r) * math.cos(az_r))
            + nz * math.sin(alt_r),
            0.0,
            1.0,
        )
        shade_h += w * cos_l

    # True-metric isotropic 30 m TPI (mesoscale ~2.5 km & local crest ~300 m)
    sig_y, sig_x = 1250.0 / dy, 1250.0 / dx_med
    tpi_meso_h = z_h - ndimage.gaussian_filter(z_h, sigma=(sig_y, sig_x), mode="nearest")

    box_y = 2 * round(150.0 / dy) + 1
    box_x = 2 * round(150.0 / dx_med) + 1
    tpi_300m_h = z_h - ndimage.uniform_filter(z_h, size=(box_y, box_x), mode="nearest")
    crest_300m_h = np.maximum(tpi_300m_h, 0.0)

    sl = (slice(hp, hp + n_rows), slice(hp, hp + n_cols))
    n_east = n_east_h[sl]
    n_north = n_north_h[sl]
    n_up = n_up_h[sl]

    # Symmetric local solar morning (09:00) & afternoon (15:00) with ray-marched mountain shadows
    base_day = np.datetime64(f"{site.season_date}T00:00:00")
    solar_offset_h = mid_lon / 15.0
    out: dict[str, np.ndarray | float] = {
        "z": z_h[sl].copy(),
        "lat": lat_h[hp : hp + n_rows].copy(),
        "lon": lon_h[hp : hp + n_cols].copy(),
        "shade": shade_h[sl].copy(),
        "slope_deg": slope_deg_h[sl].copy(),
        "tpi_meso": tpi_meso_h[sl].astype(np.float32),
        "crest_300m": crest_300m_h[sl].astype(np.float32),
    }
    for tag, solar_h in (("morning", 9.0), ("afternoon", 15.0)):
        utc_s = round((solar_h - solar_offset_h) * 3600)
        when = np.array([base_day + np.timedelta64(utc_s, "s")])
        az_arr, el_arr = terrain.sun_position([mid_lat], [mid_lon], when)
        az_val, el_val = float(az_arr[0]), float(el_arr[0])
        out[f"sun_{tag}"] = slope_sun_30m_with_shadows(
            z_h, hp, n_rows, n_cols, dy, dx_med, n_east, n_north, n_up, az_val, el_val
        )
        out[f"solar_az_{tag}"] = az_val
        out[f"solar_el_{tag}"] = el_val

    out["sun_shift"] = np.asarray(out["sun_afternoon"], np.float32) - np.asarray(out["sun_morning"], np.float32)
    return out


def verify_chip_cells_alignment(full_dem: terrain.DEM, site: SiteSpec) -> None:
    """Sanity-check that pta.terrain.chip_cells runs cleanly on overlapping chips."""
    chips = grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6)
    for cid in chips:
        cc = terrain.chip_cells(cid, full_dem)
        if cc is None or len(cc["elev_mean"]) != grid.CELLS_PER_CHIP**2:
            raise RuntimeError(f"Unexpected chip_cells output for chip {cid} on {site.slug}")


# ── Shaded relief, hillshade-draped 30 m colormaps & HD 3D block diagram ────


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


def render_relief_rgb(z: np.ndarray, shade: np.ndarray, water_mask: np.ndarray) -> np.ndarray:
    """Multidirectional 30 m hillshade blended with natural hypsometric tint -> float32 RGB [0, 1]."""
    from matplotlib.colors import LinearSegmentedColormap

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
    lo, hi = np.nanpercentile(z, [2.0, 99.2])
    zn = np.clip((z - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    base_rgb = hypso_cmap(zn)[..., :3].astype(np.float32)

    lum = np.clip(0.30 + 0.88 * shade, 0.18, 1.12)[..., None]
    rgb = np.clip(base_rgb * lum + 0.08 * (shade[..., None] - 0.5), 0.0, 1.0)

    if water_mask.any():
        water_fill = np.array([0.655, 0.792, 0.882], dtype=np.float32)
        shore_edge = ndimage.binary_dilation(water_mask, structure=np.ones((3, 3))) & ~water_mask
        rgb[water_mask] = water_fill
        rgb[shore_edge] = np.array([0.420, 0.576, 0.694], dtype=np.float32)
    return rgb


def drape_30m_cmap(
    data: np.ndarray,
    shade: np.ndarray,
    cmap,
    vmin: float,
    vmax: float,
    relief_strength: float = 0.28,
    water_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Map a 30 m continuous field through cmap and luminance-modulate with 30 m hillshade."""
    normed = np.clip((data - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    base = cmap(normed)[..., :3].astype(np.float32)
    lum = (1.0 - 0.55 * relief_strength) + relief_strength * shade[..., None]
    rgb = np.clip(base * lum, 0.0, 1.0)
    if water_mask is not None and water_mask.any():
        shore = ndimage.binary_dilation(water_mask, structure=np.ones((2, 2))) & ~water_mask
        rgb[shore] = 0.55 * rgb[shore] + 0.45 * np.array([0.32, 0.46, 0.58], dtype=np.float32)
    return rgb


def draw_era5_overlay(ax, site: SiteSpec, label_chips: bool = True) -> None:
    """Draw 0.25 deg ERA5 chip boundaries inside the site window."""
    chips = grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6)
    seen_lat, seen_lon = set(), set()
    for cid in chips:
        s, n, w, e = grid.chip_bounds(cid)
        for edge_lat in (s, n):
            if site.south + 0.004 < edge_lat < site.north - 0.004 and round(edge_lat, 4) not in seen_lat:
                seen_lat.add(round(edge_lat, 4))
                ax.axhline(edge_lat, color="#1d4f99", linestyle=(0, (5, 3)), linewidth=1.0, alpha=0.78, zorder=4)
        for edge_lon in (w, e):
            if site.west + 0.004 < edge_lon < site.east - 0.004 and round(edge_lon, 4) not in seen_lon:
                seen_lon.add(round(edge_lon, 4))
                ax.axvline(edge_lon, color="#1d4f99", linestyle=(0, (5, 3)), linewidth=1.0, alpha=0.78, zorder=4)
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
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffffdd", "edgecolor": "none"},
            zorder=7,
        )


def draw_landmarks_2d(ax, site: SiteSpec, show_labels: bool = True, launches_only: bool = False) -> None:
    import matplotlib.patheffects as pe

    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]
    for lm in site.landmarks:
        if launches_only and lm.kind != "launch":
            continue
        if not (site.south <= lm.lat <= site.north and site.west <= lm.lon <= site.east):
            continue
        if lm.kind == "launch":
            ax.scatter([lm.lon], [lm.lat], marker="^", s=54, color="#cf5222", edgecolor="white", linewidth=0.95, zorder=8)
        elif lm.kind == "lz":
            ax.scatter([lm.lon], [lm.lat], marker="o", s=34, color="#1d4f99", edgecolor="white", linewidth=0.95, zorder=8)
        elif lm.kind == "peak":
            ax.scatter([lm.lon], [lm.lat], marker="D", s=24, color="#3b3a36", edgecolor="white", linewidth=0.85, zorder=8)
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
    """Render a high-density (~45 m micro-facet) 3D cartographic block diagram."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    target_n = 600
    sr = max(1, round(z.shape[0] / target_n))
    sc = max(1, round(z.shape[1] / target_n))
    z3 = np.where(np.isfinite(z[::sr, ::sc]), z[::sr, ::sc], np.nanmedian(z)) / 1000.0
    rgb3 = rgb[::sr, ::sc]
    lat3 = lat[::sr]
    lon3 = lon[::sc]

    mid_lat = 0.5 * (site.south + site.north)
    cos_lat = math.cos(math.radians(mid_lat))
    x_km = (lon3 - site.west) * 111.32 * cos_lat
    y_km = (lat3 - site.south) * 111.32
    X, Y = np.meshgrid(x_km, y_km)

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
        antialiased=False,
        linewidth=0,
        zorder=2,
    )

    # Front-facing pedestal apron walls only
    z_min = float(np.min(z3))
    z_max = float(np.max(z3))
    z_base = z_min - max(0.12 * (z_max - z_min), 0.10)
    az_rad = math.radians(site.cam_azim)
    edges = []
    if math.sin(az_rad) < 0:
        edges.append((X[-1, :], Y[-1, :], z3[-1, :], "#cbc7bc"))
    else:
        edges.append((X[0, :], Y[0, :], z3[0, :], "#cbc7bc"))
    if math.cos(az_rad) < 0:
        edges.append((X[:, 0], Y[:, 0], z3[:, 0], "#bebaae"))
    else:
        edges.append((X[:, -1], Y[:, -1], z3[:, -1], "#bebaae"))
    polys = [list(zip(ex, ey, ez)) + [(ex[-1], ey[-1], z_base), (ex[0], ey[0], z_base)] for ex, ey, ez, _ in edges]
    pcols = [col for *_, col in edges]
    wall = Poly3DCollection(polys, facecolors=pcols, edgecolors="#8e8b82", linewidths=0.4, zorder=3)
    ax3d.add_collection3d(wall)

    import matplotlib.patheffects as pe

    stroke = [pe.withStroke(linewidth=2.3, foreground="white")]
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
        ax3d.scatter(
            [lx], [ly], [lz + pin_h], marker="v", s=38, color="#cf5222", edgecolor="white", linewidth=0.7, depthshade=False, zorder=12
        )
        ax3d.text(
            lx,
            ly,
            lz + pin_h * 1.22,
            lm.name,
            fontsize=7.3,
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


# ── Figure builders (210 DPI, lossless 24-bit RGB PNG) ───────────────────────


def make_cmaps():
    from matplotlib.colors import LinearSegmentedColormap

    tpi_cmap = LinearSegmentedColormap.from_list(
        "pta_tpi",
        ["#163e7a", "#5288d1", "#f4f3ef", "#ea7842", "#96280a"],
    )
    crest_cmap = LinearSegmentedColormap.from_list(
        "pta_crest",
        ["#f3f1eb", "#fae0cd", "#f4a574", "#eb6834", "#c44419", "#6e1b05"],
    )
    sun_cmap = LinearSegmentedColormap.from_list(
        "pta_sun",
        ["#141e33", "#253e63", "#49757a", "#b5ad59", "#ee8b3b", "#ffd97d", "#fff8d6"],
    )
    shift_cmap = LinearSegmentedColormap.from_list(
        "pta_shift",
        ["#123a73", "#558bd1", "#f4f3ef", "#ee8147", "#992a08"],
    )
    return tpi_cmap, crest_cmap, sun_cmap, shift_cmap


def save_hd_png(fig, out_path: Path) -> None:
    """Save lossless 24-bit RGB PNG (zero palette quantization, zero dithering)."""
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(out_path, format="PNG", optimize=True, compress_level=9)


def render_site_sheet(
    site: SiteSpec,
    layers: dict,
    water: np.ndarray,
    rgb: np.ndarray,
    dem,
    out_path: Path,
) -> None:
    """Render a native 30 m 2x3 HD inspection sheet for one site."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    z = np.asarray(layers["z"])
    lat = np.asarray(layers["lat"])
    lon = np.asarray(layers["lon"])
    shade = np.asarray(layers["shade"])

    tpi_cmap, crest_cmap, sun_cmap, _ = make_cmaps()
    fig = plt.figure(figsize=(14.6, 9.2), dpi=210, facecolor="white")
    gs = fig.add_gridspec(2, 3, left=0.045, right=0.975, bottom=0.055, top=0.895, wspace=0.17, hspace=0.24)
    extent = [site.west, site.east, site.south, site.north]

    # 1. 30 m Shaded Relief + Contours + ERA5 Grid
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb, extent=extent, origin="upper", interpolation="bicubic")
    levels = np.arange(
        math.ceil(float(np.nanmin(z)) / site.contour_step_m) * site.contour_step_m,
        float(np.nanmax(z)),
        site.contour_step_m,
    )
    if len(levels) > 0:
        ax1.contour(lon, lat, z, levels=levels, colors="#3a3832", linewidths=0.32, alpha=0.40, zorder=3)
    draw_era5_overlay(ax1, site, label_chips=True)
    draw_landmarks_2d(ax1, site, show_labels=True)
    draw_scalebar(ax1, site, km=5.0)
    format_latlon_ax(ax1, site, show_ticks=True)
    z_lo, z_hi = round(float(np.nanmin(z))), round(float(np.nanmax(z)))
    ax1.set_title(f"30 m GLO-30 relief ({z_lo:,}–{z_hi:,} m)", fontsize=10, fontweight="bold", loc="left", color="#1f1e1b")

    # 2. High-density 3D Block Diagram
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

    def panel_30m(spec_slot, field, cmap, vmin, vmax, title, unit, relief_strength=0.28):
        ax = fig.add_subplot(spec_slot)
        panel_img = drape_30m_cmap(field, shade, cmap, vmin, vmax, relief_strength=relief_strength, water_mask=water)
        ax.imshow(panel_img, extent=extent, origin="upper", interpolation="bicubic")
        draw_era5_overlay(ax, site, label_chips=False)
        draw_landmarks_2d(ax, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax, site, show_ticks=True)
        ax.set_title(title, fontsize=10, fontweight="bold", loc="left", color="#1f1e1b")
        sm = cm.ScalarMappable(norm=mcolors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.025)
        cb.ax.tick_params(labelsize=7.2, colors="#57564f")
        if unit:
            cb.set_label(unit, fontsize=7.5, color="#57564f")
        return ax

    # 3. Native 30 m Mesoscale TPI (~2.5 km scale)
    tpi_lim = max(round(float(np.nanpercentile(np.abs(layers["tpi_meso"]), 98.5)), -1), 150.0)
    panel_30m(gs[0, 2], np.asarray(layers["tpi_meso"]), tpi_cmap, -tpi_lim, tpi_lim, "30 m topographic position (2.5 km TPI)", "m")

    # 4. Native 30 m Local Crest Prominence (300 m scale)
    c_max = max(round(float(np.nanpercentile(layers["crest_300m"], 99.2)), 0), 30.0)
    panel_30m(gs[1, 0], np.asarray(layers["crest_300m"]), crest_cmap, 0.0, c_max, "30 m ridge & crest prominence (300 m)", "m")

    # 5 & 6. Native 30 m Direct Slope Irradiance + Cast Terrain Shadows (09:00 vs 15:00 local solar)
    az_m, el_m = float(layers["solar_az_morning"]), float(layers["solar_el_morning"])
    az_a, el_a = float(layers["solar_az_afternoon"]), float(layers["solar_el_afternoon"])
    panel_30m(
        gs[1, 1],
        np.asarray(layers["sun_morning"]),
        sun_cmap,
        0.0,
        1.0,
        f"30 m slope sun + shadows — 09:00 (az {az_m:.0f}°, el {el_m:.0f}°)",
        "cos(i)",
        relief_strength=0.22,
    )
    panel_30m(
        gs[1, 2],
        np.asarray(layers["sun_afternoon"]),
        sun_cmap,
        0.0,
        1.0,
        f"30 m slope sun + shadows — 15:00 (az {az_a:.0f}°, el {el_a:.0f}°)",
        "cos(i)",
        relief_strength=0.22,
    )

    fig.suptitle(
        f"{site.title} — Copernicus GLO-30 DEM (native 30 m relief, ridges & slope insolation)",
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
        f"{site.subtitle}  |  Solar date: {site.season_date} (local solar time, with cast terrain shadows)  |  Dashed blue: 0.25° ERA5 chips",
        ha="left",
        fontsize=8.8,
        color="#57564f",
    )
    save_hd_png(fig, out_path)
    plt.close(fig)


def render_overview(bundle: list[tuple[SiteSpec, dict, np.ndarray, np.ndarray, object]], out_path: Path) -> None:
    """Render the 3-site x 4-column native 30 m HD overview figure embedded in README.md."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    tpi_cmap, _, _, shift_cmap = make_cmaps()
    fig = plt.figure(figsize=(14.8, 10.8), dpi=210, facecolor="white")
    gs = fig.add_gridspec(3, 4, left=0.04, right=0.98, bottom=0.035, top=0.90, wspace=0.14, hspace=0.21)

    col_titles = [
        "30 m GLO-30 relief & ERA5 chips",
        "3D terrain block diagram",
        "30 m topographic position (2.5 km TPI)",
        "30 m slope sun shift (15:00 − 09:00 solar)",
    ]

    for row_idx, (site, layers, water, rgb, dem) in enumerate(bundle):
        z = np.asarray(layers["z"])
        lat = np.asarray(layers["lat"])
        lon = np.asarray(layers["lon"])
        shade = np.asarray(layers["shade"])
        extent = [site.west, site.east, site.south, site.north]
        z_lo, z_hi = round(float(np.nanmin(z))), round(float(np.nanmax(z)))

        # Col 0: 30 m Relief
        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(rgb, extent=extent, origin="upper", interpolation="bicubic")
        draw_era5_overlay(ax0, site, label_chips=(row_idx == 0))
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

        # Col 2: 30 m TPI
        ax2 = fig.add_subplot(gs[row_idx, 2])
        tpi_lim = max(round(float(np.nanpercentile(np.abs(layers["tpi_meso"]), 98.5)), -1), 150.0)
        img2 = drape_30m_cmap(np.asarray(layers["tpi_meso"]), shade, tpi_cmap, -tpi_lim, tpi_lim, relief_strength=0.28, water_mask=water)
        ax2.imshow(img2, extent=extent, origin="upper", interpolation="bicubic")
        draw_era5_overlay(ax2, site, label_chips=False)
        draw_landmarks_2d(ax2, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax2, site, show_ticks=False)
        sm2 = cm.ScalarMappable(norm=mcolors.Normalize(vmin=-tpi_lim, vmax=tpi_lim), cmap=tpi_cmap)
        cb2 = fig.colorbar(sm2, ax=ax2, fraction=0.042, pad=0.02)
        cb2.ax.tick_params(labelsize=6.8, colors="#57564f")
        if row_idx == 0:
            ax2.set_title(col_titles[2], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=8)

        # Col 3: 30 m Afternoon - Morning slope sunlight shift (with cast shadows)
        ax3 = fig.add_subplot(gs[row_idx, 3])
        sh_lim = max(round(float(np.nanpercentile(np.abs(layers["sun_shift"]), 98.5)), 2), 0.25)
        img3 = drape_30m_cmap(np.asarray(layers["sun_shift"]), shade, shift_cmap, -sh_lim, sh_lim, relief_strength=0.25, water_mask=water)
        ax3.imshow(img3, extent=extent, origin="upper", interpolation="bicubic")
        draw_era5_overlay(ax3, site, label_chips=False)
        draw_landmarks_2d(ax3, site, show_labels=False, launches_only=True)
        format_latlon_ax(ax3, site, show_ticks=False)
        sm3 = cm.ScalarMappable(norm=mcolors.Normalize(vmin=-sh_lim, vmax=sh_lim), cmap=shift_cmap)
        cb3 = fig.colorbar(sm3, ax=ax3, fraction=0.042, pad=0.02)
        cb3.ax.tick_params(labelsize=6.8, colors="#57564f")
        if row_idx == 0:
            ax3.set_title(col_titles[3], fontsize=9.8, fontweight="bold", loc="left", color="#1f1e1b", pad=8)

    fig.suptitle(
        "Copernicus GLO-30 DEM (30 m): relief, 3D surface, topographic position and slope insolation",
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
        "Valle de Bravo (Mexico), Annecy (French Alps) and King Mountain (Idaho) at native 1 arc-second (~30 m) resolution, overlaid with 0.25° ERA5 weather chips",
        ha="left",
        fontsize=8.8,
        color="#57564f",
    )
    save_hd_png(fig, out_path)
    plt.close(fig)


# ── Markdown docs (results/DEM.md & data/dem_samples/README.md) ──────────────


def write_samples_readme(samples_dir: Path, summaries: list[dict]) -> None:
    lines = [
        "# Copernicus GLO-30 DEM samples",
        "",
        "Compact 1 arc-second (~30 m) GeoTIFF crops around three flying sites, used by",
        "`scripts/dem_showcase.py --from-samples` so the terrain pipeline and HD figures in",
        "`results/` can be inspected or regenerated without downloading full 1° x 1° tiles.",
        "",
        "| File | Site | Bounds (`S, N, W, E`, incl. 0.05° halo) | Pixels (`H x W`) | Elevation (m) | Size |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        b = s["sample_bounds"]
        lines.append(
            f"| `{s['tif_name']}` | {s['title']} | `{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}, {b[3]:.3f}` | "
            f"`{s['sample_shape'][0]} x {s['sample_shape'][1]}` | "
            f"{s['elev_min_m']:,}–{s['elev_max_m']:,} m | {s['tif_mb']:.2f} MB |"
        )
    lines += [
        "",
        "## Format and loading",
        "",
        "- **CRS:** `EPSG:4326` (WGS84 geographic, pixel edges on exact arc-seconds, matching `pta/terrain.py`).",
        "- **Encoding:** `float32` metres above sea level quantized to `0.125 m` (`1/8 m`) with `DEFLATE` (`PREDICTOR=3`), `nodata = -9999.0`.",
        "- **Halo:** each file includes a `0.05°` (~5.6 km) margin outside the display window so 2.5 km TPI and ray-marched mountain cast shadows have no edge artifacts.",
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
        "# Terrain showcase (Copernicus GLO-30, native 30 m)",
        "",
        "Generated by `scripts/dem_showcase.py` from 1 arc-second (~30 m) Copernicus GLO-30 elevation data",
        "(cropped GeoTIFF samples in [`../data/dem_samples/`](../data/dem_samples/)).",
        "",
        "Each sheet renders the site at native 30 m pixel resolution alongside the `0.25°` ERA5 weather chip grid",
        "(`pta/grid.py`, `pta/terrain.py`): multidirectional shaded relief, a 3D surface block diagram, mesoscale",
        "topographic position (`2.5 km` TPI), local ridge and crest prominence (`300 m` scale), and direct slope",
        "irradiance (`cos i`) at `09:00` and `15:00` local solar time with ray-marched shadows cast by neighbouring",
        "mountains.",
        "",
        "![Overview of Valle de Bravo, Annecy and King Mountain](dem_overview.png)",
        "",
        "## Summary of 30 m window statistics",
        "",
        "| Site | Window (`km`) | 30 m pixels (`H x W`) | ERA5 chips | Elevation (`min–max`) | Relief | 99th pct slope | 99th pct 300 m crest |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['title']}** | {s['span_ns_km']:.1f} x {s['span_ew_km']:.1f} | "
            f"`{s['display_shape'][0]} x {s['display_shape'][1]}` | {s['n_chips']} | "
            f"{s['elev_min_m']:,}–{s['elev_max_m']:,} m | {s['relief_m']:,} m | "
            f"{s['p99_slope_deg']:.1f}° | +{s['p99_crest_300m_m']:.0f} m |"
        )
    lines.append("")
    for s in summaries:
        lines += [
            f"## {s['title']}",
            "",
            f"{s['subtitle']}. Sample raster: [`../data/dem_samples/{s['tif_name']}`](../data/dem_samples/{s['tif_name']}).",
            "",
            f"![{s['title']} 30 m DEM showcase](dem_{s['slug']}.png)",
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
            verify_chip_cells_alignment(full_dem, site)
        else:
            if not tif_path.exists():
                raise FileNotFoundError(f"Missing sample GeoTIFF: {tif_path}")
            dem_src = SampleDEM(tif_path)
            sample_shape = dem_src._z.shape

        layers = extract_30m_layers(dem_src, site)
        z = np.asarray(layers["z"])
        lat = np.asarray(layers["lat"])
        shade = np.asarray(layers["shade"])
        water = detect_water_mask(z, lat, site.water_max_elev_m)
        rgb = render_relief_rgb(z, shade, water)

        site_png = args.out / f"dem_{site.slug}.png"
        render_site_sheet(site, layers, water, rgb, dem_src, site_png)
        bundle.append((site, layers, water, rgb, dem_src))

        mid_lat = 0.5 * (site.south + site.north)
        span_ns = (site.north - site.south) * 111.32
        span_ew = (site.east - site.west) * 111.32 * math.cos(math.radians(mid_lat))
        n_chips = len(grid.chips_in_box(site.south + 1e-6, site.north - 1e-6, site.west + 1e-6, site.east - 1e-6))
        z_min = round(float(np.nanmin(z)))
        z_max = round(float(np.nanmax(z)))
        summaries.append(
            {
                "slug": site.slug,
                "title": site.title,
                "subtitle": site.subtitle,
                "tif_name": tif_path.name,
                "tif_mb": tif_path.stat().st_size / 1e6 if tif_path.exists() else 0.0,
                "sample_bounds": [s_b, n_b, w_b, e_b],
                "sample_shape": list(sample_shape),
                "display_shape": list(z.shape),
                "span_ns_km": round(span_ns, 1),
                "span_ew_km": round(span_ew, 1),
                "n_chips": n_chips,
                "elev_min_m": z_min,
                "elev_max_m": z_max,
                "relief_m": z_max - z_min,
                "p99_slope_deg": round(float(np.nanpercentile(layers["slope_deg"], 99)), 1),
                "p99_crest_300m_m": round(float(np.nanpercentile(layers["crest_300m"], 99)), 0),
            }
        )
        print(
            f"  {site.slug:16s}  sample={summaries[-1]['tif_mb']:.2f} MB  "
            f"px={z.shape[0]}x{z.shape[1]}  sheet={site_png.stat().st_size / 1e6:.2f} MB",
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
