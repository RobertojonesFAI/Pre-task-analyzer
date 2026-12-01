# Copernicus GLO-30 DEM samples

Compact 1 arc-second (~30 m) GeoTIFF crops around three flying sites, used by
`scripts/dem_showcase.py --from-samples` so the terrain pipeline and HD figures in
`results/` can be inspected or regenerated without downloading full 1° x 1° tiles.

| File | Site | Bounds (`S, N, W, E`, incl. 0.05° halo) | Pixels (`H x W`) | Elevation (m) | Size |
|---|---|---|---|---|---|
| `valle_de_bravo.tif` | Valle de Bravo, Mexico | `18.945, 19.305, -100.295, -99.935` | `1296 x 1296` | 1,085–3,084 m | 1.65 MB |
| `annecy.tif` | Annecy, French Alps | `45.675, 46.015, 5.995, 6.435` | `1224 x 1584` | 374–2,316 m | 1.87 MB |
| `king_mountain.tif` | King Mountain, Idaho | `43.595, 43.935, -113.515, -113.075` | `1224 x 1584` | 1,581–3,281 m | 1.54 MB |

## Format and loading

- **CRS:** `EPSG:4326` (WGS84 geographic, pixel edges on exact arc-seconds, matching `pta/terrain.py`).
- **Encoding:** `float32` metres above sea level quantized to `0.125 m` (`1/8 m`) with `DEFLATE` (`PREDICTOR=3`), `nodata = -9999.0`.
- **Halo:** each file includes a `0.05°` (~5.6 km) margin outside the display window so 2.5 km TPI and ray-marched mountain cast shadows have no edge artifacts.

```python
import rasterio

with rasterio.open('data/dem_samples/annecy.tif') as src:
    z = src.read(1)  # float32 elevation in metres
```

Regenerate the figures in `results/` offline from these crops:

```bash
python3 scripts/dem_showcase.py --from-samples
```

## Attribution

Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018
provided under COPERNICUS by the European Union and ESA; accessed from the public AWS Open Data mirror
(`s3://copernicus-dem-30m`).
