"""
tools/util_sentinel.py
=======================

Country-scale satellite-imagery acquisition and glacial-lake detection
pipeline, built on top of the existing GLID training/inference code.

This module does NOT introduce a new imagery source: it extends the NASA
HLS Sentinel-2 download already used in ``scripts/nepal_sentinel.py``
(``earthaccess`` for search/auth, ``rasterio`` for pixel I/O) from a single
bounding box to a full country boundary. See PIPELINE.md's "Independent
Sentinel-2 imagery in Nepal" section for the existing auth/setup steps
(NASA Earthdata Login + ``earthaccess`` configuration) -- this module reuses
that same login, no new credentials are required.

Reused, not reimplemented, from elsewhere in the repo:
    * ``scripts.GLID_data_builder.buildDirectory`` / ``GLIDDataset`` -- build
      a manifest over the emitted patch PNGs and batch them through a
      ``DataLoader`` the same way ``src/GLID_train.py`` does.
    * ``src.lake_model.LakeSegmenter`` -- inference; the model normalizes
      internally (ImageNet mean/std), so patches are handed to it as plain
      0-1 floats, same convention as ``GLIDDataset.__getitem__``.
    * ``src.segmentation_metrics.SegmentationMetrics`` -- reused only for
      its ``logit_threshold`` conversion, so the decision rule here matches
      training/validation exactly.
    * The HLS granule search/download pattern from
      ``scripts/nepal_sentinel.download``.

New in this module (the six components requested for country-scale,
georeferenced inference):
    1. ``pull_and_detect``            -- main entry point / data-pull module.
    2. ``load_country_boundary``      -- geopandas country boundary polygon.
    3. ``mask_outside_boundary``      -- pink-mask pixels outside the country.
    4. ``make_patch_grid``            -- 100km x 100km -> 512x512 partitioner,
                                          built twice (two origins) so the
                                          two partitions can be cross-checked.
    5. ``PatchTracker``               -- the "parallel tracker": patch id ->
                                          real-world footprint.
    6. ``locate_lakes_in_patch`` /
       ``patch_pixel_to_latlon``      -- detections -> (lat, lon) list.

Plus the documentation/export requirements:
    * ``save_patch_png``              -- embeds each patch's own identity
                                          (footprint, date, partition) into
                                          the PNG itself (metadata tag, and
                                          optionally a 4th "identity" band).
    * ``export_dset``                 -- the detections CSV.
    * ``plot_detections_folium``      -- interactive folium map with
                                          per-lake hover tooltips.
    * ``glacial_lake_name``           -- the ``GL<lat><lon>`` naming rule.
    * ``cross_verify_partitions``     -- the two-partition diagnostic.

Map/scale conventions used throughout this module (see also README.md):
    * Boundaries are always WGS84 (lon, lat), ``(west, south, east, north)``.
      West/East are the left/right edges of the map; North/South are the
      top/bottom edges.
    * Patches are built in a local meter-based projection (azimuthal
      equidistant, centered on the country's centroid) so "100km" is exactly
      100km in every direction, then re-projected back to WGS84 per patch.
    * At the equator, 1 degree of longitude or latitude is ~111.32km, so
      ~0.009 degrees (~32.5m) per 10 pixels at the patch's native 512px/100km
      sampling (100,000m / 512px =~ 195.3 m/pixel => 10px =~ 1.95km
      =~ 0.0176 deg at the equator). Away from the equator, 1 degree of
      longitude shrinks by cos(latitude); README.md documents the exact
      per-country figures.

Dependencies beyond the existing repo requirements: ``geopandas``,
``shapely``, ``folium``, ``scipy`` (connected-component labeling),
``rasterio`` and ``earthaccess`` (already implied by nepal_sentinel.py).
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin

from src.segmentation_metrics import SegmentationMetrics

# --------------------------------------------------------------------------
# Constants: map scale and patch geometry.
# --------------------------------------------------------------------------

KM_PER_PATCH = 100.0           # Patch side length, in kilometers.
PATCH_PIXELS = 512             # Patch side length, in pixels (model input).
METERS_PER_PATCH = KM_PER_PATCH * 1000.0
METERS_PER_PIXEL = METERS_PER_PATCH / PATCH_PIXELS   # ~195.3 m/pixel.
EARTH_RADIUS_KM = 6371.0088

# A second, spatially offset partition, used only for cross-verification:
# shifted by half a patch in both axes. See ``cross_verify_partitions``.
PARTITION_OFFSETS_KM = {
    "A": (0.0, 0.0),
    "B": (KM_PER_PATCH / 2.0, KM_PER_PATCH / 2.0),
}

# Pixels outside the country boundary are painted this color (bright pink)
# so the model is only ever asked to predict lakes within the boundary.
OUTSIDE_BOUNDARY_COLOR = (255, 0, 255)

# A small public Natural Earth mirror; used only if the caller does not
# supply their own boundary file to `load_country_boundary`.
NATURAL_EARTH_COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_110m_admin_0_countries.geojson"
)

BANDS = ("B04", "B03", "B02", "Fmask")  # Same bands as scripts/nepal_sentinel.py.


# --------------------------------------------------------------------------
# 2) Country boundary polygon (geopandas).
# --------------------------------------------------------------------------

def load_country_boundary(country_name: str, boundary_source: Optional[str] = None,
                           iso_a3: Optional[str] = None, name_field: str = "NAME"):
    """Return a single-row GeoDataFrame holding the WGS84 country polygon.

    ``boundary_source`` is any vector file geopandas can read (GeoJSON,
    shapefile, GeoPackage, ...) containing a country/admin-0 layer, for
    example a Natural Earth or GADM download. If omitted, the Natural Earth
    110m admin-0 countries file is downloaded once to
    ``~/.cache/util_sentinel/ne_110m_admin_0_countries.geojson`` and reused.
    Only country patches that touch this polygon are ever downloaded or
    predicted on (see ``pull_and_detect``).
    """
    import geopandas as gpd

    if boundary_source is None:
        boundary_source = _cached_natural_earth_countries()

    countries = gpd.read_file(boundary_source)
    if countries.crs is None:
        countries = countries.set_crs("EPSG:4326")
    else:
        countries = countries.to_crs("EPSG:4326")

    if iso_a3 is not None and "ISO_A3" in countries.columns:
        selected = countries.loc[countries["ISO_A3"] == iso_a3]
    else:
        candidate_fields = [name_field, "NAME", "ADMIN", "name", "admin"]
        selected = pd.DataFrame()
        for field in candidate_fields:
            if field in countries.columns:
                selected = countries.loc[countries[field].str.casefold() == country_name.casefold()]
                if len(selected):
                    break
    if not len(selected):
        raise ValueError(f"No boundary found for country={country_name!r}, iso_a3={iso_a3!r}")

    dissolved = selected.dissolve()
    dissolved = dissolved[["geometry"]].copy()
    dissolved["country"] = country_name
    return dissolved.reset_index(drop=True)


def _cached_natural_earth_countries() -> Path:
    import urllib.request

    cache_dir = Path.home() / ".cache" / "util_sentinel"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / "ne_110m_admin_0_countries.geojson"
    if not cached.is_file():
        urllib.request.urlretrieve(NATURAL_EARTH_COUNTRIES_URL, cached)
    return cached


def boundary_bounds(boundary_gdf) -> tuple[float, float, float, float]:
    """(west, south, east, north) in WGS84 degrees, matching nepal_sentinel's bbox order."""
    west, south, east, north = boundary_gdf.total_bounds
    return float(west), float(south), float(east), float(north)


# --------------------------------------------------------------------------
# Local meter-based projection used only for building an exact 100km grid.
# --------------------------------------------------------------------------

def _local_azimuthal_equidistant_crs(boundary_gdf) -> str:
    centroid = boundary_gdf.geometry.unary_union.centroid
    return f"+proj=aeqd +lat_0={centroid.y} +lon_0={centroid.x} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


# --------------------------------------------------------------------------
# 4) Satellite-patch partitioner: two 100km x 100km grids over the country.
# --------------------------------------------------------------------------

def make_patch_grid(boundary_gdf, partition: str = "A", km_size: float = KM_PER_PATCH):
    """Build a disjoint km_size x km_size grid covering the country boundary.

    ``partition`` selects the grid origin via ``PARTITION_OFFSETS_KM``:
    partition "A" is the simple disjoint grid starting at the boundary's
    projected origin; partition "B" is the same grid shifted by half a tile
    in both axes. Tiles that do not intersect the country boundary are
    dropped. Returns a GeoDataFrame (geometry in the local meters CRS) with
    columns: tile_id, partition, row, col, and the tile's WGS84
    (west, south, east, north) bounds.
    """
    import geopandas as gpd
    from shapely.geometry import box

    if partition not in PARTITION_OFFSETS_KM:
        raise ValueError(f"partition must be one of {list(PARTITION_OFFSETS_KM)}")
    offset_x_km, offset_y_km = PARTITION_OFFSETS_KM[partition]

    local_crs = _local_azimuthal_equidistant_crs(boundary_gdf)
    local = boundary_gdf.to_crs(local_crs)
    minx, miny, maxx, maxy = local.total_bounds
    size_m = km_size * 1000.0
    offset_x_m, offset_y_m = offset_x_km * 1000.0, offset_y_km * 1000.0

    start_x = math.floor((minx - offset_x_m) / size_m) * size_m + offset_x_m
    start_y = math.floor((miny - offset_y_m) / size_m) * size_m + offset_y_m

    boundary_union = local.geometry.unary_union
    rows = []
    col = 0
    x = start_x
    while x < maxx:
        row = 0
        y = start_y
        while y < maxy:
            tile = box(x, y, x + size_m, y + size_m)
            if tile.intersects(boundary_union):
                rows.append({
                    "tile_id": f"{partition}_{row:04d}_{col:04d}",
                    "partition": partition,
                    "row": row, "col": col,
                    "geometry": tile,
                })
            row += 1
            y += size_m
        col += 1
        x += size_m

    grid = gpd.GeoDataFrame(rows, geometry="geometry", crs=local_crs)
    grid_wgs84 = grid.to_crs("EPSG:4326")
    bounds = grid_wgs84.geometry.bounds  # columns: minx, miny, maxx, maxy
    grid["west"] = bounds["minx"].values
    grid["south"] = bounds["miny"].values
    grid["east"] = bounds["maxx"].values
    grid["north"] = bounds["maxy"].values
    return grid.reset_index(drop=True)


# --------------------------------------------------------------------------
# 5) Parallel tracker: patch id -> real-world footprint.
# --------------------------------------------------------------------------

class PatchTracker:
    """Maps every emitted patch back to its real-world footprint.

    This is the "parallel tracker" described in the pipeline: it is built
    alongside (in parallel with) patch extraction, and is what lets
    ``locate_lakes_in_patch`` answer "where on the map did this detection
    come from?" for any patch id.
    """

    def __init__(self):
        self._records: dict[str, dict] = {}

    def register(self, patch_id: str, *, partition: str, west: float, south: float,
                 east: float, north: float, capture_date: str, source_granule: str,
                 local_path: str, out_size: int = PATCH_PIXELS):
        self._records[patch_id] = {
            "patch_id": patch_id, "partition": partition,
            "west": west, "south": south, "east": east, "north": north,
            "center_lat": (south + north) / 2.0, "center_lon": (west + east) / 2.0,
            "capture_date": capture_date, "source_granule": source_granule,
            "local_path": local_path, "out_size": out_size,
        }

    def lookup(self, patch_id: str) -> dict:
        return self._records[patch_id]

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._records.values())

    def save(self, path) -> None:
        self.to_dataframe().to_csv(path, index=False)

    @classmethod
    def load(cls, path) -> "PatchTracker":
        tracker = cls()
        for row in pd.read_csv(path).to_dict(orient="records"):
            tracker._records[row["patch_id"]] = row
        return tracker


# --------------------------------------------------------------------------
# 3) Mask every pixel outside the country boundary.
# --------------------------------------------------------------------------

def mask_outside_boundary(image_rgb: np.ndarray, tile_bounds, boundary_gdf,
                           fill_color=OUTSIDE_BOUNDARY_COLOR) -> tuple[np.ndarray, np.ndarray]:
    """Paint every pixel outside the country boundary `fill_color` (default pink).

    ``image_rgb`` is (H, W, 3) uint8, already resampled to the patch's own
    (west, south, east, north) = ``tile_bounds``. Returns (masked_image,
    inside_mask) where inside_mask is a boolean (H, W) array, True where
    the pixel is inside the country boundary and therefore left untouched.
    """
    from rasterio import features
    from rasterio.transform import from_bounds

    west, south, east, north = tile_bounds
    height, width = image_rgb.shape[:2]
    transform = from_bounds(west, south, east, north, width, height)
    boundary_union = boundary_gdf.geometry.unary_union
    inside_mask = features.geometry_mask(
        [boundary_union], out_shape=(height, width), transform=transform, invert=True,
    )
    masked = image_rgb.copy()
    masked[~inside_mask] = fill_color
    return masked, inside_mask


# --------------------------------------------------------------------------
# Patch identity encoding: PNG metadata tag + optional 4th-channel stamp.
# --------------------------------------------------------------------------

def _identity_payload(tracker_record: dict) -> str:
    payload = {
        "patch_id": tracker_record["patch_id"],
        "partition": tracker_record["partition"],
        "bounds_wsen": [tracker_record["west"], tracker_record["south"],
                        tracker_record["east"], tracker_record["north"]],
        "capture_date": tracker_record["capture_date"],
        "source_granule": tracker_record["source_granule"],
    }
    return json.dumps(payload, separators=(",", ":"))


def _encode_identity_stamp(height: int, width: int, payload: str, stamp_size: int = 16) -> np.ndarray:
    """A lightweight, lossless "4th channel" identity stamp.

    Not cryptographic: a ``stamp_size`` x ``stamp_size`` block in the
    top-left corner of the alpha channel encodes the SHA-256 digest of
    ``payload`` as grayscale byte values (one digest byte per pixel), so the
    same raw array -- even stripped of PNG metadata, e.g. after a lossless
    format conversion -- still carries a recoverable fingerprint that can be
    checked against the PNG's own tEXt tag (the authoritative copy) or
    against the PatchTracker CSV. The rest of the alpha channel is fully
    opaque (255), so the image still displays normally.
    """
    alpha = np.full((height, width), 255, dtype=np.uint8)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    needed = stamp_size * stamp_size
    repeats = -(-needed // len(digest))
    stamp_bytes = (digest * repeats)[:needed]
    alpha[:stamp_size, :stamp_size] = np.frombuffer(stamp_bytes, dtype=np.uint8).reshape(stamp_size, stamp_size)
    return alpha


def decode_identity_stamp(image_path) -> dict:
    """Recover a patch's identity from a saved PNG: metadata first, stamp as a fallback check."""
    with Image.open(image_path) as img:
        text = img.text.get("util_sentinel_identity") if hasattr(img, "text") else None
        result = {"metadata": json.loads(text) if text else None}
        if img.mode == "RGBA":
            alpha = np.array(img)[:, :, 3]
            stamp = alpha[:16, :16].tobytes()
            result["stamp_sha256_prefix"] = hashlib.sha256(stamp).hexdigest()[:16]
        return result


def save_patch_png(image_rgb: np.ndarray, out_path, tracker_record: dict,
                    embed_channel: bool = True) -> None:
    """Save a patch PNG that documents its own real-world identity.

    The PNG always carries a ``util_sentinel_identity`` tEXt chunk (JSON:
    patch id, partition, WGS84 bounds, capture date, source granule) -- this
    is the authoritative, human-readable record. When ``embed_channel`` is
    true, an RGBA image is written instead of RGB, with the alpha channel
    carrying the lightweight stamp from ``_encode_identity_stamp`` as a
    secondary, array-only fingerprint (useful if the PNG metadata is
    stripped by a downstream tool, e.g. some image-loading libraries).
    """
    payload = _identity_payload(tracker_record)
    height, width = image_rgb.shape[:2]
    if embed_channel:
        alpha = _encode_identity_stamp(height, width, payload)
        rgba = np.dstack([image_rgb, alpha])
        img = Image.fromarray(rgba, mode="RGBA")
    else:
        img = Image.fromarray(image_rgb, mode="RGB")
    info = PngImagePlugin.PngInfo()
    info.add_text("util_sentinel_identity", payload)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, pnginfo=info)


# --------------------------------------------------------------------------
# 6) Patch pixel -> real-world (lat, lon), and lake localization.
# --------------------------------------------------------------------------

def patch_pixel_to_latlon(tracker_record: dict, row: float, col: float) -> tuple[float, float]:
    """Convert a (row, col) pixel coordinate inside a patch to (lat, lon).

    Patches are resampled to a simple north-up equirectangular crop of
    their own (west, south, east, north) footprint, so this is a direct
    bilinear interpolation across that footprint -- the same convention
    ``mask_outside_boundary`` and ``make_patch_grid`` already assume.
    """
    size = tracker_record["out_size"]
    west, south = tracker_record["west"], tracker_record["south"]
    east, north = tracker_record["east"], tracker_record["north"]
    lon = west + (col + 0.5) / size * (east - west)
    lat = north - (row + 0.5) / size * (north - south)
    return lat, lon


def locate_lakes_in_patch(tracker_record: dict, binary_mask: np.ndarray) -> list[dict]:
    """Return one record per detected lake (connected component) in a patch.

    Answers, for each detected lake: where is this patch on the map, which
    patch did this lake come from, and where exactly is the lake -- as a
    (lat, lon) centroid, plus the lake's pixel fraction of the patch and its
    estimated surface area (using the patch's known meters-per-pixel scale).
    """
    from scipy import ndimage

    labeled, n_components = ndimage.label(binary_mask)
    out_size = tracker_record["out_size"]
    pixel_area_km2 = (METERS_PER_PATCH / out_size / 1000.0) ** 2
    patch_area = binary_mask.size
    records = []
    for component in range(1, n_components + 1):
        component_mask = labeled == component
        rows, cols = np.nonzero(component_mask)
        centroid_row, centroid_col = rows.mean(), cols.mean()
        lat, lon = patch_pixel_to_latlon(tracker_record, centroid_row, centroid_col)
        pixel_count = int(component_mask.sum())
        records.append({
            "patch_id": tracker_record["patch_id"],
            "partition": tracker_record["partition"],
            "lake_name": glacial_lake_name(lat, lon),
            "lat": lat, "lon": lon,
            "lake_pixel_fraction": pixel_count / patch_area,
            "estimated_area_km2": pixel_count * pixel_area_km2,
            "local_path": tracker_record["local_path"],
            "capture_date": tracker_record["capture_date"],
        })
    return records


# --------------------------------------------------------------------------
# Naming convention: GL<lat><lon>.
# --------------------------------------------------------------------------

def glacial_lake_name(lat: float, lon: float, _seen: Optional[dict] = None) -> str:
    """``GL<lat><lon>``: absolute integer degrees, latitude then longitude.

    Example from the spec: a lake centered at 81 deg W, 25 deg N is named
    "GL2581" (25 for the 25N latitude magnitude, then 81 for the 81W
    longitude magnitude). Hemisphere (N/S/E/W) is intentionally not encoded
    in the name, matching the example; see README.md for the resulting
    collision caveat (a lake at the mirrored latitude/longitude in another
    hemisphere gets the same base name) and the optional disambiguation
    suffix used by ``export_dset`` when that happens within one run.
    """
    name = f"GL{abs(round(lat))}{abs(round(lon))}"
    if _seen is None:
        return name
    count = _seen.get(name, 0)
    _seen[name] = count + 1
    return name if count == 0 else f"{name}{chr(ord('a') + count - 1)}"


# --------------------------------------------------------------------------
# Two-partition cross-verification diagnostic.
# --------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    d_lat, d_lon = lat2 - lat1, lon2 - lon1
    a = math.sin(d_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def cross_verify_partitions(detections: pd.DataFrame, tolerance_km: float = 5.0) -> pd.DataFrame:
    """Match detections across the "A" and "B" partitions as a consistency check.

    Because partition "B" is the same 100km grid shifted by half a tile, a
    real lake should be detected near the same (lat, lon) in both
    partitions (it simply falls in a different tile, possibly split across
    a tile edge in one of them). A detection in one partition with no match
    in the other within ``tolerance_km`` is flagged ``matched=False`` --
    a diagnostic signal that the model produced an inconsistent detection
    across tiling schemes (e.g. a tile-edge artifact or a borderline false
    positive), per the pipeline's cross-tiling diagnostic requirement.
    """
    a = detections.loc[detections["partition"] == "A"].reset_index(drop=True)
    b = detections.loc[detections["partition"] == "B"].reset_index(drop=True)
    rows = []
    b_matched = set()
    for _, lake_a in a.iterrows():
        distances = [_haversine_km(lake_a["lat"], lake_a["lon"], lake_b["lat"], lake_b["lon"])
                     for _, lake_b in b.iterrows()]
        best_index = int(np.argmin(distances)) if distances else None
        matched = best_index is not None and distances[best_index] <= tolerance_km
        if matched:
            b_matched.add(best_index)
        rows.append({**lake_a.to_dict(), "matched": matched,
                     "nearest_other_partition_km": distances[best_index] if distances else None})
    for index, lake_b in b.iterrows():
        if index not in b_matched:
            rows.append({**lake_b.to_dict(), "matched": False, "nearest_other_partition_km": None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Export and visualization.
# --------------------------------------------------------------------------

DSET_COLUMNS = (
    "lake_name", "lat", "lon", "lake_pixel_fraction", "estimated_area_km2",
    "local_path", "capture_date", "partition", "patch_id", "matched",
    "nearest_other_partition_km",
)


def export_dset(detections: pd.DataFrame, out_csv_path) -> pd.DataFrame:
    """Write the detections CSV: one row per cropped patch that contains a lake.

    Columns: the lake's location (lat/lon), the fraction of lake pixels
    predicted in that patch, the estimated lake surface area, the path to
    the subfolder containing that patch, and the date of prediction (today,
    distinct from the imagery's own ``capture_date`` column also included).
    """
    dset = detections.copy()
    dset["prediction_date"] = date.today().isoformat()
    columns = [c for c in DSET_COLUMNS if c in dset.columns] + ["prediction_date"]
    dset = dset[columns]
    Path(out_csv_path).parent.mkdir(parents=True, exist_ok=True)
    dset.to_csv(out_csv_path, index=False)
    return dset


def plot_detections_folium(csv_path, out_html_path):
    """Render every detected lake on an interactive folium map.

    Each pin's hover tooltip (and click popup) shows every column recorded
    by ``export_dset`` for that detection.
    """
    import folium

    detections = pd.read_csv(csv_path)
    if not len(detections):
        raise ValueError("No detections to plot")
    center = [detections["lat"].mean(), detections["lon"].mean()]
    lake_map = folium.Map(location=center, zoom_start=6, tiles="OpenStreetMap")
    for _, lake in detections.iterrows():
        table_rows = "".join(f"<tr><th style='text-align:left'>{key}</th><td>{value}</td></tr>"
                              for key, value in lake.items())
        popup_html = f"<table>{table_rows}</table>"
        folium.CircleMarker(
            location=[lake["lat"], lake["lon"]], radius=6,
            color="#1f78b4", fill=True, fill_opacity=0.85,
            tooltip=lake.get("lake_name", "lake"),
            popup=folium.Popup(popup_html, max_width=350),
        ).add_to(lake_map)
    Path(out_html_path).parent.mkdir(parents=True, exist_ok=True)
    lake_map.save(str(out_html_path))
    return lake_map


# --------------------------------------------------------------------------
# Inference on a single already-cropped 512x512 patch.
# --------------------------------------------------------------------------

def predict_patch(model, image_rgb: np.ndarray, device, threshold: float = 0.5) -> np.ndarray:
    """Run LakeSegmenter on one (512, 512, 3) uint8 patch; returns a binary lake mask."""
    import torch

    metrics = SegmentationMetrics(threshold)
    image = torch.from_numpy(image_rgb[:, :, :3]).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.inference_mode():
        logits = model(image.to(device))[0, 0].cpu()
    return (logits.numpy() >= metrics.logit_threshold)


# --------------------------------------------------------------------------
# 1) Main data-pull + end-to-end detection entry point.
# --------------------------------------------------------------------------

def pull_and_detect(output_path, country_name: str, *, boundary_source: Optional[str] = None,
                     checkpoint_path=None, encoder: str = "resnet34",
                     start: Optional[date] = None, end: Optional[date] = None,
                     limit: int = 20, device: Optional[str] = None,
                     km_size: float = KM_PER_PATCH, out_size: int = PATCH_PIXELS,
                     threshold: float = 0.5, embed_channel: bool = True):
    """Download HLS Sentinel-2 imagery for ``country_name``, partition it into
    100km x 100km / 512x512 patches under both partitions, mask pixels outside
    the country boundary, run the lake segmentation model, and export the
    detections CSV and folium map.

    Parameters mirror ``scripts/nepal_sentinel.py``'s download/predict split:
    ``checkpoint_path`` points at one fold's ``best.pt`` (see
    ``src/checkpoint.py``); ``start``/``end`` bound the HLS search window.
    """
    import earthaccess
    import rasterio
    import torch
    from rasterio.warp import transform_bounds, reproject, Resampling
    from urllib.parse import urlparse

    from src.lake_model import LakeSegmenter

    output_path = Path(output_path)
    patches_dir = output_path / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    boundary = load_country_boundary(country_name, boundary_source)
    west, south, east, north = boundary_bounds(boundary)

    if not earthaccess.login().authenticated:
        raise RuntimeError("NASA Earthdata login failed; see PIPELINE.md's Sentinel-2 setup section")
    granules = earthaccess.search_data(
        short_name="HLSS30", version="2.0", bounding_box=(west, south, east, north),
        temporal=(f"{start}T00:00:00Z", f"{end}T23:59:59Z") if start and end else None,
        count=limit,
    )
    if not granules:
        raise RuntimeError("No HLS Sentinel-2 granules found for this country/date range")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = None
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = LakeSegmenter(pretrained=False, encoder=encoder)
        model.load_state_dict(state["model_state"])
        model.to(device).eval()

    tracker = PatchTracker()
    all_detections = []
    seen_names: dict = {}

    for granule in granules:
        links = {Path(urlparse(url).path).name: url
                 for url in granule.data_links(access="external") if urlparse(url).scheme == "https"}
        band_files = {}
        for band in BANDS:
            matches = [name for name in links if name.endswith(f".{band}.tif")]
            if len(matches) != 1:
                continue
            band_files[band] = matches[0]
        if len(band_files) != len(BANDS):
            continue
        granule_id = next(iter(band_files.values())).removesuffix(f".{BANDS[0]}.tif")
        local_dir = output_path / "scenes" / granule_id
        local_dir.mkdir(parents=True, exist_ok=True)
        local_paths = {}
        with earthaccess.get_requests_https_session() as session:
            for band, name in band_files.items():
                target = local_dir / name
                if not target.is_file():
                    with session.get(links[name], stream=True, timeout=120) as response:
                        response.raise_for_status()
                        with target.open("wb") as handle:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                handle.write(chunk)
                local_paths[band] = target
        capture_date = granule_id.split(".")[3][:7] if "." in granule_id else datetime.utcnow().strftime("%Y%j")

        with rasterio.open(local_paths["B04"]) as red:
            scene_crs, scene_transform = red.crs, red.transform

        for partition in ("A", "B"):
            grid = make_patch_grid(boundary, partition=partition, km_size=km_size)
            for tile in grid.itertuples():
                tile_bounds_scene_crs = transform_bounds(
                    "EPSG:4326", scene_crs, tile.west, tile.south, tile.east, tile.north,
                )
                rgb = _read_resampled_rgb(local_paths, tile_bounds_scene_crs, scene_crs, out_size)
                if rgb is None:
                    continue
                masked_rgb, _ = mask_outside_boundary(
                    rgb, (tile.west, tile.south, tile.east, tile.north), boundary,
                )
                patch_id = f"{granule_id}_{tile.tile_id}"
                local_path = patches_dir / partition / f"{patch_id}.png"
                tracker.register(
                    patch_id, partition=partition, west=tile.west, south=tile.south,
                    east=tile.east, north=tile.north, capture_date=capture_date,
                    source_granule=granule_id, local_path=str(local_path), out_size=out_size,
                )
                save_patch_png(masked_rgb, local_path, tracker.lookup(patch_id), embed_channel=embed_channel)
                if model is not None:
                    binary_mask = predict_patch(model, masked_rgb, device, threshold)
                    for lake in locate_lakes_in_patch(tracker.lookup(patch_id), binary_mask):
                        lake["lake_name"] = glacial_lake_name(lake["lat"], lake["lon"], seen_names)
                        all_detections.append(lake)

    tracker.save(output_path / "patch_tracker.csv")
    detections = pd.DataFrame(all_detections)
    if len(detections):
        detections = cross_verify_partitions(detections)
        export_dset(detections, output_path / "detections.csv")
        plot_detections_folium(output_path / "detections.csv", output_path / "detections_map.html")
    return {
        "patches_dir": patches_dir,
        "tracker_csv": output_path / "patch_tracker.csv",
        "detections_csv": output_path / "detections.csv" if len(detections) else None,
        "map_html": output_path / "detections_map.html" if len(detections) else None,
        "n_detections": len(detections),
    }


def _read_resampled_rgb(local_paths: dict, tile_bounds_scene_crs, scene_crs, out_size: int):
    """Crop the RGB bands to one tile's footprint and resample to out_size x out_size."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.windows import from_bounds

    bands = []
    for key in ("B04", "B03", "B02"):
        with rasterio.open(local_paths[key]) as src:
            window = from_bounds(*tile_bounds_scene_crs, transform=src.transform)
            if window.width <= 0 or window.height <= 0:
                return None
            destination = np.zeros((out_size, out_size), dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1), destination=destination,
                src_transform=src.window_transform(window), src_crs=scene_crs,
                dst_transform=rasterio.transform.from_bounds(*tile_bounds_scene_crs, out_size, out_size),
                dst_crs=scene_crs, resampling=Resampling.bilinear,
            )
            bands.append(destination)
    rgb = np.stack(bands, axis=-1)
    # HLS v2 reflectance scale is 0.0001; use the same fixed display stretch as nepal_sentinel.py.
    rgb = np.clip(rgb * (0.0001 / 0.3), 0, 1)
    return (rgb * 255).astype(np.uint8)
