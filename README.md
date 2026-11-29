# Glacial_Detection

GLID-based glacial lake segmentation: a U-Net (`src/lake_model.py`) with a
ResNet-18 or ResNet-34 encoder, trained and cross-validated on the GLID
dataset (`src/GLID_train.py`, `PIPELINE.md`), with a country-scale
Sentinel-2 inference pipeline (`tools/util_sentinel.py`) built on top of the
single-scene NASA HLS workflow in `scripts/nepal_sentinel.py`.

See `PIPELINE.md` for the training pipeline, experiment settings, and the
existing single-bounding-box Sentinel-2 workflow. This file documents the
country-scale satellite pipeline added in `tools/util_sentinel.py`: its map
conventions, its two independent 100km patch partitions, its detection
export format, and its glacial-lake naming convention.

## Map and patch conventions (`tools/util_sentinel.py`)

**Boundary orientation.** Every boundary in this pipeline is a WGS84
`(west, south, east, north)` tuple: **West/East are the map's left/right
edges**, **North/South are the map's top/bottom edges** (matching the
`--bbox WEST SOUTH EAST NORTH` convention already used by
`scripts/nepal_sentinel.py`). West and south are negative in the western and
southern hemispheres respectively.

**Pixel scale.** Each patch is built at exactly `KM_PER_PATCH = 100` km per
side, resampled to exactly `PATCH_PIXELS = 512` pixels per side -- the
model's expected input size. That gives a fixed native resolution of

```
100,000 m / 512 px ≈ 195.3 m / pixel   =>   10 px ≈ 1.953 km
```

Degrees-per-10-pixels is **not** fixed, because a degree of longitude
shrinks away from the equator while a degree of latitude does not:

| direction | distance per 10 px | degrees per 10 px |
|---|---|---|
| latitude (any location) | ≈ 1.953 km | 1.953 / 111.32 ≈ **0.01755°** |
| longitude at the equator | ≈ 1.953 km | ≈ **0.01755°** |
| longitude at 25°N (≈ this study's test case) | ≈ 1.953 km | 1.953 / (111.32·cos 25°) ≈ **0.01936°** |
| longitude at 60°N/S | ≈ 1.953 km | 1.953 / (111.32·cos 60°) ≈ **0.0351°** |

`util_sentinel.load_country_boundary` reports a country's exact
`(west, south, east, north)` bounds at run time (`boundary_bounds`); the
table above is the general rule for converting that boundary's pixel grid
back to lat/lon at any latitude; see `patch_pixel_to_latlon` for the exact
per-patch computation actually used (linear interpolation across each
patch's own bounds, not the approximation above).

**Two independent partitions, for cross-verification.** `make_patch_grid`
can build two different tilings of the same country:

- **Partition A** -- a simple disjoint 100km × 100km grid, anchored at the
  country boundary's own projected origin.
- **Partition B** -- the identical 100km grid, spatially offset by half a
  tile (50km, 50km) in both axes (`PARTITION_OFFSETS_KM` in
  `tools/util_sentinel.py`).

Because the two partitions tile the same ground differently, a real lake
should be detected at (approximately) the same latitude/longitude by both
partitions, just from a different patch (or split across a different tile
edge). `cross_verify_partitions` matches each partition-A detection to its
nearest partition-B detection (haversine distance, default 5km tolerance)
and flags any detection with no match in the other partition as
`matched=False` -- a diagnostic signal that the model's output for that
location is sensitive to tile placement (e.g. a tile-edge artifact or a
borderline false positive), rather than a robust detection.

## Patch identity

Every emitted patch PNG documents its own real-world identity, independent
of its filename or folder, in two ways (`save_patch_png`):

1. A PNG `tEXt` metadata chunk (`util_sentinel_identity`) holding a JSON
   record: patch id, partition, WGS84 `(west, south, east, north)` bounds,
   capture date, and source HLS granule. This is the authoritative record
   and is always present.
2. An optional 4th (alpha) channel stamp: a small corner block of pixels
   encoding the SHA-256 digest of that same JSON record, so a bare
   512×512×4 array -- even if PNG metadata is stripped by a downstream tool
   -- still carries a recoverable fingerprint that can be checked against
   the `patch_tracker.csv` manifest. This is a lightweight consistency
   check, not encryption. Use `decode_identity_stamp(path)` to read either
   form back.

The authoritative patch-to-geography mapping for an entire run is also
written in full to `patch_tracker.csv` (`PatchTracker.save`), one row per
patch.

## Detection export (`export_dset`)

`util_sentinel.export_dset` writes a `.csv` listing every cropped patch
that contains at least one detected glacial lake, with one row per detected
lake:

| column | meaning |
|---|---|
| `lake_name` | `GL<lat><lon>` code name (see below) |
| `lat`, `lon` | the detected lake's centroid |
| `lake_pixel_fraction` | fraction of the patch's pixels predicted as lake |
| `estimated_area_km2` | lake pixel count × the patch's known m²/pixel |
| `local_path` | path to the patch's own PNG file/subfolder |
| `capture_date` | the source imagery's capture date |
| `partition`, `patch_id` | which of the two partitions, and which tile |
| `matched`, `nearest_other_partition_km` | the cross-verification diagnostic |
| `prediction_date` | the date this detection was produced (today) |

## Lake naming convention: `GL<lat><lon>`

Each detected glacial lake is assigned a code name
`GL<lat><lon>` using the absolute integer degrees of its centroid latitude,
then its centroid longitude -- for example, a lake centered at 81°W, 25°N
is named **`GL2581`** (`25` for the latitude magnitude, then `81` for the
longitude magnitude). Hemisphere (N/S/E/W) is intentionally not encoded in
the name. This means two lakes at mirrored latitudes/longitudes in
different hemispheres (e.g. 25°N/81°W and 25°S/81°E) share the same base
name; within a single `pull_and_detect` run, `glacial_lake_name` appends a
disambiguating suffix (`a`, `b`, ...) if more than one detection rounds to
the same name, so names stay unique per run. See
`util_sentinel.glacial_lake_name`.

## Interactive map

`plot_detections_folium(csv_path, out_html_path)` renders every row of the
detections CSV as a pin on a `folium` map; hovering/clicking a pin shows
every column recorded for that detection (lake name, location, lake
fraction, estimated area, patch path, capture date, partition, and the
cross-verification match status).
