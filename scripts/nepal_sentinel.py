"""Download NASA HLS Sentinel-2 imagery and run GLID lake segmentation."""
import argparse
from contextlib import ExitStack
from datetime import date
import json
import math
from pathlib import Path
from urllib.parse import urlparse

# Everest and the upper Dudh Koshi region, in west/south/east/north order.
DEFAULT_BOUNDS = (86.65, 27.75, 87.05, 28.05)
BANDS = ("B04", "B03", "B02", "Fmask")
OUTPUT = Path("data_sentinel")


def download(args):
    import earthaccess

    if args.start > args.end:
        raise ValueError("Start date must be on or before end date")
    if not earthaccess.login().authenticated:
        raise RuntimeError("NASA Earthdata login failed")
    granules = earthaccess.search_data(
        short_name="HLSS30", version="2.0", bounding_box=tuple(args.bbox),
        temporal=(f"{args.start}T00:00:00Z", f"{args.end}T23:59:59Z"), count=args.limit,
    )
    if not granules:
        raise RuntimeError("No HLS Sentinel-2 granules found for this area and date range")
    for granule in granules:
        links = {
            Path(urlparse(url).path).name: url
            for url in granule.data_links(access="external") if urlparse(url).scheme == "https"
        }
        assets = []
        for band in BANDS:
            matches = [name for name in links if name.endswith(f".{band}.tif")]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one {band} GeoTIFF: {granule}")
            assets.append(matches[0])
        folder = args.output / assets[0].removesuffix(".B04.tif")
        folder.mkdir(parents=True, exist_ok=True)
        pending = [links[name] for name in assets if not (folder / name).is_file()]
        if pending:
            with earthaccess.get_requests_https_session() as session:
                for url in pending:
                    target = folder / Path(urlparse(url).path).name
                    partial = target.with_suffix(".part")
                    with session.get(url, stream=True, timeout=120) as response:
                        response.raise_for_status()
                        with partial.open("wb") as output:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                output.write(chunk)
                    partial.replace(target)
        print(folder)


def predict(args):
    import numpy as np
    import rasterio
    from rasterio.windows import Window, from_bounds
    from rasterio.warp import transform_bounds
    import torch
    from torch.nn.functional import pad

    from src.lake_model import LakeSegmenter
    from src.segmentation_metrics import SegmentationMetrics

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state.get("config") or {}
    encoder = config.get("encoder", "resnet18")
    threshold = args.threshold if args.threshold is not None else config.get("threshold", 0.5)
    metrics = SegmentationMetrics(threshold)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = LakeSegmenter(pretrained=False, encoder=encoder)
    model.load_state_dict(state["model_state"])
    model.to(device).eval()

    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / args.scene.name
    probability_path = prefix.with_suffix(prefix.suffix + ".probability.tif")
    mask_path = prefix.with_suffix(prefix.suffix + ".lake.tif")
    valid_count = predicted_count = total_count = 0

    with ExitStack() as stack, torch.inference_mode():
        bands = [
            stack.enter_context(rasterio.open(args.scene / f"{args.scene.name}.{name}.tif"))
            for name in BANDS
        ]
        red = bands[0]
        grid = (red.crs, red.transform, red.shape)
        if red.crs is None or any((b.crs, b.transform, b.shape) != grid for b in bands):
            raise ValueError("HLS bands and Fmask must share a georeferenced grid")
        bounds = transform_bounds("EPSG:4326", red.crs, *args.bbox)
        region = from_bounds(*bounds, transform=red.transform)
        left = max(0, math.floor(region.col_off))
        top = max(0, math.floor(region.row_off))
        right = min(red.width, math.ceil(region.col_off + region.width))
        bottom = min(red.height, math.ceil(region.row_off + region.height))
        if right <= left or bottom <= top:
            raise ValueError("The selected granule does not overlap the requested area")
        crop = Window(left, top, right - left, bottom - top)
        profile = dict(driver="GTiff", count=1, width=right - left, height=bottom - top,
                       crs=red.crs, transform=red.window_transform(crop), compress="deflate")
        labels = None
        if args.labels:
            labels = stack.enter_context(rasterio.open(args.labels))
            if (labels.crs, labels.transform, labels.shape) != grid:
                raise ValueError("Reference labels must match the full HLS band grid")
        probability = stack.enter_context(rasterio.open(
            probability_path, "w", **profile, dtype="float32", nodata=-1,
        ))
        mask = stack.enter_context(rasterio.open(
            mask_path, "w", **profile, dtype="uint8", nodata=255,
        ))
        for row in range(top, bottom, args.tile_size):
            for col in range(left, right, args.tile_size):
                height, width = min(args.tile_size, bottom - row), min(args.tile_size, right - col)
                source = Window(col, row, width, height)
                destination = Window(col - left, row - top, width, height)
                rgb = np.ma.stack([band.read(1, window=source, masked=True) for band in bands[:3]])
                quality = bands[3].read(1, window=source, masked=True)
                # HLS Fmask bits 1–4 flag cloud, cloud adjacency, shadow, and snow/ice.
                valid = (~np.ma.getmaskarray(rgb).any(axis=0)
                         & ~np.ma.getmaskarray(quality)
                         & (quality.data != 255) & ((quality.data & 0b11110) == 0))
                scores = np.full((height, width), -1, dtype=np.float32)
                classes = np.full((height, width), 255, dtype=np.uint8)
                if valid.any():
                    # HLS v2 reflectance scale is 0.0001. Use a fixed display stretch.
                    image = np.clip(rgb.filled(0).astype(np.float32) * (0.0001 / args.white), 0, 1)
                    image = torch.from_numpy(image).unsqueeze(0).to(device)
                    image = pad(image, (0, -width % 32, 0, -height % 32), mode="replicate")
                    logits = model(image)[0, 0, :height, :width].cpu()
                    scores[valid] = logits.sigmoid().numpy()[valid]
                    classes[valid] = logits.numpy()[valid] >= metrics.logit_threshold
                    if labels is not None:
                        reference = labels.read(1, window=source, masked=True)
                        evaluate = valid & ~np.ma.getmaskarray(reference)
                        if not np.isin(reference.data[evaluate], (0, 1)).all():
                            raise ValueError("Reference labels must be 0/1 with separate nodata")
                        metrics.update(logits[evaluate], torch.from_numpy(reference.data[evaluate]))
                probability.write(scores, 1, window=destination)
                mask.write(classes, 1, window=destination)
                valid_count += int(valid.sum())
                predicted_count += int((classes == 1).sum())
                total_count += width * height

    report = {
        "scene": args.scene.name, "encoder": encoder, "checkpoint": str(args.checkpoint),
        "threshold": threshold, "white_reflectance": args.white, "bbox": args.bbox,
        "valid_pixels": valid_count, "total_pixels": total_count,
        "predicted_lake_pixels": predicted_count,
    }
    if args.labels:
        report["reference"] = str(args.labels)
        report["confusion"] = {key: getattr(metrics, key) for key in ("tp", "fp", "fn", "tn")}
        report["metrics"] = {
            key: value if math.isfinite(value) else None for key, value in metrics.compute().items()
        }
    summary = json.dumps(report, indent=2)
    Path(f"{prefix}.json").write_text(summary + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download")
    fetch.add_argument("--start", type=date.fromisoformat, required=True)
    fetch.add_argument("--end", type=date.fromisoformat, required=True)
    fetch.add_argument("--limit", type=int, default=3)
    fetch.add_argument("--output", type=Path, default=OUTPUT / "scenes")
    infer = commands.add_parser("predict")
    infer.add_argument("scene", type=Path)
    infer.add_argument("checkpoint", type=Path)
    infer.add_argument("--labels", type=Path)
    infer.add_argument("--device")
    infer.add_argument("--threshold", type=float)
    infer.add_argument("--tile-size", type=int, default=256)
    infer.add_argument("--white", type=float, default=0.3)
    infer.add_argument("--output", type=Path, default=OUTPUT / "predictions")
    for command in (fetch, infer):
        command.add_argument("--bbox", nargs=4, type=float, default=DEFAULT_BOUNDS,
                             metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    args = parser.parse_args()
    west, south, east, north = args.bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        parser.error("Provide ordered WGS84 bounds: west south east north")
    if args.command == "download":
        if args.limit < 1:
            parser.error("--limit must be positive")
        download(args)
    else:
        if args.tile_size < 32 or args.tile_size % 32 or not 0 < args.white <= 1:
            parser.error("--tile-size must be a positive multiple of 32 and --white must be in (0, 1]")
        predict(args)


if __name__ == "__main__":
    main()
