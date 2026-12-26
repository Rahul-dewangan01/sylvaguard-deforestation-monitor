"""Satellite imagery & reference data acquisition via STAC API and GeoTIFF uploads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping

from src.config import (
    CACHE_DIR,
    LANDSAT_BANDS,
    SAMPLE_DIR,
    SENTINEL2_BANDS,
    STAC_API_URL,
)


@dataclass
class SceneMetadata:
    year: int
    scene_id: str
    acquisition_date: str
    cloud_cover_pct: float
    collection: str
    bbox: list[float]
    assets: dict[str, str]
    item: Any = None
    processing_baseline: str = "02.00"


def load_aoi_gdf(geojson_or_path: str | Path | dict[str, Any]) -> gpd.GeoDataFrame:
    """Load and validate an AOI polygon into EPSG:4326 GeoDataFrame."""
    if isinstance(geojson_or_path, (str, Path)):
        gdf = gpd.read_file(str(geojson_or_path))
    elif isinstance(geojson_or_path, dict):
        if geojson_or_path.get("type") == "FeatureCollection":
            gdf = gpd.GeoDataFrame.from_features(geojson_or_path["features"], crs="EPSG:4326")
        elif geojson_or_path.get("type") == "Feature":
            gdf = gpd.GeoDataFrame.from_features([geojson_or_path], crs="EPSG:4326")
        else:
            gdf = gpd.GeoDataFrame(geometry=[box(*geojson_or_path["bbox"])], crs="EPSG:4326")
    else:
        raise ValueError("Unsupported AOI input type.")

    if gdf.empty:
        raise ValueError("Study area geometry is empty.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notnull() & gdf.geometry.is_valid]
    if gdf.empty:
        raise ValueError("No valid polygon geometry found in study area.")
    return gdf


def search_stac_scenes(
    aoi_bbox: tuple[float, float, float, float],
    collection: str,
    year: int,
    season_start: str = "07-01",
    season_end: str = "09-30",
    max_cloud_cover: float = 20.0,
    max_items: int = 5,
    stac_url: str = STAC_API_URL,
) -> list[SceneMetadata]:
    """Search Planetary Computer STAC catalog for Sentinel-2 L2A or Landsat C2 L2 scenes."""
    catalog = pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)
    datetime_range = f"{year}-{season_start}/{year}-{season_end}"

    query: dict[str, Any] = {"eo:cloud_cover": {"lt": float(max_cloud_cover)}}
    if collection == "landsat-c2-l2":
        query["platform"] = {"in": ["landsat-8", "landsat-9"]}

    search = catalog.search(
        collections=[collection],
        bbox=list(aoi_bbox),
        datetime=datetime_range,
        query=query,
        max_items=max(20, max_items * 5),
    )
    items = sorted(
        list(search.items()),
        key=lambda x: float(x.properties.get("eo:cloud_cover", 100.0)),
    )[:max_items]

    band_map = SENTINEL2_BANDS if collection == "sentinel-2-l2a" else LANDSAT_BANDS
    results: list[SceneMetadata] = []
    for item in items:
        assets = {}
        for std_name, asset_key in band_map.items():
            if asset_key in item.assets:
                assets[std_name] = item.assets[asset_key].href
        if not {"red", "nir"}.issubset(assets.keys()):
            continue
        results.append(
            SceneMetadata(
                year=year,
                scene_id=item.id,
                acquisition_date=str(item.datetime.date()) if item.datetime else f"{year}-01-01",
                cloud_cover_pct=float(item.properties.get("eo:cloud_cover", 0.0)),
                collection=collection,
                bbox=list(item.bbox) if item.bbox else list(aoi_bbox),
                assets=assets,
                item=item,
                processing_baseline=str(item.properties.get("s2:processing_baseline", "02.00")),
            )
        )
    return results


def _determine_utm_crs(lon: float, lat: float) -> str:
    """Compute the appropriate WGS84 UTM EPSG code for a lon/lat centroid."""
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return f"EPSG:{epsg}"


def _aoi_hash(bounds: tuple[float, float, float, float] | np.ndarray) -> str:
    key = ",".join(f"{float(v):.5f}" for v in bounds)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def fetch_and_align_scene_bands(
    scene: SceneMetadata,
    aoi_gdf: gpd.GeoDataFrame,
    target_crs: str | None = None,
    target_resolution: float = 20.0,
    out_dir: Path | None = None,
) -> Path:
    """Download AOI-clipped COG bands for a STAC scene, align to a common UTM grid, and save stacked GeoTIFF."""
    out_dir = out_dir or (CACHE_DIR / scene.collection)
    out_dir.mkdir(parents=True, exist_ok=True)
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    aoi_tag = _aoi_hash((minx, miny, maxx, maxy))
    out_path = out_dir / f"{scene.year}_{scene.scene_id}_{aoi_tag}.tif"
    if out_path.exists():
        return out_path
    if target_crs is None:
        target_crs = _determine_utm_crs((minx + maxx) / 2.0, (miny + maxy) / 2.0)

    # Compute target grid in target_crs
    t_minx, t_miny, t_maxx, t_maxy = transform_bounds("EPSG:4326", target_crs, minx, miny, maxx, maxy, densify_pts=21)
    width = max(16, int(np.ceil((t_maxx - t_minx) / target_resolution)))
    height = max(16, int(np.ceil((t_maxy - t_miny) / target_resolution)))
    dst_transform = rasterio.transform.from_bounds(t_minx, t_miny, t_maxx, t_maxy, width, height)

    band_order = ["blue", "green", "red", "nir", "swir1", "swir2", "qa"]
    available_bands = [b for b in band_order if b in scene.assets]
    stacked = np.full((len(available_bands), height, width), np.nan, dtype=np.float32)

    is_landsat = scene.collection == "landsat-c2-l2"

    for idx, bname in enumerate(available_bands):
        href = scene.assets[bname]
        with rasterio.open(href) as src:
            src_bounds = transform_bounds("EPSG:4326", src.crs, minx, miny, maxx, maxy, densify_pts=21)
            win = from_bounds(*src_bounds, transform=src.transform)
            win = win.round_offsets().round_lengths()
            # Pad by 2 pixels to avoid edge artifacts during reprojection
            win = rasterio.windows.Window(
                max(0, win.col_off - 2),
                max(0, win.row_off - 2),
                min(src.width - max(0, win.col_off - 2), win.width + 4),
                min(src.height - max(0, win.row_off - 2), win.height + 4),
            )
            arr = src.read(1, window=win).astype(np.float32)
            src_win_transform = src.window_transform(win)

            resampling = Resampling.nearest if bname == "qa" else Resampling.bilinear
            dst_arr = np.full((height, width), np.nan, dtype=np.float32)
            reproject(
                source=arr,
                destination=dst_arr,
                src_transform=src_win_transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                resampling=resampling,
                src_nodata=src.nodata,
                dst_nodata=np.nan,
            )

            # Radiometric scaling to Surface Reflectance [0, 1]
            if bname != "qa":
                if is_landsat:
                    # Landsat C2 L2 scale: 0.0000275 * DN - 0.2
                    valid = np.isfinite(dst_arr) & (dst_arr > 0)
                    dst_arr = np.where(valid, dst_arr * 0.0000275 - 0.2, np.nan)
                    dst_arr = np.clip(dst_arr, 0.0, 1.0)
                else:
                    # Sentinel-2 L2A PB04.00+ introduced BOA_ADD_OFFSET = -1000
                    try:
                        baseline_val = float(scene.processing_baseline)
                    except (TypeError, ValueError):
                        baseline_val = 0.0
                    valid = np.isfinite(dst_arr) & (dst_arr > 0)
                    if baseline_val >= 4.0:
                        dst_arr = np.where(valid, (dst_arr - 1000.0) / 10000.0, np.nan)
                    else:
                        dst_arr = np.where(valid, dst_arr / 10000.0, np.nan)
                    dst_arr = np.clip(dst_arr, 0.0, 1.0)

            stacked[idx] = dst_arr

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(available_bands),
        "dtype": "float32",
        "crs": target_crs,
        "transform": dst_transform,
        "nodata": np.nan,
        "compress": "deflate",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stacked)
        dst.descriptions = tuple(available_bands)
        dst.update_tags(
            year=str(scene.year),
            scene_id=scene.scene_id,
            acquisition_date=scene.acquisition_date,
            cloud_cover_pct=str(scene.cloud_cover_pct),
            collection=scene.collection,
        )

    return out_path


def fetch_esa_worldcover(
    aoi_gdf: gpd.GeoDataFrame,
    target_crs: str,
    target_transform: rasterio.Affine,
    target_width: int,
    target_height: int,
    out_path: Path | None = None,
    stac_url: str = STAC_API_URL,
) -> Path | None:
    """Fetch ESA WorldCover 10m reference map aligned to the target grid."""
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    aoi_tag = _aoi_hash((minx, miny, maxx, maxy))
    out_path = out_path or (CACHE_DIR / f"esa_worldcover_{aoi_tag}.tif")
    if out_path.exists():
        return out_path

    try:
        catalog = pystac_client.Client.open(stac_url, modifier=planetary_computer.sign_inplace)
        minx, miny, maxx, maxy = aoi_gdf.total_bounds
        search = catalog.search(
            collections=["esa-worldcover"],
            bbox=[minx, miny, maxx, maxy],
            max_items=2,
        )
        items = list(search.items())
        if not items:
            return None
        href = items[0].assets["map"].href
        with rasterio.open(href) as src:
            src_bounds = transform_bounds("EPSG:4326", src.crs, minx, miny, maxx, maxy, densify_pts=21)
            win = from_bounds(*src_bounds, transform=src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win)
            src_win_transform = src.window_transform(win)

            dst_arr = np.zeros((target_height, target_width), dtype=np.uint8)
            reproject(
                source=arr,
                destination=dst_arr,
                src_transform=src_win_transform,
                src_crs=src.crs,
                dst_transform=target_transform,
                dst_crs=target_crs,
                resampling=Resampling.nearest,
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=target_height,
            width=target_width,
            count=1,
            dtype="uint8",
            crs=target_crs,
            transform=target_transform,
            nodata=0,
            compress="deflate",
        ) as dst:
            dst.write(dst_arr, 1)
        return out_path
    except Exception:
        return None


def load_sample_dataset(sample_dir: Path = SAMPLE_DIR) -> dict[int, Path]:
    """Load pre-fetched real Sentinel-2 sample GeoTIFFs keyed by year."""
    files = sorted(sample_dir.glob("sample_*.tif"))
    year_map: dict[int, Path] = {}
    for f in files:
        parts = f.stem.split("_")
        for p in parts:
            if p.isdigit() and len(p) == 4:
                year_map[int(p)] = f
                break
    return year_map
