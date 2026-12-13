"""Raster preprocessing: cloud/shadow masking, clipping, alignment, and seasonal compositing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject

from src.config import S2_MASKED_SCL_VALUES


@dataclass
class PreprocessedRaster:
    year: int
    bands: dict[str, np.ndarray]  # blue, green, red, nir, swir1, swir2
    valid_mask: np.ndarray        # boolean (H, W) True = clear valid pixel
    cloud_mask: np.ndarray        # boolean (H, W) True = cloud/shadow masked
    crs: str
    transform: rasterio.Affine
    resolution_m: float
    cloud_pct_aoi: float
    metadata: dict[str, Any]


def _landsat_qa_cloud_mask(qa: np.ndarray) -> np.ndarray:
    """Decode Landsat Collection 2 QA_PIXEL bitmask: bits 1(dilated cloud), 2(cirrus), 3(cloud), 4(cloud shadow)."""
    qa_int = np.where(np.isfinite(qa), qa.astype(np.int32), 0)
    mask_bits = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
    return (qa_int & mask_bits) != 0


def _sentinel2_scl_cloud_mask(scl: np.ndarray) -> np.ndarray:
    """Mask Sentinel-2 SCL classes (nodata, saturated, dark, cloud shadow, medium/high cloud, cirrus)."""
    scl_int = np.where(np.isfinite(scl), np.round(scl).astype(np.int32), 0)
    return np.isin(scl_int, S2_MASKED_SCL_VALUES)


def read_stacked_geotiff(
    tif_path: Path,
    band_names: list[str] | None = None,
    aoi_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Read a stacked multi-band GeoTIFF, optionally clip to AOI, and apply cloud/QA mask."""
    with rasterio.open(tif_path) as src:
        if aoi_gdf is not None:
            aoi_proj = aoi_gdf.to_crs(src.crs)
            out_image, out_transform = rio_mask(src, aoi_proj.geometry, crop=True, filled=True, nodata=np.nan)
            crs_str = str(src.crs)
        else:
            out_image = src.read().astype(np.float32)
            out_transform = src.transform
            crs_str = str(src.crs)

        descriptions = list(src.descriptions) if src.descriptions else []
        tags = dict(src.tags())

    if band_names is None:
        if descriptions and all(d is not None for d in descriptions):
            band_names = [str(d) for d in descriptions]
        else:
            default_order = ["blue", "green", "red", "nir", "swir1", "swir2", "qa"]
            band_names = default_order[: out_image.shape[0]]

    bands: dict[str, np.ndarray] = {}
    qa_arr = None
    for i, name in enumerate(band_names):
        if i >= out_image.shape[0]:
            break
        arr = out_image[i].astype(np.float32)
        # Auto-normalize DN if uploaded GeoTIFF is 0-10000 integer reflectance
        if name != "qa" and np.nanmax(arr) > 2.0:
            arr = np.where(arr > 0, arr / 10000.0, np.nan)
            arr = np.clip(arr, 0.0, 1.0)
        if name == "qa":
            qa_arr = arr
        else:
            bands[name] = arr

    if "red" not in bands or "nir" not in bands:
        raise ValueError(f"GeoTIFF {tif_path.name} must contain at least 'red' and 'nir' bands.")

    # Compute cloud/shadow mask
    h, w = bands["red"].shape
    cloud_mask = np.zeros((h, w), dtype=bool)
    if qa_arr is not None:
        collection = tags.get("collection", "sentinel-2-l2a")
        if "landsat" in collection.lower():
            cloud_mask = _landsat_qa_cloud_mask(qa_arr)
        else:
            cloud_mask = _sentinel2_scl_cloud_mask(qa_arr)

    meta = {
        "crs": crs_str,
        "transform": out_transform,
        "resolution_m": float(abs(out_transform.a)),
        "tags": tags,
        "source_path": str(tif_path),
    }
    return bands, cloud_mask, meta


def create_seasonal_composite(
    year: int,
    tif_paths: list[Path],
    aoi_gdf: gpd.GeoDataFrame | None = None,
    band_names: list[str] | None = None,
) -> PreprocessedRaster:
    """Combine multiple observations in a season into a cloud-masked median composite."""
    if not tif_paths:
        raise ValueError(f"No raster paths provided for year {year}.")

    all_bands: dict[str, list[np.ndarray]] = {}
    all_clouds: list[np.ndarray] = []
    ref_meta: dict[str, Any] = {}

    for idx, p in enumerate(tif_paths):
        bands, cloud_mask, meta = read_stacked_geotiff(p, band_names=band_names, aoi_gdf=aoi_gdf)
        if idx == 0:
            ref_meta = meta
        all_clouds.append(cloud_mask)
        for bname, arr in bands.items():
            masked = np.where(cloud_mask, np.nan, arr)
            all_bands.setdefault(bname, []).append(masked)

    composited: dict[str, np.ndarray] = {}
    for bname, stack_list in all_bands.items():
        if len(stack_list) == 1:
            composited[bname] = stack_list[0]
        else:
            stack = np.stack(stack_list, axis=0)
            with np.errstate(all="ignore"):
                composited[bname] = np.nanmedian(stack, axis=0).astype(np.float32)

    valid_mask = np.isfinite(composited["red"]) & np.isfinite(composited["nir"])
    combined_cloud_mask = ~valid_mask
    total_pixels = valid_mask.size
    cloud_pct_aoi = float(np.sum(combined_cloud_mask) / total_pixels * 100.0) if total_pixels > 0 else 0.0

    return PreprocessedRaster(
        year=year,
        bands=composited,
        valid_mask=valid_mask,
        cloud_mask=combined_cloud_mask,
        crs=ref_meta["crs"],
        transform=ref_meta["transform"],
        resolution_m=ref_meta["resolution_m"],
        cloud_pct_aoi=cloud_pct_aoi,
        metadata=ref_meta.get("tags", {}),
    )


def align_rasters_to_reference(
    rasters: dict[int, PreprocessedRaster],
) -> dict[int, PreprocessedRaster]:
    """Ensure all multi-temporal rasters share the exact same CRS, transform, and pixel dimensions."""
    years = sorted(rasters.keys())
    if len(years) <= 1:
        return rasters

    ref = rasters[years[0]]
    ref_h, ref_w = ref.valid_mask.shape
    aligned: dict[int, PreprocessedRaster] = {years[0]: ref}

    for y in years[1:]:
        cur = rasters[y]
        if (
            cur.crs == ref.crs
            and cur.valid_mask.shape == (ref_h, ref_w)
            and cur.transform == ref.transform
        ):
            aligned[y] = cur
            continue

        new_bands: dict[str, np.ndarray] = {}
        for bname, arr in cur.bands.items():
            dst = np.full((ref_h, ref_w), np.nan, dtype=np.float32)
            reproject(
                source=arr,
                destination=dst,
                src_transform=cur.transform,
                src_crs=cur.crs,
                dst_transform=ref.transform,
                dst_crs=ref.crs,
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
            new_bands[bname] = dst

        valid_mask = np.isfinite(new_bands["red"]) & np.isfinite(new_bands["nir"])
        cloud_mask = ~valid_mask
        cloud_pct = float(np.sum(cloud_mask) / valid_mask.size * 100.0)
        aligned[y] = PreprocessedRaster(
            year=y,
            bands=new_bands,
            valid_mask=valid_mask,
            cloud_mask=cloud_mask,
            crs=ref.crs,
            transform=ref.transform,
            resolution_m=ref.resolution_m,
            cloud_pct_aoi=cloud_pct,
            metadata=cur.metadata,
        )
    return aligned
