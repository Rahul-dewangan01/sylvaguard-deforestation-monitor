"""Deforestation hotspot clustering, grid density analysis, and polygon extraction."""

from __future__ import annotations

from typing import Any
import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape

from src.config import CHANGE_FOREST_LOSS
from src.explainability import explain_change_cluster


def compute_loss_density_grid(
    change_map: np.ndarray,
    pixel_area_ha: float,
    window_px: int = 15,
) -> np.ndarray:
    """Compute local forest-loss density (hectares of loss per km²) using a moving window."""
    loss_bin = (change_map == CHANGE_FOREST_LOSS).astype(np.float32)
    kernel_area_km2 = (window_px * window_px * pixel_area_ha) / 100.0
    if kernel_area_km2 <= 0:
        return np.zeros_like(loss_bin)
    loss_sum = ndimage.uniform_filter(loss_bin, size=window_px, mode="constant") * (window_px * window_px)
    density_ha_per_km2 = (loss_sum * pixel_area_ha) / kernel_area_km2
    return density_ha_per_km2.astype(np.float32)


def extract_deforestation_hotspots(
    change_map: np.ndarray,
    confidence_map: np.ndarray,
    idx_before: dict[str, np.ndarray],
    idx_after: dict[str, np.ndarray],
    crs: str,
    transform: rasterio.Affine,
    pixel_area_ha: float,
    min_cluster_pixels: int = 8,
    top_n: int = 20,
) -> tuple[gpd.GeoDataFrame, list[dict[str, Any]]]:
    """Identify contiguous deforestation clusters, rank by severity, and generate explanations."""
    loss_mask = (change_map == CHANGE_FOREST_LOSS).astype(np.uint8)
    labeled, num_features = ndimage.label(loss_mask, structure=np.ones((3, 3), dtype=np.int32))

    if num_features == 0:
        empty_gdf = gpd.GeoDataFrame(
            columns=["cluster_id", "area_ha", "severity_score", "centroid_lon", "centroid_lat", "geometry"],
            crs="EPSG:4326",
        )
        return empty_gdf, []

    transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    # Extract polygons via rasterio.features.shapes
    poly_by_id: dict[int, Any] = {}
    for geom, val in shapes(labeled.astype(np.int32), mask=labeled > 0, transform=transform):
        cid = int(val)
        shp = shape(geom)
        if cid in poly_by_id:
            poly_by_id[cid] = poly_by_id[cid].union(shp)
        else:
            poly_by_id[cid] = shp

    records: list[dict[str, Any]] = []
    gdf_rows: list[dict[str, Any]] = []

    counts = np.bincount(labeled.ravel())
    for cid in range(1, num_features + 1):
        px_count = int(counts[cid])
        if px_count < min_cluster_pixels:
            continue

        mask = labeled == cid
        area_ha = px_count * pixel_area_ha
        mean_conf = float(np.nanmean(confidence_map[mask]))
        ndvi_b = float(np.nanmean(idx_before["NDVI"][mask]))
        ndvi_a = float(np.nanmean(idx_after["NDVI"][mask]))
        ndmi_b = float(np.nanmean(idx_before["NDMI"][mask])) if "NDMI" in idx_before else None
        ndmi_a = float(np.nanmean(idx_after["NDMI"][mask])) if "NDMI" in idx_after else None
        nbr_b = float(np.nanmean(idx_before["NBR"][mask])) if "NBR" in idx_before else None
        nbr_a = float(np.nanmean(idx_after["NBR"][mask])) if "NBR" in idx_after else None

        d_ndvi = ndvi_a - ndvi_b
        d_nbr = (nbr_a - nbr_b) if (nbr_a is not None and nbr_b is not None) else 0.0
        severity = round(area_ha * (1.0 + abs(d_ndvi)) * mean_conf, 2)

        geom_proj = poly_by_id.get(cid)
        if geom_proj is None:
            continue
        cx, cy = geom_proj.centroid.x, geom_proj.centroid.y
        lon, lat = transformer.transform(cx, cy)

        explanation = explain_change_cluster(
            cluster_id=cid,
            lon=lon,
            lat=lat,
            area_ha=area_ha,
            ndvi_before=ndvi_b,
            ndvi_after=ndvi_a,
            ndmi_before=ndmi_b,
            ndmi_after=ndmi_a,
            nbr_before=nbr_b,
            nbr_after=nbr_a,
            confidence=mean_conf,
        )

        rec = {
            "cluster_id": cid,
            "centroid_lon": round(lon, 5),
            "centroid_lat": round(lat, 5),
            "area_ha": round(area_ha, 2),
            "severity_score": severity,
            "confidence": round(mean_conf, 3),
            "mean_ndvi_before": round(ndvi_b, 3),
            "mean_ndvi_after": round(ndvi_a, 3),
            "mean_nbr_delta": round(d_nbr, 3),
            "explanation": explanation,
        }
        records.append(rec)
        gdf_rows.append({**rec, "geometry": geom_proj})

    records.sort(key=lambda r: r["severity_score"], reverse=True)
    records = records[:top_n]
    top_ids = {r["cluster_id"] for r in records}
    gdf_rows = [r for r in gdf_rows if r["cluster_id"] in top_ids]

    if not gdf_rows:
        empty_gdf = gpd.GeoDataFrame(
            columns=["cluster_id", "area_ha", "severity_score", "centroid_lon", "centroid_lat", "geometry"],
            crs="EPSG:4326",
        )
        return empty_gdf, []

    gdf = gpd.GeoDataFrame(gdf_rows, crs=crs).to_crs("EPSG:4326")
    gdf = gdf.sort_values("severity_score", ascending=False).reset_index(drop=True)
    return gdf, records
