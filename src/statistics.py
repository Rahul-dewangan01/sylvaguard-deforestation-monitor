"""CRS-aware area calculations and multi-temporal forest statistics."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
import pyproj
import rasterio

from src.config import (
    CHANGE_FOREST_GAIN,
    CHANGE_FOREST_LOSS,
    CHANGE_NODATA,
    CHANGE_STABLE_FOREST,
    CHANGE_UNCERTAIN,
    CLASS_BUILT_BARREN,
    CLASS_FOREST,
    CLASS_NODATA,
    CLASS_OTHER_VEG,
    CLASS_WATER,
)


def compute_pixel_area_ha(crs: str, transform: rasterio.Affine, height: int, width: int) -> float:
    """Compute single pixel area in hectares, handling both projected (meters) and geographic (degrees) CRS."""
    crs_obj = pyproj.CRS.from_user_input(crs)
    if crs_obj.is_projected:
        pixel_m2 = abs(float(transform.a) * float(transform.e))
        return pixel_m2 / 10000.0

    # Geographic CRS: approximate at center latitude using WGS84 ellipsoid
    center_lat = float(transform.f + (height / 2.0) * transform.e)
    geod = pyproj.Geod(ellps="WGS84")
    lon0, lat0 = float(transform.c), center_lat
    lon1, lat1 = lon0 + abs(float(transform.a)), center_lat - abs(float(transform.e))
    _, _, dx_m = geod.inv(lon0, lat0, lon1, lat0)
    _, _, dy_m = geod.inv(lon0, lat0, lon0, lat1)
    return abs(dx_m * dy_m) / 10000.0


def compute_annual_statistics(
    class_maps: dict[int, np.ndarray],
    pixel_area_ha: float,
) -> pd.DataFrame:
    """Compute annual land-cover area (ha and %) across all years."""
    rows: list[dict[str, Any]] = []
    for year in sorted(class_maps.keys()):
        cmap = class_maps[year]
        valid = cmap != CLASS_NODATA
        valid_px = int(np.sum(valid))
        valid_ha = valid_px * pixel_area_ha

        forest_ha = int(np.sum(cmap == CLASS_FOREST)) * pixel_area_ha
        other_veg_ha = int(np.sum(cmap == CLASS_OTHER_VEG)) * pixel_area_ha
        water_ha = int(np.sum(cmap == CLASS_WATER)) * pixel_area_ha
        built_ha = int(np.sum(cmap == CLASS_BUILT_BARREN)) * pixel_area_ha
        forest_pct = (forest_ha / valid_ha * 100.0) if valid_ha > 0 else 0.0

        rows.append(
            {
                "Year": int(year),
                "Valid Area (ha)": round(valid_ha, 2),
                "Forest (ha)": round(forest_ha, 2),
                "Forest (%)": round(forest_pct, 2),
                "Other Veg (ha)": round(other_veg_ha, 2),
                "Water (ha)": round(water_ha, 2),
                "Built-up / Barren (ha)": round(built_ha, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_change_summary(
    change_map: np.ndarray,
    years: list[int],
    pixel_area_ha: float,
    annual_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute overall forest loss, gain, net change, percentages, and annual rates."""
    years = sorted(years)
    span_years = max(1, years[-1] - years[0])

    valid_px = int(np.sum(change_map != CHANGE_NODATA))
    total_valid_ha = valid_px * pixel_area_ha

    stable_forest_ha = int(np.sum(change_map == CHANGE_STABLE_FOREST)) * pixel_area_ha
    loss_ha = int(np.sum(change_map == CHANGE_FOREST_LOSS)) * pixel_area_ha
    gain_ha = int(np.sum(change_map == CHANGE_FOREST_GAIN)) * pixel_area_ha
    uncertain_ha = int(np.sum(change_map == CHANGE_UNCERTAIN)) * pixel_area_ha
    net_change_ha = gain_ha - loss_ha

    baseline_forest_ha = float(annual_df.iloc[0]["Forest (ha)"]) if not annual_df.empty else 0.0
    latest_forest_ha = float(annual_df.iloc[-1]["Forest (ha)"]) if not annual_df.empty else 0.0
    latest_forest_pct = float(annual_df.iloc[-1]["Forest (%)"]) if not annual_df.empty else 0.0

    loss_pct_of_baseline = (loss_ha / baseline_forest_ha * 100.0) if baseline_forest_ha > 0 else 0.0
    annual_loss_ha_yr = loss_ha / span_years
    annual_loss_pct_yr = loss_pct_of_baseline / span_years

    return {
        "start_year": years[0],
        "end_year": years[-1],
        "span_years": span_years,
        "pixel_area_ha": round(pixel_area_ha, 4),
        "total_study_area_ha": round(total_valid_ha, 2),
        "baseline_forest_ha": round(baseline_forest_ha, 2),
        "latest_forest_ha": round(latest_forest_ha, 2),
        "latest_forest_pct": round(latest_forest_pct, 2),
        "stable_forest_ha": round(stable_forest_ha, 2),
        "total_loss_ha": round(loss_ha, 2),
        "total_gain_ha": round(gain_ha, 2),
        "net_change_ha": round(net_change_ha, 2),
        "uncertain_change_ha": round(uncertain_ha, 2),
        "loss_pct_of_baseline": round(loss_pct_of_baseline, 2),
        "annual_loss_rate_ha_yr": round(annual_loss_ha_yr, 2),
        "annual_loss_rate_pct_yr": round(annual_loss_pct_yr, 2),
    }
