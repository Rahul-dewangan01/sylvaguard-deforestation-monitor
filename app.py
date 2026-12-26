"""AI-Assisted Multi-Temporal Deforestation Monitoring & Early Warning System."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import folium
from folium.plugins import Draw, MousePosition
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import rasterio
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.acquisition import (
    fetch_and_align_scene_bands,
    fetch_esa_worldcover,
    load_aoi_gdf,
    load_sample_dataset,
    search_stac_scenes,
)
from src.change_detection import run_multitemporal_change_detection
from src.classification import (
    classify_random_forest,
    classify_rule_based,
    map_esa_worldcover_to_classes,
)
from src.config import (
    CHANGE_COLORS,
    CHANGE_LABELS,
    CLASS_COLORS,
    CLASS_LABELS,
    OUTPUT_DIR,
    SAMPLE_DIR,
    STUDY_AREAS,
    UPLOAD_DIR,
)
from src.database import list_analysis_runs, save_analysis_run
from src.hotspots import compute_loss_density_grid, extract_deforestation_hotspots
from src.indices import INDEX_INFO, compute_all_indices
from src.preprocessing import align_rasters_to_reference, create_seasonal_composite
from src.reporting import (
    export_change_png,
    export_csv,
    export_geojson,
    export_geotiff,
    generate_pdf_report,
)
from src.risk_model import predict_future_loss_risk
from src.statistics import (
    compute_annual_statistics,
    compute_change_summary,
    compute_pixel_area_ha,
)
from src.validation import evaluate_classification

st.set_page_config(
    page_title="SylvaGuard | AI Deforestation Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark forest-green & neutral environmental intelligence theme
st.markdown(
    """
    <style>
    .stApp {
        background-color: #09110d;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0d1a14;
        border-right: 1px solid #1e3a2b;
    }
    .kpi-card {
        background: linear-gradient(135deg, #0f2419 0%, #132a1e 100%);
        border: 1px solid #1f4732;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #ecfdf5;
        margin-top: 2px;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #34d399;
        margin-top: 2px;
    }
    .kpi-warn {
        color: #f87171;
    }
    .disclaimer-box {
        background-color: #1c1917;
        border-left: 4px solid #f59e0b;
        padding: 12px 14px;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #fde68a;
        margin: 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_kpi(label: str, value: str, sub: str = "", warn: bool = False) -> None:
    sub_cls = "kpi-sub kpi-warn" if warn else "kpi-sub"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="{sub_cls}">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _array_to_rgba(
    arr: np.ndarray,
    cmap_name: str | None = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
    discrete_colors: dict[int, str] | None = None,
    alpha: float = 0.85,
) -> np.ndarray:
    """Convert a 2D array into an RGBA uint8 image for Folium ImageOverlay."""
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if discrete_colors is not None:
        for code, hex_col in discrete_colors.items():
            if code == 0:
                continue
            mask = arr == code
            r = int(hex_col[1:3], 16)
            g = int(hex_col[3:5], 16)
            b = int(hex_col[5:7], 16)
            rgba[mask, 0] = r
            rgba[mask, 1] = g
            rgba[mask, 2] = b
            rgba[mask, 3] = int(alpha * 255)
        return rgba

    cmap = plt.get_cmap(cmap_name or "YlGn")
    valid = np.isfinite(arr)
    norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / max(1e-6, (vmax - vmin)), 0.0, 1.0)
    mapped = (cmap(norm) * 255).astype(np.uint8)
    mapped[~valid, 3] = 0
    mapped[valid, 3] = int(alpha * 255)
    return mapped


def _make_basemap(lat: float, lon: float, zoom: int = 11, satellite_first: bool = False) -> folium.Map:
    """Create a Folium map using free, unauthenticated basemaps (no CartoDB API key watermarks)."""
    m = folium.Map(location=[lat, lon], zoom_start=zoom, tiles=None)
    esri_dark = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri Dark Gray Canvas",
        name="Dark Gray Canvas (Esri)",
        overlay=False,
    )
    esri_sat = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery (Esri)",
        overlay=False,
    )
    osm = folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
    )
    if satellite_first:
        esri_sat.add_to(m)
        esri_dark.add_to(m)
        osm.add_to(m)
    else:
        esri_dark.add_to(m)
        esri_sat.add_to(m)
        osm.add_to(m)
    return m


def _geocode_place(query: str) -> tuple[float, float, str] | None:
    """Geocode a place name using OpenStreetMap Nominatim."""
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "json", "limit": 1},
            headers={"User-Agent": "SylvaGuard-GIS/1.0"},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"]), str(data[0].get("display_name", query))
    except Exception:
        pass
    return None


def _get_wgs84_bounds(crs: str, transform: rasterio.Affine, height: int, width: int) -> list[list[float]]:
    from rasterio.warp import transform_bounds

    left = transform.c
    top = transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e
    minx, miny, maxx, maxy = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
    return [[miny, minx], [maxy, maxx]]


def _run_full_pipeline(
    aoi_gdf: gpd.GeoDataFrame,
    study_area_name: str,
    mode: str,
    satellite_source: str,
    years: list[int],
    season_start: str,
    season_end: str,
    cloud_threshold: float,
    ndvi_forest_thresh: float,
    ndvi_veg_thresh: float,
    ndmi_forest_thresh: float,
    ndvi_drop_thresh: float,
    clf_method: str,
    uploaded_files_by_year: dict[int, list[Path]] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end geospatial pipeline and return structured results."""
    years = sorted(years)
    rasters_raw: dict[int, Any] = {}
    scenes_meta: list[dict[str, Any]] = []
    wc_path: Path | None = None

    if mode == "Sample Real Sentinel-2 (Rondônia, Brazil)":
        sample_map = load_sample_dataset(SAMPLE_DIR)
        if not sample_map:
            raise RuntimeError("Sample dataset not found in data/sample/. Run scripts/prepare_sample_data.py.")
        available_years = [y for y in years if y in sample_map]
        if len(available_years) < 2:
            available_years = sorted(sample_map.keys())
        years = available_years
        for y in years:
            p = sample_map[y]
            rasters_raw[y] = create_seasonal_composite(y, [p], aoi_gdf=None)
            with rasterio.open(p) as src:
                tags = src.tags()
            scenes_meta.append(
                {
                    "year": y,
                    "scene_id": tags.get("scene_id", p.stem),
                    "acquisition_date": tags.get("acquisition_date", f"{y}-08-15"),
                    "cloud_cover_pct": float(tags.get("cloud_cover_pct", 2.0)),
                    "collection": "sentinel-2-l2a (Sample)",
                }
            )
        wc_sample = SAMPLE_DIR / "sample_esa_worldcover.tif"
        if wc_sample.exists():
            wc_path = wc_sample

    elif mode == "Live Satellite STAC (Planetary Computer)":
        bbox = tuple(aoi_gdf.total_bounds)
        ref_crs = None
        for y in years:
            found = search_stac_scenes(
                aoi_bbox=bbox,
                collection=satellite_source,
                year=y,
                season_start=season_start,
                season_end=season_end,
                max_cloud_cover=cloud_threshold,
                max_items=2,
            )
            if not found:
                continue
            tif_paths = []
            for sc in found:
                p = fetch_and_align_scene_bands(
                    scene=sc,
                    aoi_gdf=aoi_gdf,
                    target_crs=ref_crs,
                    target_resolution=20.0 if satellite_source == "sentinel-2-l2a" else 30.0,
                )
                if ref_crs is None:
                    with rasterio.open(p) as src:
                        ref_crs = str(src.crs)
                tif_paths.append(p)
                scenes_meta.append(
                    {
                        "year": y,
                        "scene_id": sc.scene_id,
                        "acquisition_date": sc.acquisition_date,
                        "cloud_cover_pct": sc.cloud_cover_pct,
                        "collection": satellite_source,
                    }
                )
            if tif_paths:
                rasters_raw[y] = create_seasonal_composite(y, tif_paths, aoi_gdf=aoi_gdf)
        if len(rasters_raw) < 2:
            raise RuntimeError(
                "Fewer than 2 years of cloud-free imagery found for the selected AOI and thresholds. "
                "Try increasing cloud threshold or widening the seasonal window."
            )
        years = sorted(rasters_raw.keys())

    elif mode == "Upload Custom GeoTIFFs":
        if not uploaded_files_by_year or len(uploaded_files_by_year) < 2:
            raise RuntimeError("Please upload GeoTIFF imagery for at least 2 years.")
        for y, paths in sorted(uploaded_files_by_year.items()):
            rasters_raw[y] = create_seasonal_composite(y, paths, aoi_gdf=aoi_gdf)
            scenes_meta.append(
                {
                    "year": y,
                    "scene_id": paths[0].name,
                    "acquisition_date": f"{y}-01-01",
                    "cloud_cover_pct": rasters_raw[y].cloud_pct_aoi,
                    "collection": "Custom GeoTIFF",
                }
            )
        years = sorted(rasters_raw.keys())

    # Align all years to exact reference grid
    rasters = align_rasters_to_reference(rasters_raw)
    ref_raster = rasters[years[0]]
    h, w = ref_raster.valid_mask.shape

    # Fetch ESA WorldCover reference if not already loaded
    if wc_path is None:
        wc_path = fetch_esa_worldcover(
            aoi_gdf=aoi_gdf,
            target_crs=ref_raster.crs,
            target_transform=ref_raster.transform,
            target_width=w,
            target_height=h,
        )

    ref_class_map = None
    if wc_path is not None and wc_path.exists():
        with rasterio.open(wc_path) as src:
            wc_arr = src.read(1)
        if wc_arr.shape == (h, w):
            ref_class_map = map_esa_worldcover_to_classes(wc_arr)

    # Compute indices for every year
    indices_by_year = {y: compute_all_indices(rasters[y].bands, rasters[y].valid_mask) for y in years}

    # Classification for every year
    class_results = {}
    for y in years:
        if clf_method == "Random Forest (Supervised)" and ref_class_map is not None:
            try:
                class_results[y] = classify_random_forest(
                    rasters[y].bands,
                    indices_by_year[y],
                    rasters[y].valid_mask,
                    reference_labels=ref_class_map,
                )
                continue
            except Exception:
                pass
        class_results[y] = classify_rule_based(
            rasters[y].bands,
            indices_by_year[y],
            rasters[y].valid_mask,
            ndvi_forest_thresh=ndvi_forest_thresh,
            ndvi_veg_thresh=ndvi_veg_thresh,
            ndmi_forest_thresh=ndmi_forest_thresh,
        )

    class_maps = {y: class_results[y].class_map for y in years}

    # Change detection
    change_res = run_multitemporal_change_detection(
        years=years,
        class_maps=class_maps,
        indices_by_year=indices_by_year,
        ndvi_drop_thresh=ndvi_drop_thresh,
    )

    # Statistics
    pixel_area_ha = compute_pixel_area_ha(ref_raster.crs, ref_raster.transform, h, w)
    annual_df = compute_annual_statistics(class_maps, pixel_area_ha)
    summary = compute_change_summary(change_res.change_map, years, pixel_area_ha, annual_df)

    # Hotspots & loss density
    loss_density = compute_loss_density_grid(change_res.change_map, pixel_area_ha)
    hotspots_gdf, hotspot_records = extract_deforestation_hotspots(
        change_map=change_res.change_map,
        confidence_map=change_res.confidence_map,
        idx_before=indices_by_year[years[0]],
        idx_after=indices_by_year[years[-1]],
        crs=ref_raster.crs,
        transform=ref_raster.transform,
        pixel_area_ha=pixel_area_ha,
    )

    # Experimental Risk Prediction (leak-free: trained on baseline pre-change state, scored on latest state)
    risk_res = predict_future_loss_risk(
        latest_class=class_maps[years[-1]],
        change_map=change_res.change_map,
        latest_indices=indices_by_year[years[-1]],
        resolution_m=ref_raster.resolution_m,
        pixel_area_ha=pixel_area_ha,
        baseline_class=class_maps[years[0]],
        baseline_indices=indices_by_year[years[0]],
    )

    # Scientific Validation (against ESA WorldCover on latest/closest year)
    val_report = evaluate_classification(
        predicted_map=class_maps[years[-1]],
        reference_map=ref_class_map,
        source_name="ESA WorldCover 10m",
    )

    # Save run to SQLite
    save_analysis_run(
        study_area_name=study_area_name,
        satellite_source=satellite_source if mode != "Sample Real Sentinel-2 (Rondônia, Brazil)" else "sentinel-2-l2a (Sample)",
        years=years,
        season_window=f"{season_start} to {season_end}",
        cloud_threshold=cloud_threshold,
        crs=ref_raster.crs,
        resolution_m=ref_raster.resolution_m,
        total_area_ha=summary["total_study_area_ha"],
        latest_forest_pct=summary["latest_forest_pct"],
        total_loss_ha=summary["total_loss_ha"],
        total_gain_ha=summary["total_gain_ha"],
        net_change_ha=summary["net_change_ha"],
        high_risk_ha=risk_res.high_risk_ha,
        summary=summary,
        scenes=scenes_meta,
        hotspots=hotspot_records,
    )

    return {
        "study_area_name": study_area_name,
        "aoi_gdf": aoi_gdf,
        "years": years,
        "rasters": rasters,
        "scenes_meta": scenes_meta,
        "indices_by_year": indices_by_year,
        "class_results": class_results,
        "class_maps": class_maps,
        "change_res": change_res,
        "pixel_area_ha": pixel_area_ha,
        "annual_df": annual_df,
        "summary": summary,
        "loss_density": loss_density,
        "hotspots_gdf": hotspots_gdf,
        "hotspot_records": hotspot_records,
        "risk_res": risk_res,
        "val_report": val_report,
        "ref_class_map": ref_class_map,
    }


# ==================== SIDEBAR NAVIGATION & CONTROLS ====================
with st.sidebar:
    st.markdown("## 🛰️ SylvaGuard GIS")
    st.caption("Multi-Temporal Forest Intelligence & Early Warning")

    nav = st.radio(
        "Navigation",
        [
            "1. Home Dashboard",
            "2. Study Area & Data",
            "3. Preprocessing & Indices",
            "4. Classification & Change",
            "5. Hotspots & Risk AI",
            "6. Interactive GIS Map",
            "7. Validation & Reports",
        ],
    )

    st.divider()
    st.markdown("### Pipeline Configuration")
    data_mode = st.selectbox(
        "Data Mode",
        [
            "Sample Real Sentinel-2 (Rondônia, Brazil)",
            "Live Satellite STAC (Planetary Computer)",
            "Upload Custom GeoTIFFs",
        ],
    )

    if data_mode == "Sample Real Sentinel-2 (Rondônia, Brazil)":
        study_area_name = "Rondonia Amazon (Brazil)"
        aoi_gdf = load_aoi_gdf(STUDY_AREAS[study_area_name]["file"])
        sat_source = "sentinel-2-l2a"
        selected_years = st.multiselect("Years", [2018, 2020, 2022, 2024], default=[2018, 2020, 2022, 2024])
        season_start, season_end = "07-01", "09-30"
        cloud_thresh = 15.0
    else:
        aoi_choice = st.selectbox(
            "Study Area Source",
            ["Draw / Search Any Area"] + list(STUDY_AREAS.keys()) + ["Upload GeoJSON/Shapefile", "Enter Coordinates (BBox)"],
        )
        if aoi_choice == "Draw / Search Any Area":
            if "custom_aoi_gdf" in st.session_state:
                aoi_gdf = st.session_state["custom_aoi_gdf"]
                study_area_name = st.session_state.get("custom_aoi_name", "Custom Drawn Area")
            else:
                study_area_name = "Rondonia Amazon (Brazil)"
                aoi_gdf = load_aoi_gdf(STUDY_AREAS[study_area_name]["file"])
            def_s, def_e = "06-01", "09-30"
            def_years = [2020, 2022, 2024]
        elif aoi_choice in STUDY_AREAS:
            study_area_name = aoi_choice
            aoi_gdf = load_aoi_gdf(STUDY_AREAS[aoi_choice]["file"])
            def_s, def_e = STUDY_AREAS[aoi_choice]["default_season"]
            def_years = STUDY_AREAS[aoi_choice]["default_years"]
        elif aoi_choice == "Upload GeoJSON/Shapefile":
            study_area_name = "Custom Uploaded AOI"
            up_aoi = st.file_uploader("Upload .geojson or .zip shapefile", type=["geojson", "json", "zip"])
            if up_aoi is not None:
                tmp_p = UPLOAD_DIR / up_aoi.name
                tmp_p.write_bytes(up_aoi.getvalue())
                aoi_gdf = load_aoi_gdf(tmp_p)
            else:
                aoi_gdf = load_aoi_gdf(STUDY_AREAS["Rondonia Amazon (Brazil)"]["file"])
            def_s, def_e = "07-01", "09-30"
            def_years = [2020, 2022, 2024]
        else:
            study_area_name = "Custom BBox AOI"
            c1, c2 = st.columns(2)
            min_lon = c1.number_input("Min Lon", value=-62.32, format="%.4f")
            min_lat = c2.number_input("Min Lat", value=-9.84, format="%.4f")
            max_lon = c1.number_input("Max Lon", value=-62.22, format="%.4f")
            max_lat = c2.number_input("Max Lat", value=-9.74, format="%.4f")
            aoi_gdf = load_aoi_gdf({"bbox": [min_lon, min_lat, max_lon, max_lat]})
            def_s, def_e = "07-01", "09-30"
            def_years = [2020, 2022, 2024]

        sat_source = st.selectbox("Satellite Collection", ["sentinel-2-l2a", "landsat-c2-l2"])
        selected_years = st.multiselect(
            "Analysis Years (select 2+)",
            [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
            default=def_years,
        )
        season_start = st.text_input("Season Start (MM-DD)", value=def_s)
        season_end = st.text_input("Season End (MM-DD)", value=def_e)
        cloud_thresh = st.slider("Max Cloud Cover (%)", 5, 60, 20)

    with st.expander("Classification & Change Thresholds"):
        clf_method = st.selectbox("Classifier", ["Rule-Based Multi-Index", "Random Forest (Supervised)"])
        ndvi_forest_thresh = st.slider("Forest NDVI Threshold", 0.35, 0.75, 0.55, 0.02)
        ndvi_veg_thresh = st.slider("Other Veg NDVI Threshold", 0.10, 0.40, 0.25, 0.02)
        ndmi_forest_thresh = st.slider("Forest NDMI Threshold", -0.10, 0.30, 0.05, 0.02)
        ndvi_drop_thresh = st.slider("Loss ΔNDVI Threshold", -0.35, -0.05, -0.15, 0.02)

    uploaded_tifs_by_year: dict[int, list[Path]] = {}
    if data_mode == "Upload Custom GeoTIFFs":
        st.info("Upload multi-band GeoTIFFs (Red, NIR, optionally Blue, Green, SWIR1, SWIR2, QA).")
        for y in sorted(selected_years):
            f = st.file_uploader(f"GeoTIFF for {y}", type=["tif", "tiff"], key=f"up_{y}")
            if f is not None:
                p = UPLOAD_DIR / f"{y}_{f.name}"
                p.write_bytes(f.getvalue())
                uploaded_tifs_by_year.setdefault(y, []).append(p)

    run_btn = st.button("🚀 Run Multi-Temporal Analysis", type="primary", use_container_width=True)

# Auto-run Sample Mode on first load so dashboard is immediately live & populated
if "results" not in st.session_state and data_mode == "Sample Real Sentinel-2 (Rondônia, Brazil)":
    try:
        with st.spinner("Loading real multi-temporal Sentinel-2 L2A sample dataset..."):
            st.session_state["results"] = _run_full_pipeline(
                aoi_gdf=aoi_gdf,
                study_area_name=study_area_name,
                mode=data_mode,
                satellite_source=sat_source,
                years=selected_years or [2018, 2020, 2022, 2024],
                season_start=season_start,
                season_end=season_end,
                cloud_threshold=cloud_thresh,
                ndvi_forest_thresh=ndvi_forest_thresh,
                ndvi_veg_thresh=ndvi_veg_thresh,
                ndmi_forest_thresh=ndmi_forest_thresh,
                ndvi_drop_thresh=ndvi_drop_thresh,
                clf_method=clf_method,
            )
    except Exception as exc:
        st.error(f"Initialization error: {exc}")

if run_btn:
    if len(selected_years) < 2:
        st.error("Please select at least 2 years for multi-temporal analysis.")
    else:
        try:
            with st.spinner("Acquiring satellite imagery, cloud-masking, and running geospatial models..."):
                st.session_state["results"] = _run_full_pipeline(
                    aoi_gdf=aoi_gdf,
                    study_area_name=study_area_name,
                    mode=data_mode,
                    satellite_source=sat_source,
                    years=selected_years,
                    season_start=season_start,
                    season_end=season_end,
                    cloud_threshold=cloud_thresh,
                    ndvi_forest_thresh=ndvi_forest_thresh,
                    ndvi_veg_thresh=ndvi_veg_thresh,
                    ndmi_forest_thresh=ndmi_forest_thresh,
                    ndvi_drop_thresh=ndvi_drop_thresh,
                    clf_method=clf_method,
                    uploaded_files_by_year=uploaded_tifs_by_year,
                )
            st.success("Analysis completed successfully!")
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

res = st.session_state.get("results")

# ==================== MAIN VIEWS ====================
if res is None:
    st.warning("Configure your study area and click **Run Multi-Temporal Analysis** in the sidebar.")
    st.stop()

summary = res["summary"]
annual_df = res["annual_df"]
years = res["years"]

# -------------------- 1. HOME DASHBOARD --------------------
if nav == "1. Home Dashboard":
    st.title("🛰️ Multi-Temporal Forest Intelligence Dashboard")
    st.caption(f"Study Area: **{res['study_area_name']}** | Period: **{years[0]} – {years[-1]}** | CRS: `{res['rasters'][years[0]].crs}`")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi("Total Study Area", f"{summary['total_study_area_ha']:,.1f} ha", f"Pixel: {summary['pixel_area_ha']} ha")
    with c2:
        _render_kpi("Latest Forest Cover", f"{summary['latest_forest_pct']}%", f"{summary['latest_forest_ha']:,.1f} ha ({years[-1]})")
    with c3:
        _render_kpi("Probable Forest Loss", f"{summary['total_loss_ha']:,.1f} ha", f"{summary['annual_loss_rate_ha_yr']} ha/yr ({summary['loss_pct_of_baseline']}%)", warn=True)
    with c4:
        _render_kpi("High-Risk Forest Zone", f"{res['risk_res'].high_risk_ha:,.1f} ha", f"Net Change: {summary['net_change_ha']:+,.1f} ha", warn=True)

    col_l, col_r = st.columns([1.4, 1])
    with col_l:
        st.subheader("Annual Forest Cover & Non-Forest Dynamics")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=annual_df["Year"], y=annual_df["Forest (ha)"], mode="lines+markers", name="Forest (ha)", line=dict(color="#22c55e", width=3)))
        fig.add_trace(go.Scatter(x=annual_df["Year"], y=annual_df["Other Veg (ha)"], mode="lines+markers", name="Other Veg (ha)", line=dict(color="#a3e635", width=2)))
        fig.add_trace(go.Scatter(x=annual_df["Year"], y=annual_df["Built-up / Barren (ha)"], mode="lines+markers", name="Built-up / Barren (ha)", line=dict(color="#f59e0b", width=2)))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#09110d", plot_bgcolor="#0d1a14", height=360, xaxis=dict(dtick=1))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Change Summary Breakdown")
        chg_df = pd.DataFrame(
            {
                "Category": ["Stable Forest", "Probable Loss", "Forest Gain", "Uncertain/Seasonal"],
                "Area (ha)": [
                    summary["stable_forest_ha"],
                    summary["total_loss_ha"],
                    summary["total_gain_ha"],
                    summary["uncertain_change_ha"],
                ],
            }
        )
        fig_bar = px.bar(
            chg_df,
            x="Category",
            y="Area (ha)",
            color="Category",
            color_discrete_map={
                "Stable Forest": "#166534",
                "Probable Loss": "#dc2626",
                "Forest Gain": "#22d3ee",
                "Uncertain/Seasonal": "#f59e0b",
            },
            template="plotly_dark",
        )
        fig_bar.update_layout(paper_bgcolor="#09110d", plot_bgcolor="#0d1a14", height=360, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Recent Analysis Runs (SQLite History)")
    runs = list_analysis_runs(limit=8)
    if runs:
        runs_df = pd.DataFrame(runs)[["id", "created_at", "study_area_name", "satellite_source", "years_json", "total_loss_ha", "net_change_ha", "high_risk_ha"]]
        st.dataframe(runs_df, use_container_width=True)

# -------------------- 2. STUDY AREA & DATA --------------------
elif nav == "2. Study Area & Data":
    st.title("🗺️ Study Area & Satellite Scene Acquisition")

    # Flexible Any-Area Selector (Search + Draw on Map + Live STAC Analysis)
    with st.expander("🌍 Select or Draw ANY Custom Study Area on Earth (Live Satellite Mode)", expanded=True):
        sc1, sc2, sc3 = st.columns([2.2, 1, 1])
        place_query = sc1.text_input("Search any forest, city, or region (e.g., Sundarbans, Western Ghats, Congo Basin)", value="")
        box_km = sc2.number_input("Search Box Size (km)", min_value=2.0, max_value=30.0, value=10.0, step=2.0)
        if sc3.button("🔍 Jump to Location", use_container_width=True) and place_query.strip():
            geo = _geocode_place(place_query.strip())
            if geo:
                g_lat, g_lon, g_name = geo
                # ~0.009 deg per km at equator; adjust lon by cos(lat)
                half_dlat = (box_km / 2.0) / 111.0
                half_dlon = (box_km / 2.0) / max(20.0, 111.0 * abs(np.cos(np.radians(g_lat))))
                custom_gdf = load_aoi_gdf({"bbox": [g_lon - half_dlon, g_lat - half_dlat, g_lon + half_dlon, g_lat + half_dlat]})
                st.session_state["custom_aoi_gdf"] = custom_gdf
                st.session_state["custom_aoi_name"] = g_name.split(",")[0][:40]
                st.success(f"Centered on **{g_name}** ({g_lat:.4f}°, {g_lon:.4f}°)")
            else:
                st.warning("Location not found. Try a broader place name or draw directly on the map below.")

        active_aoi = st.session_state.get("custom_aoi_gdf", res["aoi_gdf"])
        abounds = active_aoi.total_bounds
        clat, clon = (abounds[1] + abounds[3]) / 2.0, (abounds[0] + abounds[2]) / 2.0

        draw_map = _make_basemap(clat, clon, zoom=11, satellite_first=True)
        folium.GeoJson(
            active_aoi,
            name="Current Study Area",
            style_function=lambda _: {"color": "#34d399", "weight": 2.5, "fillOpacity": 0.15},
        ).add_to(draw_map)
        Draw(
            export=False,
            draw_options={"polyline": False, "circle": False, "circlemarker": False, "marker": False, "polygon": True, "rectangle": True},
            edit_options={"edit": False},
        ).add_to(draw_map)
        MousePosition().add_to(draw_map)
        folium.LayerControl(collapsed=True).add_to(draw_map)

        st.caption("Use the **rectangle (□)** or **polygon (⬠)** tool on the left of the map to draw any custom area anywhere in the world.")
        draw_out = st_folium(draw_map, height=400, use_container_width=True, key="aoi_draw_map")

        if draw_out and draw_out.get("last_active_drawing"):
            drawn_feat = draw_out["last_active_drawing"]
            try:
                drawn_gdf = load_aoi_gdf(drawn_feat)
                st.session_state["custom_aoi_gdf"] = drawn_gdf
                st.session_state["custom_aoi_name"] = "Custom Drawn Area"
                active_aoi = drawn_gdf
            except Exception as exc:
                st.warning(f"Invalid drawn geometry: {exc}")

        # Show custom AOI bounds & direct Live Analysis trigger
        b_cur = active_aoi.total_bounds
        approx_w_km = abs(b_cur[2] - b_cur[0]) * 111.0 * abs(np.cos(np.radians((b_cur[1] + b_cur[3]) / 2.0)))
        approx_h_km = abs(b_cur[3] - b_cur[1]) * 111.0
        st.info(
            f"**Selected Custom AOI:** `{st.session_state.get('custom_aoi_name', res['study_area_name'])}` | "
            f"Bounds: `[{b_cur[0]:.4f}, {b_cur[1]:.4f}, {b_cur[2]:.4f}, {b_cur[3]:.4f}]` (~{approx_w_km:.1f} km × {approx_h_km:.1f} km)"
        )

        lc1, lc2, lc3, lc4 = st.columns([1.2, 1.5, 1, 1.3])
        live_sat = lc1.selectbox("Satellite", ["sentinel-2-l2a", "landsat-c2-l2"], key="live_sat_page")
        live_years = lc2.multiselect("Years (2+)", [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], default=[2020, 2022, 2024], key="live_yrs_page")
        live_cloud = lc3.slider("Max Cloud %", 5, 60, 25, key="live_cld_page")
        live_season = lc4.text_input("Season (MM-DD to MM-DD)", value="06-01 to 09-30", key="live_sea_page")

        if st.button("🚀 Analyze Selected Custom Area (Live STAC)", type="primary", use_container_width=True):
            if len(live_years) < 2:
                st.error("Select at least 2 years.")
            elif approx_w_km * approx_h_km > 2500:
                st.error("Area exceeds 2,500 km² (50 km × 50 km). Please draw a smaller study area for interactive processing.")
            else:
                parts = [p.strip() for p in live_season.split("to")]
                s_start, s_end = (parts[0], parts[1]) if len(parts) == 2 else ("06-01", "09-30")
                try:
                    with st.spinner("Querying Planetary Computer STAC & processing satellite imagery for your custom area..."):
                        st.session_state["results"] = _run_full_pipeline(
                            aoi_gdf=active_aoi,
                            study_area_name=st.session_state.get("custom_aoi_name", "Custom Drawn Area"),
                            mode="Live Satellite STAC (Planetary Computer)",
                            satellite_source=live_sat,
                            years=live_years,
                            season_start=s_start,
                            season_end=s_end,
                            cloud_threshold=float(live_cloud),
                            ndvi_forest_thresh=ndvi_forest_thresh,
                            ndvi_veg_thresh=ndvi_veg_thresh,
                            ndmi_forest_thresh=ndmi_forest_thresh,
                            ndvi_drop_thresh=ndvi_drop_thresh,
                            clf_method=clf_method,
                        )
                    st.success("Custom area analysis completed! Switch to Home Dashboard or Interactive GIS Map to inspect results.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Live STAC acquisition error: {exc}")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("Active Analyzed Boundary")
        bounds = res["aoi_gdf"].total_bounds
        center_lat, center_lon = (bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2
        m = _make_basemap(center_lat, center_lon, zoom=11, satellite_first=False)
        folium.GeoJson(res["aoi_gdf"], style_function=lambda _: {"color": "#34d399", "weight": 2.5, "fillOpacity": 0.15}).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)
        st_folium(m, height=340, use_container_width=True, key="active_aoi_preview")
    with col2:
        st.subheader("Acquired Satellite Scenes")
        scenes_df = pd.DataFrame(res["scenes_meta"])
        st.dataframe(scenes_df, use_container_width=True)
        st.markdown(
            f"""
            - **CRS:** `{res['rasters'][years[0]].crs}`
            - **Spatial Resolution:** `{res['rasters'][years[0]].resolution_m:.2f} m`
            - **Single Pixel Area:** `{res['pixel_area_ha']} ha`
            - **Active Study Area:** `{res['study_area_name']}`
            """
        )

# -------------------- 3. PREPROCESSING & INDICES --------------------
elif nav == "3. Preprocessing & Indices":
    st.title("🔬 Image Preprocessing & Multi-Index Vegetation Analysis")
    sel_year = st.select_slider("Select Observation Year", options=years, value=years[-1])
    rast = res["rasters"][sel_year]
    idxs = res["indices_by_year"][sel_year]

    st.subheader(f"Cloud-Masked Preprocessing ({sel_year})")
    c1, c2 = st.columns(2)
    with c1:
        # True-color RGB composite
        rgb = np.stack([rast.bands["red"], rast.bands["green"], rast.bands["blue"]], axis=-1)
        rgb_disp = np.clip(np.nan_to_num(rgb, nan=0.0) * 3.5, 0.0, 1.0)
        fig_rgb, ax = plt.subplots(figsize=(5, 4), facecolor="#09110d")
        ax.imshow(rgb_disp)
        ax.set_title(f"True Color Composite ({sel_year})", color="#e2e8f0")
        ax.axis("off")
        st.pyplot(fig_rgb)
        plt.close(fig_rgb)
    with c2:
        fig_cm, ax = plt.subplots(figsize=(5, 4), facecolor="#09110d")
        ax.imshow(rast.cloud_mask.astype(np.uint8), cmap=ListedColormap(["#14532d", "#ef4444"]), vmin=0, vmax=1)
        ax.set_title(f"Cloud / Shadow / NoData Mask ({rast.cloud_pct_aoi:.1f}% masked)", color="#e2e8f0")
        ax.axis("off")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    st.divider()
    st.subheader("Multi-Index Spectral Analysis")
    avail_indices = list(idxs.keys())
    sel_idx = st.selectbox("Select Spectral Index", avail_indices)
    info = INDEX_INFO.get(sel_idx, {})
    st.info(f"**{info.get('name', sel_idx)}** | Formula: `{info.get('formula', '')}` | {info.get('purpose', '')}")

    ic1, ic2 = st.columns([1.2, 1])
    with ic1:
        fig_i, ax = plt.subplots(figsize=(6, 4.5), facecolor="#09110d")
        cmap_i = "RdYlGn" if sel_idx in ("NDVI", "EVI", "SAVI") else ("PuBuGn" if sel_idx == "NDMI" else "BrBG")
        im = ax.imshow(idxs[sel_idx], cmap=cmap_i, vmin=-0.3, vmax=0.9)
        ax.set_title(f"{sel_idx} ({sel_year})", color="#e2e8f0")
        ax.axis("off")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors="#cbd5e1")
        st.pyplot(fig_i)
        plt.close(fig_i)
    with ic2:
        vals = idxs[sel_idx][np.isfinite(idxs[sel_idx])]
        fig_h = px.histogram(x=vals[::4], nbins=50, title=f"{sel_idx} Distribution ({sel_year})", template="plotly_dark")
        fig_h.update_layout(paper_bgcolor="#09110d", plot_bgcolor="#0d1a14", xaxis_title=sel_idx, yaxis_title="Pixel Count")
        st.plotly_chart(fig_h, use_container_width=True)

# -------------------- 4. CLASSIFICATION & CHANGE --------------------
elif nav == "4. Classification & Change":
    st.title("🌲 Forest Classification & Multi-Temporal Change Detection")
    c1, c2 = st.columns(2)
    with c1:
        yr_cls = st.selectbox("Classification Year", years, index=len(years) - 1)
        cres = res["class_results"][yr_cls]
        st.caption(f"Method: **{cres.method}** | Mean Pixel Confidence: **{float(np.mean(cres.confidence[cres.class_map > 0])):.2f}**")
        fig_c, ax = plt.subplots(figsize=(5.5, 4.5), facecolor="#09110d")
        cmap_cls = ListedColormap([CLASS_COLORS[i] for i in range(5)])
        ax.imshow(cres.class_map, cmap=cmap_cls, vmin=0, vmax=4, interpolation="nearest")
        ax.set_title(f"Land Cover Classification ({yr_cls})", color="#e2e8f0")
        ax.axis("off")
        st.pyplot(fig_c)
        plt.close(fig_c)
    with c2:
        st.caption(f"Multi-Temporal Change ({years[0]} → {years[-1]}) with Seasonal/Multi-Index Filtering")
        fig_chg, ax = plt.subplots(figsize=(5.5, 4.5), facecolor="#09110d")
        cmap_chg = ListedColormap([CHANGE_COLORS[i] for i in range(6)])
        ax.imshow(res["change_res"].change_map, cmap=cmap_chg, vmin=0, vmax=5, interpolation="nearest")
        ax.set_title(f"Forest Change Map ({years[0]}–{years[-1]})", color="#e2e8f0")
        ax.axis("off")
        st.pyplot(fig_chg)
        plt.close(fig_chg)

    st.subheader("Annual Land-Cover & Change Statistics")
    st.dataframe(annual_df, use_container_width=True)
    st.markdown(
        "**Formula:** Area (ha) = `Pixel_Count × (|dx × dy| / 10,000)` in projected UTM coordinates. "
        "Probable Forest Loss requires both canopy greenness drop (`ΔNDVI ≤ threshold`) and moisture/burn corroboration (`ΔNDMI` or `ΔNBR`) to avoid false seasonal alarms. "
        "*Note:* `Net Change (Gain − Loss)` excludes pixels flagged as **Uncertain / Seasonal Change**, so it may differ slightly from `Latest Forest − Baseline Forest`."
    )

# -------------------- 5. HOTSPOTS & RISK AI --------------------
elif nav == "5. Hotspots & Risk AI":
    st.title("🔥 Deforestation Hotspots & Experimental Future Risk AI")

    st.subheader("Top Priority Deforestation Hotspots")
    if res["hotspot_records"]:
        h_df = pd.DataFrame(res["hotspot_records"])
        st.dataframe(
            h_df[["cluster_id", "centroid_lat", "centroid_lon", "area_ha", "severity_score", "confidence", "mean_ndvi_before", "mean_ndvi_after", "mean_nbr_delta"]],
            use_container_width=True,
        )
        sel_cid = st.selectbox("Inspect Explainable Change Detection for Hotspot #", [r["cluster_id"] for r in res["hotspot_records"]])
        rec = next(r for r in res["hotspot_records"] if r["cluster_id"] == sel_cid)
        st.success(rec["explanation"])
    else:
        st.info("No contiguous deforestation hotspot clusters exceeded the minimum cluster size.")

    st.divider()
    st.subheader("Experimental Future Forest-Loss Risk Prediction")
    risk_res = res["risk_res"]
    st.markdown(f'<div class="disclaimer-box">⚠️ <b>Scientific Disclaimer:</b> {risk_res.note}</div>', unsafe_allow_html=True)

    rc1, rc2 = st.columns([1.1, 1])
    with rc1:
        fig_r, ax = plt.subplots(figsize=(5.5, 4.5), facecolor="#09110d")
        cmap_r = ListedColormap(["#1f2937", "#15803d", "#f59e0b", "#dc2626"])
        ax.imshow(risk_res.risk_zone_map, cmap=cmap_r, vmin=0, vmax=3, interpolation="nearest")
        ax.set_title("Relative Future Loss Risk (Low / Med / High)", color="#e2e8f0")
        ax.axis("off")
        st.pyplot(fig_r)
        plt.close(fig_r)
    with rc2:
        st.metric("High-Risk Forest Zone", f"{risk_res.high_risk_ha:,.2f} ha")
        st.metric("Medium-Risk Forest Zone", f"{risk_res.medium_risk_ha:,.2f} ha")
        st.metric("Low-Risk Forest Zone", f"{risk_res.low_risk_ha:,.2f} ha")
        if risk_res.feature_importances:
            imp_df = pd.DataFrame(
                {"Driver": list(risk_res.feature_importances.keys()), "Importance": list(risk_res.feature_importances.values())}
            ).sort_values("Importance", ascending=True)
            fig_imp = px.bar(imp_df, x="Importance", y="Driver", orientation="h", title="ML Risk Driver Importance", template="plotly_dark")
            fig_imp.update_layout(paper_bgcolor="#09110d", plot_bgcolor="#0d1a14", height=260)
            st.plotly_chart(fig_imp, use_container_width=True)

# -------------------- 6. INTERACTIVE GIS MAP --------------------
elif nav == "6. Interactive GIS Map":
    st.title("🌍 Interactive Multi-Layer GIS Map")
    opacity = st.slider("Overlay Opacity", 0.2, 1.0, 0.78, 0.05)

    ref_r = res["rasters"][years[-1]]
    h, w = ref_r.valid_mask.shape
    wgs_bounds = _get_wgs84_bounds(ref_r.crs, ref_r.transform, h, w)
    c_lat = (wgs_bounds[0][0] + wgs_bounds[1][0]) / 2.0
    c_lon = (wgs_bounds[0][1] + wgs_bounds[1][1]) / 2.0

    m = _make_basemap(c_lat, c_lon, zoom=12, satellite_first=True)

    # Layer 1: Latest NDVI
    ndvi_rgba = _array_to_rgba(res["indices_by_year"][years[-1]]["NDVI"], cmap_name="YlGn", vmin=-0.1, vmax=0.85, alpha=opacity)
    folium.raster_layers.ImageOverlay(ndvi_rgba, bounds=wgs_bounds, name=f"NDVI ({years[-1]})", show=False).add_to(m)

    # Layer 2: Forest Classification
    cls_rgba = _array_to_rgba(res["class_maps"][years[-1]], discrete_colors=CLASS_COLORS, alpha=opacity)
    folium.raster_layers.ImageOverlay(cls_rgba, bounds=wgs_bounds, name=f"Forest Classification ({years[-1]})", show=False).add_to(m)

    # Layer 3: Change Detection (Deforestation & Gain)
    chg_rgba = _array_to_rgba(res["change_res"].change_map, discrete_colors=CHANGE_COLORS, alpha=opacity)
    folium.raster_layers.ImageOverlay(chg_rgba, bounds=wgs_bounds, name=f"Forest Change ({years[0]}–{years[-1]})", show=True).add_to(m)

    # Layer 4: Risk Zones
    risk_colors = {0: "#000000", 1: "#15803d", 2: "#f59e0b", 3: "#dc2626"}
    risk_rgba = _array_to_rgba(res["risk_res"].risk_zone_map, discrete_colors=risk_colors, alpha=opacity)
    folium.raster_layers.ImageOverlay(risk_rgba, bounds=wgs_bounds, name="Future Loss Risk Zones", show=False).add_to(m)

    # Layer 5: Hotspot Polygons
    if not res["hotspots_gdf"].empty:
        fg = folium.FeatureGroup(name="Deforestation Hotspots (Polygons)", show=True)
        for _, row in res["hotspots_gdf"].iterrows():
            folium.GeoJson(
                row["geometry"],
                style_function=lambda _: {"color": "#fef08a", "weight": 2, "fillColor": "#ef4444", "fillOpacity": 0.35},
                tooltip=f"Hotspot #{row['cluster_id']} | {row['area_ha']} ha | Severity: {row['severity_score']}",
                popup=folium.Popup(row["explanation"], max_width=320),
            ).add_to(fg)
        fg.add_to(m)

    MousePosition().add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, height=580, use_container_width=True)

# -------------------- 7. VALIDATION & REPORTS --------------------
elif nav == "7. Validation & Reports":
    st.title("📊 Scientific Validation & Export Center")
    val = res["val_report"]

    st.subheader("1. Classification Accuracy Assessment")
    if val.validation_available:
        st.success(val.note)
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("Overall Accuracy", f"{val.overall_accuracy * 100:.2f}%")
        vc2.metric("Cohen's Kappa", f"{val.kappa:.3f}")
        vc3.metric("Macro Precision", f"{val.precision_macro:.3f}")
        vc4.metric("Macro F1-Score", f"{val.f1_macro:.3f}")

        cm_df = pd.DataFrame(val.confusion_matrix, index=val.label_names, columns=val.label_names)
        fig_cm = px.imshow(cm_df, text_auto=True, color_continuous_scale="Greens", title="Confusion Matrix vs. Reference", template="plotly_dark")
        fig_cm.update_layout(paper_bgcolor="#09110d", plot_bgcolor="#0d1a14")
        st.plotly_chart(fig_cm, use_container_width=True)
        st.dataframe(pd.DataFrame(val.per_class_metrics), use_container_width=True)
    else:
        st.warning(val.note)

    with st.expander("Scientific Definitions: Tree-Cover Loss vs. Deforestation"):
        st.markdown(
            """
            - **Tree-Cover Loss:** Physical removal or mortality of tree canopy (>5m height) detectable from satellite reflectance.
            - **Deforestation:** Permanent human-induced conversion of natural forest to non-forest land use (e.g., pasture, cropland, urban).
            - **Temporary Disturbance:** Wildfire, windthrow, or rotational timber harvest where forest regrows.
            - **Seasonal Variation:** Phenological leaf-shedding in dry seasons causing temporary NDVI drops without structural loss.
            - **Forest Degradation:** Partial canopy thinning or selective logging that reduces biomass without full stand replacement.
            """
        )

    st.divider()
    st.subheader("2. Export Analytical Results")
    ref_r = res["rasters"][years[-1]]

    if st.button("📦 Generate All Export Files (PDF, CSV, GeoTIFF, GeoJSON, PNG)", type="primary"):
        png_p = export_change_png(
            res["change_res"].change_map,
            res["indices_by_year"][years[-1]]["NDVI"],
            res["risk_res"].risk_zone_map,
            years,
            OUTPUT_DIR / "change_summary.png",
        )
        csv_p = export_csv(annual_df, OUTPUT_DIR / "annual_forest_statistics.csv")
        tif_chg_p = export_geotiff(
            res["change_res"].change_map, ref_r.crs, ref_r.transform, OUTPUT_DIR / "forest_change_map.tif", dtype="uint8", nodata=0
        )
        tif_risk_p = export_geotiff(
            res["risk_res"].risk_zone_map, ref_r.crs, ref_r.transform, OUTPUT_DIR / "forest_risk_zones.tif", dtype="uint8", nodata=0
        )
        geojson_p = export_geojson(res["hotspots_gdf"], OUTPUT_DIR / "deforestation_hotspots.geojson")
        val_metrics_dict = (
            {"overall_accuracy": val.overall_accuracy, "kappa": val.kappa, "f1_macro": val.f1_macro}
            if val.validation_available
            else None
        )
        pdf_p = generate_pdf_report(
            study_area_name=res["study_area_name"],
            satellite_source=sat_source,
            summary=summary,
            annual_df=annual_df,
            hotspots=res["hotspot_records"],
            scenes_meta=res["scenes_meta"],
            validation_note=val.note,
            validation_metrics=val_metrics_dict,
            map_png_path=png_p,
            out_path=OUTPUT_DIR / "deforestation_analytical_report.pdf",
        )
        st.session_state["exports"] = {
            "PDF Report": pdf_p,
            "CSV Statistics": csv_p,
            "Change GeoTIFF": tif_chg_p,
            "Risk GeoTIFF": tif_risk_p,
            "Hotspots GeoJSON": geojson_p,
            "Summary PNG": png_p,
        }
        st.success("All exports generated in `outputs/`!")

    if "exports" in st.session_state:
        cols = st.columns(3)
        for i, (label, path) in enumerate(st.session_state["exports"].items()):
            with cols[i % 3]:
                st.download_button(
                    label=f"⬇️ {label}",
                    data=Path(path).read_bytes(),
                    file_name=Path(path).name,
                    use_container_width=True,
                )
