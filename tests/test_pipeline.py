"""Comprehensive end-to-end test suite for the deforestation monitoring pipeline."""

from pathlib import Path
import numpy as np
import pytest
import rasterio

from src.acquisition import load_aoi_gdf, load_sample_dataset
from src.change_detection import run_multitemporal_change_detection
from src.classification import (
    classify_random_forest,
    classify_rule_based,
    map_esa_worldcover_to_classes,
)
from src.config import BOUNDARIES_DIR, CHANGE_FOREST_LOSS, CHANGE_UNCERTAIN, CLASS_FOREST, SAMPLE_DIR
from src.hotspots import compute_loss_density_grid, extract_deforestation_hotspots
from src.indices import compute_all_indices, compute_ndvi
from src.preprocessing import align_rasters_to_reference, create_seasonal_composite
from src.reporting import (
    export_change_png,
    export_csv,
    export_geojson,
    export_geotiff,
    generate_pdf_report,
)
from src.risk_model import predict_future_loss_risk
from src.statistics import compute_annual_statistics, compute_change_summary, compute_pixel_area_ha
from src.validation import evaluate_classification


def test_ndvi_edge_cases():
    red = np.array([[0.1, 0.0, 0.4], [np.nan, 0.2, 0.5]], dtype=np.float32)
    nir = np.array([[0.5, 0.0, 0.1], [0.5, 0.6, 0.5]], dtype=np.float32)
    ndvi = compute_ndvi(red, nir)
    assert np.isclose(ndvi[0, 0], (0.5 - 0.1) / (0.5 + 0.1), atol=1e-5)
    assert np.isnan(ndvi[0, 1])  # 0/0 safe
    assert np.isnan(ndvi[1, 0])  # NaN preserved
    assert ndvi[0, 2] < 0.0


def test_aoi_validation():
    aoi = load_aoi_gdf(BOUNDARIES_DIR / "rondonia_amazon.geojson")
    assert not aoi.empty
    assert str(aoi.crs) == "EPSG:4326"


def test_pixel_area_projected_and_geographic():
    t_utm = rasterio.Affine(20.0, 0.0, 500000.0, 0.0, -20.0, 9000000.0)
    area_utm = compute_pixel_area_ha("EPSG:32720", t_utm, 100, 100)
    assert np.isclose(area_utm, 0.04, atol=1e-5)  # 20m x 20m = 400 m2 = 0.04 ha

    t_geo = rasterio.Affine(0.0002, 0.0, -62.3, 0.0, -0.0002, -9.7)
    area_geo = compute_pixel_area_ha("EPSG:4326", t_geo, 100, 100)
    assert 0.03 < area_geo < 0.06


def test_validation_missing_reference():
    pred = np.ones((20, 20), dtype=np.uint8)
    rep = evaluate_classification(pred, None)
    assert rep.validation_available is False
    assert rep.overall_accuracy is None
    assert "incomplete" in rep.note.lower()


def test_end_to_end_real_sample_pipeline(tmp_path: Path):
    sample_map = load_sample_dataset(SAMPLE_DIR)
    assert len(sample_map) >= 2, "Real sample Sentinel-2 dataset must be present."

    years = sorted(sample_map.keys())
    rasters_raw = {y: create_seasonal_composite(y, [sample_map[y]]) for y in years}
    rasters = align_rasters_to_reference(rasters_raw)

    ref = rasters[years[0]]
    h, w = ref.valid_mask.shape
    assert ref.crs.startswith("EPSG:")
    assert ref.resolution_m > 0

    indices_by_year = {y: compute_all_indices(rasters[y].bands, rasters[y].valid_mask) for y in years}
    assert set(indices_by_year[years[0]].keys()) == {"NDVI", "SAVI", "EVI", "NDMI", "NBR"}

    # Rule-based classification
    class_maps = {}
    for y in years:
        res = classify_rule_based(rasters[y].bands, indices_by_year[y], rasters[y].valid_mask)
        class_maps[y] = res.class_map
        assert res.class_map.shape == (h, w)
        assert np.all((res.confidence >= 0.0) & (res.confidence <= 1.0))

    # Multi-temporal change detection
    chg = run_multitemporal_change_detection(years, class_maps, indices_by_year)
    assert chg.change_map.shape == (h, w)
    assert len(chg.yearly_transitions) == len(years) - 1

    # Statistics
    px_ha = compute_pixel_area_ha(ref.crs, ref.transform, h, w)
    annual_df = compute_annual_statistics(class_maps, px_ha)
    summary = compute_change_summary(chg.change_map, years, px_ha, annual_df)
    assert summary["total_study_area_ha"] > 0
    assert summary["total_loss_ha"] >= 0

    # Hotspots & Risk
    density = compute_loss_density_grid(chg.change_map, px_ha)
    assert density.shape == (h, w)
    hotspots_gdf, records = extract_deforestation_hotspots(
        chg.change_map,
        chg.confidence_map,
        indices_by_year[years[0]],
        indices_by_year[years[-1]],
        ref.crs,
        ref.transform,
        px_ha,
    )
    risk = predict_future_loss_risk(
        class_maps[years[-1]],
        chg.change_map,
        indices_by_year[years[-1]],
        ref.resolution_m,
        px_ha,
    )
    assert risk.risk_zone_map.shape == (h, w)

    # Validation against ESA WorldCover if present
    wc_path = SAMPLE_DIR / "sample_esa_worldcover.tif"
    val_metrics = None
    val_note = "No reference"
    if wc_path.exists():
        with rasterio.open(wc_path) as src:
            wc_arr = src.read(1)
        ref_cls = map_esa_worldcover_to_classes(wc_arr)
        val_rep = evaluate_classification(class_maps[years[-1]], ref_cls)
        assert val_rep.validation_available is True
        assert 0.0 <= val_rep.overall_accuracy <= 1.0
        val_metrics = {"overall_accuracy": val_rep.overall_accuracy, "kappa": val_rep.kappa, "f1_macro": val_rep.f1_macro}
        val_note = val_rep.note

        # Also test Supervised Random Forest on ESA WorldCover labels
        rf_res = classify_random_forest(rasters[years[-1]].bands, indices_by_year[years[-1]], rasters[years[-1]].valid_mask, ref_cls)
        assert rf_res.feature_importances is not None

    # Exports
    png_p = export_change_png(chg.change_map, indices_by_year[years[-1]]["NDVI"], risk.risk_zone_map, years, tmp_path / "map.png")
    csv_p = export_csv(annual_df, tmp_path / "stats.csv")
    tif_p = export_geotiff(chg.change_map, ref.crs, ref.transform, tmp_path / "chg.tif", dtype="uint8", nodata=0)
    geo_p = export_geojson(hotspots_gdf, tmp_path / "hotspots.geojson")
    pdf_p = generate_pdf_report(
        "Rondonia Amazon (Brazil)",
        "sentinel-2-l2a (Sample)",
        summary,
        annual_df,
        records,
        [],
        val_note,
        val_metrics,
        png_p,
        tmp_path / "report.pdf",
    )
    for p in (png_p, csv_p, tif_p, geo_p, pdf_p):
        assert p.exists() and p.stat().st_size > 0
