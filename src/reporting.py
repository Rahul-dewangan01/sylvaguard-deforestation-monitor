"""Export module: PDF analytical report, CSV summaries, GeoTIFF rasters, GeoJSON polygons, and PNG maps."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import rasterio
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import CHANGE_COLORS, OUTPUT_DIR


def export_geotiff(
    array: np.ndarray,
    crs: str,
    transform: rasterio.Affine,
    out_path: Path,
    dtype: str = "float32",
    nodata: float | int = np.nan,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="deflate",
    ) as dst:
        dst.write(array.astype(dtype), 1)
    return out_path


def export_geojson(gdf: gpd.GeoDataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if gdf.empty:
        out_path.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")
    else:
        gdf.to_file(str(out_path), driver="GeoJSON")
    return out_path


def export_csv(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(out_path), index=False)
    return out_path


def export_change_png(
    change_map: np.ndarray,
    ndvi_latest: np.ndarray,
    risk_zone_map: np.ndarray,
    years: list[int],
    out_path: Path,
) -> Path:
    """Render a 3-panel publication-grade PNG visualization."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0b1410")

    # Panel 1: Latest NDVI
    ax = axes[0]
    im1 = ax.imshow(ndvi_latest, cmap="YlGn", vmin=-0.1, vmax=0.9)
    ax.set_title(f"Latest NDVI ({years[-1]})", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax.axis("off")
    cb1 = plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(colors="#cbd5e1", labelsize=8)

    # Panel 2: Multi-Temporal Change Map
    ax = axes[1]
    cmap_chg = ListedColormap([CHANGE_COLORS[i] for i in range(6)])
    ax.imshow(change_map, cmap=cmap_chg, vmin=0, vmax=5, interpolation="nearest")
    ax.set_title(f"Forest Change ({years[0]}–{years[-1]})", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax.axis("off")

    # Panel 3: Future Risk Zones
    ax = axes[2]
    cmap_risk = ListedColormap(["#1f2937", "#15803d", "#f59e0b", "#dc2626"])
    ax.imshow(risk_zone_map, cmap=cmap_risk, vmin=0, vmax=3, interpolation="nearest")
    ax.set_title("Relative Future Loss Risk", color="#e2e8f0", fontsize=11, fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_pdf_report(
    study_area_name: str,
    satellite_source: str,
    summary: dict[str, Any],
    annual_df: pd.DataFrame,
    hotspots: list[dict[str, Any]],
    scenes_meta: list[dict[str, Any]],
    validation_note: str,
    validation_metrics: dict[str, Any] | None,
    map_png_path: Path,
    out_path: Path | None = None,
) -> Path:
    """Generate a structured, academic-grade PDF analytical report."""
    out_path = out_path or (OUTPUT_DIR / f"deforestation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>AI-Assisted Multi-Temporal Deforestation Monitoring Report</b>", styles["Title"]))
    story.append(Paragraph(f"Study Area: <b>{study_area_name}</b> | Source: {satellite_source}", styles["Normal"]))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Executive KPIs
    story.append(Paragraph("<b>1. Executive Summary & Change Statistics</b>", styles["Heading2"]))
    kpi_data = [
        ["Metric", "Value", "Metric", "Value"],
        ["Analysis Period", f"{summary['start_year']} – {summary['end_year']}", "Total Study Area", f"{summary['total_study_area_ha']:,.2f} ha"],
        ["Baseline Forest", f"{summary['baseline_forest_ha']:,.2f} ha", "Latest Forest Cover", f"{summary['latest_forest_ha']:,.2f} ha ({summary['latest_forest_pct']}%)"],
        ["Probable Forest Loss", f"{summary['total_loss_ha']:,.2f} ha", "Forest Gain", f"{summary['total_gain_ha']:,.2f} ha"],
        ["Net Forest Change", f"{summary['net_change_ha']:+,.2f} ha", "Annual Loss Rate", f"{summary['annual_loss_rate_ha_yr']:,.2f} ha/yr ({summary['annual_loss_rate_pct_yr']}%)"],
        ["Uncertain / Seasonal", f"{summary['uncertain_change_ha']:,.2f} ha", "Pixel Resolution Area", f"{summary['pixel_area_ha']} ha/px"],
    ]
    t = Table(kpi_data, colWidths=[1.6 * inch, 1.8 * inch, 1.6 * inch, 1.8 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 12))

    # Map visualization
    if map_png_path.exists():
        story.append(Paragraph("<b>2. Spatial Analysis Maps</b>", styles["Heading2"]))
        story.append(Image(str(map_png_path), width=6.8 * inch, height=2.2 * inch))
        story.append(Spacer(1, 10))

    # Annual table
    if not annual_df.empty:
        story.append(Paragraph("<b>3. Annual Land-Cover Breakdown</b>", styles["Heading2"]))
        ann_data = [list(annual_df.columns)] + annual_df.values.tolist()
        t_ann = Table(ann_data)
        t_ann.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(t_ann)
        story.append(Spacer(1, 10))

    # Top Hotspots
    if hotspots:
        story.append(Paragraph("<b>4. Top Priority Deforestation Hotspots</b>", styles["Heading2"]))
        for h in hotspots[:5]:
            story.append(Paragraph(f"• {h['explanation']}", styles["Normal"]))
            story.append(Spacer(1, 4))

    # Methodology & Validation
    story.append(Paragraph("<b>5. Methodology, Validation & Limitations</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "Imagery was cloud-masked using Sentinel-2 Scene Classification Layer (SCL) or Landsat QA_PIXEL, "
            "reprojected to a common UTM coordinate reference system, and composited seasonally. "
            "Deforestation detection requires multi-index corroboration (NDVI drop + NDMI/NBR moisture or burn signal) "
            "and temporal persistence checks to separate probable permanent loss from seasonal phenology.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Validation:</b> {validation_note}", styles["Normal"]))
    if validation_metrics:
        story.append(
            Paragraph(
                f"Overall Accuracy: {validation_metrics.get('overall_accuracy')} | "
                f"Kappa: {validation_metrics.get('kappa')} | "
                f"Macro F1: {validation_metrics.get('f1_macro')}",
                styles["Normal"],
            )
        )
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Limitations:</b> Optical satellite imagery is constrained by persistent cloud cover. "
            "Tree-cover loss detected from spectral indices does not automatically distinguish permanent land-use "
            "conversion from rotational forestry or natural disturbances without field verification. "
            "Future risk zones represent an experimental relative vulnerability index, not a guaranteed forecast.",
            styles["Normal"],
        )
    )

    doc.build(story)
    return out_path
