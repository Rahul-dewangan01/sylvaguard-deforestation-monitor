# SylvaGuard: AI-Assisted Multi-Temporal Deforestation Monitoring & Early Warning System

A complete, scientifically grounded geospatial web application for multi-temporal forest cover monitoring, vegetation index analysis, probable deforestation detection, hotspot clustering, experimental future risk prediction, and automated PDF/GIS reporting.

---

## Key Features & Differentiators

1. **Multi-Temporal Forest Change Intelligence**: Compares 2+ years (e.g., 2018, 2020, 2022, 2024, up to 2026) with annual forest statistics, loss/gain trends, net change, and year-by-year transition tracking.
2. **Multi-Index Spectral Analysis**: Computes **NDVI**, **EVI**, **NDMI**, **NBR**, and **SAVI** with formulas and domain interpretations—never relying on a low NDVI value alone as confirmed deforestation.
3. **Seasonal Change & Uncertainty Filtering**: Uses same-season windows, Sentinel-2 Scene Classification Layer (SCL) / Landsat `QA_PIXEL` cloud & shadow masking, seasonal median compositing, multi-index corroboration ($\Delta$NDVI + $\Delta$NDMI/$\Delta$NBR), and temporal oscillation checks to flag uncertain/seasonal changes separately from probable forest loss.
4. **Intelligent Classification**: Supports both configurable **Rule-Based Multi-Index Classification** and **Supervised Random Forest Classification** (trained against ESA WorldCover 10m reference data when available), with per-pixel confidence scores.
5. **Deforestation Hotspot Clustering & Explainability**: Extracts contiguous loss polygons, ranks hotspots by area-severity score, and generates natural-language explanations grounded strictly in computed spectral deltas and coordinates.
6. **Experimental Future Forest-Loss Risk Prediction**: Trains an explainable Random Forest risk model on historical forest-loss vs. stable-forest spatial drivers (distance to historical loss, distance to cleared/built edges, forest fragmentation, local loss density, NDVI, NDMI) to map Low/Medium/High relative vulnerability zones.
7. **Scientific Validation**: Computes Confusion Matrix, Overall Accuracy, Cohen's Kappa, Macro Precision/Recall/F1 against ESA WorldCover 10m (or honestly reports incomplete validation if no reference labels exist).
8. **Publication-Ready Exports**: PDF Analytical Report, CSV Annual Statistics, GeoTIFF Change & Risk Maps, GeoJSON Hotspot Polygons, and 3-Panel PNG Map Visualizations.

---

## Project Structure

```
project/
├── app.py                          # Main Streamlit GIS Dashboard
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── README.md                       # Setup & usage guide
├── docs/
│   ├── LITERATURE_REVIEW.md        # Existing systems comparison & novelty
│   ├── ARCHITECTURE.md             # System architecture, DFD, Use-Case & DB schema
│   └── ACADEMIC_PRESENTATION.md    # 20-section academic report + Viva Q&A
├── data/
│   ├── boundaries/                 # Predefined study area GeoJSONs
│   └── sample/                     # Real pre-fetched Sentinel-2 L2A & ESA WorldCover sample
├── db/
│   └── forest_monitor.db           # SQLite run history & hotspot metadata
├── outputs/                        # Exported PDF, CSV, GeoTIFF, GeoJSON, PNG files
├── scripts/
│   └── prepare_sample_data.py      # Reproducible real Sentinel-2 STAC downloader
├── src/
│   ├── config.py                   # Paths, band mappings, class/change palettes
│   ├── database.py                 # SQLite persistence layer
│   ├── acquisition.py              # Planetary Computer STAC API & GeoTIFF loader
│   ├── preprocessing.py            # Cloud/QA masking, CRS alignment, seasonal compositing
│   ├── indices.py                  # NDVI, EVI, NDMI, NBR, SAVI
│   ├── classification.py           # Rule-based & Random Forest classifiers
│   ├── change_detection.py         # Multi-temporal change & seasonal oscillation filter
│   ├── statistics.py               # CRS-aware pixel-area (hectares, %) & annual rates
│   ├── hotspots.py                 # Spatial clustering & loss density grid
│   ├── risk_model.py               # Explainable ML future loss risk model
│   ├── explainability.py           # Natural-language hotspot explanations
│   ├── validation.py               # Confusion matrix & accuracy metrics
│   └── reporting.py                # PDF, CSV, GeoTIFF, GeoJSON, PNG exporters
└── tests/
    └── test_pipeline.py            # End-to-end automated test suite
```

---

## Installation & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Configure Environment
Copy `.env.example` to `.env` if you want to customize paths or add an optional Planetary Computer subscription key (public STAC access works **without** any API key).

### 3. (Optional) Refresh Real Sample Data
The repository includes a script to download real, cloud-masked Sentinel-2 L2A (2018, 2020, 2022, 2024) and ESA WorldCover 10m data for Rondônia, Brazil:
```bash
python scripts/prepare_sample_data.py
```

### 4. Run the Application
```bash
streamlit run app.py
```

### 5. Run Automated Tests
```bash
python -m pytest -v
```
