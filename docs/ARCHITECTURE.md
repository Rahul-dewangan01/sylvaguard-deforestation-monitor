# System Architecture, Data Flow & Database Design

## 1. System Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Interactive GIS Dashboard (app.py)"] --> ACQ["Data Acquisition (src/acquisition.py)"]
    ACQ --> STAC["Planetary Computer STAC API (Sentinel-2 L2A, Landsat C2 L2, ESA WorldCover)"]
    ACQ --> UP["Custom GeoTIFF & AOI Upload"]
    ACQ --> SAMPLE["Pre-fetched Real Sentinel-2 Sample (data/sample/)"]

    ACQ --> PRE["Preprocessing Engine (src/preprocessing.py)"]
    PRE --> IDX["Spectral Indices: NDVI, EVI, NDMI, NBR, SAVI (src/indices.py)"]
    IDX --> CLF["Classification: Rule-Based & Random Forest (src/classification.py)"]
    CLF --> CHG["Multi-Temporal Change & Seasonal Filter (src/change_detection.py)"]

    CHG --> STAT["CRS-Aware Statistics (src/statistics.py)"]
    CHG --> HOT["Hotspot Clustering & Explainability (src/hotspots.py, src/explainability.py)"]
    CHG --> RISK["Experimental ML Risk Model (src/risk_model.py)"]
    CLF --> VAL["Scientific Validation vs WorldCover (src/validation.py)"]

    STAT --> DB["SQLite History (db/forest_monitor.db)"]
    HOT --> DB
    STAT --> REP["Export Engine: PDF, CSV, GeoTIFF, GeoJSON, PNG (src/reporting.py)"]
    HOT --> REP
    RISK --> REP
    VAL --> REP
```

## 2. Data Flow Diagram (DFD Level 1)

```mermaid
flowchart LR
    User((User / Analyst)) -->|AOI, Years, Thresholds| UI[Dashboard Controller]
    UI -->|STAC Query| STAC[(Public Cloud Catalog)]
    STAC -->|COG Bands + SCL/QA| Pre[Cloud Mask & UTM Alignment]
    Pre -->|Reflectance Stack| Idx[5 Spectral Indices]
    Idx -->|Feature Stack| Clf[Forest Classifier]
    Clf -->|Annual Class Maps| Chg[Multi-Temporal Change Detector]
    Chg -->|Change & Confidence Rasters| Stats[Hectare & Rate Calculator]
    Chg -->|Loss Pixels| Hot[Hotspot Clustering & AI Narratives]
    Chg -->|Historical Transitions| Risk[Random Forest Risk Predictor]
    Stats & Hot & Risk -->|Tables, Maps, PDF| User
```

## 3. Use-Case Diagram

```mermaid
flowchart LR
    Analyst([GIS / Environmental Analyst])
    Researcher([Remote Sensing Researcher])

    UC1((Select / Upload AOI))
    UC2((Acquire Multi-Year Imagery))
    UC3((Inspect Spectral Indices))
    UC4((Detect Deforestation & Filter Seasonality))
    UC5((Inspect Hotspots & Risk Zones))
    UC6((Validate Accuracy vs WorldCover))
    UC7((Export PDF / GeoTIFF / GeoJSON))

    Analyst --> UC1
    Analyst --> UC2
    Analyst --> UC4
    Analyst --> UC5
    Analyst --> UC7
    Researcher --> UC3
    Researcher --> UC4
    Researcher --> UC6
    Researcher --> UC7
```

## 4. Database Schema (`db/forest_monitor.db`)

- **`analysis_runs`**: `id`, `created_at`, `study_area_name`, `satellite_source`, `years_json`, `season_window`, `cloud_threshold`, `crs`, `resolution_m`, `total_area_ha`, `latest_forest_pct`, `total_loss_ha`, `total_gain_ha`, `net_change_ha`, `high_risk_ha`, `summary_json`
- **`scene_records`**: `id`, `run_id (FK)`, `year`, `scene_id`, `acquisition_date`, `cloud_cover_pct`, `collection`
- **`hotspot_records`**: `id`, `run_id (FK)`, `cluster_id`, `centroid_lon`, `centroid_lat`, `area_ha`, `severity_score`, `mean_ndvi_before`, `mean_ndvi_after`, `mean_nbr_delta`, `explanation`
