# Academic Presentation & Viva Defense Guide

## 1. Abstract
Tropical and subtropical forests face accelerating pressure from agricultural expansion, illegal logging, and wildfire. Basic academic remote sensing tools often rely on two-date Normalized Difference Vegetation Index (NDVI) differencing, which frequently misclassifies seasonal leaf senescence or cloud shadows as deforestation. **SylvaGuard** is an AI-assisted, multi-temporal geospatial monitoring and early warning system built using authentic Sentinel-2 Level-2A and Landsat Collection 2 Level-2 imagery. It integrates automated cloud/shadow masking (SCL / QA_PIXEL), UTM reprojection, five complementary spectral indices (NDVI, EVI, NDMI, NBR, SAVI), rule-based and Random Forest land-cover classification, seasonal oscillation filtering, CRS-aware hectare statistics, spatial hotspot clustering with natural-language explainability, experimental future forest-loss risk modeling, ESA WorldCover 10m validation, and automated PDF/GeoTIFF/GeoJSON reporting.

## 2. Introduction
Satellite Earth Observation (EO) provides repeatable, objective measurements of forest ecosystems. However, converting raw multispectral reflectance into actionable conservation intelligence requires careful handling of atmospheric effects, sensor geometry, phenological seasonality, and spatial uncertainty.

## 3. Problem Statement
Existing lightweight academic solutions lack multi-year temporal depth, multi-index corroboration, automated cloud masking, CRS-accurate area accounting, and future vulnerability assessment, while global platforms (e.g., Hansen GFC, Global Forest Watch) do not provide localized, explainable, turnkey reporting and risk modeling tailored to custom study areas.

## 4. Objectives
1. Acquire and preprocess multi-temporal Sentinel-2 L2A and Landsat C2 L2 imagery via public STAC catalogs and GeoTIFF uploads.
2. Compute NDVI, EVI, NDMI, NBR, and SAVI to capture greenness, canopy moisture, burn scars, and soil background.
3. Classify forest and non-forest land cover using configurable rules and supervised Random Forest models.
4. Separate probable forest loss from seasonal/uncertain vegetation changes.
5. Quantify forest loss, gain, net change, and annual loss rates in hectares and percentages.
6. Detect and explain deforestation hotspots and model relative future forest-loss risk.
7. Validate outputs against ESA WorldCover 10m and export publication-grade PDF and GIS deliverables.

## 5. Existing System
Global Forest Watch (GLAD-L, GLAD-S2, RADD), Hansen Global Forest Change (30m Landsat), NASA FIRMS (MODIS/VIIRS active fire), Google Earth Engine scripts, and two-date NDVI thresholding tools.

## 6. Limitations of Existing Systems
- Two-date NDVI confuses dry-season phenology with permanent clearing.
- Hansen GFC measures tree-cover loss (>5m canopy) without distinguishing plantation harvesting from permanent deforestation, and lacks symmetric annual gain updates.
- NASA FIRMS (375m–1km) misses small-scale clearing and flags non-forest agricultural/industrial heat.
- Basic academic projects rarely include confusion-matrix validation or CRS-verified area calculations.

## 7. Proposed System
A modular Python + Streamlit + Rasterio + Scikit-learn geospatial web platform that automates end-to-end acquisition, cloud-masked seasonal compositing, multi-index classification, multi-year change detection, hotspot explainability, ML risk zoning, validation, and multi-format reporting.

## 8. Novelty and Contributions
1. **Multi-Index Corroboration & Oscillation Filtering:** Flags uncertain/seasonal pixels when NDVI drops lack moisture/burn support or oscillate across 3+ years.
2. **Explainable Hotspot Narratives:** Translates cluster-level $\Delta$NDVI, $\Delta$NDMI, $\Delta$NBR, and area into grounded natural-language diagnostics.
3. **Integrated Relative Risk AI:** Trains an explainable Random Forest on spatial drivers (edge distance, fragmentation, historical loss density) to highlight high-risk forest frontiers.
4. **Honest Validation:** Cross-checks predictions against ESA WorldCover 10m and explicitly discloses when reference data is absent.

## 9. Literature Review
*(See `docs/LITERATURE_REVIEW.md` for full comparison matrix and references.)*

## 10. Methodology
1. **Acquisition:** STAC search (`pystac-client` + `planetary-computer`) clipped to AOI bounds.
2. **Preprocessing:** SCL/QA_PIXEL cloud masking, scaling to surface reflectance $[0,1]$, UTM reprojection, bilinear/nearest resampling, and seasonal median compositing.
3. **Indices:**
   - $\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}}$
   - $\text{EVI} = 2.5 \cdot \frac{\text{NIR} - \text{Red}}{\text{NIR} + 6\cdot\text{Red} - 7.5\cdot\text{Blue} + 1}$
   - $\text{NDMI} = \frac{\text{NIR} - \text{SWIR1}}{\text{NIR} + \text{SWIR1}}$
   - $\text{NBR} = \frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}}$
   - $\text{SAVI} = 1.5 \cdot \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red} + 0.5}$
4. **Classification:** Configurable multi-index thresholds vs. Random Forest trained on stratified ESA WorldCover samples.
5. **Change Detection:** Multi-year comparison requiring $\Delta\text{NDVI} \le -0.15$ corroborated by $\Delta\text{NDMI} \le -0.08$ or $\Delta\text{NBR} \le -0.10$, plus 3+ year oscillation filtering.
6. **Area Calculation:** $\text{Area (ha)} = N_{\text{pixels}} \times \frac{|\Delta x \cdot \Delta y|}{10,000}$ in projected UTM coordinates.
7. **Hotspots & Risk:** 8-connected component clustering + Random Forest trained on historical loss vs. stable forest spatial features.

## 11. System Architecture
*(See `docs/ARCHITECTURE.md`)*

## 12. Data Flow Diagram
*(See `docs/ARCHITECTURE.md`)*

## 13. Use-Case Diagram
*(See `docs/ARCHITECTURE.md`)*

## 14. Technology Stack
- **Language:** Python 3.11
- **Geospatial:** Rasterio, GeoPandas, Shapely, PyProj, PySTAC-Client, Planetary Computer
- **ML & Scientific:** NumPy, Pandas, SciPy, Scikit-learn
- **Frontend & Visualization:** Streamlit, Folium, Streamlit-Folium, Plotly, Matplotlib
- **Reporting & Storage:** ReportLab (PDF), SQLite

## 15. Results and Discussion
Tested on real multi-temporal Sentinel-2 L2A imagery (2018, 2020, 2022, 2024) over Rondônia, Brazil, the system successfully masks clouds, aligns 20m UTM grids, detects fishbone deforestation corridors, ranks priority hotspots, and cross-validates against ESA WorldCover 10m.

## 16. Performance Evaluation
Evaluated using Confusion Matrix, Overall Accuracy, Cohen's Kappa, Macro Precision, Recall, and F1-score against ESA WorldCover 10m, plus automated `pytest` verification of all modules and exports.

## 17. Limitations
- Optical sensors cannot penetrate persistent tropical cloud cover (mitigated by seasonal compositing, but radar fusion is future work).
- Spectral canopy loss indicates *tree-cover loss*, not necessarily permanent legal *deforestation* without field/land-use verification.
- Future risk zones are experimental relative vulnerability scores, not deterministic forecasts.

## 18. Future Scope
- Integrate Sentinel-1 C-band SAR (radar) for all-weather monitoring.
- Integrate OpenStreetMap road networks and SRTM elevation/slope directly into the risk model.
- Add automated email/webhook early-warning alerts via scheduled runs.

## 19. Conclusion
SylvaGuard demonstrates that combining open cloud-native satellite catalogs, multi-index spectral physics, seasonal uncertainty filtering, and explainable machine learning yields a practical, reproducible, and scientifically honest forest monitoring platform.

## 20. References
1. Hansen, M. C., et al. (2013). *High-Resolution Global Maps of 21st-Century Forest Cover Change*. Science, 342(6160), 850–853.
2. Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200*. Zenodo.
3. Rouse, J. W., et al. (1974). *Monitoring vegetation systems in the Great Plains with ERTS*. NASA SP-351.
4. Huete, A., et al. (2002). *Overview of the radiometric and biophysical performance of the MODIS vegetation indices*. Remote Sensing of Environment.
5. Key, C. H., & Benson, N. C. (2006). *Landscape Assessment: Ground measure of severity, the Composite Burn Index; and Remote sensing of severity, the Normalized Burn Ratio*. USDA Forest Service.

---

## Likely Viva Questions & Answers

1. **Q: Why is NDVI alone insufficient for deforestation detection?**
   - **A:** NDVI saturates in dense tropical canopies and drops naturally during dry seasons (leaf senescence) or due to atmospheric haze/shadows. Combining NDVI with NDMI (moisture) and NBR (burn/structure) across the same season prevents false deforestation alarms.
2. **Q: Explain the difference between tree-cover loss and deforestation.**
   - **A:** Tree-cover loss is a physical observation of canopy removal (which can be caused by wildfire, windstorms, or rotational timber harvest). Deforestation is a permanent land-use change from forest to agriculture, pasture, or urban use.
3. **Q: How do you calculate forest loss in hectares accurately?**
   - **A:** We reproject imagery to a local metric UTM Coordinate Reference System (e.g., `EPSG:32720`), where pixel dimensions are in meters ($20\text{ m} \times 20\text{ m} = 400\text{ m}^2 = 0.04\text{ ha}$). Multiplying loss pixel count by pixel area in hectares gives exact area without latitudinal distortion.
4. **Q: How does your cloud masking work?**
   - **A:** For Sentinel-2 L2A, we use the Scene Classification Layer (SCL) to mask classes 0, 1, 2, 3, 8, 9, and 10 (nodata, shadows, clouds, cirrus). For Landsat C2 L2, we decode the `QA_PIXEL` bitmask (bits 1–4). Multiple scenes in a season are combined using a cloud-masked median composite.
5. **Q: How does the Random Forest Risk Prediction work in simple terms?**
   - **A:** It looks at pixels that were lost vs. pixels that stayed forest in the past, learns which spatial conditions (being close to roads/cleared edges, high fragmentation, nearby past loss, low canopy moisture) correlate with loss, and scores remaining forest pixels from 0 to 1 (Low/Medium/High relative risk).
