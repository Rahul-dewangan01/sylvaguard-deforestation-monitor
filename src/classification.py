"""Forest and land-cover classification: rule-based & Random Forest with confidence scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_BUILT_BARREN,
    CLASS_FOREST,
    CLASS_NODATA,
    CLASS_OTHER_VEG,
    CLASS_WATER,
)


@dataclass
class ClassificationResult:
    class_map: np.ndarray        # uint8 (H, W)
    confidence: np.ndarray       # float32 (H, W) in [0, 1]
    method: str
    feature_importances: dict[str, float] | None = None
    rf_model: RandomForestClassifier | None = None
    y_test: np.ndarray | None = None
    y_pred: np.ndarray | None = None


def classify_rule_based(
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    ndvi_forest_thresh: float = 0.55,
    ndvi_veg_thresh: float = 0.25,
    ndmi_forest_thresh: float = 0.05,
) -> ClassificationResult:
    """Configurable multi-index rule-based classification with margin-based confidence."""
    h, w = valid_mask.shape
    cls = np.full((h, w), CLASS_NODATA, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)

    ndvi = indices["NDVI"]
    ndmi = indices.get("NDMI")
    green = bands.get("green")
    nir = bands["nir"]

    # Water detection via NDWI = (Green - NIR)/(Green + NIR) > 0.05 or NDVI < 0.0
    if green is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            ndwi = (green - nir) / np.where(np.abs(green + nir) > 1e-6, green + nir, np.nan)
        is_water = valid_mask & ((ndwi > 0.05) | (ndvi < -0.05))
    else:
        is_water = valid_mask & (ndvi < 0.0)

    # Dense Forest: high NDVI AND adequate canopy moisture (when NDMI available)
    if ndmi is not None:
        is_forest = valid_mask & (~is_water) & (ndvi >= ndvi_forest_thresh) & (ndmi >= ndmi_forest_thresh)
        # Confidence increases with distance above threshold
        ndvi_margin = np.clip((ndvi - ndvi_forest_thresh) / 0.25, 0.0, 1.0)
        ndmi_margin = np.clip((ndmi - ndmi_forest_thresh) / 0.25, 0.0, 1.0)
        forest_conf = 0.5 + 0.5 * (0.6 * ndvi_margin + 0.4 * ndmi_margin)
    else:
        is_forest = valid_mask & (~is_water) & (ndvi >= ndvi_forest_thresh)
        forest_conf = 0.5 + 0.5 * np.clip((ndvi - ndvi_forest_thresh) / 0.25, 0.0, 1.0)

    is_other_veg = valid_mask & (~is_water) & (~is_forest) & (ndvi >= ndvi_veg_thresh)
    is_built_barren = valid_mask & (~is_water) & (~is_forest) & (~is_other_veg)

    cls[is_water] = CLASS_WATER
    cls[is_forest] = CLASS_FOREST
    cls[is_other_veg] = CLASS_OTHER_VEG
    cls[is_built_barren] = CLASS_BUILT_BARREN

    conf[is_water] = np.clip(0.6 + 0.4 * np.abs(ndvi[is_water]), 0.5, 0.99)
    conf[is_forest] = np.clip(forest_conf[is_forest], 0.5, 0.99)
    conf[is_other_veg] = np.clip(
        0.5 + 0.4 * (1.0 - np.abs(ndvi[is_other_veg] - (ndvi_forest_thresh + ndvi_veg_thresh) / 2.0) / 0.3),
        0.45,
        0.9,
    )
    conf[is_built_barren] = np.clip(0.55 + 0.4 * np.clip((ndvi_veg_thresh - ndvi[is_built_barren]) / 0.25, 0.0, 1.0), 0.5, 0.95)

    return ClassificationResult(
        class_map=cls,
        confidence=conf,
        method="Rule-Based Multi-Index",
    )


def map_esa_worldcover_to_classes(wc_arr: np.ndarray) -> np.ndarray:
    """Map ESA WorldCover 10m codes to internal 4-class scheme.
    ESA codes: 10=Tree cover, 20=Shrubland, 30=Grassland, 40=Cropland,
               50=Built-up, 60=Bare/sparse, 80=Permanent water, 90=Herbaceous wetland, 95=Mangroves.
    """
    mapped = np.full(wc_arr.shape, CLASS_NODATA, dtype=np.uint8)
    mapped[np.isin(wc_arr, [10, 95])] = CLASS_FOREST
    mapped[np.isin(wc_arr, [20, 30, 40, 90])] = CLASS_OTHER_VEG
    mapped[wc_arr == 80] = CLASS_WATER
    mapped[np.isin(wc_arr, [50, 60, 70])] = CLASS_BUILT_BARREN
    return mapped


def _build_feature_stack(bands: dict[str, np.ndarray], indices: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    feat_names: list[str] = []
    feat_arrays: list[np.ndarray] = []
    for k in ["blue", "green", "red", "nir", "swir1", "swir2"]:
        if k in bands:
            feat_names.append(k)
            feat_arrays.append(bands[k])
    for k in ["NDVI", "EVI", "NDMI", "NBR", "SAVI"]:
        if k in indices:
            feat_names.append(k)
            feat_arrays.append(indices[k])
    stack = np.stack(feat_arrays, axis=-1)  # (H, W, F)
    return stack, feat_names


def classify_random_forest(
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    reference_labels: np.ndarray,
    max_samples: int = 12000,
    random_state: int = 42,
) -> ClassificationResult:
    """Train and evaluate a Random Forest classifier using reference labels (e.g., ESA WorldCover)."""
    stack, feat_names = _build_feature_stack(bands, indices)
    h, w, n_feat = stack.shape

    train_mask = valid_mask & (reference_labels > 0) & np.all(np.isfinite(stack), axis=-1)
    ys, xs = np.where(train_mask)
    if len(ys) < 100:
        raise ValueError("Insufficient valid labeled pixels to train Random Forest.")

    X_all = stack[ys, xs]
    y_all = reference_labels[ys, xs]

    # Check at least 2 classes exist
    unique_cls, counts = np.unique(y_all, return_counts=True)
    valid_cls = unique_cls[counts >= 10]
    if len(valid_cls) < 2:
        raise ValueError("Reference labels contain fewer than 2 classes with >=10 pixels.")

    keep = np.isin(y_all, valid_cls)
    X_all, y_all = X_all[keep], y_all[keep]

    if len(y_all) > max_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(y_all), size=max_samples, replace=False)
        X_all, y_all = X_all[idx], y_all[idx]

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.3, random_state=random_state, stratify=y_all
    )

    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    # Predict across full valid raster
    cls_map = np.full((h, w), CLASS_NODATA, dtype=np.uint8)
    conf_map = np.zeros((h, w), dtype=np.float32)

    pred_mask = valid_mask & np.all(np.isfinite(stack), axis=-1)
    p_ys, p_xs = np.where(pred_mask)
    X_pred = stack[p_ys, p_xs]
    probs = rf.predict_proba(X_pred)
    preds = rf.classes_[np.argmax(probs, axis=1)]
    max_prob = np.max(probs, axis=1)

    cls_map[p_ys, p_xs] = preds.astype(np.uint8)
    conf_map[p_ys, p_xs] = max_prob.astype(np.float32)

    importances = {name: float(imp) for name, imp in zip(feat_names, rf.feature_importances_)}

    return ClassificationResult(
        class_map=cls_map,
        confidence=conf_map,
        method="Random Forest (Supervised)",
        feature_importances=importances,
        rf_model=rf,
        y_test=y_test,
        y_pred=y_pred,
    )
