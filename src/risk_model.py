"""Explainable experimental future forest-loss risk prediction module."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from src.config import CHANGE_FOREST_LOSS, CHANGE_STABLE_FOREST, CLASS_BUILT_BARREN, CLASS_FOREST


@dataclass
class RiskPredictionResult:
    risk_prob_map: np.ndarray        # float32 (H, W) [0, 1] on remaining forest pixels, NaN elsewhere
    risk_zone_map: np.ndarray        # uint8 (H, W): 0=Non-Forest/NoData, 1=Low, 2=Medium, 3=High
    feature_importances: dict[str, float]
    high_risk_ha: float
    medium_risk_ha: float
    low_risk_ha: float
    model_trained: bool
    note: str


def _compute_spatial_drivers(
    latest_class: np.ndarray,
    change_map: np.ndarray,
    latest_indices: dict[str, np.ndarray],
    resolution_m: float,
) -> tuple[np.ndarray, list[str]]:
    """Build spatial & spectral risk features for each pixel."""
    loss_mask = change_map == CHANGE_FOREST_LOSS
    non_forest_edge = (latest_class == CLASS_BUILT_BARREN) | loss_mask

    # Distance to previous forest loss (meters)
    if np.any(loss_mask):
        dist_loss_m = ndimage.distance_transform_edt(~loss_mask) * resolution_m
    else:
        dist_loss_m = np.full(latest_class.shape, 5000.0, dtype=np.float32)

    # Distance to cleared / built-up / road-proxy edge (meters)
    if np.any(non_forest_edge):
        dist_edge_m = ndimage.distance_transform_edt(~non_forest_edge) * resolution_m
    else:
        dist_edge_m = np.full(latest_class.shape, 5000.0, dtype=np.float32)

    # Forest fragmentation: local forest proportion in 9x9 window
    forest_bin = (latest_class == CLASS_FOREST).astype(np.float32)
    local_forest_density = ndimage.uniform_filter(forest_bin, size=9, mode="nearest")
    fragmentation = 1.0 - local_forest_density

    # Historical local loss intensity in 11x11 window
    local_loss_density = ndimage.uniform_filter(loss_mask.astype(np.float32), size=11, mode="constant")

    ndvi = np.nan_to_num(latest_indices["NDVI"], nan=0.0)
    ndmi = np.nan_to_num(latest_indices.get("NDMI", np.zeros_like(ndvi)), nan=0.0)

    feat_names = [
        "Dist. to Historical Loss (m)",
        "Dist. to Cleared/Built Edge (m)",
        "Forest Fragmentation Index",
        "Local Loss Density",
        "Canopy NDVI",
        "Canopy Moisture (NDMI)",
    ]
    stack = np.stack(
        [
            dist_loss_m.astype(np.float32),
            dist_edge_m.astype(np.float32),
            fragmentation.astype(np.float32),
            local_loss_density.astype(np.float32),
            ndvi.astype(np.float32),
            ndmi.astype(np.float32),
        ],
        axis=-1,
    )
    return stack, feat_names


def predict_future_loss_risk(
    latest_class: np.ndarray,
    change_map: np.ndarray,
    latest_indices: dict[str, np.ndarray],
    resolution_m: float,
    pixel_area_ha: float,
    max_samples: int = 10000,
    random_state: int = 42,
) -> RiskPredictionResult:
    """Estimate relative future forest-loss risk (Low/Medium/High) on remaining forest pixels."""
    h, w = latest_class.shape
    stack, feat_names = _compute_spatial_drivers(latest_class, change_map, latest_indices, resolution_m)

    loss_mask = change_map == CHANGE_FOREST_LOSS
    stable_mask = change_map == CHANGE_STABLE_FOREST
    remaining_forest = latest_class == CLASS_FOREST

    n_loss = int(np.sum(loss_mask))
    n_stable = int(np.sum(stable_mask))

    risk_prob = np.full((h, w), np.nan, dtype=np.float32)
    risk_zone = np.zeros((h, w), dtype=np.uint8)

    if n_loss < 25 or n_stable < 25:
        # Fallback heuristic spatial pressure score when historical loss is minimal
        dist_edge = stack[:, :, 1]
        frag = stack[:, :, 2]
        heuristic = np.clip(0.5 * np.exp(-dist_edge / 400.0) + 0.5 * frag, 0.0, 1.0)
        risk_prob[remaining_forest] = heuristic[remaining_forest]
        importances = {
            "Dist. to Cleared/Built Edge (m)": 0.5,
            "Forest Fragmentation Index": 0.5,
        }
        model_trained = False
        note = (
            "Experimental spatial pressure heuristic used because fewer than 25 historical loss pixels "
            "were detected to train a supervised ML risk model."
        )
    else:
        rng = np.random.default_rng(random_state)
        l_ys, l_xs = np.where(loss_mask)
        s_ys, s_xs = np.where(stable_mask)

        n_per_cls = min(max_samples // 2, len(l_ys), len(s_ys))
        l_idx = rng.choice(len(l_ys), size=n_per_cls, replace=False)
        s_idx = rng.choice(len(s_ys), size=n_per_cls, replace=False)

        X_train = np.vstack([stack[l_ys[l_idx], l_xs[l_idx]], stack[s_ys[s_idx], s_xs[s_idx]]])
        y_train = np.concatenate([np.ones(n_per_cls, dtype=np.int32), np.zeros(n_per_cls, dtype=np.int32)])

        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=random_state,
        )
        rf.fit(X_train, y_train)

        f_ys, f_xs = np.where(remaining_forest)
        if len(f_ys) > 0:
            probs = rf.predict_proba(stack[f_ys, f_xs])[:, 1]
            risk_prob[f_ys, f_xs] = probs.astype(np.float32)

        importances = {name: round(float(imp), 4) for name, imp in zip(feat_names, rf.feature_importances_)}
        model_trained = True
        note = (
            "Experimental relative risk index estimated by Random Forest trained on historical forest-loss "
            "vs. stable-forest spatial patterns. Represents relative vulnerability, not a guaranteed forecast."
        )

    # Categorize remaining forest into Low (<0.35), Medium (0.35-0.65), High (>0.65)
    valid_f = remaining_forest & np.isfinite(risk_prob)
    low_m = valid_f & (risk_prob < 0.35)
    med_m = valid_f & (risk_prob >= 0.35) & (risk_prob < 0.65)
    high_m = valid_f & (risk_prob >= 0.65)

    risk_zone[low_m] = 1
    risk_zone[med_m] = 2
    risk_zone[high_m] = 3

    return RiskPredictionResult(
        risk_prob_map=risk_prob,
        risk_zone_map=risk_zone,
        feature_importances=importances,
        high_risk_ha=round(int(np.sum(high_m)) * pixel_area_ha, 2),
        medium_risk_ha=round(int(np.sum(med_m)) * pixel_area_ha, 2),
        low_risk_ha=round(int(np.sum(low_m)) * pixel_area_ha, 2),
        model_trained=model_trained,
        note=note,
    )
