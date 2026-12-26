"""Explainable, leak-free experimental future forest-loss risk prediction module."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import CHANGE_FOREST_LOSS, CHANGE_STABLE_FOREST, CLASS_FOREST, CLASS_NODATA


@dataclass
class RiskPredictionResult:
    risk_prob_map: np.ndarray        # float32 (H, W) [0, 1] on remaining forest pixels, NaN elsewhere
    risk_zone_map: np.ndarray        # uint8 (H, W): 0=Non-Forest/NoData, 1=Low, 2=Medium, 3=High
    feature_importances: dict[str, float]
    high_risk_ha: float
    medium_risk_ha: float
    low_risk_ha: float
    model_trained: bool
    roc_auc: float | None
    note: str


def _compute_spatial_drivers(
    class_map: np.ndarray,
    indices: dict[str, np.ndarray],
    resolution_m: float,
) -> tuple[np.ndarray, list[str]]:
    """Build leak-free spatial & biophysical risk features from a single time-step state."""
    non_forest = (class_map != CLASS_FOREST) & (class_map != CLASS_NODATA)

    # Distance from each forest pixel to the nearest non-forest / cleared edge (meters)
    if np.any(non_forest):
        dist_edge_m = ndimage.distance_transform_edt(~non_forest) * resolution_m
    else:
        dist_edge_m = np.full(class_map.shape, 5000.0, dtype=np.float32)

    # Local forest fragmentation in a 9x9 window (0 = solid interior forest, 1 = isolated edge)
    forest_bin = (class_map == CLASS_FOREST).astype(np.float32)
    local_forest_density = ndimage.uniform_filter(forest_bin, size=9, mode="nearest")
    fragmentation = 1.0 - local_forest_density

    # Broader landscape openness in a 21x21 window (~420m radius at 20m resolution)
    broad_forest_density = ndimage.uniform_filter(forest_bin, size=21, mode="nearest")
    broad_fragmentation = 1.0 - broad_forest_density

    ndvi = np.nan_to_num(indices["NDVI"], nan=0.0)
    ndmi = np.nan_to_num(indices.get("NDMI", np.zeros_like(ndvi)), nan=0.0)
    nbr = np.nan_to_num(indices.get("NBR", np.zeros_like(ndvi)), nan=0.0)

    feat_names = [
        "Dist. to Non-Forest Edge (m)",
        "Local Fragmentation (9x9)",
        "Landscape Fragmentation (21x21)",
        "Canopy NDVI",
        "Canopy Moisture (NDMI)",
        "Structural / Burn Index (NBR)",
    ]
    stack = np.stack(
        [
            dist_edge_m.astype(np.float32),
            fragmentation.astype(np.float32),
            broad_fragmentation.astype(np.float32),
            ndvi.astype(np.float32),
            ndmi.astype(np.float32),
            nbr.astype(np.float32),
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
    baseline_class: np.ndarray | None = None,
    baseline_indices: dict[str, np.ndarray] | None = None,
    max_samples: int = 12000,
    random_state: int = 42,
) -> RiskPredictionResult:
    """Estimate leak-free relative future forest-loss risk (Low/Medium/High) on remaining forest.

    Trains on baseline (pre-change) spatial & spectral features to predict which baseline
    forest pixels transitioned to Probable Forest Loss vs. remained Stable Forest, then
    applies the trained model to the latest forest state to score relative future risk.
    """
    h, w = latest_class.shape
    train_cls = baseline_class if baseline_class is not None else latest_class
    train_idx = baseline_indices if baseline_indices is not None else latest_indices

    X_train_stack, feat_names = _compute_spatial_drivers(train_cls, train_idx, resolution_m)
    X_pred_stack, _ = _compute_spatial_drivers(latest_class, latest_indices, resolution_m)

    loss_mask = change_map == CHANGE_FOREST_LOSS
    stable_mask = change_map == CHANGE_STABLE_FOREST
    remaining_forest = latest_class == CLASS_FOREST

    n_loss = int(np.sum(loss_mask))
    n_stable = int(np.sum(stable_mask))

    risk_prob = np.full((h, w), np.nan, dtype=np.float32)
    risk_zone = np.zeros((h, w), dtype=np.uint8)
    roc_auc: float | None = None

    if n_loss < 25 or n_stable < 25:
        dist_edge = X_pred_stack[:, :, 0]
        frag = X_pred_stack[:, :, 1]
        heuristic = np.clip(0.55 * np.exp(-dist_edge / 250.0) + 0.45 * frag, 0.0, 1.0)
        risk_prob[remaining_forest] = heuristic[remaining_forest]
        importances = {
            "Dist. to Non-Forest Edge (m)": 0.55,
            "Local Fragmentation (9x9)": 0.45,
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

        X_all = np.vstack(
            [X_train_stack[l_ys[l_idx], l_xs[l_idx]], X_train_stack[s_ys[s_idx], s_xs[s_idx]]]
        )
        y_all = np.concatenate(
            [np.ones(n_per_cls, dtype=np.int32), np.zeros(n_per_cls, dtype=np.int32)]
        )

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_all, y_all, test_size=0.3, random_state=random_state, stratify=y_all
        )

        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=random_state,
        )
        rf.fit(X_tr, y_tr)
        y_te_prob = rf.predict_proba(X_te)[:, 1]
        roc_auc = round(float(roc_auc_score(y_te, y_te_prob)), 4)

        f_ys, f_xs = np.where(remaining_forest)
        if len(f_ys) > 0:
            probs = rf.predict_proba(X_pred_stack[f_ys, f_xs])[:, 1]
            risk_prob[f_ys, f_xs] = probs.astype(np.float32)

        importances = {
            name: round(float(imp), 4) for name, imp in zip(feat_names, rf.feature_importances_)
        }
        model_trained = True
        note = (
            f"Leak-free experimental relative risk index estimated by Random Forest (held-out ROC-AUC = {roc_auc:.3f}) "
            "trained on baseline (pre-change) spatial edge distance, fragmentation, and canopy index drivers. "
            "Represents relative vulnerability, not a guaranteed forecast."
        )

    # Categorize remaining forest into Low (<0.35), Medium (0.35-0.65), High (>=0.65)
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
        roc_auc=roc_auc,
        note=note,
    )
