"""Multi-temporal forest change detection with seasonal & multi-index uncertainty filtering."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.config import (
    CHANGE_FOREST_GAIN,
    CHANGE_FOREST_LOSS,
    CHANGE_NODATA,
    CHANGE_STABLE_FOREST,
    CHANGE_STABLE_NONFOREST,
    CHANGE_UNCERTAIN,
    CLASS_FOREST,
    CLASS_NODATA,
)


@dataclass
class ChangeDetectionResult:
    years: list[int]
    change_map: np.ndarray           # uint8 (H, W) using CHANGE_* codes
    confidence_map: np.ndarray       # float32 (H, W) [0, 1]
    loss_year_map: np.ndarray        # int16 (H, W) year of first detected loss, 0 if none
    delta_ndvi: np.ndarray           # float32 (H, W) latest - baseline
    delta_ndmi: np.ndarray | None    # float32 (H, W)
    delta_nbr: np.ndarray | None     # float32 (H, W)
    yearly_transitions: dict[str, np.ndarray]  # e.g. "2018->2020": change_map


def detect_pair_change(
    cls_before: np.ndarray,
    cls_after: np.ndarray,
    idx_before: dict[str, np.ndarray],
    idx_after: dict[str, np.ndarray],
    ndvi_drop_thresh: float = -0.15,
    ndmi_drop_thresh: float = -0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare two dates using multi-index corroboration to separate probable loss from uncertain/seasonal change."""
    h, w = cls_before.shape
    change = np.full((h, w), CHANGE_NODATA, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)

    valid = (cls_before != CLASS_NODATA) & (cls_after != CLASS_NODATA)
    was_forest = cls_before == CLASS_FOREST
    is_forest = cls_after == CLASS_FOREST

    d_ndvi = idx_after["NDVI"] - idx_before["NDVI"]
    d_ndmi = (idx_after["NDMI"] - idx_before["NDMI"]) if ("NDMI" in idx_before and "NDMI" in idx_after) else None
    d_nbr = (idx_after["NBR"] - idx_before["NBR"]) if ("NBR" in idx_before and "NBR" in idx_after) else None

    # 1. Stable Forest
    stable_f = valid & was_forest & is_forest
    change[stable_f] = CHANGE_STABLE_FOREST
    conf[stable_f] = 0.9

    # 2. Stable Non-Forest
    stable_nf = valid & (~was_forest) & (~is_forest)
    change[stable_nf] = CHANGE_STABLE_NONFOREST
    conf[stable_nf] = 0.85

    # 3. Potential Forest Loss (Forest -> Non-Forest)
    raw_loss = valid & was_forest & (~is_forest)
    # Multi-index corroboration: require strong NDVI drop AND (NDMI drop or NBR drop if available)
    strong_ndvi_drop = d_ndvi <= ndvi_drop_thresh
    if d_ndmi is not None and d_nbr is not None:
        moisture_or_burn = (d_ndmi <= ndmi_drop_thresh) | (d_nbr <= -0.10)
        confirmed_loss = raw_loss & strong_ndvi_drop & moisture_or_burn
    elif d_ndmi is not None:
        confirmed_loss = raw_loss & strong_ndvi_drop & (d_ndmi <= ndmi_drop_thresh)
    else:
        confirmed_loss = raw_loss & strong_ndvi_drop

    uncertain_loss = raw_loss & (~confirmed_loss)
    change[confirmed_loss] = CHANGE_FOREST_LOSS
    conf[confirmed_loss] = np.clip(0.65 + 0.35 * np.abs(d_ndvi[confirmed_loss]) / 0.4, 0.65, 0.98)

    change[uncertain_loss] = CHANGE_UNCERTAIN
    conf[uncertain_loss] = 0.40

    # 4. Potential Forest Gain (Non-Forest -> Forest)
    raw_gain = valid & (~was_forest) & is_forest
    strong_ndvi_gain = d_ndvi >= abs(ndvi_drop_thresh) * 0.8
    confirmed_gain = raw_gain & strong_ndvi_gain
    uncertain_gain = raw_gain & (~confirmed_gain)

    change[confirmed_gain] = CHANGE_FOREST_GAIN
    conf[confirmed_gain] = np.clip(0.60 + 0.35 * d_ndvi[confirmed_gain] / 0.4, 0.60, 0.95)

    change[uncertain_gain] = CHANGE_UNCERTAIN
    conf[uncertain_gain] = 0.40

    return change, conf


def run_multitemporal_change_detection(
    years: list[int],
    class_maps: dict[int, np.ndarray],
    indices_by_year: dict[int, dict[str, np.ndarray]],
    ndvi_drop_thresh: float = -0.15,
    ndmi_drop_thresh: float = -0.08,
) -> ChangeDetectionResult:
    """Perform multi-temporal change detection across 2+ years with persistence & seasonal filtering."""
    years = sorted(years)
    if len(years) < 2:
        raise ValueError("At least 2 years are required for change detection.")

    y_start, y_end = years[0], years[-1]
    base_change, base_conf = detect_pair_change(
        class_maps[y_start],
        class_maps[y_end],
        indices_by_year[y_start],
        indices_by_year[y_end],
        ndvi_drop_thresh=ndvi_drop_thresh,
        ndmi_drop_thresh=ndmi_drop_thresh,
    )

    # Track year-by-year transitions and first year of loss
    h, w = base_change.shape
    loss_year_map = np.zeros((h, w), dtype=np.int16)
    yearly_transitions: dict[str, np.ndarray] = {}

    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i + 1]
        pair_chg, _ = detect_pair_change(
            class_maps[y1],
            class_maps[y2],
            indices_by_year[y1],
            indices_by_year[y2],
            ndvi_drop_thresh=ndvi_drop_thresh,
            ndmi_drop_thresh=ndmi_drop_thresh,
        )
        yearly_transitions[f"{y1}->{y2}"] = pair_chg
        newly_lost = (pair_chg == CHANGE_FOREST_LOSS) & (loss_year_map == 0)
        loss_year_map[newly_lost] = y2

    # Temporal oscillation filter: if >= 3 years, check if a pixel oscillates (Forest -> NonForest -> Forest)
    if len(years) >= 3:
        forest_stack = np.stack([class_maps[y] == CLASS_FOREST for y in years], axis=0)
        transitions_count = np.sum(np.abs(np.diff(forest_stack.astype(np.int8), axis=0)), axis=0)
        oscillating = (transitions_count >= 2) & (base_change != CHANGE_NODATA)
        # Flag oscillating pixels as uncertain rather than permanent deforestation
        base_change[oscillating] = CHANGE_UNCERTAIN
        base_conf[oscillating] = 0.35

    d_ndvi = (indices_by_year[y_end]["NDVI"] - indices_by_year[y_start]["NDVI"]).astype(np.float32)
    d_ndmi = (
        (indices_by_year[y_end]["NDMI"] - indices_by_year[y_start]["NDMI"]).astype(np.float32)
        if ("NDMI" in indices_by_year[y_start] and "NDMI" in indices_by_year[y_end])
        else None
    )
    d_nbr = (
        (indices_by_year[y_end]["NBR"] - indices_by_year[y_start]["NBR"]).astype(np.float32)
        if ("NBR" in indices_by_year[y_start] and "NBR" in indices_by_year[y_end])
        else None
    )

    return ChangeDetectionResult(
        years=years,
        change_map=base_change,
        confidence_map=base_conf,
        loss_year_map=loss_year_map,
        delta_ndvi=d_ndvi,
        delta_ndmi=d_ndmi,
        delta_nbr=d_nbr,
        yearly_transitions=yearly_transitions,
    )
