"""Spectral vegetation, moisture, burn, and soil-adjusted index calculations."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

INDEX_INFO = {
    "NDVI": {
        "name": "Normalized Difference Vegetation Index",
        "formula": "(NIR - Red) / (NIR + Red)",
        "range": "[-1.0, +1.0]",
        "purpose": "Measures canopy greenness and photosynthetic vigor. Saturates in very dense tropical canopies; low values alone do not confirm deforestation.",
    },
    "EVI": {
        "name": "Enhanced Vegetation Index",
        "formula": "2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)",
        "range": "[-1.0, +1.0]",
        "purpose": "Reduces atmospheric aerosol and soil background noise; remains sensitive in high-biomass dense forests where NDVI saturates.",
    },
    "NDMI": {
        "name": "Normalized Difference Moisture Index",
        "formula": "(NIR - SWIR1) / (NIR + SWIR1)",
        "range": "[-1.0, +1.0]",
        "purpose": "Detects canopy water content and moisture stress. Crucial for distinguishing true canopy removal/logging from dry-season leaf senescence.",
    },
    "NBR": {
        "name": "Normalized Burn Ratio",
        "formula": "(NIR - SWIR2) / (NIR + SWIR2)",
        "range": "[-1.0, +1.0]",
        "purpose": "Highlights burned areas and severe structural disturbance; dNBR = NBR_before - NBR_after quantifies fire/clearing severity.",
    },
    "SAVI": {
        "name": "Soil-Adjusted Vegetation Index",
        "formula": "((NIR - Red) / (NIR + Red + 0.5)) * 1.5",
        "range": "[-1.5, +1.5]",
        "purpose": "Minimizes soil brightness influences in fragmented forests, open woodlands, and recently cleared plots with exposed soil.",
    },
}


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-6), num / den, np.nan)
    return out.astype(np.float32)


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return np.clip(_safe_ratio(nir - red, nir + red), -1.0, 1.0)


def compute_evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    den = nir + 6.0 * red - 7.5 * blue + 1.0
    return np.clip(_safe_ratio(2.5 * (nir - red), den), -1.0, 1.0)


def compute_ndmi(nir: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    return np.clip(_safe_ratio(nir - swir1, nir + swir1), -1.0, 1.0)


def compute_nbr(nir: np.ndarray, swir2: np.ndarray) -> np.ndarray:
    return np.clip(_safe_ratio(nir - swir2, nir + swir2), -1.0, 1.0)


def compute_savi(red: np.ndarray, nir: np.ndarray, L: float = 0.5) -> np.ndarray:
    return np.clip(_safe_ratio((nir - red) * (1.0 + L), nir + red + L), -1.5, 1.5)


def compute_all_indices(bands: dict[str, np.ndarray], valid_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute all available spectral indices from harmonized reflectance bands."""
    indices: dict[str, np.ndarray] = {}
    red = bands["red"]
    nir = bands["nir"]

    indices["NDVI"] = compute_ndvi(red, nir)
    indices["SAVI"] = compute_savi(red, nir)

    if "blue" in bands:
        indices["EVI"] = compute_evi(bands["blue"], red, nir)
    if "swir1" in bands:
        indices["NDMI"] = compute_ndmi(nir, bands["swir1"])
    if "swir2" in bands:
        indices["NBR"] = compute_nbr(nir, bands["swir2"])

    if valid_mask is not None:
        for k in indices:
            indices[k] = np.where(valid_mask, indices[k], np.nan).astype(np.float32)

    return indices
