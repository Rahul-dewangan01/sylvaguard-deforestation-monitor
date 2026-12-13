"""Central configuration, constants, study area presets, and band mappings."""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / os.getenv("DATA_DIR", "data")
BOUNDARIES_DIR = DATA_DIR / "boundaries"
SAMPLE_DIR = DATA_DIR / "sample"
CACHE_DIR = DATA_DIR / "cache"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = ROOT_DIR / os.getenv("OUTPUT_DIR", "outputs")
DB_PATH = ROOT_DIR / os.getenv("DB_PATH", "db/forest_monitor.db")

for _d in (DATA_DIR, BOUNDARIES_DIR, SAMPLE_DIR, CACHE_DIR, UPLOAD_DIR, OUTPUT_DIR, DB_PATH.parent):
    _d.mkdir(parents=True, exist_ok=True)

STAC_API_URL = os.getenv("STAC_API_URL", "https://planetarycomputer.microsoft.com/api/stac/v1")

# Standard harmonized internal band names:
# blue, green, red, nir, swir1, swir2, qa (SCL for S2 or QA_PIXEL for Landsat)
SENTINEL2_BANDS = {
    "blue": "B02",
    "green": "B03",
    "red": "B04",
    "nir": "B08",
    "swir1": "B11",
    "swir2": "B12",
    "qa": "SCL",
}

LANDSAT_BANDS = {
    "blue": "blue",
    "green": "green",
    "red": "red",
    "nir": "nir08",
    "swir1": "swir16",
    "swir2": "swir22",
    "qa": "qa_pixel",
}

# Sentinel-2 Scene Classification Layer (SCL) valid clear classes:
# 4: Vegetation, 5: Not vegetated, 6: Water, 7: Unclassified (low prob), 11: Snow/Ice
# Masked (invalid/cloudy): 0 (No data), 1 (Saturated), 2 (Dark area/cast shadow),
# 3 (Cloud shadow), 8 (Cloud medium prob), 9 (Cloud high prob), 10 (Thin cirrus)
S2_MASKED_SCL_VALUES = (0, 1, 2, 3, 8, 9, 10)

# Land cover class codes
CLASS_NODATA = 0
CLASS_FOREST = 1
CLASS_OTHER_VEG = 2
CLASS_WATER = 3
CLASS_BUILT_BARREN = 4

CLASS_LABELS = {
    CLASS_NODATA: "NoData / Cloud",
    CLASS_FOREST: "Dense Forest",
    CLASS_OTHER_VEG: "Other Vegetation / Shrub",
    CLASS_WATER: "Water",
    CLASS_BUILT_BARREN: "Built-up / Barren",
}

CLASS_COLORS = {
    CLASS_NODATA: "#1f2937",
    CLASS_FOREST: "#15803d",
    CLASS_OTHER_VEG: "#84cc16",
    CLASS_WATER: "#0284c7",
    CLASS_BUILT_BARREN: "#d97706",
}

# Change detection classes
CHANGE_NODATA = 0
CHANGE_STABLE_FOREST = 1
CHANGE_FOREST_LOSS = 2
CHANGE_FOREST_GAIN = 3
CHANGE_STABLE_NONFOREST = 4
CHANGE_UNCERTAIN = 5

CHANGE_LABELS = {
    CHANGE_NODATA: "NoData / Masked",
    CHANGE_STABLE_FOREST: "Stable Forest",
    CHANGE_FOREST_LOSS: "Probable Forest Loss",
    CHANGE_FOREST_GAIN: "Forest Regeneration / Gain",
    CHANGE_STABLE_NONFOREST: "Stable Non-Forest",
    CHANGE_UNCERTAIN: "Uncertain / Seasonal Change",
}

CHANGE_COLORS = {
    CHANGE_NODATA: "#1f2937",
    CHANGE_STABLE_FOREST: "#166534",
    CHANGE_FOREST_LOSS: "#dc2626",
    CHANGE_FOREST_GAIN: "#22d3ee",
    CHANGE_STABLE_NONFOREST: "#52525b",
    CHANGE_UNCERTAIN: "#f59e0b",
}

STUDY_AREAS = {
    "Rondonia Amazon (Brazil)": {
        "file": BOUNDARIES_DIR / "rondonia_amazon.geojson",
        "description": "Ariquemes / Jamari buffer zone in Rondônia, Brazil — active tropical deforestation frontier.",
        "default_season": ("07-01", "09-30"),
        "default_years": [2018, 2020, 2022, 2024],
    },
    "Western Ghats (India)": {
        "file": BOUNDARIES_DIR / "western_ghats_india.geojson",
        "description": "Kodagu-Wayanad biodiversity corridor, Western Ghats, India — seasonal monsoon forest dynamics.",
        "default_season": ("01-01", "03-31"),
        "default_years": [2019, 2021, 2023, 2025],
    },
    "Central Kalimantan (Indonesia)": {
        "file": BOUNDARIES_DIR / "borneo_kalimantan.geojson",
        "description": "Peatland and lowland tropical forest mosaic in Central Kalimantan, Borneo.",
        "default_season": ("06-01", "09-30"),
        "default_years": [2018, 2020, 2022, 2024],
    },
}
