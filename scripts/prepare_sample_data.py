"""Download real multi-temporal Sentinel-2 L2A & ESA WorldCover sample dataset for Rondônia, Brazil."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.acquisition import (
    fetch_and_align_scene_bands,
    fetch_esa_worldcover,
    load_aoi_gdf,
    search_stac_scenes,
)
from src.config import BOUNDARIES_DIR, SAMPLE_DIR
import rasterio


def main() -> None:
    aoi_path = BOUNDARIES_DIR / "rondonia_amazon.geojson"
    aoi_gdf = load_aoi_gdf(aoi_path)
    bbox = tuple(aoi_gdf.total_bounds)
    years = [2018, 2020, 2022, 2024]

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    ref_crs = None
    ref_transform = None
    ref_w = None
    ref_h = None

    for y in years:
        out_target = SAMPLE_DIR / f"sample_rondonia_{y}.tif"
        if out_target.exists():
            print(f"[{y}] Already exists: {out_target.name}")
            with rasterio.open(out_target) as src:
                ref_crs, ref_transform, ref_w, ref_h = str(src.crs), src.transform, src.width, src.height
            continue

        print(f"[{y}] Searching Sentinel-2 L2A...")
        scenes = search_stac_scenes(
            aoi_bbox=bbox,
            collection="sentinel-2-l2a",
            year=y,
            season_start="07-01",
            season_end="09-30",
            max_cloud_cover=15.0,
            max_items=1,
        )
        if not scenes:
            print(f"[{y}] No scenes found, trying 30% cloud threshold...")
            scenes = search_stac_scenes(
                aoi_bbox=bbox,
                collection="sentinel-2-l2a",
                year=y,
                season_start="06-01",
                season_end="10-31",
                max_cloud_cover=30.0,
                max_items=1,
            )
        if not scenes:
            print(f"[{y}] Failed to find scene.")
            continue

        scene = scenes[0]
        print(f"[{y}] Downloading & aligning {scene.scene_id} (cloud={scene.cloud_cover_pct:.1f}%)...")
        downloaded = fetch_and_align_scene_bands(
            scene=scene,
            aoi_gdf=aoi_gdf,
            target_crs=ref_crs,
            target_resolution=20.0,
            out_dir=SAMPLE_DIR,
        )
        downloaded.replace(out_target)
        with rasterio.open(out_target) as src:
            ref_crs, ref_transform, ref_w, ref_h = str(src.crs), src.transform, src.width, src.height
        print(f"[{y}] Saved {out_target.name}")

    if ref_crs is not None:
        wc_path = SAMPLE_DIR / "sample_esa_worldcover.tif"
        if not wc_path.exists():
            print("Fetching ESA WorldCover 10m reference...")
            fetch_esa_worldcover(aoi_gdf, ref_crs, ref_transform, ref_w, ref_h, out_path=wc_path)
            print("Saved ESA WorldCover reference.")


if __name__ == "__main__":
    main()
