import configparser
import logging
from pathlib import Path

import pandas as pd

import constants as c
import utils.process_utils

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def main():
    """Video ground truth: manual labels, GIS / OSM features and segmentation shares."""
    config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    config.read("config.ini")

    video_geom_dir = Path(config["paths"]["video_geom_dir"])
    video_dir = Path(config["paths"]["video_candidates_path"])
    segmentation_results_file = Path(config["filenames"]["segmentation_results_file"])
    output_file = Path(config["filenames"]["video_info_ground_truth"])

    # ==============================================================================
    # PHASE 1: GIS AND VIDEO LABELS PER TRACE
    # ==============================================================================
    gpx_paths = [video_geom_dir / f for f in video_geom_dir.iterdir() if f.suffix.lower() in [".gpkg", ".gpx"]]
    video_geom = utils.process_utils.aggregate_video_level_geometry(gpx_paths)
    video_geom = utils.process_utils.enrich_with_spatial_data(video_geom, config)

    # ==============================================================================
    # PHASE 2: SEMANTIC SEGMENTATION (1 frame per second; only run if missing)
    # ==============================================================================
    # Segmentation stack imported only when needed
    if not any(d.is_dir() for d in video_dir.iterdir()):
        from utils.segmentation_utils import extract_frames_from_videos
        extract_frames_from_videos(video_dir, interval_seconds=1)
    if not segmentation_results_file.exists():
        from utils.segmentation_utils import run_semantic_segmentation
        run_semantic_segmentation(config)

    segmentation_df = pd.read_csv(segmentation_results_file)
    segmentation_df[c.VIDEO_ID_COL] = segmentation_df[c.VIDEO_ID_COL].str.extract(r"_video_(\d+)").astype(int)
    video_geom = pd.merge(video_geom, segmentation_df, on=c.VIDEO_ID_COL, how="left")

    video_geom.drop(columns=["geometry"]).to_csv(output_file, index=False)
    log.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
