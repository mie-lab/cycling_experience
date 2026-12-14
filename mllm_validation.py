"""Table A1: MLLM annotations compared with the manual labels, GIS and segmentation."""
import configparser
import json
import logging
import re
from pathlib import Path

import pandas as pd

import constants as c
import utils.process_utils

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# field -> (feature, reference, group), in table order. Left out: bike lane width (no reference)
MANUAL, SEGMENTATION = "Manual annotation", "Semantic segmentation (SegFormer)"
EVENTS, COUNTS, STREET, VIEW = "Traffic events used in the analysis", "Single counts", "Street attributes", "Scene composition"
TABLE_A1 = {
    "motor_vehicle_overtakes_count": ("Overtakes (n)", MANUAL, EVENTS),
    "light_vehicles_count": ("Light vehicles (n)", MANUAL, EVENTS),
    "heavy_vehicles_count": ("Heavy vehicles (n)", MANUAL, EVENTS),
    "ped_and_cycl_count": ("Pedestrians and cyclists (n)", MANUAL, EVENTS),
    "average_vehicle_speed_kmh": ("Vehicle speed (km/h)", "City speed limit (GIS)", EVENTS),
    "unique_motor_vehicles_count": ("Motor vehicles (n)", MANUAL, COUNTS),
    "buses_passing_count": ("Buses (n)", MANUAL, COUNTS),
    "trams_passing_count": ("Trams (n)", MANUAL, COUNTS),
    "trucks_passing_count": ("Trucks (n)", MANUAL, COUNTS),
    "unique_pedestrians_count": ("Pedestrians (n)", MANUAL, COUNTS),
    "unique_cyclists_count": ("Cyclists (n)", MANUAL, COUNTS),
    "surface_material": ("Surface material", MANUAL, STREET),
    "car_lanes_total_count": ("Motorised lanes (n)", MANUAL, STREET),
    "bus_lane_presence": ("Bus route", MANUAL, STREET),
    "tram_lane_presence": ("Tram tracks", "Tram route (GIS)", STREET),
    "one_way": ("One-way street", "One-way network (GIS)", STREET),
    "side_parking_presence": ("Side parking", "Parking points (GIS)", STREET),
    "bike_infra_type": ("Bicycle infrastructure type", "City bike network (GIS)", STREET),
    "average_greenery_share": ("Greenery share (%)", SEGMENTATION, VIEW),
    "average_building_share": ("Building share (%)", SEGMENTATION, VIEW),
    "average_sky_share": ("Sky share (%)", SEGMENTATION, VIEW),
    "average_road_share": ("Road share (%)", SEGMENTATION, VIEW),
}
REFERENCE_COLUMN = {"tram_lane_presence": "tram_line_gis", "surface_material": "surface_type",
                    "average_vehicle_speed_kmh": "motorized_traffic_speed_kmh"}


def read_mllm(path):
    """MLLM output by video id, with the combined counts of the analysis."""
    df = pd.DataFrame.from_dict(json.loads(path.read_text(encoding="utf-8")), orient="index")
    df.index = df.index.map(lambda name: int(re.search(r"_video_(\d+)", name).group(1)))
    events = utils.process_utils.read_mllm_events(path).set_index(c.VIDEO_ID_COL)
    return df.join(events[events.columns.difference(df.columns)])


def compare(field, ref, x):
    """MAE for counts and shares, accuracy (%) for categories."""
    if field == "average_vehicle_speed_kmh":  # the limit is an upper bound; only videos with moving traffic
        x, ref = x[x > 0], ref[x > 0]
        return {"accuracy_pct": 100 * (x <= ref).mean(), "mae": (x - ref).abs().mean()}
    if field.endswith(("_count", "_share")):
        return {"mae": (x - ref).abs().mean()}
    if field == "surface_material":  # labels also note cracks and colour
        ref = ref.str.replace(r"^asphalt_.*", "asphalt", regex=True)
    return {"accuracy_pct": 100 * (ref == x).mean()}


def main():
    """Compare the combined MLLM output with the reference data of the 100 videos."""
    config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    config.read("config.ini")

    truth = pd.read_csv(config["filenames"]["video_info_ground_truth"]).set_index(c.VIDEO_ID_COL)
    mllm = read_mllm(Path(config["filenames"]["video_info_llm"])).loc[truth.index]
    output_file = Path(config["paths"]["dynamic_gap_output_dir"]) / "mllm_agreement.csv"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for field, (feature, reference, group) in TABLE_A1.items():
        result = compare(field, truth[REFERENCE_COLUMN.get(field, field)], mllm[field])
        rows.append({"group": group, "feature": feature, "reference": reference, "field": field, **result})

    table = pd.DataFrame(rows)[["group", "feature", "reference", "field", "accuracy_pct", "mae"]].round(4)
    table.to_csv(output_file, index=False)
    log.info(f"MLLM compared with the reference data, {len(mllm)} videos:\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
