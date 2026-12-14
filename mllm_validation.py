"""Table A1: agreement of the MLLM annotations with the manual labels, GIS and segmentation."""
import configparser
import json
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import constants as c
import utils.process_utils

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")  # bootstrap draws without any rare event (e.g. trams)

# Every MLLM field with a reference: field -> (feature, reference, group), in table order
# Left out: bike lane width (no reference); bus route until the runs are repeated (they asked for bus lane markings)
MANUAL, SEGMENTATION = "Manual annotation", "Semantic segmentation"
EVENTS, COUNTS, STREET, VIEW = "Traffic events used in the analysis", "Single counts", "Street attributes", "Street view shares"
TABLE_A1 = {
    "motor_vehicle_overtakes_count": ("Overtakes (n)", MANUAL, EVENTS),
    "light_vehicles_count": ("Light vehicles (n)", MANUAL, EVENTS),
    "heavy_vehicles_count": ("Heavy vehicles (n)", MANUAL, EVENTS),
    "ped_and_cycl_count": ("Pedestrians + cyclists (n)", MANUAL, EVENTS),
    "motor_vehicle_overtakes_presence": ("Overtakes present", MANUAL, COUNTS),
    "unique_motor_vehicles_count": ("Motor vehicles (n)", MANUAL, COUNTS),
    "buses_passing_count": ("Buses (n)", MANUAL, COUNTS),
    "trams_passing_count": ("Trams (n)", MANUAL, COUNTS),
    "trucks_passing_count": ("Trucks (n)", MANUAL, COUNTS),
    "unique_pedestrians_count": ("Pedestrians (n)", MANUAL, COUNTS),
    "unique_cyclists_count": ("Cyclists (n)", MANUAL, COUNTS),
    "surface_material": ("Surface material", MANUAL, STREET),
    "car_lanes_total_count": ("Motorised lanes (n)", MANUAL, STREET),
    "tram_lane_presence": ("Tram tracks", "Tram route (GIS)", STREET),
    "one_way": ("One-way street", "One-way network (GIS)", STREET),
    "side_parking_presence": ("Side parking", "Parking points (GIS)", STREET),
    "bike_infra_type": ("Bicycle infrastructure type", "City bike network (GIS)", STREET),
    "motorized_traffic_speed_kmh": ("Speed limit (km/h)", "City speed limit (GIS)", STREET),
    "average_greenery_share": ("Greenery share (%)", SEGMENTATION, VIEW),
    "average_building_share": ("Building share (%)", SEGMENTATION, VIEW),
    "average_sky_share": ("Sky share (%)", SEGMENTATION, VIEW),
    "average_road_share": ("Road share (%)", SEGMENTATION, VIEW),
}
REFERENCE_COLUMN = {"tram_lane_presence": "tram_line_gis", "surface_material": "surface_type"}
BIKE_INFRA_LEVELS = {"no_bike_infra": 0, "advisory": 1, "shared_path": 2}


def read_mllm(path):
    """MLLM output by video id, with the combined counts of the analysis."""
    df = pd.DataFrame.from_dict(json.loads(path.read_text(encoding="utf-8")), orient="index")
    df.index = df.index.map(lambda name: int(re.search(r"_video_(\d+)", name).group(1)))
    events = utils.process_utils.read_mllm_events(path).set_index(c.VIDEO_ID_COL)
    return df.join(events.drop(columns="motor_vehicle_overtakes_count"))


def icc(ref, x):
    """ICC(2,1): absolute agreement of two raters."""
    y = np.column_stack([ref, x]).astype(float)
    n, k = y.shape
    rows, cols, grand = y.mean(axis=1, keepdims=True), y.mean(axis=0), y.mean()
    ms_rows = k * ((rows - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((cols - grand) ** 2).sum() / (k - 1)
    ms_error = ((y - rows - cols + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)


def kappa(ref, x):
    return cohen_kappa_score(ref, x)


def weighted_kappa(ref, x):
    return cohen_kappa_score(ref, x, weights="linear")


def with_ci(measure, ref, x, n_boot=5000, seed=1):
    """Agreement with a 95% bootstrap interval over the videos."""
    ref, x = ref.to_numpy(), x.to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(ref), (n_boot, len(ref)))
    low, high = np.nanpercentile([measure(ref[i], x[i]) for i in draws], [2.5, 97.5])
    return {"agreement": measure(ref, x), "ci_low": low, "ci_high": high}


def compare(field, ref, x):
    """ICC, MAE and bias for counts and shares; kappa and accuracy for categories."""
    if field.endswith(("_count", "_share", "_kmh")):
        return {
            "agreement_measure": "ICC(2,1)", **with_ci(icc, ref, x),
            "mae": (x - ref).abs().mean(), "bias_mllm_minus_ref": (x - ref).mean(), "ref_mean": ref.mean(),
        }
    if field == "bike_infra_type":  # ordered levels
        ref, x, measure, name = ref.map(BIKE_INFRA_LEVELS), x.map(BIKE_INFRA_LEVELS), weighted_kappa, "weighted kappa"
    elif field == "surface_material":  # labels also note cracks and colour
        ref, x, measure, name = ref.str.replace(r"^asphalt_.*", "asphalt", regex=True), x.astype(str), kappa, "Cohen's kappa"
    else:
        ref, x, measure, name = ref.astype(bool), x.astype(bool), kappa, "Cohen's kappa"
    return {
        "agreement_measure": name, **with_ci(measure, ref, x),
        "accuracy_pct": 100 * (ref == x).mean(),
        "majority_baseline_pct": 100 * ref.value_counts(normalize=True).iloc[0],  # always the most common answer
    }


def main():
    """Compare the combined MLLM output with the reference data of the 100 videos."""
    config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    config.read("config.ini")

    truth = pd.read_csv(config["filenames"]["video_info_ground_truth"]).set_index(c.VIDEO_ID_COL)
    mllm = read_mllm(Path(config["filenames"]["video_info_llm"])).loc[truth.index]
    output_file = Path(config["paths"]["dynamic_gap_output_dir"]) / "mllm_agreement.csv"

    rows = []
    for field, (feature, reference, group) in TABLE_A1.items():
        result = compare(field, truth[REFERENCE_COLUMN.get(field, field)], mllm[field])
        rows.append({"group": group, "feature": feature, "reference": reference, "field": field, "n": len(mllm), **result})

    table = pd.DataFrame(rows).round(4)
    table.to_csv(output_file, index=False)
    log.info(f"MLLM agreement with the reference data:\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
