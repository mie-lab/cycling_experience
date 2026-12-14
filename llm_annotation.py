"""Annotate the 100 study videos with Gemini: three runs, combined into one file."""
import configparser
import json
import logging
import re
import time
from enum import Enum
from pathlib import Path

import pandas as pd
from google import genai
from pydantic import BaseModel

import constants as c

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

MODEL = "gemini-4-hydrogen"
SEEDS = [1233, 1234, 1235]  # one run per seed
VIDEO_SUFFIXES = {".mp4", ".mov"}
FIELDS = [  # fields of the output, in this order
    "surface_material", "car_lanes_total_count", "one_way", "bike_infra_type", "bike_infra_presence",
    "bike_infra_width_estimate_meters", "side_parking_presence", "tram_lane_presence", "bus_lane_presence",
    "unique_motor_vehicles_count", "buses_passing_count", "trams_passing_count", "trucks_passing_count",
    "motorized_traffic_speed_kmh", "motor_vehicle_overtakes_count", "motor_vehicle_overtakes_presence",
    "unique_cyclists_count", "unique_pedestrians_count", "average_greenery_share", "average_building_share",
    "average_sky_share", "average_road_share",
]


# --- Response schema, in the order of the prompt ---
class Overtake(BaseModel):
    time_s: float
    vehicle: str


class HeavyType(str, Enum):
    bus = "bus"
    tram = "tram"
    truck = "truck"


class Heavy(BaseModel):
    time_s: float
    type: HeavyType
    vehicle: str


class Answer(BaseModel):
    surface_material: c.SURFACE_MATERIAL
    car_lanes_total_count: int
    one_way: bool
    bike_infra_type: c.BIKE_LANE_TYPE
    bike_infra_width_estimate_meters: float | None
    side_parking_presence: bool
    tram_lane_presence: bool
    bus_lane_presence: bool
    unique_motor_vehicles_count: int
    motorized_traffic_speed_kmh: int
    overtakes: list[Overtake]
    heavy_vehicles: list[Heavy]
    unique_cyclists_count: int
    unique_pedestrians_count: int
    average_greenery_share: float
    average_building_share: float
    average_sky_share: float
    average_road_share: float


def video_id(name):
    return int(re.search(r"_video_(\d+)", name).group(1))


def save_features(features, path):
    """Write the JSON in one step, so an interrupted run never leaves a broken file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(features, indent=2), encoding="utf-8")
    tmp.replace(path)


def upload(client, video):
    """Upload one video and wait until the Files API has processed it."""
    f = client.files.upload(file=video, config={"mime_type": "video/mp4"})
    while f.state.name == "PROCESSING":
        time.sleep(5)
        f = client.files.get(name=f.name)
    if f.state.name != "ACTIVE":
        raise RuntimeError(f"Upload of {video.name} failed: {f.state.name}")
    return f


def generate_with_retry(client, contents, generation, waits=(30, 60, 120, 240)):
    """Request, retried with growing waits while the model is overloaded (HTTP 503)."""
    for wait in waits + (None,):
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=generation)
        except Exception as e:
            if wait is None or not ("503" in str(e) or "UNAVAILABLE" in str(e)):
                raise
            log.warning(f"Model overloaded, retrying in {wait} s")
            time.sleep(wait)


def is_quota_error(error):
    """Daily or per-minute request limit reached (HTTP 429)."""
    return getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(error)


def annotate_video(client, video, prompt, seed):
    """One upload, one request."""
    generation = genai.types.GenerateContentConfig(
        thinking_config=genai.types.ThinkingConfig(include_thoughts=False, thinking_budget=1024),
        seed=seed, candidate_count=1, top_k=1, top_p=0.0, temperature=0.0,
        response_mime_type="application/json", response_schema=Answer,
    )
    f = upload(client, video)
    try:
        part = genai.types.Part.from_uri(file_uri=f.uri, mime_type=f.mime_type)
        response = generate_with_retry(client, [part, genai.types.Part(text=prompt)], generation)
        return response.parsed.model_dump(mode="json")
    finally:
        client.files.delete(name=f.name)


def to_features(answer):
    """One answer as the output fields, counts from the lists."""
    overtakes = answer["overtakes"]
    heavy = answer["heavy_vehicles"]
    presence = answer["bike_infra_type"] != "no_bike_infra"
    features = {
        **answer,
        "bike_infra_presence": presence,
        "bike_infra_width_estimate_meters": answer["bike_infra_width_estimate_meters"] if presence else None,
        **{col: sum(e["type"] == t for e in heavy)
           for t, col in [("bus", "buses_passing_count"), ("tram", "trams_passing_count"), ("truck", "trucks_passing_count")]},
        "motor_vehicle_overtakes_count": len(overtakes),
        "motor_vehicle_overtakes_presence": len(overtakes) > 0,
    }
    return {field: features[field] for field in FIELDS}


def annotate_run(client, prompt, videos, seed, run_file):
    """One run over all videos; videos already in the file are skipped."""
    raw = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {}
    todo = [v for v in videos if v.name not in raw]
    log.info(f"Seed {seed}: {len(videos) - len(todo)} of {len(videos)} videos done, {len(todo)} to go")
    for i, video in enumerate(todo, 1):
        log.info(f"[{i}/{len(todo)}] {video.name}")
        try:
            raw[video.name] = annotate_video(client, video, prompt, seed)
            save_features(raw, run_file)
        except Exception as e:
            if is_quota_error(e):
                log.warning("API quota reached. Run again tomorrow to continue.")
                break
            log.error(f"Failed on {video.name}: {e}")
    return raw


def combine_values(values):
    """Median for numbers, most frequent answer for the rest."""
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
    return values.median() if numeric else values.mode().iloc[0]


def main():
    """Annotate all videos three times and combine the runs."""
    # ==============================================================================
    # PHASE 0: SETUP & CONFIGURATION
    # ==============================================================================
    config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    config.read("config.ini")

    prompt = Path(config["filenames"]["prompt_file"]).read_text(encoding="utf-8").strip()
    raw_file = Path(config["filenames"]["video_info_llm_raw"])
    output_file = Path(config["filenames"]["video_info_llm"])
    video_dir = Path(config["paths"]["video_candidates_path"])

    videos = [p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
    videos = sorted(videos, key=lambda p: video_id(p.name))

    # ==============================================================================
    # PHASE 1: ANNOTATION, ONE FILE PER RUN
    # ==============================================================================
    client = genai.Client(api_key=Path(config["models"]["gemini_api_key"]).read_text().strip())
    runs = []
    for seed in SEEDS:
        raw = annotate_run(client, prompt, videos, seed, raw_file.with_stem(f"{raw_file.stem}_seed{seed}"))
        runs.append(pd.DataFrame.from_dict({v.name: to_features(raw[v.name]) for v in videos if v.name in raw}, orient="index"))
    if any(len(run) < len(videos) for run in runs):
        log.warning("Runs not complete, nothing combined. Run again to continue.")
        return

    # ==============================================================================
    # PHASE 2: COMBINE THE RUNS
    # ==============================================================================
    by_video = pd.concat(runs).groupby(level=0, sort=False)
    same = by_video.nunique(dropna=False).eq(1).mean().mul(100).rename("same_in_all_runs_pct")
    same.rename_axis("field").to_csv(output_file.with_name("video_llm_run_agreement.csv"))
    log.info(f"Videos with the same answer in all runs (%):\n{same.round(1).to_string()}")

    combined = by_video.agg(combine_values)
    combined.loc[combined["bike_infra_type"] == "no_bike_infra", "bike_infra_width_estimate_meters"] = None
    save_features(json.loads(combined.to_json(orient="index")), output_file)


if __name__ == "__main__":
    main()
