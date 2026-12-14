# Cycling Experience: Affective Responses to Street Environments

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

Code for our studies on how street environments shape cyclists' emotional experience,
measured as valence (pleasant–unpleasant) and arousal (calm–stressed).

The project has two data sources:

- **Online survey:** participants rated short first-person cycling videos from Zurich.
  These ratings show which street features make a ride feel more or less pleasant,
  and they were used to select the videos for the lab study.
- **Lab study:** participants watched single videos and sequences of videos while their skin
  conductance (EDA) and heart rate (PPG) were recorded, and rated each one.

Each video is described by its street features: GIS data (e.g. traffic volume, bike
infrastructure), image segmentation (e.g. greenery) and traffic events annotated with a
multimodal LLM (Gemini), which are validated against manual labels.

The analyses ask (1) what drives cyclists' ratings in the online survey, (2) how the order
of street segments along a route shapes how the whole route is remembered, and (3) how much
static features (the street layout) and dynamic features (traffic and other events)
explain cyclists' ratings and physiological responses.

## Installation

```bash
git clone https://github.com/mie-lab/cycling_experience.git
cd cycling_experience
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Data

1. Put the data in `input_data/` (GIS layers, GPX traces, videos, survey and lab results).
2. Set the paths in `config.ini` to your machine.
3. To run the LLM annotation, put a Gemini API key in `gemini_api_key.txt`.

All outputs are written to `output_data/`. Run every script from the repository root.

## Folder structure

```
cycling_experience/
├── input_data/              # not in the repository
│   ├── context_data/        # GIS layers
│   ├── video_traces/        # GPS trace of each video
│   ├── video_data/          # manual labels, LLM prompt
│   ├── online_results/      # online survey ratings
│   ├── pilot_results/       # pilot on transitions between videos
│   └── lab_results/         # lab ratings, EDA and PPG recordings
├── output_data/
│   ├── video_data/          # video features, LLM annotations, physiological measures
│   ├── online_survey/       # results of analysis 2
│   ├── sequence_effects/    # results of analysis 3
│   └── dynamic_gap/         # results of analysis 4
├── utils/                   # helper functions
├── config.ini               # paths and settings
├── constants.py             # shared names and constants
└── *.py                     # analysis scripts, see Usage
```

## Usage

**1. Prepare the video and physiological data** (needed by all analyses)

```bash
python llm_annotation.py                # videos annotated with Gemini (three runs, combined)
python build_ground_truth.py            # video features: manual labels, GIS, segmentation
python physiological_data_analysis.py   # EDA and heart-rate measures
```

**2. Online survey analysis**

```bash
python online_survey_analysis.py        # survey ratings and subgroup analysis
```

**3. Sequence effects analysis** (how segment order shapes route ratings)

```bash
python pilot_analysis.py                # pilot: choice of the transition between videos
python candidate_video_prediction.py    # predicts ratings of unrated videos to select the lab videos
python sequence_effects_analysis.py     # main analysis (lab Tasks 1–3)
python bikeability_indices_example.py   # influence on bikeability indices
```

**4. Static vs dynamic features analysis** (path models of ratings and physiology)

```bash
python dynamic_gap_analysis.py          # main analysis, traffic events from the LLM
python mllm_validation.py               # validation of LLM annotation with reference data
```

## License

MIT. See [LICENSE](LICENSE).
