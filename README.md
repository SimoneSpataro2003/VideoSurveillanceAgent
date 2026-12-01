# A Neuro-Symbolic System for Video Anomaly Detection

**Alessia Donata Camarda · Simona Perri · Simone Spataro**

---

## Overview

This repository contains a video anomaly detection system built for a
university project. It combines object detection, pose estimation and logical
rules to analyze a video frame by frame.

YOLO-World detects people and objects, and YOLO-Pose estimates body keypoints.
The perception code turns these results into facts and sends them to DP-SR.
Each scenario has its own rules, written in ASP, for describing the events the
system should report. The output includes detected events, their rule-based
reasons, a video with annotations and, for confirmed events, optional LIME
images.

This is a prototype for exploring the approach, not a production surveillance
system. Its results depend on the video, the object detections, the tracking
and the rules configured for each scenario.

## Architecture

The main parts of the pipeline are:

1. **Perception**
   YOLO-World detects the configured classes. YOLO-Pose estimates poses, and
   ByteTrack associates people between frames. Python adds geometric
   relationships, such as a person overlapping a weapon or being in an
   entrance area.

2. **Reasoning**
   The perception module sends facts for each frame to DP-SR. The selected
   scenario's `rules.lp` derives anomalies, candidate anomalies and reasons
   from those facts.

3. **Results**
   The program groups events by type, writes `outputs/agent.log`, and saves
   an annotated video under `outputs/video/`. LIME can produce an image
   explaining a YOLO-World detection for each confirmed event. It does not
   explain the pose estimate or the DP-SR rule.

The VLM does not classify anomaly candidates in this version. Gemini is
available only as a fallback to locate the door in the Effrazione (Burglary)
scenario when YOLO does not detect it and no manual area has been supplied.

## Requirements

- Python 3.10
- [uv](https://docs.astral.sh/uv/)
- Java, to run the DP-SR runtime included in the repository
- [Git LFS](https://git-lfs.com/), to download the models, videos and DP-SR
  runtime files

The default YOLO-World weights are `models/yolov8s-worldv2.pt`. YOLO-Pose uses
`yolov8n-pose.pt` in the project root. The program uses CUDA when available;
otherwise it uses the CPU. You can select a device with `--yolo-device`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SimoneSpataro2003/VideoSurveillanceAgent.git
cd VideoSurveillanceAgent
git lfs pull
```

### 2. Install the dependencies

Choose the PyTorch package for your machine:

```bash
uv sync --extra cpu
```

Or, on a machine with a compatible NVIDIA GPU:

```bash
uv sync --extra cuda
```

### 3. Run the program

To choose a scenario and video from the menus, run this command in a terminal:

```bash
uv run python agent.py
```

You can also select them directly. For example:

```bash
uv run python agent.py \
  --scenario docs/examples/burglary \
  --video-path docs/examples/burglary/Burglary1.mp4
```

Most scenario folders contain more than one video, so provide `--video-path`
when selecting one of them. The program analyzes every frame. Run
`uv run python agent.py --help` to see the available options.

## Scenarios

A scenario folder contains:

- `rules.lp` — the DP-SR rules for that scenario
- `perception.json` — object classes and scenario-specific settings
- one or more `.mp4` videos
- optionally, `areas.json` with manually defined areas

The example scenarios are in `docs/examples/`:

- **Burglary** (`burglary`): identifies events at an entrance using posture,
  face coverings and door interaction.
- **Guns** (`guns`): reports `aiming` when a detected firearm and the person's
  pose meet the configured geometric conditions.
- **Robbery** (`robbery`): an overlapping weapon can identify a person as
  `thief`. A face covering produces a `suspicious_face_covering` candidate;
  by itself, it does not confirm `thief`.
- **Jaywalking**, **U-turn** and **Wrong-way**: additional example rules for
  traffic videos. Vehicle tracking is not implemented, so the two motion
  scenarios cannot be detected reliably.

The reported names describe conditions in the rules. For example, `aiming`
does not establish that a shot was fired, and `thief` does not prove that a
crime took place. Object overlap in a two-dimensional frame is not proof of
physical contact.

## Tests

Run `uv run pytest` to test the original components and the main scenario,
perception and command-line behavior.

For the input and output facts available to rules, see
[docs/predicates.md](docs/predicates.md). The helper programs in
[tools/README.md](tools/README.md) can be used to define areas and inspect
events.

## Vision-Language Model

Gemini is optional and is used only for the door fallback in the Burglary
scenario. It is considered when YOLO has not detected a door and there is no
manual area file. The resulting area is reused for frames where YOLO still
does not find the door.

To enable the fallback, provide a Google AI Studio key through
`GEMINI_API_KEY`, `GOOGLE_API_KEY` or `--vlm-api-key`. If no key is provided,
add an `areas.json` file when YOLO cannot find the door. When Gemini is used,
the video is sent to Google for door localization. Do not configure a key if
the video must remain local.

The VLM anomaly classifier is disabled: anomaly candidates are not sent to
Gemini for validation.

## Resources

- [**Predicate reference**](docs/predicates.md) — facts used by perception
  and the output produced by scenario rules.
- [**Tools**](tools/README.md) — utilities for drawing areas and reviewing
  detected events.
- [**Examples**](docs/examples/) — scenario rules, configurations and videos.
- [**DP-SR documentation**](http://ares.mat.unical.it:20140/en/language) —
  language reference for the reasoning engine.
