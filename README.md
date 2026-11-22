<<<<<<< HEAD
A Neuro-Symbolic Agent for Video Anomaly Detection

Alessia Donata Camarda · Simona Perri · Simone Spataro

A local, explainable AI system for real-time video anomaly detection. Combines YOLO-World (open-vocabulary object and dynamic door detection) and YOLO-Pose (posture analysis) with a DP-SR logical solver (ASP) and visual explainability (SHAP) to detect intrusions with zero manual setup and no external API reliance.
## Run the agent

From the project root:
=======
# A Neuro-Symbolic Agent for Video Anomaly Detection

**Alessia Donata Camarda · Simona Perri · Simone Spataro**

A local, explainable AI system for real-time video anomaly detection. Combines YOLO-World (open-vocabulary object and dynamic door detection) and YOLO-Pose (posture analysis) with a DP-SR logical solver (ASP) and visual explainability (SHAP) to detect intrusions with zero manual setup and no external API reliance.
>>>>>>> 03bd3485bb1286a0a10f9365b5b35ae2d2ba46fc

### Run the agent
```bash
<<<<<<< HEAD
uv run python agent.py
```

Quick start first asks which use case under `docs/examples` to run, then which
MP4 video in that use case to analyze. A use case is a folder containing a
`rules.lp` file and at least one MP4 video (for example, `thief`). It enables
LIME explanations for confirmed anomalies using 30 samples; candidate
anomalies are explained automatically. Enter the menu number at each prompt,
or `q` to exit.

Advanced options remain available, for example `--frame-skip 1` to run YOLO on
every frame, `--lime-num-samples 50` to adjust explanation detail, or
`--video-path path/to/video.mp4` to select a video without the prompt. Run
`uv run python agent.py --help` to see all options.

YOLO inference runs every 3 frames by default and reuses the latest detections
for intervening frames. LIME saves one explanation per anomaly episode; by
default, another is saved after 5 seconds without anomalies. Results are stored
under `outputs/explanations/`.
=======
uv run python -m agent --scenario docs/examples/thief --video-path docs/examples/thief/Burglary1.mp4 --yolo-model models/yolov8s-worldv2.pt
```
>>>>>>> 03bd3485bb1286a0a10f9365b5b35ae2d2ba46fc
