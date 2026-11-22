# A Neuro-Symbolic Agent for Video Anomaly Detection

**Alessia Donata Camarda · Simona Perri · Simone Spataro**

A local video anomaly detection system combining YOLO-World object detection,
YOLO-Pose posture analysis, a DP-SR logical solver (ASP), and optional Gemini
Vision-Language Model support.

## Run the agent

From the project root:

```bash
uv run python agent.py
```

Quick start first asks which use case under `docs/examples` to run, then which
MP4 video in that use case to analyze. A use case is a folder containing a
`rules.lp` file and at least one MP4 video (for example, `thief`). It enables
LIME explanations for confirmed anomalies using 30 samples; candidate
anomalies are explained automatically. Enter the menu number at each prompt,
or `q` to exit.

Advanced options remain available, for example `--frame-skip 3` to reduce YOLO
inference frequency, `--lime-num-samples 50` to adjust explanation detail, or
`--video-path path/to/video.mp4` to select a video without the prompt. Run
`uv run python agent.py --help` to see all options.

Each run writes `outputs/perception_debug.mp4` with tracking boxes, the
entrance area, and the perception facts sent to the reasoner. The video includes
every source frame; when frame skipping is enabled, it marks frames where
detections and facts are reused instead of recomputed.

YOLO inference runs on every frame by default. LIME saves one explanation per
anomaly episode; by
default, another is saved after 5 seconds without anomalies. Results are stored
under `outputs/explanations/`.

If YOLO-World cannot detect a door in the first analyzed frame, the agent can
ask Gemini to locate it as a one-time fallback. Set `GOOGLE_API_KEY` or
`GEMINI_API_KEY` to enable this; Gemini is not initialized unless the fallback
is needed, and its client is closed immediately after that single request.
Only that still frame is sent to Google. Gemini is not used to analyze anomaly
clips; VLM anomaly validation is disabled. For strict local-only
processing, do not configure a Gemini key and provide `areas.json` if YOLO
cannot find the door. The returned box is accepted only when its confidence is
at least 0.4.
