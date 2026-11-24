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
`rules.lp` file and at least one MP4 video. Door detection and the optional
Gemini door fallback are enabled only for the `burglary` scenario; other
scenarios run without requiring an entrance area.
Enter the menu number at each prompt, or `q` to exit.

Advanced options remain available, for example `--frame-skip 3` to reduce YOLO
inference frequency, or `--video-path path/to/video.mp4` to select a video
without the prompt. Run
`uv run python agent.py --help` to see all options.

The only anomaly-analysis visual output is the annotated video at
`outputs/video/<video-name>.mp4`. It contains tracking boxes and the entrance
area, and includes every source frame; when frame skipping is enabled, it marks
frames where detections and facts are reused instead of recomputed. No anomaly
snapshot images are generated.

YOLO inference runs on every frame by default.
The perception pipeline removes dark letterbox borders before inference and
selects an input size of 640, 960, or 1280 pixels based on the remaining frame
resolution. Class-specific confidence thresholds also vary by input size;
standard-object thresholds are 0.06, 0.07, and 0.08; specific firearm
thresholds are 0.003, 0.02, and 0.02, while generic firearm labels use 0.05,
0.08, and 0.08. Inference uses a stricter overlap threshold to reduce duplicate
person boxes. Raw suspicious-tool detections are retained when the tracker has
not yet confirmed a new track, subject to the same class-specific thresholds.
Bounding boxes are mapped back to the original video dimensions.

If YOLO-World cannot detect a door in the first analyzed frame, the agent can
ask Gemini to locate it as a one-time fallback. Set `GOOGLE_API_KEY` or
`GEMINI_API_KEY` to enable this; Gemini is not initialized unless the fallback
is needed, and its client is closed immediately after that single request.
Only that still frame is sent to Google. Gemini is not used to analyze anomaly
clips; VLM anomaly validation is disabled. For strict local-only
processing, do not configure a Gemini key and provide `areas.json` if YOLO
cannot find the door. The returned box is accepted only when its confidence is
at least 0.4.
