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
Gemini door fallback (whole video) are enabled for a scenario only if its
`rules.lp` declares `door_class(...)` facts (currently `burglary`).

The objects perception can detect come exclusively from the selected scenario's
`rules.lp` (`suspicious_tool_class`, `firearm_class`, `specific_firearm_class`,
`face_covering_class`, `face_covering_person_prompt`, `door_class`,
`detectable_class`); no class is hardcoded in the Python code.

In the `burglary` scenario, a person wearing a detected mask whose bounding box
overlaps the entrance is flagged as a `break_in_attempt`, alongside the existing
tool and posture signals. This is a heuristic, not proof of theft: ordinary face
masks can also trigger it. As with other signals, the person remains flagged for
the rest of the video.
At the entrance, a detected torso tilt of at least 25 degrees from vertical
is suspicious, including poses classified as lying down; crouching is also a
suspicious posture.
An `unknown` posture for a person overlapping the entrance produces an
`unknown_posture` potential anomaly, not a confirmed break-in. It lasts only
while that condition is detected.

If YOLO does not find the door, the agent first looks for a per-video areas
file named `<video-stem>.areas.json` next to the
video (e.g. `docs/examples/burglary/Burglary2.areas.json`), which overrides the
scenario `areas.json`. Only if no such file exists is Gemini asked on the
whole video. Polygons are in source-video pixels:
`{"areas":[{"id":"door","type":"entrance_zone","polygon":[[x,y],...]}]}`.
Enter the menu number at each prompt, or `q` to exit.

Advanced options remain available, for example `--frame-skip 3` to reduce YOLO
inference frequency, or `--video-path path/to/video.mp4` to select a video
without the prompt. Run
`uv run python agent.py --help` to see all options.

The only anomaly-analysis visual output is the annotated video at
`outputs/video/<video-name>.mp4`. It is rendered after reasoning ends, so boxes
are red from the frames of a confirmed anomaly and yellow for candidate
anomalies. In the `guns` scenario, only firearm boxes are drawn and they
turn red immediately when detected; people and candidate anomalies are not
shown. Door-dependent scenarios do not create the video if the door cannot be
found. It includes every source frame and scenario-specific area overlays; when
frame skipping is enabled, it marks frames where detections and facts are reused
instead of recomputed. No anomaly snapshot images are generated.
The `guns` scenario uses a 10% minimum firearm confidence. Overlapping firearm
tracked labels are merged by confidence, overlapping raw fallback detections
are discarded, and fast nearby firearm detections are associated across frames
to reduce duplicate boxes and entity IDs. This spatial association can confuse
nearby weapons. For display
only, gaps of up to 0.2 seconds between
confirmed, overlapping boxes of the same tracked entity are interpolated and
marked `estimated`; they do not create new reasoning facts or anomaly events.
This threshold can increase false positives, and very blurry or small weapons
may still be missed.

YOLO inference runs on every frame by default.
The perception pipeline removes dark letterbox borders before inference and
selects an input size of 640, 960, or 1280 pixels based on the remaining frame
resolution. Class-specific confidence thresholds also vary by input size;
standard-object thresholds are 0.06, 0.07, and 0.08; specific firearm
thresholds are 0.003, 0.015, and 0.015, while generic firearm labels use 0.04,
0.05, and 0.05, before applying scenario-specific minimums. Inference uses a
stricter overlap threshold to reduce duplicate
person boxes. Raw suspicious-tool detections are retained when the tracker has
not yet confirmed a new track, subject to the same class-specific thresholds.
Bounding boxes are mapped back to the original video dimensions.

Face-covering objects and person descriptions implying a face covering must
reach a confidence of at least 0.50 before they can produce a
`wearing_face_covering` fact. This stricter threshold reduces false positives
but can miss real coverings. Anomaly logs include the tracked entity ID:
repeated events of the same type for the same entity are grouped when separated
by at most five seconds, while events involving distinct entities remain visible.

If YOLO-World cannot detect a door in the first analyzed frame, the agent can
ask Gemini to locate it as a one-time fallback. Set `GOOGLE_API_KEY` or
`GEMINI_API_KEY` to enable this; Gemini is not initialized unless the fallback
is needed, and its client is closed after the fallback. It can request up to three
responses when no usable door box is returned. If Gemini responds with
HTTP 503, the request is retried up to two times, after 2 and 4 seconds; if it
remains unavailable, the error is reported. The whole input video is sent to
Google for this fallback and may be sent again on retry. Gemini is not used to analyze anomaly
clips; VLM anomaly validation is disabled. For strict local-only
processing, do not configure a Gemini key and provide `areas.json` if YOLO
cannot find the door. The returned box is accepted only when its confidence is
at least 0.4.
