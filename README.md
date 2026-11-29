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
`rules.lp` file, a `perception.json` configuration, and at least one MP4 video.

Enter the menu number at each prompt, or `q` to exit. To select a video
directly, use `--scenario docs/examples/burglary --video-path path/to/video.mp4`.
Run `uv run python agent.py --help` for all options. The previous
`--experimental` and `--yolo-only` flags remain compatibility aliases; they are
no longer required.

## Detection and reasoning pipeline

YOLO-World and YOLO-Pose run on every frame with confidence 0.25. Their
detections, bounding boxes and visible keypoints are processed by Python
geometry and pose helpers, which emit atomic facts for DP-SR.
Ultralytics ByteTrack associates YOLO-World person detections across frames,
without an additional model; its bounding-box matching is internal to the tracker.
The tracker keeps lost tracks for up to 30 frames, but reacquisition is not
guaranteed and identities can switch, especially during occlusion or crossings.
Unconfirmed person detections retain a temporary frame-local ID; the console
does not display warnings; the first occurrence is recorded in `agent.log`.
Other objects and poses have frame-local IDs.
Person IDs are assigned sequentially from 1, independently of other detections
and poses. Other detections use IDs such as `object_1`, while poses use IDs
such as `pose_1`, so their identifiers do not collide. An unconfirmed person
can receive a new ID in successive frames; sequential numbering does not
guarantee that a lost person will be recognized again.
The scenario's `rules.lp` combines these facts to derive anomalies and reasons;
some scenarios also derive geometric relationships from bounding-box facts.
YOLO-Pose skeletons remain visible
in the annotated video. As each frame is processed, the console shows the
YOLO-World detection count, classes and IDs; the same summaries
are saved in `agent.log`. DP-SR anomaly messages may arrive later.
Anomaly and potential-anomaly messages show one interval per event type, with
the first and last detected seconds and zero-based frames, without entity IDs.
An interval closes after 30 consecutive frames without a detection of that
type, or at the end of the video; those trailing frames are not included.
Thirty frames equal one second only for a 30 FPS video. Grouping is scene-level:
different people can contribute to one interval, and gaps shorter than 30
frames can occur inside it. The annotated video still marks individual detections.
Each interval also lists all reasons derived by its scenario rules during that
interval; they need not occur simultaneously or belong to the same person.
For example, `suspicious_posture_at_door` and `kicking_at_door` identify
different Burglary conditions. The latter is a pose heuristic, not proof of a kick.

The tracker applies only to people, not vehicles or other objects; there is no
additional project-level deduplication. The legacy `untracked_frame` fact is
still emitted to preserve frame-local anomaly semantics, including disabling
thief persistence in Robbery; it does not mean that people are untracked.
Therefore `u_turn` and `wrong_way`, which require vehicle identities across
frames, cannot be detected reliably with this pipeline.

In Burglary, the rules identify `thief` immediately for a pose compatible
with kicking at the entrance or a suspicious tool overlapping both the person
and the same entrance. A suspicious posture at the door identifies `thief`
only after 300 elapsed frames for the same person ID, and only in frames where
that posture is detected. Counting starts at the first such frame; gaps shorter
than 30 consecutive frames without a suspicious posture count as elapsed time,
while a gap of 30 resets the count. An `unknown` posture, missing detections,
leaving the door and changes of ID also count as gaps for the previous ID.
At 30 FPS, 300 frames equal 10 seconds; at other frame rates the duration
differs. This per-person count is separate from the scene-level output
interval described above.
A torso inclination of at least 30 degrees, lying or crouching is considered
suspicious. The angle is a 2D estimate and the threshold is a heuristic, not a
guarantee against false positives.
The kick heuristic checks an extended leg that is raised or predominantly
horizontal, with an ankle inside
the door box; a single pose cannot prove motion or contact. A pose-box centre
can match multiple person boxes, so ambiguous detections can affect results.

A face-covering box that partially overlaps the door box produces a
`covered_face` potential anomaly, not `thief`. A person at the entrance with
no matched pose or insufficient reliable torso keypoints produces an
`unknown_posture` potential anomaly. Candidate descriptions are declared in
the scenario rules and propagated with candidate facts; they do not enable VLM
anomaly validation.

Burglary uses Python geometry and pose helpers for door interactions and
postures. Its rules also retain bounding-box geometry for compatibility; these
checks use the door's bounding rectangle, even for a non-rectangular polygon.
Other area membership calculations use polygon intersection in the rules,
including for concave areas.
DP-SR uses 32-bit integers: coordinates are rounded to a 0.5-pixel grid when
all coordinates are within 2000 pixels, otherwise to a 1-pixel grid.
Coordinates beyond 4000 pixels and polygons invalid after rounding are
rejected. Results near boundaries can therefore depend on rounding.

Perception settings are loaded from `perception.json` next to the rules, or
from `--perception-config path/to/perception.json`. Arrays include `detectable`,
`suspicious_tools`, `firearms`, `specific_firearms`, `face_coverings`, `doors`
and `face_covering_person_prompts`; class names are lowercase atoms. The rules
separately define which classes and relationships are anomalous. Custom rules
must consume the emitted `object_bbox`, `person_bbox`, `face_bbox`, `area_edge`,
`pose_bbox`, `pose_keypoint` and other relevant facts, and handle
`untracked_frame`. `--frame-skip` must be 1.
To provide event reasons, custom rules can emit
`anomaly_reason(ID, Type, Reason)` or `candidate_reason(ID, Type, Reason)` in
the same answer as the corresponding event. If no reason is supplied, output
explicitly says `not specified by rules`.

The annotated video is saved as `outputs/video/<video-name>_yolo.mp4` after
reasoning; confirmed and potential events are shown in red and yellow.
Its path and agent warnings are recorded in `agent.log`, not printed to the
console.
Use `--output-dir` to change the output directory. Existing files from
previous runs are not removed.

## LIME explanations

For each confirmed anomaly, the agent reads the first frame directly from the
video and uses LIME to explain the YOLO-World detection associated with the event
ID. Potential anomalies are still reported but do not produce LIME images. The
PNG is saved in `outputs/lime/`; its filename includes the frame, category and
event number so simultaneous events do not overwrite each other. No separate
event frame or LIME JSON is saved.
The LIME progress message identifies the detection by its event ID, not a count.
The saved image path is recorded in `agent.log`, not printed to the console.
The PNG shows up to ten influential superpixels: green supports the detection
score and red opposes it; the white rectangle is the original bounding box.

LIME runs YOLO on 200 perturbed images per confirmed event, so it can considerably slow
down processing. For each perturbation, its score is the highest confidence of
a detection of the same class whose box has intersection over union (IoU) of
at least 0.5 with the original box, or zero if none matches. If the event ID
does not identify a YOLO detection in that frame, or the detection is not found
again in the source frame, the agent reports that no explanation is available.

This explains a local approximation of YOLO-World's detection score, not
YOLO-Pose, posture, the DP-SR rule, or the cause of the anomaly. DP-SR supplies
the symbolic reasons shown with each event. Since an interval can aggregate
different people and reasons, one LIME explanation does not explain every
detection or reason in that interval.

## Door fallback

On each frame, YOLO door detections take precedence. If none is detected, the
agent uses a per-video `<video-stem>.areas.json` file if present, otherwise the
scenario's `areas.json`. Polygons use source-video pixels, e.g.
`{"areas":[{"id":"door","type":"entrance_zone","polygon":[[x,y],...]}]}`.
When no manual area is configured, the Burglary scenario can ask Gemini to
locate the door; the result is reused as a video-level fallback only when YOLO
does not detect a door.

Burglary is identified by the project directory
`docs/examples/burglary`: the selected rules must be in that directory, and
if `--scenario` is provided it must select the same directory. Other scenarios
never use Gemini, even if they configure door detection. Set `GOOGLE_API_KEY` or
`GEMINI_API_KEY` to enable this; Gemini is not initialized unless the fallback
is needed, and its client is closed after the fallback. It can request up to three
responses when no usable door box is returned, including inverted or
out-of-bounds coordinates. Invalid boxes are never automatically reordered;
if no usable response is obtained, the error is reported and a per-video areas
file can be supplied instead. If Gemini responds with
HTTP 503, the request is retried up to two times, after 2 and 4 seconds; if it
remains unavailable, the error is reported. The whole input video is sent to
Google for this fallback and may be sent again on retry. Gemini is not used to analyze anomaly
clips; VLM anomaly validation is disabled. For strict local-only
processing, do not configure a Gemini key and provide `areas.json` if YOLO
cannot find the door. The returned box is accepted only when its confidence is
at least 0.4.
