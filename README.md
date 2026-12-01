# A Neuro-Symbolic Agent for Video Anomaly Detection

**Alessia Donata Camarda · Simona Perri · Simone Spataro**

This project detects anomalies in videos using YOLO-World for object detection,
YOLO-Pose for pose estimation and DP-SR for logical reasoning. Gemini can also
be used to locate a door when YOLO does not detect one.

## Requirements

The project uses Python 3.10, [uv](https://docs.astral.sh/uv/) and Java to run
the bundled DP-SR runtime. Install the Python dependencies from the project root:

```bash
uv sync
```

The default YOLO-World weights are `models/yolov8s-worldv2.pt`; YOLO-Pose uses
`yolov8n-pose.pt` in the project root. CUDA is selected when available, otherwise
the program uses the CPU. `--yolo-device` can override the selection.

## Run the agent

From the project root:

```bash
uv run python agent.py
```

The program asks you to choose a scenario from `docs/examples` and then an MP4
video to analyze. Each scenario folder needs a `rules.lp` file, a
`perception.json` file and at least one MP4 video.

Enter the number shown in the menu, or `q` to exit. You can also select a
scenario and video directly:

```bash
uv run python agent.py --scenario docs/examples/burglary --video-path path/to/video.mp4
```

Run `uv run python agent.py --help` to see the available options. The old
`--experimental` and `--yolo-only` flags are still accepted but are no longer
needed.

## Detection and reasoning pipeline

The available perception and reasoning facts are described in
[docs/predicates.md](docs/predicates.md).

YOLO-World and YOLO-Pose analyze every frame. Python then processes the
detections, bounding boxes and visible keypoints and sends facts to DP-SR.
The scenario's `rules.lp` uses these facts to identify anomalies and their
reasons. Some rules also derive geometric relationships from bounding boxes.

Burglary and Robbery use the same face-covering classes, with confidence
above 0.20. Other detections use confidence above 0.25, unless a firearm
threshold is configured.

### Tracking

Ultralytics ByteTrack associates person detections across frames using bounding
boxes; it does not require another model. The tracker keeps lost tracks for up
to 30 frames, but it may not recover the same ID. IDs can also switch, especially
when people cross or are occluded.

Confirmed person IDs start from 1 and are assigned independently of other
detections. Unconfirmed people receive temporary frame-local IDs, which can
change in the next frame. The first occurrence is reported in the console and
recorded in `agent.log`. Other objects and poses also have frame-local IDs,
such as `object_1` and `pose_1`.

Tracking applies only to people, and the project does not add another
deduplication step. The legacy fact `untracked_frame` is still emitted even
though people are tracked. Since vehicles are not tracked, `u_turn` and
`wrong_way` cannot be detected reliably.

### Burglary

Burglary identifies `thief` immediately when a pose is compatible with a kick
at the entrance. It can also identify a thief after a suspicious or unknown
posture, or a face covering, persists at the entrance.

For posture, the default threshold is 300 elapsed frames for the same person
ID. Suspicious and `unknown` postures both start or continue the sequence and
reset the gap. A non-suspicious posture or absence from the entrance creates a
gap: fewer than 30 consecutive frames still count as elapsed time, while a gap
of 30 resets the sequence. A missed detection, leaving the door or an ID change
creates a gap for the previous ID. Confirmation requires a suspicious or
unknown posture at the entrance in the current frame.

An `unknown_posture` can also be reported as a potential anomaly, including
during a confirmed event from another condition; it is suppressed when the
prolonged-posture condition is confirmed. It can start when no pose is matched or there are
not enough reliable torso keypoints. Even 300 frames of unknown posture can
confirm `thief`, which can lead to false positives. At 30 FPS, 300 frames are
10 seconds; the duration changes with the frame rate.

The face-covering sequence has its own threshold and gap settings:
`prolonged_face_covering_frames` and `face_covering_gap_frames`. Their defaults
are 300 and 30 frames; if omitted, they inherit the posture settings. There is
no separate `covered_face` potential anomaly. The association compares the
covering's center with an estimated head region in the person box, so it does
not prove that the face is covered.

For both sequences, a confirmed interval starts from the first qualifying
frame, and LIME uses that frame too. The per-person count is separate from the
scene-level intervals described below.

The posture rules consider a torso tilted by at least 25 degrees, a lying
person or a crouched person suspicious. The angle is estimated in 2D and can
produce false positives. The kick heuristic looks for an extended leg that is
raised or mostly horizontal, with an ankle inside the door box. One pose
cannot prove movement or contact. A pose-box center can also match more than
one person, making the result ambiguous.

Candidate descriptions come from the scenario rules and are passed along with
candidate facts. They do not enable VLM anomaly validation.

### Robbery

Robbery uses the same firearm classes as Guns, plus other weapons. A person
whose box overlaps a configured weapon can be identified as `thief`, even
without a face covering. A face covering can instead produce the candidate
`suspicious_face_covering`; both events can appear together. The scenario does
not use suspicious tools as evidence. Weapons and face coverings are configured
in `perception.json`. The firearm confidence threshold is 2%, which can
increase false positives. Robbery does not use Burglary's 300-frame rule.

In both Burglary and Robbery, once a person is identified as a thief, the rules
remember their ID until the video ends. Each time that ID is detected again,
even away from the entrance, it is reported as `thief` and its box is red.
No box is drawn when the person is not detected. If the tracker returns the
same ID after a disappearance, the label remains; a new ID does not inherit
it. Frames without current evidence use the reason
`known_thief`. Tracking errors can cause an incorrect label
to be retained or transferred.

### Guns

Guns confirms `aiming` when a firearm box overlaps exactly one person and a
single pose can be associated with that person. The pose must either place one
wrist near the firearm with that arm perpendicular to the torso, or show both
arms perpendicular.

The shoulder-to-wrist vector is considered perpendicular when it is within
30 degrees of a 90-degree angle to the torso. A wrist is near the firearm if
it is within 25% of the torso length from the firearm box. Both wrists,
shoulders and hips need reliable keypoints; the torso runs between the
shoulder and hip midpoints. If both wrists are near the firearm and both arms
are perpendicular, the rule does not need to choose which hand holds it.

If the person, pose or holding wrist cannot be associated unambiguously,
including when no person overlaps the firearm, the system reports the
potential anomaly `possible_firearm_use`. An associated arm outside the angle
range triggers neither event. These checks use 2D proximity and pose: they
cannot prove that a person holds or fires a weapon, or determine depth. A bent
arm can also affect the estimate.

The Guns example uses a 10% firearm confidence threshold. It includes long-gun
and rifle prompts, runs YOLO-World at 1280 pixels and YOLO-Pose at 960 pixels.
If a firearm overlaps one person but the arm association is uncertain,
YOLO-Pose is retried at 864 pixels with the same confidence and geometry
checks. This costs more processing time. Overlapping firearm labels are
deduplicated, but the predicted subtype can still be wrong.

Guns reads its firearm classes from the `firearms` list in `perception.json`.
Adding or removing a class changes which detections the rules consider firearms.

### Areas and configuration

Burglary uses Python geometry and pose helpers for door interactions and
postures. Its rules also support bounding-box geometry: they use the door's
bounding rectangle even if its area is a non-rectangular polygon. Other area
membership checks in the rules use polygon intersection, including for concave
areas.

DP-SR uses 32-bit integers. Coordinates are rounded to a 0.5-pixel grid when
all values are within 2000 pixels, otherwise to a 1-pixel grid. Coordinates
beyond 4000 pixels and polygons that become invalid after rounding are
rejected. Results near an area's boundary can depend on rounding.

The agent loads `perception.json` next to the rules, unless another file is
provided with `--perception-config path/to/perception.json`. Its arrays include
`detectable`, `suspicious_tools`, `weapons`, `firearms`, `face_coverings`,
`doors` and `face_covering_person_prompts`. Class names are lowercase atoms.
Weapons, firearms and suspicious tools are separate classes. The supplied
scenarios do not configure suspicious tools; custom scenarios can still use
them. Configured weapons and firearms are no longer emitted as
`suspicious_tool_class` unless explicitly listed under `suspicious_tools`.
Custom rules that relied on the previous automatic classification must be
updated. The rules decide which classes and relationships are anomalous.

All firearm classes use `firearm_min_confidence_percent` when it is set. The
current pipeline otherwise uses the general 25% detection threshold. The
`firearms_only` option enables the firearm and pose processing used by Guns. In older
configurations, move classes from `specific_firearms` to `firearms`: the old
key is no longer accepted.

Custom rules need to use the relevant facts, such as `object_bbox`,
`person_bbox`, `face_bbox`, `area_edge`, `pose_bbox` and `pose_keypoint`,
and handle `untracked_frame`. `--frame-skip` must be 1. Rules can also emit
`anomaly_reason(ID, Type, Reason)` or `candidate_reason(ID, Type, Reason)`
in the same answer as the event. Only explicitly supplied reasons appear in
the output; there is no generic reason for events without one.

## Output

The console shows the YOLO-World detection count, classes and IDs for each
frame. These summaries are also saved in `agent.log`; DP-SR anomaly messages
may arrive later.

Confirmed and potential anomalies are grouped into one interval per event type.
Each interval shows its first and last detected times and zero-based frame
numbers, without entity IDs. It closes after 30 consecutive frames without a
detection of that type, or when the video ends. The trailing frames without
detections are not included. Thirty frames are one second only at 30 FPS.

Intervals describe the scene: different people can contribute to one interval,
and gaps shorter than 30 frames can occur inside it. The listed reasons are
those derived by the rules during the interval; they do not have to occur at
the same time or belong to the same person. For example,
`prolonged_posture` and `kicking_at_door` describe different
Burglary conditions. The second is a pose heuristic, not proof of a kick.

After reasoning, the agent saves the annotated video as
`outputs/video/<video-name>_yolo.mp4`. Confirmed and potential events are
shown in red and yellow, and YOLO-Pose skeletons remain visible. The video
path is saved in `agent.log`; some warnings are also printed to the console.
Use `--output-dir` to change the output directory. Files from previous runs
are not removed.

## LIME explanations

After processing the frames and DP-SR results, the agent reads the first frame
of each confirmed anomaly from the video. LIME then explains the YOLO-World
detection associated with the event ID. By default, confirmed and potential
intervals are reported once, when they close, with their final range and
reasons. Potential anomalies do not produce LIME images.

The explanation is saved as a PNG in `outputs/lime/`. Its name includes the
frame, category and event number, so simultaneous events do not overwrite each
other. No separate event frame or LIME JSON is saved. The progress message uses
the event ID, not a count, and the image path is saved in `agent.log`.

The PNG shows up to ten influential superpixels: green supports the detection
score and red opposes it. The white rectangle is the original bounding box.
LIME runs YOLO on 200 perturbed images per confirmed event, so this final step
can take time, although it does not interrupt frame scanning.

For each perturbed image, the score is the highest confidence of a detection
of the same class with an intersection over union (IoU) of at least 0.5 with
the original box. The score is zero if there is no match. If the event ID does
not identify a YOLO detection in that frame, or the detection is not found
again in the source frame, the agent reports that no explanation is available.
In Guns, LIME uses the same 1280-pixel YOLO-World input as the original
firearm detection.

LIME explains a local approximation of the YOLO-World detection score, not
YOLO-Pose, posture, the DP-SR rule or the cause of the anomaly. DP-SR provides
the symbolic reasons. Since an interval can include different people and
reasons, one LIME image does not explain everything in that interval.

## Door fallback

For each frame, YOLO door detections take precedence. If no door is detected,
the agent uses `<video-stem>.areas.json` if present, or the scenario's
`areas.json` otherwise. Polygon coordinates are in source-video pixels:

```json
{"areas":[{"id":"door","type":"entrance_zone","polygon":[[0,0],[100,0],[100,200],[0,200]]}]}
```

If no manual area is configured, Burglary can ask Gemini to locate the door.
The returned box must have confidence of at least 0.4. It is reused as a
fallback for the video when YOLO does not detect a door.

This fallback is available only for `docs/examples/burglary`: the rules must
be in that directory and, if `--scenario` is provided, it must select the same
directory. Other scenarios do not use Gemini, even if they detect doors.
Set `GOOGLE_API_KEY` or `GEMINI_API_KEY` to enable it. The client is initialized
only when needed and closed after the fallback.

The agent can request up to three responses if the returned box is unusable,
for example because its coordinates are inverted or outside the frame.
Coordinates are not automatically reordered. If no usable box is returned,
the error is reported; you can supply a per-video areas file instead. An HTTP
503 response is retried up to twice, after 2 and 4 seconds, then reported if
the service is still unavailable.

The whole input video is sent to Google for this fallback and may be sent again
on retry. Gemini is not used to analyze anomaly clips; VLM anomaly validation
is disabled. To keep processing local, do not configure a Gemini key and
provide an `areas.json` file if YOLO cannot find the door.
