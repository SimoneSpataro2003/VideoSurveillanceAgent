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

For a detailed Italian walkthrough, see [Flusso di analisi video](docs/flusso-analisi-video.md).

YOLO-World and YOLO-Pose run on every frame. Burglary and Robbery use the same
face-covering classes and a confidence above 0.20. Other detections use above
0.25 unless a firearm confidence threshold is configured. Their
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
Robbery uses the same firearm classes as Guns, alongside its own non-firearm
weapons. These classes and face coverings are defined in the perception
configuration and emitted as facts for the rules. Its configured
firearm confidence threshold is 2%; such a low threshold may increase false
positives. A face covering still produces an immediate candidate in Robbery;
it does not use Burglary's 300-frame confirmation rule.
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
still emitted; it does not mean that people are untracked.
Therefore `u_turn` and `wrong_way`, which require vehicle identities across
frames, cannot be detected reliably with this pipeline.

In Burglary, the rules identify `thief` immediately for a pose compatible
with kicking at the entrance or a suspicious tool overlapping both the person
and the same entrance. A suspicious posture at the door identifies `thief`
only after 300 elapsed frames for the same person ID, and only in frames where
there is a suspicious or unknown posture at the entrance. Counting starts with
either a suspicious or an `unknown` posture; both continue a sequence and reset
its gap. Gaps shorter than 30 consecutive frames
with a concrete non-suspicious posture or without the person at the entrance
count as elapsed time; a gap of 30 resets the count. Missing detections, leaving
the door and changes of ID count as gaps for the previous ID. An unknown posture
can also be reported as a potential anomaly, including during a confirmed event.
Even 300 frames of unknown posture can trigger `thief`; uncertainty is not
proof of suspicious behavior and this choice can increase false positives.
At 30 FPS, 300 frames equal 10 seconds; at other frame rates the duration
differs. This per-person count is separate from the scene-level output
interval described above. Once confirmed, the anomaly interval is reported
retroactively from the first frame in that qualifying sequence; LIME uses that
same starting frame.

Once Burglary or Robbery identifies a thief, its rules remember that person ID until the
video ends and emit `thief` whenever that ID is detected again, including away
from the entrance. The box is red in those frames; no box is drawn while the
person is not detected. A temporary disappearance does not erase the state if
the tracker later returns the same ID. A new ID does not inherit it. Subsequent
frames without current evidence have reason `previously_identified_thief`.
Tracking errors can therefore retain or transfer a label incorrectly.

A torso inclination of at least 25 degrees, lying or crouching is considered
suspicious. The angle is a 2D estimate and the threshold is a heuristic, not a
guarantee against false positives.
The kick heuristic checks an extended leg that is raised or predominantly
horizontal, with an ankle inside
the door box; a single pose cannot prove motion or contact. A pose-box centre
can match multiple person boxes, so ambiguous detections can affect results.

A face covering associated with a person at the entrance can identify `thief`
after 300 elapsed frames for that person ID, with a default 30-frame gap tolerance.
There is no separate `covered_face` potential anomaly. The configuration
keys `prolonged_face_covering_frames` and `face_covering_gap_frames` control the
face-covering sequence independently of the posture settings.
If omitted, they inherit the corresponding posture settings for compatibility.
The association uses the covering's center and an estimated head region of the
person box; it is an approximation, not proof that the face is covered. Once
confirmed, the event interval and LIME start at the first face-covering frame
in the qualifying sequence.
A person at the entrance with
no matched pose or insufficient reliable torso keypoints produces an
`unknown_posture` potential anomaly, and can start or continue a posture
sequence. Candidate descriptions are declared in
the scenario rules and propagated with candidate facts; they do not enable VLM
anomaly validation.

In Guns, `aiming` is confirmed when a firearm box overlaps exactly one
person box and a uniquely associated pose either places one wrist near the
firearm with that arm perpendicular to the torso, or shows both arms
perpendicular. Perpendicular means a shoulder-to-wrist vector at 90 degrees to
the torso, within 30 degrees. A wrist is considered near the firearm within 25%
of the torso length from its box. Both wrists, shoulders and hips must have
reliable keypoints; the torso runs between the shoulder and hip midpoints.
When both wrists are near the firearm and both arms are perpendicular, the
rule does not require distinguishing which hand holds it. Otherwise, if the
person, pose or holding wrist cannot be associated unambiguously, including
when no person overlaps the firearm, `possible_firearm_use` is reported as a
potential anomaly. An associated arm outside the angle range triggers neither
event.
This is a 2D proximity and pose heuristic: it cannot prove that a person holds
or fires the firearm or determine depth, and a bent arm can affect the estimate. Firearm
detections use the configured confidence threshold (10% in the Guns example).
Guns includes additional long-gun and rifle prompts and runs YOLO-World at
1280 pixels and YOLO-Pose at 960 pixels to improve detection of small firearms
and arm keypoints. When a firearm overlaps one person but the arm association
is uncertain, YOLO-Pose is retried at 864 pixels; the same confidence and
geometry checks still apply. This increases processing cost. Overlapping
firearm labels are deduplicated; subtype labels are model estimates and may be
incorrect.
The Guns rules use the firearm classes from `perception.json`, so adding or
removing a class in its `firearms` list also changes which detections the rules
consider firearms.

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
`suspicious_tools`, `weapons`, `firearms`, `specific_firearms`, `face_coverings`,
`doors`, and `face_covering_person_prompts`; class names are lowercase atoms.
Configured `weapons` and firearms also count as `suspicious_tools`; other
`suspicious_tools` need not count as weapons. The rules
separately define which classes and relationships are anomalous. Custom rules
must consume the emitted `object_bbox`, `person_bbox`, `face_bbox`, `area_edge`,
`pose_bbox`, `pose_keypoint` and other relevant facts, and handle
`untracked_frame`. `--frame-skip` must be 1.
To provide event reasons, custom rules can emit
`anomaly_reason(ID, Type, Reason)` or `candidate_reason(ID, Type, Reason)` in
the same answer as the corresponding event. Only explicitly supplied, specific
reasons are included in the output; events without one have no generic reason
text appended.

The annotated video is saved as `outputs/video/<video-name>_yolo.mp4` after
reasoning; confirmed and potential events are shown in red and yellow.
Its path and agent warnings are recorded in `agent.log`, not printed to the
console.
Use `--output-dir` to change the output directory. Existing files from
previous runs are not removed.

## LIME explanations

After all frames and DP-SR results have been processed, the agent reads the first
frame of each confirmed anomaly directly from the video and uses LIME to explain
the YOLO-World detection associated with the event ID. By default, each confirmed or
potential interval is reported once, when it closes, with its final range and
reasons; it is not announced immediately. Potential anomalies do not produce LIME images. The
PNG is saved in `outputs/lime/`; its filename includes the frame, category and
event number so simultaneous events do not overwrite each other. No separate
event frame or LIME JSON is saved.
The LIME progress message identifies the detection by its event ID, not a count.
The saved image path is recorded in `agent.log`, not printed to the console.
The PNG shows up to ten influential superpixels: green supports the detection
score and red opposes it; the white rectangle is the original bounding box.

LIME runs YOLO on 200 perturbed images per confirmed event, so the final
explanation phase can take considerable time even though it no longer interrupts
frame scanning. For each perturbation, its score is the highest confidence of
a detection of the same class whose box has intersection over union (IoU) of
at least 0.5 with the original box, or zero if none matches. If the event ID
does not identify a YOLO detection in that frame, or the detection is not found
again in the source frame, the agent reports that no explanation is available.
In Guns, LIME uses the same 1280-pixel YOLO-World input size as the original
firearm detection.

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
