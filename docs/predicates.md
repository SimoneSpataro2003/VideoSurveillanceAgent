# Predicate Reference

This document defines the predicates used in the neuro-symbolic pipeline.

The predicates are divided into:
- input predicates (produced by the perception module)
- output predicates (defined by the user through ASP rules)

## Time semantics

In this implementation, DP-SR timepoints correspond to sequential video frame
numbers, assigned by the agent starting from `0`. At each reasoning step, `@now`
denotes the current frame number.

When an output predicate contains temporal arguments, `T` denotes the frame
number in which the anomaly or candidate anomaly occurs, while `T1` and `T2`
denote the inclusive bounds of a frame interval.

## Input predicates

These predicates are generated automatically at each reasoning step.

### `object(ID, Class, X, Y)`
Represents a detected object in the given frame.

- `ID`: identifier assigned by perception for the current video
- `Class`: predicted object class
- `X`, `Y`: coordinates of the center of the bounding box

The coordinate system follows the standard image convention:
- origin at the top-left corner
- X increases from left to right
- Y increases from top to bottom

### `person_bbox(PersonID, X1, Y1, X2, Y2)`

Represents the bounding box of a detected person in image coordinates.
Coordinates are integer thousandths of a pixel so the reasoning engine can
compare box edges without rounding fractional detector coordinates to pixels.

### `person_at_entrance(PersonID, AreaID)`

Associates a person with an overlapping entrance area. Python emits this fact
from the area polygon; Burglary rules can also derive it from bounding boxes.

### `door_bbox(AreaID, X1, Y1, X2, Y2)`

Represents the axis-aligned bounding box of an entrance area in image
coordinates, also encoded as integer thousandths of a pixel. Scenario rules
can use these coordinates with `person_bbox/5` to derive whether a person
overlaps the entrance.

Person IDs start at `1` for each video and are assigned sequentially, independently
of other detections and poses. Other detection IDs use the `object_` prefix and
pose IDs use the `pose_` prefix, preventing collisions. Person IDs follow the
YOLO tracker when a track is confirmed; unconfirmed detections receive frame-local
IDs. A lost track may receive a new ID.

---

### `wearing_face_covering(PersonID, Class)`

Represents a detected face covering associated with a person.

- `PersonID`: normalized identifier of the person
- `Class`: detected covering class, such as `mask`, `helmet`, or `hood`

The perception module emits this predicate only when a covering detection is
associated with a detected person. Object-only detections must fall within the
upper region of the person's box; semantic detections such as "person wearing a
hood" are matched to the overlapping person box. The covering is represented by
the person's box in diagnostic video, not by an additional overlapping object
box. A semantic person detection that is mostly contained in a much larger
detected person box is discarded as a fragment rather than treated as evidence
of a face covering.

---

### `person_face_covering(PersonID, Class)`

The current perception pipeline emits this fact when a detected face covering
is associated with the closest compatible person's estimated head region.
Burglary combines it with `person_at_entrance` and counts elapsed frames per
person ID; the covering's frame-local object ID is not used for the count.
The geometric association is an approximation, not proof that the face is covered.

---

### `face_bbox(FaceID, Class, X1, Y1, X2, Y2)`

Represents a detected face-covering bounding box. When associated with a person,
`FaceID` follows that person's stable tracking ID within the video
(`face_<PersonID>`); otherwise the frame-local detection ID is used. Rules
should use the class and coordinates for geometry rather than treating an
unassociated detection ID as a track.

---

### `person_tool_overlap(PersonID, ToolID)`

Represents a positive-area intersection between a person's bounding box and a
detected weapon, firearm or configured suspicious tool. Even a small overlap
is reported.

---

### `firearm_class(Class)`

Perception emits this fact for each firearm class in the scenario's
configuration. Guns and Robbery use it without maintaining separate class lists.

### `weapon_class(Class)`

Perception emits this fact for each class in the `weapons` configuration.
Robbery also derives it for configured firearm classes. Suspicious-tool
classes are configured separately and are not used by the Robbery rules.

---

### `firearm_held_perpendicular(FirearmID, PersonID, Side)`

In the firearms-only pipeline, a firearm box overlaps exactly one person and a
uniquely matched pose places exactly one visible wrist near the box. `Side` is
`left` or `right`. The corresponding shoulder-to-wrist vector is 90 degrees
to the shoulder-to-hip-midpoint torso vector, within 30 degrees. This is a 2D
estimate, not proof of a grip.

### `firearm_both_arms_perpendicular(FirearmID, PersonID)`

A firearm box overlaps exactly one person and a uniquely associated pose has
both wrists near the firearm and both shoulder-to-wrist vectors perpendicular
to the torso, within 30 degrees. It is emitted when a unique holding wrist
cannot be identified; it does not prove that the firearm is being held.

### `firearm_arm_unresolved(FirearmID)`

The firearm cannot be unambiguously associated with a person and holding arm,
including when no person overlaps it or the required pose keypoints are missing.
No such fact is emitted for a confidently associated arm outside the angle range.

---

### `area(AreaID, AreaType)`
Represents a semantic region defined by the user.

- `AreaID`: unique identifier of the region
- `AreaType`: semantic label

Examples of area types include:
- `sidewalk`
- `bikelane`
- `doorway`

This predicate is provided only if the user defines regions.

---

### `in_area(AreaID, ObjectID)`

Represents the spatial relation between an object and a region.
This fact is emitted by the legacy perception pipeline; the current pipeline
uses `person_at_entrance` and area geometry instead.

- `AreaID`: region identifier
- `ObjectID`: object identifier

Semantics:
for persons and detected objects, the object is considered in the region if its **bounding box overlaps the region** with a positive area, even slightly.

---

## Output predicates

These predicates are not provided as input.
They must be **derived through user-defined ASP rules**.

---

### `has_posture(PersonID, Posture)`

In the official pipeline, Burglary rules derive this predicate from YOLO-Pose
keypoints and pose-to-person box matching. A person at the entrance without a
matched pose is also assigned `unknown`.

- `Posture`: `upright`, `leaning_forward` (2D torso tilt from 30 to less than 75 degrees), `crouched`, `lying` (tilt of at least 75 degrees or an inverted torso), `unknown`

---

### `anomaly(ID, AnomalyType, T)`

Represents a **single-frame confirmed anomaly**.

- `ID`: identifier of the involved entity
- `AnomalyType`: label of the anomaly
- `T`: frame number at which the anomaly occurs. Use `@now` to refer to the current frame.

Use this predicate when the anomaly can be fully determined using symbolic reasoning alone.

---

### `anomaly(ID, AnomalyType, T1, T2)`

Represents a **temporal confirmed anomaly** over an interval.

- `ID`: identifier of the involved entity
- `AnomalyType`: label of the anomaly
- `T1`: first frame number of the interval
- `T2`: last frame number of the interval, with `T1 <= T2`

Use this predicate when the confirmed anomaly depends on temporal behavior and does not require VLM-based validation.

---

### `candidate_anomaly(ID, AnomalyType, T)`

Represents a **single-frame candidate anomaly**.

- `ID`: identifier of the involved entity
- `AnomalyType`: label of the candidate anomaly
- `T`: frame number. Use `@now` to refer to the current frame.

Use this predicate when:
- the situation may be anomalous
- symbolic reasoning is not sufficient to confirm it

The candidate is reported as a potential anomaly; it is not classified by a VLM.

---

### `candidate_anomaly(ID, AnomalyType, T1, T2)`

Represents a **temporal candidate anomaly** over an interval.

- `ID`: identifier of the involved entity
- `AnomalyType`: label of the candidate anomaly
- `T1`: first frame number of the interval
- `T2`: last frame number of the interval, with `T1 <= T2`

Use this predicate when the anomaly depends on temporal behavior.

The candidate is reported as a potential anomaly; it is not classified by a VLM.

### `candidate_description(AnomalyType, Description)`

Associates a candidate type with its natural-language description. The parser
requires this description for each candidate using the forms above. The
included Burglary, Guns and Robbery rules also emit the temporary
`candidate_context(AnomalyType, Description)` when a candidate exists, so
the description accompanies the candidate in DP-SR's output. Either predicate
is accepted by the parser; conflicting descriptions for the same type are
rejected.

For compatibility, the parser also accepts the legacy forms
`candidate_anomaly(ID, AnomalyType, Description, T)` and
`candidate_anomaly(ID, AnomalyType, Description, T1, T2)`. These embed the
description directly and do not require a separate description fact.

### `anomaly_reason(ID, AnomalyType, Reason)` and `candidate_reason(ID, AnomalyType, Reason)`

Optional output facts attach symbolic reasons to confirmed anomalies and
candidates, respectively. Reasons are associated by ID and type; they do not
change the classification on their own.

---

## Meaning of `ID`

The first argument of `anomaly/3`, `anomaly/4`, `candidate_anomaly/3`, `candidate_anomaly/4`, and
`candidate_anomaly/5` identifies the entity involved in the anomaly.

In most examples, anomalies are expressed with respect to detected objects.
Therefore, this argument is often an object identifier coming from `object/4`.

However, its semantics is intentionally left to the user-defined rules. It can
refer to any entity that is meaningful for the program, such as an object, an area, or a frame. For instance,
a frame-level anomaly may use an identifier such as `frame` to indicate that the
anomaly concerns the frame as a whole rather than a specific tracked object.
