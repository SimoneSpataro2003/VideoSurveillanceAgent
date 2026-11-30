from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from ultralytics import YOLO, YOLOWorld
from ultralytics.engine.results import Boxes, Results
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace

from ..common.text import sanitize_atom
from ..model.types import Area, PerceptionFrame, TrackAssignment
from .door import locate_door
from .explain import LimeDetectionExplainer
from .geometry import associate_face_covering, box_overlaps_area, boxes_intersect, firearm_boxes_duplicate
from .pose import PoseAnalyzer
from .video import read_source_frame, save_source_frame
from .vocabulary import ScenarioVocabulary

if TYPE_CHECKING:
    from ..logging.events import EventLogger
    from ..vlm.protocols import DoorLocator


@dataclass(frozen=True)
class _Detection:
    identifier: int | str
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


def load_experimental_areas(path: Path) -> list[Area]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = payload.get("areas") if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Areas file must contain a non-empty areas list: {path}")
    areas: list[Area] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid area {index} in {path}")
        identifier = sanitize_atom(entry.get("id", f"area_{index}"))
        area_type = sanitize_atom(entry.get("type", "generic"))
        if identifier in seen:
            raise ValueError(f"Duplicate area ID {identifier} in {path}")
        seen.add(identifier)
        vertices = entry.get("polygon")
        if not isinstance(vertices, list) or len(vertices) < 3:
            raise ValueError(f"Area {identifier} requires at least three vertices")
        points: list[tuple[float, float]] = []
        for vertex in vertices:
            if (
                not isinstance(vertex, list)
                or len(vertex) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in vertex)
            ):
                raise ValueError(f"Invalid vertex in area {identifier}")
            points.append((float(vertex[0]), float(vertex[1])))
        polygon = Polygon(points)
        if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
            raise ValueError(f"Invalid polygon in area {identifier}")
        areas.append(Area(identifier, area_type, polygon))
    return areas


class ExperimentalPerception:
    """YOLO detections serialized as per-frame geometric facts."""

    _PERSON_TRACK_BUFFER = 30
    _DETECTION_MIN_CONFIDENCE = 0.25
    _FIREARMS_INFERENCE_SIZE = 1280
    _FIREARMS_POSE_SIZE = 960
    _FIREARMS_FALLBACK_POSE_SIZE = 864

    def __init__(
        self,
        *,
        video_path: Path,
        output_path: Path,
        model_path: str,
        device: str,
        vocabulary: ScenarioVocabulary,
        areas: list[Area],
        logger: EventLogger,
        door_locator_factory: Callable[[], DoorLocator] | None,
    ) -> None:
        if video_path.resolve() == output_path.resolve():
            raise ValueError("The output cannot overwrite the input video")
        self._video_path = str(video_path)
        self._output_path = output_path
        self._vocabulary = vocabulary
        self._manual_areas = list(areas)
        self._gemini_areas: list[Area] | None = None
        self._area_mode: str | None = None
        self._area_records: list[list[Area]] = []
        self._door_locator_factory = None if areas else door_locator_factory
        self._logger = logger
        self._device = device
        self._next_frame = 0
        self._next_person_id = 1
        self._next_object_id = 1
        self._next_pose_id = 1
        self._person_track_ids: dict[int, tuple[int, int]] = {}
        self._untracked_person_warned = False
        self._ended = False
        self._closed = False
        self._scale: int | None = None
        self._frame_size: tuple[int, int] | None = None
        self._records: list[list[_Detection]] = []
        self._track_assignments: dict[tuple[int, str], str] = {}
        self._writer: cv2.VideoWriter | None = None
        self._capture = cv2.VideoCapture(self._video_path)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"OpenCV cannot open video: {video_path}")
        self._temp = tempfile.TemporaryDirectory(prefix="yolo-pose-")
        self._pose_video = Path(self._temp.name) / "pose.mp4"
        try:
            self._fps = float(self._capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(self._fps) or self._fps <= 0:
                raise RuntimeError(f"OpenCV cannot read FPS from video: {video_path}")
            self._world = YOLOWorld(model_path)
            prompts = list(dict.fromkeys(["person", *vocabulary.prompts]))
            self._world.set_classes(prompts)
            self._pose = YOLO("yolov8n-pose.pt")
            tracker_config = YAML.load(ROOT / "cfg/trackers/bytetrack.yaml")
            tracker_config["track_buffer"] = self._PERSON_TRACK_BUFFER
            self._person_tracker = BYTETracker(
                IterableSimpleNamespace(**tracker_config), frame_rate=30
            )
        except Exception:
            self.close()
            raise

    @property
    def fps(self) -> float:
        return self._fps

    def has_ended(self) -> bool:
        return self._ended

    def _new_person_id(self) -> int:
        if self._next_person_id > 2_147_483_647:
            raise OverflowError("Too many people for DP-SR integer identifiers")
        identifier = self._next_person_id
        self._next_person_id += 1
        return identifier

    def _coordinate(self, value: float) -> int:
        if not math.isfinite(value):
            raise ValueError("YOLO or area data contains a non-finite coordinate")
        assert self._scale is not None
        result = round(value * self._scale)
        if abs(result) > 4000:
            raise ValueError("Coordinate exceeds the safe integer range for ASP geometry")
        return result

    def _box_fact(self, name: str, identifier: int | str, xyxy: tuple[float, ...]) -> str:
        coordinates = ",".join(str(self._coordinate(value)) for value in xyxy)
        return f"{name}({identifier},{coordinates})"

    def _select_areas(self, frame: np.ndarray, detections: list[_Detection]) -> list[Area]:
        if not self._vocabulary.doors:
            return self._manual_areas
        doors = [
            Area(f"door_roi_{index}", "entrance_zone", box(*detection.xyxy))
            for index, detection in enumerate(
                (item for item in detections if item.class_name in self._vocabulary.doors), 1
            )
        ]
        if doors:
            self._log_area_mode("yolo", "Areas mode: YOLO door detection.")
            return doors
        if self._manual_areas:
            self._log_area_mode("manual", "YOLO did not detect a door; using the areas file.")
            return self._manual_areas
        if self._gemini_areas is not None:
            self._log_area_mode("gemini", "Areas mode: door detected by Gemini fallback.")
            return self._gemini_areas
        # Il fallback viene tentato una sola volta e la sua area è riutilizzata;
        # una porta rilevata da YOLO nei frame successivi ha comunque priorità.
        factory = self._door_locator_factory
        self._door_locator_factory = None
        if factory is None:
            raise RuntimeError(
                "YOLO did not detect a door; provide an areas file "
                "or configure Gemini for the project Burglary scenario."
            )
        polygon = locate_door(
            video_path=self._video_path,
            frame=frame,
            factory=factory,
            logger=self._logger,
            min_confidence=0.4,
        )
        if polygon is None:
            raise RuntimeError("Neither YOLO nor Gemini could confidently locate a door")
        self._gemini_areas = [Area("door_roi", "entrance_zone", polygon)]
        self._log_area_mode("gemini", "Areas mode: door detected by Gemini fallback.")
        return self._gemini_areas

    def _log_area_mode(self, mode: str, message: str) -> None:
        if self._area_mode != mode:
            self._logger.info(message, console=True)
            self._area_mode = mode

    def _area_facts(self, areas: list[Area]) -> list[str]:
        facts: list[str] = []
        for area in areas:
            vertices = [
                (self._coordinate(x), self._coordinate(y))
                for x, y in list(area.polygon.exterior.coords)[:-1]
            ]
            quantized = Polygon(vertices)
            if not quantized.is_valid or quantized.is_empty or quantized.area <= 0:
                raise ValueError(f"Area {area.area_id} is invalid at the selected coordinate precision")
            facts.append(f"area({area.area_id},{area.area_type})")
            for index, (first, second) in enumerate(zip(vertices, vertices[1:] + vertices[:1])):
                facts.append(
                    f"area_edge({area.area_id},{index},{first[0]},{first[1]},{second[0]},{second[1]})"
                )
            if area.area_type == "entrance_zone":
                x1, y1, x2, y2 = quantized.bounds
                facts.append(
                    f"door_bbox({area.area_id},{int(x1)},{int(y1)},{int(x2)},{int(y2)})"
                )
        return facts

    def _extract_detections(self, result: Results) -> list[_Detection]:
        boxes = result.boxes
        xyxys = [] if boxes is None else boxes.xyxy.cpu().tolist()
        classes = [] if boxes is None else boxes.cls.cpu().tolist()
        confidences = [] if boxes is None else boxes.conf.cpu().tolist()
        if not (len(xyxys) == len(classes) == len(confidences)):
            raise RuntimeError("YOLO-World returned inconsistent detection arrays")
        names = [sanitize_atom(result.names[int(class_id)]) for class_id in classes]
        for xyxy, confidence in zip(xyxys, confidences):
            if (
                len(xyxy) != 4
                or not all(math.isfinite(float(value)) for value in xyxy)
                or not math.isfinite(float(confidence))
            ):
                raise RuntimeError("YOLO-World returned an invalid bounding box")
            x1, y1, x2, y2 = (float(value) for value in xyxy)
            if x1 >= x2 or y1 >= y2:
                raise RuntimeError("YOLO-World returned an empty bounding box")

        selected = []
        for index, (name, confidence) in enumerate(zip(names, confidences)):
            if (
                name in self._vocabulary.firearms
                and self._vocabulary.firearm_min_confidence is not None
            ):
                if confidence >= self._vocabulary.firearm_min_confidence:
                    selected.append(index)
                continue

            if name in self._vocabulary.face_coverings:
                minimum_confidence = self._vocabulary.face_covering_min_confidence
            else:
                minimum_confidence = self._DETECTION_MIN_CONFIDENCE
            if confidence > minimum_confidence:
                selected.append(index)
        if self._vocabulary.firearms_only:
            kept: list[int] = []
            for index in sorted(selected, key=lambda i: -confidences[i]):
                if names[index] in self._vocabulary.firearms and any(
                    names[other] in self._vocabulary.firearms
                    and firearm_boxes_duplicate(xyxys[index], xyxys[other])
                    for other in kept
                ):
                    continue
                kept.append(index)
            selected = sorted(kept)
        xyxys = [xyxys[index] for index in selected]
        classes = [classes[index] for index in selected]
        confidences = [confidences[index] for index in selected]
        names = [names[index] for index in selected]

        person_indices = [
            i for i, name in enumerate(names)
            if (name == "person" or self._vocabulary.face_covering_for_person_prompt(name) is not None)
            and confidences[i] >= self._person_tracker.args.track_high_thresh
        ]
        # ByteTrack riceve solo persone; gli indici restituiti si riferiscono
        # a questa lista filtrata, non a tutte le rilevazioni YOLO.
        rows = np.asarray([
            [*xyxys[i], confidences[i], classes[i]] for i in person_indices
        ], dtype=np.float32).reshape(-1, 6)
        assert self._frame_size is not None
        width, height = self._frame_size
        tracks = self._person_tracker.update(Boxes(rows, (height, width)))
        self._person_track_ids = {
            tracker_id: (identifier, last_seen)
            for tracker_id, (identifier, last_seen) in self._person_track_ids.items()
            if self._next_frame - last_seen <= self._PERSON_TRACK_BUFFER + 1
        }
        tracked_indices: dict[int, int] = {}
        seen_tracker_ids: set[int] = set()
        for track in tracks:
            tracker_id, index = int(track[4]), int(track[-1])
            if (
                not 0 <= index < len(person_indices)
                or index in tracked_indices
                or tracker_id in seen_tracker_ids
            ):
                raise RuntimeError("YOLO tracker returned invalid detection associations")
            seen_tracker_ids.add(tracker_id)
            person_identifier, _ = self._person_track_ids.get(tracker_id, (0, 0))
            if not person_identifier:
                person_identifier = self._new_person_id()
            self._person_track_ids[tracker_id] = (person_identifier, self._next_frame)
            tracked_indices[index] = person_identifier
        person_ids = {
            person_indices[index]: identifier
            for index, identifier in tracked_indices.items()
        }

        detections = []
        for index, (xyxy, name, confidence) in enumerate(zip(xyxys, names, confidences)):
            is_person = (
                name == "person"
                or self._vocabulary.face_covering_for_person_prompt(name) is not None
            )
            identifier: int | str
            if is_person:
                person_id = person_ids.get(index)
                if person_id is None:
                    # Una rilevazione non confermata non eredita un ID stabile.
                    person_id = self._new_person_id()
                identifier = person_id
                if index not in person_ids and not self._untracked_person_warned:
                    self._logger.warning(
                        "Some person detections have no confirmed YOLO track; "
                        "their IDs are frame-local until tracking is confirmed.",
                        console=True,
                    )
                    self._untracked_person_warned = True
            else:
                identifier = f"object_{self._next_object_id}"
                self._next_object_id += 1
            detections.append(
                _Detection(
                    identifier,
                    name,
                    float(confidence),
                    tuple(float(value) for value in xyxy),
                )
            )

        person_boxes = self._person_boxes(detections)
        for index, detection in enumerate(detections):
            if detection.class_name not in self._vocabulary.face_coverings:
                continue
            person_id = associate_face_covering(detection.xyxy, person_boxes)
            if person_id is not None:
                detections[index] = _Detection(
                    f"face_{person_id}",
                    detection.class_name,
                    detection.confidence,
                    detection.xyxy,
                )
        return detections

    def _person_boxes(
        self, detections: list[_Detection]
    ) -> list[tuple[int | str, tuple[float, float, float, float]]]:
        return [
            (detection.identifier, detection.xyxy)
            for detection in detections
            if detection.class_name not in self._vocabulary.doors
            and detection.class_name not in self._vocabulary.face_coverings
            and (
                detection.class_name == "person"
                or self._vocabulary.face_covering_for_person_prompt(detection.class_name) is not None
            )
        ]

    def _detection_facts(self, detections: list[_Detection], areas: list[Area]) -> list[str]:
        facts: list[str] = []
        for class_name in sorted(self._vocabulary.suspicious_tools):
            facts.append(f"suspicious_tool_class({class_name})")
        for class_name in sorted(self._vocabulary.weapons):
            facts.append(f"weapon_class({class_name})")
        for class_name in sorted(self._vocabulary.firearms):
            facts.append(f"firearm_class({class_name})")
        for class_name in sorted(self._vocabulary.face_coverings):
            facts.append(f"face_covering_class({class_name})")
        for class_name in sorted(self._vocabulary.suspicious_postures):
            facts.append(f"suspicious_posture_class({class_name})")
        facts.append(f"prolonged_posture_frames({self._vocabulary.prolonged_posture_frames})")
        facts.append(f"posture_gap_frames({self._vocabulary.posture_gap_frames})")
        facts.append(f"prolonged_face_covering_frames({self._vocabulary.prolonged_face_covering_frames})")
        facts.append(f"face_covering_gap_frames({self._vocabulary.face_covering_gap_frames})")
        person_boxes = self._person_boxes(detections)
        tool_boxes: list[tuple[int | str, tuple[float, float, float, float]]] = []
        face_detections: list[tuple[int | str, str, tuple[float, float, float, float]]] = []
        for detection in detections:
            identifier, name, xyxy = detection.identifier, detection.class_name, detection.xyxy
            if name in self._vocabulary.doors:
                continue
            covering = self._vocabulary.face_covering_for_person_prompt(name)
            if name in self._vocabulary.face_coverings:
                face_detections.append((identifier, name, xyxy))
                continue
            if covering is not None:
                name = "person"
                facts.append(f"prompt_covering({identifier},{covering})")
            x1, y1, x2, y2 = xyxy
            facts.append(f"object({identifier},{name},{round((x1+x2)/2)},{round((y1+y2)/2)})")
            facts.append(self._box_fact("object_bbox", identifier, xyxy))
            if name == "person":
                facts.append(self._box_fact("person_bbox", identifier, xyxy))
            if name in self._vocabulary.suspicious_tools:
                facts.append(f"threat_object({identifier})")
                tool_boxes.append((identifier, xyxy))

        entrance_areas = [area for area in areas if area.area_type == "entrance_zone"]
        for person_id, person_box in person_boxes:
            for area in entrance_areas:
                if box_overlaps_area(area.polygon, person_box):
                    facts.append(f"person_at_entrance({person_id},{area.area_id})")
            for tool_id, tool_box in tool_boxes:
                if boxes_intersect(person_box, tool_box):
                    facts.append(f"person_tool_overlap({person_id},{tool_id})")
                    for area in entrance_areas:
                        if (
                            box_overlaps_area(area.polygon, person_box)
                            and box_overlaps_area(area.polygon, tool_box)
                        ):
                            facts.append(f"tool_at_entrance({tool_id},{area.area_id})")
                            facts.append(f"person_with_tool_at_door({person_id})")
        for face_id, face_class, face_box in face_detections:
            person_id = associate_face_covering(face_box, person_boxes)
            face_identifier = f"face_{person_id}" if person_id is not None else face_id
            coords = ",".join(str(self._coordinate(value)) for value in face_box)
            facts.append(f"face_bbox({face_identifier},{face_class},{coords})")
            if person_id is not None:
                facts.append(f"person_face_covering({person_id},{face_class})")
        return facts

    def _pose_facts(
        self,
        result: Results,
        detections: list[_Detection],
        areas: list[Area],
    ) -> list[str]:
        keypoints = result.keypoints
        boxes = result.boxes
        entrance_areas = [area for area in areas if area.area_type == "entrance_zone"]
        person_detections = [
            (detection.identifier, detection.xyxy)
            for detection in detections
            if detection.class_name == "person"
        ]
        if keypoints is None and boxes is not None and len(boxes) > 0:
            raise RuntimeError("YOLO-Pose returned boxes without keypoints")
        if keypoints is None or len(keypoints) == 0:
            # L'assenza di posa è distinta da una postura osservata come normale.
            return [
                f"has_posture({person_id},unknown)"
                for person_id, person_box in person_detections
                if any(box_overlaps_area(area.polygon, person_box) for area in entrance_areas)
            ]
        if boxes is None:
            raise RuntimeError("YOLO-Pose returned keypoints without bounding boxes")
        xyxys = boxes.xyxy.cpu().tolist()
        points = keypoints.xy.cpu().numpy()
        confidences = None if keypoints.conf is None else keypoints.conf.cpu().numpy()
        if len(xyxys) != len(points) or (confidences is not None and len(confidences) != len(points)):
            raise RuntimeError("YOLO-Pose returned inconsistent detection arrays")
        facts: list[str] = []
        matched_person_ids: set[int | str] = set()
        for index, (xyxy, pose_points) in enumerate(zip(xyxys, points)):
            identifier = f"pose_{self._next_pose_id}"
            self._next_pose_id += 1
            facts.append(self._box_fact("pose_bbox", identifier, tuple(xyxy)))
            for joint in (5, 6, 11, 12, 13, 14, 15, 16):
                if joint >= len(pose_points):
                    continue
                if (
                    confidences is not None
                    and joint < len(confidences[index])
                    and not math.isfinite(float(confidences[index][joint]))
                ):
                    raise RuntimeError("YOLO-Pose returned a non-finite keypoint confidence")
                if confidences is not None and (
                    joint >= len(confidences[index]) or confidences[index][joint] < 0.5
                ):
                    continue
                x, y = pose_points[joint]
                assert self._frame_size is not None
                width, height = self._frame_size
                if not (0 <= x <= width and 0 <= y <= height):
                    raise RuntimeError("YOLO-Pose returned a keypoint outside the source frame")
                facts.append(
                    f"pose_keypoint({identifier},{joint},"
                    f"{self._coordinate(float(x))},{self._coordinate(float(y))})"
                )
            pose_confidence = confidences[index] if confidences is not None else None
            posture = PoseAnalyzer.estimate_posture(pose_points, pose_confidence)
            for person_id, person_box in person_detections:
                matched = PoseAnalyzer.match_person(
                    person_box,
                    [pose_points],
                    [pose_confidence] if pose_confidence is not None else None,
                )
                if matched is not None:
                    matched_person_ids.add(person_id)
                    facts.append(f"has_posture({person_id},{posture})")
                    for area in entrance_areas:
                        if (
                            box_overlaps_area(area.polygon, person_box)
                            and PoseAnalyzer.has_extended_ankle_in_area(
                                pose_points,
                                pose_confidence,
                                tuple(area.polygon.bounds),
                            )
                        ):
                            facts.append(f"kicking_at_door({person_id})")
        for person_id, person_box in person_detections:
            if (
                person_id not in matched_person_ids
                and any(box_overlaps_area(area.polygon, person_box) for area in entrance_areas)
            ):
                facts.append(f"has_posture({person_id},unknown)")
        return facts

    def _firearm_pose_facts(
        self, result: Results, detections: list[_Detection]
    ) -> list[str]:
        if not self._vocabulary.firearms_only:
            return []
        persons = self._person_boxes(detections)
        keypoints = result.keypoints
        points = [] if keypoints is None else keypoints.xy.cpu().numpy()
        confidences = (
            None if keypoints is None or keypoints.conf is None
            else keypoints.conf.cpu().numpy()
        )
        if confidences is not None and len(points) != len(confidences):
            raise RuntimeError("YOLO-Pose returned inconsistent detection arrays")
        facts: list[str] = []
        for firearm in detections:
            if firearm.class_name not in self._vocabulary.firearms:
                continue
            overlapping = [
                (person_id, person_box)
                for person_id, person_box in persons
                if boxes_intersect(person_box, firearm.xyxy)
            ]
            association = None
            if len(overlapping) == 1 and confidences is not None:
                # Conferma l'associazione solo se arma, persona e posa sono
                # univoche; nei casi ambigui resta un candidato non risolto.
                person_id, person_box = overlapping[0]
                matching_poses = [
                    index for index, pose_points in enumerate(points)
                    if PoseAnalyzer.match_person(
                        person_box, [pose_points], [confidences[index]]
                    ) is not None
                ]
                if len(matching_poses) == 1:
                    index = matching_poses[0]
                    matching_person_count = sum(
                        PoseAnalyzer.match_person(
                            other_box, [points[index]], [confidences[index]]
                        ) is not None
                        for _, other_box in persons
                    )
                    if matching_person_count == 1:
                        association = PoseAnalyzer.firearm_arm(
                            firearm.xyxy, points[index], confidences[index]
                        )
                    if association is not None and association[1]:
                        if association[0] == "both":
                            facts.append(
                                f"firearm_both_arms_perpendicular({firearm.identifier},{person_id})"
                            )
                        else:
                            facts.append(
                                f"firearm_held_perpendicular({firearm.identifier},{person_id},{association[0]})"
                            )
            if association is None:
                facts.append(f"firearm_arm_unresolved({firearm.identifier})")
        return facts

    def next_frame(self) -> PerceptionFrame:
        if self._ended:
            raise StopIteration
        ok, frame = self._capture.read()
        if not ok:
            self._ended = True
            if not self._records:
                raise RuntimeError(f"OpenCV cannot read any frames from video: {self._video_path}")
            raise StopIteration
        if self._scale is None:
            values = [frame.shape[0], frame.shape[1]]
            values.extend(abs(value) for area in self._manual_areas for value in area.polygon.bounds)
            maximum = max(values)
            if maximum > 4000:
                raise ValueError("ASP geometry supports coordinates up to 4000 pixels")
            # Raddoppia le coordinate quando possibile per conservare i mezzi
            # pixel restando nel limite intero usato dalla geometria ASP.
            self._scale = 2 if maximum <= 2000 else 1
            self._frame_size = (frame.shape[1], frame.shape[0])
            self._logger.warning(
                f"ASP geometry uses a coordinate step of {1 / self._scale:g} pixel; "
                "person IDs use YOLO tracking; other detection IDs are frame-local.",
                console=True,
            )
        elif self._frame_size != (frame.shape[1], frame.shape[0]):
            raise RuntimeError("Video frame dimensions changed during processing")
        world_confidence = min(
            self._DETECTION_MIN_CONFIDENCE, self._vocabulary.face_covering_min_confidence
        )
        if self._vocabulary.firearms and self._vocabulary.firearm_min_confidence is not None:
            world_confidence = min(world_confidence, self._vocabulary.firearm_min_confidence)
        world_options = (
            {"imgsz": self._FIREARMS_INFERENCE_SIZE}
            if self._vocabulary.firearms_only else {}
        )
        world_result = self._world.predict(
            frame, conf=world_confidence, device=self._device, verbose=False, **world_options
        )[0]
        pose_options = {"imgsz": self._FIREARMS_POSE_SIZE} if self._vocabulary.firearms_only else {}
        pose_result = self._pose.predict(
            frame, conf=0.25, device=self._device, verbose=False, **pose_options
        )[0]
        detections = self._extract_detections(world_result)
        areas = self._select_areas(frame, detections)
        # I fatti geometrici e di posa passano al ragionatore tramite PerceptionFrame.
        facts = ["untracked_frame", f"coordinate_scale({self._scale})"]
        facts.extend(self._area_facts(areas))
        facts.extend(self._detection_facts(detections, areas))
        facts.extend(self._pose_facts(pose_result, detections, areas))
        firearm_facts = self._firearm_pose_facts(pose_result, detections)
        person_boxes = self._person_boxes(detections)
        unresolved = [
            detection for detection in detections
            if f"firearm_arm_unresolved({detection.identifier})" in firearm_facts
            and sum(boxes_intersect(person_box, detection.xyxy) for _, person_box in person_boxes) == 1
        ]
        if unresolved:
            # Riprova la posa a risoluzione maggiore solo per armi associate
            # a una sola persona ma prive di una relazione affidabile col braccio.
            fallback_pose = self._pose.predict(
                frame, conf=0.25, device=self._device, verbose=False,
                imgsz=self._FIREARMS_FALLBACK_POSE_SIZE,
            )[0]
            fallback_facts = self._firearm_pose_facts(fallback_pose, detections)
            for detection in unresolved:
                prefixes = (
                    f"firearm_held_perpendicular({detection.identifier},",
                    f"firearm_both_arms_perpendicular({detection.identifier},",
                )
                resolved = [fact for fact in fallback_facts if fact.startswith(prefixes)]
                if resolved:
                    firearm_facts.remove(f"firearm_arm_unresolved({detection.identifier})")
                    firearm_facts.extend(resolved)
        facts.extend(firearm_facts)

        annotated = pose_result.plot(img=frame.copy(), boxes=False, labels=False)
        if self._writer is None:
            height, width = annotated.shape[:2]
            self._writer = cv2.VideoWriter(
                str(self._pose_video), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (width, height)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Cannot create intermediate video: {self._pose_video}")
        self._writer.write(annotated)
        self._records.append(detections)
        self._area_records.append(areas)
        frame_id = self._next_frame
        self._next_frame += 1
        detected_by_class: dict[str, list[int | str]] = {}
        for detection in detections:
            detected_by_class.setdefault(detection.class_name, []).append(detection.identifier)
        self._logger.perception_progress(frame_id, detected_by_class)
        return PerceptionFrame(frame_id, tuple(facts))

    def save_frame(self, *, frame_id: int, output_path: str) -> None:
        save_source_frame(video_path=self._video_path, frame_id=frame_id, output_path=output_path)

    def explain_event(
        self, frame_id: int, detection_id: str, output_path: Path
    ) -> bool:
        if frame_id < 0 or frame_id >= len(self._records):
            raise ValueError(f"Unknown frame for LIME explanation: {frame_id}")
        detection = next(
            (
                item for item in self._records[frame_id]
                if self._track_assignments.get((frame_id, str(item.identifier)), str(item.identifier))
                == detection_id
            ),
            None,
        )
        if detection is None:
            return False
        frame = read_source_frame(video_path=self._video_path, frame_id=frame_id)
        if self._vocabulary.firearms_only:
            explainer = LimeDetectionExplainer(
                self._world, self._device, image_size=self._FIREARMS_INFERENCE_SIZE
            )
        else:
            explainer = LimeDetectionExplainer(self._world, self._device)
        return explainer.explain(frame, detection, output_path)

    def record_track_assignments(self, assignments: tuple[TrackAssignment, ...]) -> None:
        for assignment in assignments:
            if assignment.frame_id < 0 or assignment.frame_id >= len(self._records):
                raise ValueError(f"Unknown frame in track assignment: {assignment.frame_id}")
            if not any(
                str(detection.identifier) == assignment.detection_id
                for detection in self._records[assignment.frame_id]
            ):
                raise ValueError(f"Unknown detection in track assignment: {assignment.detection_id}")
            key = (assignment.frame_id, assignment.detection_id)
            existing = self._track_assignments.get(key)
            if existing is not None and existing != assignment.track_id:
                raise ValueError(f"Conflicting track assignments for detection {assignment.detection_id}")
            self._track_assignments[key] = assignment.track_id

    def write_debug_video(
        self, confirmed_frames: dict[str, set[int]], potential_frames: dict[str, set[int]],
        thief_frames: dict[str, set[int]] | None = None,
    ) -> Path:
        if self._writer is None:
            raise RuntimeError("No frames were processed")
        # Il video intermedio contiene gli scheletri; i colori definitivi
        # richiedono i risultati DP-SR e vengono aggiunti in un secondo passaggio.
        self._writer.release()
        self._writer = None
        capture = cv2.VideoCapture(str(self._pose_video))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot reopen intermediate video: {self._pose_video}")
        writer: cv2.VideoWriter | None = None
        try:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            for frame_id, detections in enumerate(self._records):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read intermediate video frame {frame_id}")
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(self._output_path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot create output video: {self._output_path}")
                for area in self._area_records[frame_id]:
                    points = np.rint(np.asarray(area.polygon.exterior.coords)).astype(np.int32)
                    cv2.polylines(frame, [points], True, (0, 255, 0), 2)
                person_boxes = self._person_boxes(detections)
                for detection in detections:
                    detection_id = str(detection.identifier)
                    key = self._track_assignments.get((frame_id, detection_id), detection_id)
                    person_key = None
                    if detection.class_name in self._vocabulary.face_coverings:
                        person_id = associate_face_covering(detection.xyxy, person_boxes)
                        if person_id is None:
                            label = f"{detection.class_name} persona=non_associata"
                        else:
                            person_key = self._track_assignments.get(
                                (frame_id, str(person_id)), str(person_id)
                            )
                            label = f"{detection.class_name} persona={person_key}"
                    else:
                        label = f"{detection.class_name} id={key}"
                    if frame_id in confirmed_frames.get(key, set()) or (
                        person_key is not None
                        and thief_frames is not None
                        and frame_id in thief_frames.get(person_key, set())
                    ):
                        color = (0, 0, 255)
                    elif frame_id in potential_frames.get(key, set()):
                        color = (0, 165, 255)
                    else:
                        color = (255, 180, 0)
                    x1, y1, x2, y2 = (round(value) for value in detection.xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame, f"{label} {detection.confidence:.2f}",
                        (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
                    )
                writer.write(frame)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        self._logger.info(f"Annotated video: {self._output_path}")
        return self._output_path

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._capture.release()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._temp.cleanup()
