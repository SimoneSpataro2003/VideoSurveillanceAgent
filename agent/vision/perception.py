from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import json
from pathlib import Path
import shutil
import sys
from typing import TYPE_CHECKING

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from ultralytics import YOLO, YOLOWorld

from ..common.text import sanitize_atom
from ..model.types import Area, PerceptionFrame

if TYPE_CHECKING:
    from ..logging.events import EventLogger
    from ..vlm.protocols import DoorLocator


class Perception:
    _POSE_MIN_CONFIDENCE = 0.35
    _POSE_MIN_BOX_AREA = 32 * 32
    _INFERENCE_SIZES = (640, 960, 1280)
    _CONFIDENCE_THRESHOLDS = {
        640: (0.06, 0.003, 0.04),
        960: (0.07, 0.015, 0.05),
        1280: (0.08, 0.015, 0.05),
    }
    _FIREARM_CLASSES = {
        "weapon",
        "gun",
        "pistol",
        "handgun",
        "firearm",
        "revolver",
        "shotgun",
        "rifle",
    }
    _NON_FIREARM_SUSPICIOUS_TOOL_CLASSES = frozenset(
        {
            "baseball_bat",
            "crowbar",
            "knife",
            "bag",
            "backpack",
            "handbag",
            "purse",
            "suitcase",
            "luggage",
            "duffel_bag",
            "sports_bag",
            "gym_bag",
            "travel_bag",
            "tote_bag",
            "shoulder_bag",
            "messenger_bag",
            "briefcase",
            "shopping_bag",
            "waist_bag",
            "fanny_pack",
        }
    )
    _SUSPICIOUS_TOOL_CLASSES = _FIREARM_CLASSES | _NON_FIREARM_SUSPICIOUS_TOOL_CLASSES
    _SPECIFIC_FIREARM_CLASSES = frozenset({"pistol", "handgun", "revolver", "shotgun", "rifle"})
    _FACE_COVERING_PERSON_MIN_CONFIDENCE = 0.08
    _FACE_COVERING_CLASSES = frozenset(
        {
            "mask",
            "face_mask",
            "balaclava",
            "ski_mask",
            "helmet",
            "motorcycle_helmet",
            "hood",
        }
    )
    _FACE_COVERING_PERSON_PROMPTS = (
        ("hooded person", "hood"),
        ("person wearing a hood", "hood"),
        ("person wearing a mask", "mask"),
        ("person wearing a face mask", "face_mask"),
        ("person wearing a balaclava", "balaclava"),
        ("person wearing a ski mask", "ski_mask"),
        ("person wearing a helmet", "helmet"),
        ("person with face covered", "face_covering"),
    )
    _TRACKER_CONFIG_PATH = Path(__file__).with_name("botsort_resolution_aware.yaml")
    _DARK_BORDER_THRESHOLD = 20
    _DARK_BORDER_RATIO = 0.995
    _MIN_BORDER_RATIO = 0.02
    _MAX_BORDER_RATIO = 0.25
    _VLM_DOOR_MIN_CONFIDENCE = 0.4

    def __init__(
        self,
        video_path: str,
        model_path: str,
        yolo_device: str | None = None,
        areas: list[Area] | None = None,
        logger: EventLogger | None = None,
        door_locator_factory: Callable[[], DoorLocator] | None = None,
        door_detection_enabled: bool = False,
        frame_skip: int = 1,
        debug_video_path: str | Path | None = None,
    ) -> None:
        if frame_skip < 1:
            raise ValueError("Frame skip must be at least 1")

        self._manual_areas = list(areas) if areas else []
        self._last_known_door_polygons: list[Polygon] = []
        self._logged_dynamic_area_mode = False
        self._logger = logger
        self._door_detection_enabled = door_detection_enabled
        self._door_locator_factory = (
            None
            if self._manual_areas or not self._door_detection_enabled
            else door_locator_factory
        )
        self._door_fallback_configured = self._door_locator_factory is not None
        self._door_fallback_attempted = False
        self._debug_video_path = (
            None if debug_video_path is None else Path(debug_video_path)
        )
        self._debug_video_writer: cv2.VideoWriter | None = None
        self._frame_skip = frame_skip
        self._cached_facts: tuple[str, ...] | None = None
        self._cached_debug_detections: tuple[
            list[list[float]],
            list[float],
            list[float],
            list[int | float],
        ] | None = None
        self._last_active_areas: list[Area] = []
        self._current_frame: np.ndarray | None = None

        self._capture = cv2.VideoCapture(video_path)
        if not self._capture.isOpened():
            raise RuntimeError(f"OpenCV cannot open video: {video_path}")

        fps = self._capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            self._capture.release()
            raise RuntimeError(f"OpenCV cannot read FPS from video: {video_path}")

        # 1. Modello Open-Vocabulary YOLO-World
        if "world" in model_path.lower():
            self._model = YOLOWorld(model_path)
        else:
            self._model = YOLOWorld("yolov8s-worldv2.pt")

        # Prompt essenziali (snelliti per accelerare il Text Encoder)
        self._door_prompts = ["door", "entrance", "front door", "doorway"]
        self._threat_prompts = [
            "baseball bat",
            "crowbar",
            "knife",
            "bag",
            "backpack",
            "handbag",
            "purse",
            "suitcase",
            "luggage",
            "duffel bag",
            "sports bag",
            "gym bag",
            "travel bag",
            "tote bag",
            "shoulder bag",
            "messenger bag",
            "briefcase",
            "shopping bag",
            "waist bag",
            "fanny pack",
            "weapon",
            "mask",
            "face mask",
            "balaclava",
            "ski mask",
            "helmet",
            "motorcycle helmet",
            "hood",
        ]
        self._face_covering_person_prompts = [
            prompt for prompt, _ in self._FACE_COVERING_PERSON_PROMPTS
        ]
        self._firearm_prompts = [
            "gun",
            "pistol",
            "handgun",
            "revolver",
            "shotgun",
            "rifle",
        ]

        prompts = (
            ["person"]
            + self._threat_prompts
            + self._face_covering_person_prompts
            + self._firearm_prompts
        )
        if self._door_detection_enabled:
            prompts += self._door_prompts
        self._model.set_classes(prompts)
        self._class_names = getattr(self._model, "names", {})
        self._raw_detection_candidates: list[tuple[list[float], int, float]] = []
        self._entity_tracks: dict[
            int,
            tuple[str, list[float], int],
        ] = {}
        self._tracker_entity_ids: dict[tuple[str, str], tuple[int, int]] = {}
        self._next_entity_id = 1
        self._model.add_callback(
            "on_predict_postprocess_end",
            self._capture_raw_detection_candidates,
        )

        # 2. Modello YOLO-Pose (Inizializzazione Lazy per velocizzare l'avvio)
        self._pose_model: YOLO | None = None
        self._pose_model_path = "yolov8n-pose.pt"

        self._fps = float(fps)
        requested_device = "" if yolo_device is None else yolo_device.strip()
        if requested_device.lower() == "auto" or not requested_device:
            try:
                import torch

                self._yolo_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self._yolo_device = "cpu"
        else:
            self._yolo_device = requested_device
            if requested_device.lower().startswith("cuda"):
                try:
                    import torch

                    if not torch.cuda.is_available():
                        self._yolo_device = "cpu"
                        if self._logger is not None:
                            self._logger.warning(
                                "CUDA was requested but is unavailable; using CPU.",
                                console=True,
                            )
                except ImportError:
                    self._yolo_device = "cpu"

        if not self._yolo_device:
            self._capture.release()
            raise ValueError("YOLO device cannot be empty")
        self._next_frame_index = 0
        self._ended = False
        if self._logger is not None:
            self._logger.info(
                f"YOLO device: {self._yolo_device}; frame_skip={self._frame_skip}"
                + (
                    f"; debug_video={self._debug_video_path}"
                    if self._debug_video_path is not None
                    else ""
                ),
                console=True,
            )

    @staticmethod
    def load_areas_from_json(path: str) -> list[Area]:
        """Carica le aree da JSON se presente, come fallback di sicurezza."""
        if not path or not Path(path).exists():
            return []
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            entries = payload.get("areas") if isinstance(payload, dict) else payload
            if not isinstance(entries, list):
                return []

            areas: list[Area] = []
            for index, entry in enumerate(entries, start=1):
                if not isinstance(entry, dict):
                    continue
                area_id = sanitize_atom(entry.get("id", f"area_{index}"))
                area_type = sanitize_atom(entry.get("type", "generic"))
                raw_polygon = entry.get("polygon")
                if isinstance(raw_polygon, list) and len(raw_polygon) >= 3:
                    points = [(float(p[0]), float(p[1])) for p in raw_polygon if len(p) == 2]
                    if len(points) >= 3:
                        areas.append(Area(area_id=area_id, area_type=area_type, polygon=Polygon(points)))
            return areas
        except Exception:
            return []

    def has_ended(self) -> bool:
        return self._ended

    def next_frame(self) -> PerceptionFrame:
        if self._ended:
            raise StopIteration("Perception stream has ended")

        ok, frame = self._capture.read()
        if not ok:
            self._ended = True
            raise StopIteration("No more frames")

        frame_id = self._next_frame_index
        self._next_frame_index += 1
        self._current_frame = frame

        if frame_id % self._frame_skip != 0 and self._cached_facts is not None:
            if self._debug_video_path is not None:
                cached_detections = self._cached_debug_detections
                if cached_detections is None:
                    cached_detections = ([], [], [], [])
                self._write_debug_frame(
                    frame,
                    frame_id,
                    *cached_detections,
                    self._last_active_areas,
                    list(self._cached_facts),
                    inference_skipped=True,
                )
            return PerceptionFrame(frame_id=frame_id, facts=self._cached_facts)

        inference_frame, transform = self._prepare_inference_frame(frame)
        inference_size = max(inference_frame.shape[:2])
        (
            detection_min_confidence,
            firearm_min_confidence,
            generic_firearm_min_confidence,
        ) = (
            self._confidence_thresholds_for_size(inference_size)
        )
        result = self._model.track(
            inference_frame,
            conf=min(firearm_min_confidence, generic_firearm_min_confidence),
            imgsz=inference_size,
            iou=0.45,
            device=self._yolo_device,
            verbose=False,
            persist=True,
            tracker=str(self._TRACKER_CONFIG_PATH),
        )[0]

        boxes = result.boxes
        detected_by_class: dict[str, list[int]] = defaultdict(list)
        xyxy_list: list[list[float]] = []
        cls_list: list[float] = []
        raw_confidences = (
            boxes.conf.cpu().tolist()
            if boxes is not None and boxes.conf is not None
            else []
        )
        raw_track_ids = (
            boxes.id.cpu().tolist()
            if boxes is not None and boxes.id is not None
            else []
        )
        raw_xyxy_list = (
            boxes.xyxy.cpu().tolist()
            if boxes is not None and boxes.xyxy is not None
            else []
        )
        raw_cls_list = (
            boxes.cls.cpu().tolist()
            if boxes is not None and boxes.cls is not None
            else []
        )
        raw_detection_candidates = self._raw_detection_candidates
        self._raw_detection_candidates = []
        kept_indices = [
            index
            for index, (class_id, confidence) in enumerate(
                zip(raw_cls_list, raw_confidences)
            )
            if self._face_covering_class_for_person_prompt(
                sanitize_atom(self._resolve_class_name(int(class_id)))
            )
            is None
            if confidence
            >= self._confidence_threshold_for_class(
                self._resolve_class_name(int(class_id)),
                detection_min_confidence=detection_min_confidence,
                firearm_min_confidence=firearm_min_confidence,
                generic_firearm_min_confidence=generic_firearm_min_confidence,
            )
        ]
        xyxy_list = [
            self._map_box_to_source(raw_xyxy_list[index], transform)
            for index in kept_indices
        ]
        cls_list = [raw_cls_list[index] for index in kept_indices]
        confidences = [raw_confidences[index] for index in kept_indices]
        raw_entity_ids = [
            raw_track_ids[index] if index < len(raw_track_ids) else None
            for index in kept_indices
        ]
        track_ids = [
            raw_id if raw_id is not None else fallback_id
            for fallback_id, raw_id in enumerate(raw_entity_ids, start=1)
        ]
        matched_entity_ids: set[int] = set()
        track_ids = [
            self._normalize_entity_id(
                self._resolve_class_name(int(class_id)),
                raw_id,
                xyxy,
                frame_id,
                matched_entity_ids,
            )
            for xyxy, class_id, raw_id in zip(
                xyxy_list,
                cls_list,
                raw_entity_ids,
            )
        ]

        # 1. Rilevamento automatico della porta solo per lo scenario Burglary
        current_door_polygons: list[Polygon] = []
        if xyxy_list:
            if self._door_detection_enabled:
                door_detections: list[tuple[Polygon, float]] = []
                for index, (xyxy, cls_id) in enumerate(zip(xyxy_list, cls_list)):
                    class_name = sanitize_atom(self._resolve_class_name(int(cls_id)))
                    if "door" in class_name or class_name == "doorway":
                        x1, y1, x2, y2 = [float(v) for v in xyxy]
                        confidence = confidences[index] if index < len(confidences) else 0.0
                        door_detections.append((box(x1, y1, x2, y2), confidence))
                current_door_polygons = self._deduplicate_door_polygons(door_detections)

        # Se YOLO trova la porta, aggiorniamo la memoria di persistenza
        if current_door_polygons:
            self._last_known_door_polygons = current_door_polygons
            self._door_locator_factory = None

        target_polygons = current_door_polygons or self._last_known_door_polygons

        # FALLBACK VLM (GEMINI): Se YOLO e JSON non individuano la porta
        if (
            self._door_detection_enabled
            and not target_polygons
            and not self._manual_areas
        ):
            if not self._door_fallback_attempted:
                self._door_fallback_attempted = True
                try:
                    vlm_poly = self._detect_door_with_vlm(frame)
                except Exception:
                    if self._debug_video_path is not None:
                        self._write_debug_frame(
                            frame,
                            frame_id,
                            xyxy_list,
                            cls_list,
                            confidences,
                            track_ids,
                            [],
                            [],
                            inference_skipped=False,
                        )
                    raise
                if vlm_poly is not None:
                    target_polygons = [vlm_poly]
                    self._last_known_door_polygons = target_polygons
                    if self._logger is not None:
                        self._logger.info(
                            "Areas mode: door detected by Gemini fallback.",
                            console=True,
                        )
                    self._logged_dynamic_area_mode = True

        # CONTROLLO BLOCCANTE: Se neanche il VLM è riuscito a rilevare la porta
        if (
            self._door_detection_enabled
            and not target_polygons
            and not self._manual_areas
        ):
            if not self._door_fallback_configured:
                details = (
                    "Gemini fallback is unavailable. Set GEMINI_API_KEY or "
                    "GOOGLE_API_KEY, or provide an areas.json file."
                )
            else:
                details = (
                    "Neither YOLO nor Gemini could confidently locate a door. "
                    "Check the camera view or provide an areas.json file."
                )
            if self._debug_video_path is not None:
                self._write_debug_frame(
                    frame,
                    frame_id,
                    xyxy_list,
                    cls_list,
                    confidences,
                    track_ids,
                    [],
                    [],
                    inference_skipped=False,
                )
            raise RuntimeError(
                f"Zero-Configuration Failure: Unable to detect door at frame_id={frame_id}. "
                f"{details}"
            )

        # 2. Definizione delle aree attive per la percezione
        active_areas: list[Area] = []
        if self._door_detection_enabled and target_polygons:
            for idx, door_poly in enumerate(target_polygons, start=1):
                area_id = "door_roi" if idx == 1 else f"door_roi_{idx}"
                active_areas.append(Area(area_id=area_id, area_type="entrance_zone", polygon=door_poly))
            
            if not self._logged_dynamic_area_mode:
                if self._logger is not None:
                    self._logger.info("Areas mode: Dynamic runtime detection.", console=True)
                self._logged_dynamic_area_mode = True

        elif self._manual_areas:
            active_areas = list(self._manual_areas)

        facts = [f"area({area.area_id},{area.area_type})" for area in active_areas]

        # Cache locale per YOLO-Pose (eseguito solo se necessario per questo frame)
        pose_results = None
        person_boxes: list[tuple[int, list[float]]] = []
        threat_boxes: list[tuple[int, str, list[float]]] = []
        face_covering_detections: list[tuple[str, list[float], float]] = []

        # 3. Elaborazione persone ed oggetti di minaccia
        if boxes is not None and len(boxes) > 0:
            for local_index, (xyxy, cls_id) in enumerate(zip(xyxy_list, cls_list), start=1):
                class_name = sanitize_atom(self._resolve_class_name(int(cls_id)))
                if self._door_detection_enabled and (
                    "door" in class_name or class_name == "doorway"
                ):
                    continue

                x1, y1, x2, y2 = [float(v) for v in xyxy]
                centroid_x = int(round((x1 + x2) / 2.0))
                centroid_y = int(round((y1 + y2) / 2.0))

                object_id = (
                    int(track_ids[local_index - 1])
                    if local_index - 1 < len(track_ids)
                    else local_index
                )
                confidence = (
                    float(confidences[local_index - 1])
                    if local_index - 1 < len(confidences)
                    else 1.0
                )

                if class_name == "person":
                    detected_by_class[class_name].append(object_id)
                    person_boxes.append((object_id, [x1, y1, x2, y2]))
                    facts.append(f"object({object_id},person,{centroid_x},{centroid_y})")

                    is_in_door_roi = False
                    expanded_obj_box = box(x1 - 40.0, y1 - 40.0, x2 + 40.0, y2 + 40.0)

                    for area in active_areas:
                        if area.polygon.intersects(expanded_obj_box):
                            facts.append(f"in_area({area.area_id},{object_id})")
                            if "door_roi" in area.area_id or area.area_type == "entrance_zone":
                                is_in_door_roi = True

                    # Esegue YOLO-Pose SOLO se la persona è nell'area d'ingresso
                    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    if (
                        is_in_door_roi
                        and confidence >= self._POSE_MIN_CONFIDENCE
                        and box_area
                        >= self._POSE_MIN_BOX_AREA * transform[2] * transform[3]
                    ):
                        if pose_results is None:
                            if self._pose_model is None:
                                self._pose_model = YOLO(self._pose_model_path)
                            
                            pose_results = self._pose_model(
                                frame, device=self._yolo_device, verbose=False
                            )[0]

                        if pose_results.keypoints is not None and len(pose_results.keypoints) > 0:
                            best_kp = None
                            min_dist = float("inf")

                            for kp_data in pose_results.keypoints:
                                kp_xy = kp_data.xy[0].cpu().numpy()
                                if len(kp_xy) >= 17:
                                    kp_center_x = (kp_xy[5][0] + kp_xy[6][0] + kp_xy[11][0] + kp_xy[12][0]) / 4.0
                                    kp_center_y = (kp_xy[5][1] + kp_xy[6][1] + kp_xy[11][1] + kp_xy[12][1]) / 4.0
                                    dist = (centroid_x - kp_center_x) ** 2 + (centroid_y - kp_center_y) ** 2
                                    if dist < min_dist:
                                        min_dist = dist
                                        best_kp = kp_xy

                            if best_kp is not None:
                                posture = Perception.estimate_posture(best_kp)
                                facts.append(f"has_posture({object_id},{posture})")

                elif class_name in self._FACE_COVERING_CLASSES:
                    face_covering_detections.append(
                        (class_name, [x1, y1, x2, y2], confidence)
                    )
                else:
                    detected_by_class[class_name].append(object_id)
                    facts.append(f"threat_object({object_id})")
                    facts.append(f"object({object_id},{class_name},{centroid_x},{centroid_y})")
                    if class_name in self._SUSPICIOUS_TOOL_CLASSES:
                        threat_boxes.append(
                            (object_id, class_name, [x1, y1, x2, y2])
                        )

        face_coverings_by_person: dict[int, tuple[str, float]] = {}

        def record_face_covering(
            person_id: int,
            class_name: str,
            confidence: float,
        ) -> None:
            current = face_coverings_by_person.get(person_id)
            if current is None or confidence > current[1]:
                face_coverings_by_person[person_id] = (class_name, confidence)

        for class_name, covering_xyxy, confidence in face_covering_detections:
            person_id = self._associate_face_covering_with_person(
                covering_xyxy,
                person_boxes,
            )
            if person_id is not None:
                record_face_covering(person_id, class_name, confidence)

        for raw_xyxy, class_id, confidence in raw_detection_candidates:
            class_name = sanitize_atom(self._resolve_class_name(class_id))
            person_face_covering_class = self._face_covering_class_for_person_prompt(
                class_name
            )
            if (
                class_name not in self._FIREARM_CLASSES
                and class_name not in self._NON_FIREARM_SUSPICIOUS_TOOL_CLASSES
                and person_face_covering_class is None
            ):
                continue

            required_confidence = self._confidence_threshold_for_class(
                class_name,
                detection_min_confidence=detection_min_confidence,
                firearm_min_confidence=firearm_min_confidence,
                generic_firearm_min_confidence=generic_firearm_min_confidence,
            )
            if confidence < required_confidence:
                continue

            source_box = self._map_box_to_source(raw_xyxy, transform)
            duplicate = False
            for existing_box, existing_class_id in zip(xyxy_list, cls_list):
                existing_class = sanitize_atom(
                    self._resolve_class_name(int(existing_class_id))
                )
                same_tool_group = (
                    class_name in self._FIREARM_CLASSES
                    and existing_class in self._FIREARM_CLASSES
                )
                if (
                    (class_name == existing_class or same_tool_group)
                    and self._box_iou(source_box, existing_box) >= 0.5
                ):
                    duplicate = True
                    break
            if duplicate:
                continue

            if person_face_covering_class is not None:
                person_id = self._associate_person_detection_with_person(
                    source_box,
                    person_boxes,
                )
                if person_id is None:
                    supplemental_id = self._normalize_entity_id(
                        class_name,
                        None,
                        source_box,
                        frame_id,
                        matched_entity_ids,
                    )
                    person_id = supplemental_id
                    person_boxes.append((person_id, source_box))
                    centroid_x = int(round((source_box[0] + source_box[2]) / 2.0))
                    centroid_y = int(round((source_box[1] + source_box[3]) / 2.0))
                    facts.append(
                        f"object({person_id},person,{centroid_x},{centroid_y})"
                    )
                    detected_by_class["person"].append(person_id)
                    xyxy_list.append(source_box)
                    cls_list.append(float(class_id))
                    confidences.append(confidence)
                    track_ids.append(supplemental_id)
                    expanded_person_box = box(
                        source_box[0] - 40.0,
                        source_box[1] - 40.0,
                        source_box[2] + 40.0,
                        source_box[3] + 40.0,
                    )
                    for area in active_areas:
                        if area.polygon.intersects(expanded_person_box):
                            facts.append(f"in_area({area.area_id},{person_id})")
                record_face_covering(
                    person_id,
                    person_face_covering_class,
                    confidence,
                )
            else:
                supplemental_id = self._normalize_entity_id(
                    class_name,
                    None,
                    source_box,
                    frame_id,
                    matched_entity_ids,
                )
                xyxy_list.append(source_box)
                cls_list.append(float(class_id))
                confidences.append(confidence)
                track_ids.append(supplemental_id)
                detected_by_class[class_name].append(supplemental_id)
                facts.append(f"threat_object({supplemental_id})")
                centroid_x = int(round((source_box[0] + source_box[2]) / 2.0))
                centroid_y = int(round((source_box[1] + source_box[3]) / 2.0))
                facts.append(
                    f"object({supplemental_id},{class_name},{centroid_x},{centroid_y})"
                )
                if class_name in self._SUSPICIOUS_TOOL_CLASSES:
                    threat_boxes.append(
                        (supplemental_id, class_name, source_box)
                    )

        for person_id, (class_name, _) in face_coverings_by_person.items():
            facts.append(
                f"wearing_face_covering({person_id},{class_name})"
            )

        person_tool_overlaps = {
            (person_id, tool_id)
            for person_id, person_box in person_boxes
            for tool_id, _, tool_box in threat_boxes
            if self._box_iou(person_box, tool_box) > 0
        }
        facts.extend(
            f"person_tool_overlap({person_id},{tool_id})"
            for person_id, tool_id in sorted(person_tool_overlaps)
        )

        self._log_detected_objects(frame_id, detected_by_class)
        self._last_active_areas = active_areas
        self._cached_debug_detections = (
            [list(xyxy) for xyxy in xyxy_list],
            list(cls_list),
            list(confidences),
            list(track_ids),
        )
        if self._debug_video_path is not None:
            self._write_debug_frame(
                frame,
                frame_id,
                xyxy_list,
                cls_list,
                confidences,
                track_ids,
                active_areas,
                facts,
                inference_skipped=False,
            )

        self._cached_facts = tuple(facts)
        return PerceptionFrame(
            frame_id=frame_id,
            facts=self._cached_facts,
        )

    @classmethod
    def _prepare_inference_frame(
        cls,
        frame: np.ndarray,
        *,
        max_side: int | None = None,
    ) -> tuple[np.ndarray, tuple[int, int, float, float]]:
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dark = gray <= cls._DARK_BORDER_THRESHOLD
        dark_columns = dark.mean(axis=0) >= cls._DARK_BORDER_RATIO
        dark_rows = dark.mean(axis=1) >= cls._DARK_BORDER_RATIO

        left = cls._count_leading_true(dark_columns)
        right = cls._count_leading_true(dark_columns[::-1])
        top = cls._count_leading_true(dark_rows)
        bottom = cls._count_leading_true(dark_rows[::-1])

        if not cls._is_letterbox_pair(left, right, width):
            left = right = 0
        if not cls._is_letterbox_pair(top, bottom, height):
            top = bottom = 0

        cropped = frame[top : height - bottom, left : width - right]
        crop_height, crop_width = cropped.shape[:2]
        if max_side is None:
            effective_max_side = max(crop_width, crop_height)
            inference_max_side = next(
                (
                    size
                    for size in cls._INFERENCE_SIZES
                    if effective_max_side <= size
                ),
                cls._INFERENCE_SIZES[-1],
            )
        else:
            inference_max_side = max_side
        scale = inference_max_side / max(crop_width, crop_height)
        resized_width = max(1, round(crop_width * scale))
        resized_height = max(1, round(crop_height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        inference_frame = cv2.resize(
            cropped,
            (resized_width, resized_height),
            interpolation=interpolation,
        )

        return inference_frame, (
            left,
            top,
            crop_width / resized_width,
            crop_height / resized_height,
        )

    @classmethod
    def _confidence_thresholds_for_size(
        cls,
        inference_size: int,
    ) -> tuple[float, float, float]:
        for size in cls._INFERENCE_SIZES:
            if inference_size <= size:
                return cls._CONFIDENCE_THRESHOLDS[size]
        return cls._CONFIDENCE_THRESHOLDS[cls._INFERENCE_SIZES[-1]]

    @classmethod
    def _confidence_threshold_for_class(
        cls,
        class_name: str,
        *,
        detection_min_confidence: float,
        firearm_min_confidence: float,
        generic_firearm_min_confidence: float,
    ) -> float:
        normalized_class = sanitize_atom(class_name)
        if normalized_class in cls._SPECIFIC_FIREARM_CLASSES:
            return firearm_min_confidence
        if normalized_class in cls._FIREARM_CLASSES:
            return generic_firearm_min_confidence
        if normalized_class in cls._NON_FIREARM_SUSPICIOUS_TOOL_CLASSES:
            return max(0.02, detection_min_confidence - 0.02)
        if cls._face_covering_class_for_person_prompt(normalized_class) is not None:
            return cls._FACE_COVERING_PERSON_MIN_CONFIDENCE
        return detection_min_confidence

    @staticmethod
    def _count_leading_true(values: np.ndarray) -> int:
        false_indices = np.flatnonzero(~values)
        return int(false_indices[0]) if false_indices.size else len(values)

    @classmethod
    def _is_letterbox_pair(cls, first: int, second: int, dimension: int) -> bool:
        minimum = dimension * cls._MIN_BORDER_RATIO
        maximum = dimension * cls._MAX_BORDER_RATIO
        return minimum <= first <= maximum and minimum <= second <= maximum

    @staticmethod
    def _map_box_to_source(
        xyxy: list[float],
        transform: tuple[int, int, float, float],
    ) -> list[float]:
        left, top, scale_x, scale_y = transform
        x1, y1, x2, y2 = xyxy
        return [
            left + x1 * scale_x,
            top + y1 * scale_y,
            left + x2 * scale_x,
            top + y2 * scale_y,
        ]

    @staticmethod
    def _deduplicate_door_polygons(
        detections: list[tuple[Polygon, float]],
    ) -> list[Polygon]:
        unique: list[tuple[Polygon, float]] = []
        for polygon, confidence in sorted(
            detections,
            key=lambda detection: detection[1],
            reverse=True,
        ):
            if any(
                polygon.intersection(existing).area
                / max(polygon.union(existing).area, 1e-12)
                >= 0.7
                for existing, _ in unique
            ):
                continue
            unique.append((polygon, confidence))
        return [polygon for polygon, _ in unique]

    def _detect_door_with_vlm(self, frame: np.ndarray) -> Polygon | None:
        """Create a one-shot locator only after YOLO finds no door."""
        if self._door_locator_factory is None:
            return None
        if self._logger is not None:
            self._logger.info(
                "YOLO did not detect a door; requesting one Gemini fallback analysis.",
                console=True,
            )

        locator = self._door_locator_factory()
        self._door_locator_factory = None
        try:
            location = locator.locate_door(frame)
        finally:
            close_method = getattr(locator, "close", None)
            if callable(close_method):
                close_method()

        if location is None:
            return None

        xmin, ymin, xmax, ymax, confidence = location
        if confidence < self._VLM_DOOR_MIN_CONFIDENCE:
            if self._logger is not None:
                self._logger.warning(
                    (
                        "Gemini door detection rejected: "
                        f"confidence={confidence:.2f} is below "
                        f"{self._VLM_DOOR_MIN_CONFIDENCE:.2f}."
                    ),
                    console=True,
                )
            return None

        height, width = frame.shape[:2]
        polygon = box(xmin * width, ymin * height, xmax * width, ymax * height)
        if polygon.is_empty or polygon.area <= 0:
            raise RuntimeError("Gemini returned an invalid door bounding box")
        return polygon

    def close(self) -> None:
        self._capture.release()
        if self._debug_video_writer is not None:
            self._debug_video_writer.release()
            self._debug_video_writer = None

    @staticmethod
    def _associate_face_covering_with_person(
        covering_xyxy: list[float],
        person_boxes: list[tuple[int, list[float]]],
    ) -> int | None:
        covering_center_x = (covering_xyxy[0] + covering_xyxy[2]) / 2.0
        covering_center_y = (covering_xyxy[1] + covering_xyxy[3]) / 2.0
        matches: list[tuple[float, int]] = []

        for person_id, person_xyxy in person_boxes:
            person_x1, person_y1, person_x2, person_y2 = person_xyxy
            person_width = max(person_x2 - person_x1, 1.0)
            person_height = max(person_y2 - person_y1, 1.0)
            head_x1 = person_x1 - 0.1 * person_width
            head_x2 = person_x2 + 0.1 * person_width
            head_y1 = person_y1 - 0.05 * person_height
            head_y2 = person_y1 + 0.4 * person_height
            if (
                head_x1 <= covering_center_x <= head_x2
                and head_y1 <= covering_center_y <= head_y2
            ):
                normalized_x = (
                    covering_center_x - (person_x1 + person_x2) / 2.0
                ) / person_width
                normalized_y = (
                    covering_center_y - (person_y1 + 0.2 * person_height)
                ) / person_height
                matches.append((normalized_x**2 + normalized_y**2, person_id))

        return min(matches)[1] if matches else None

    def _capture_raw_detection_candidates(self, predictor: object) -> None:
        candidates: list[tuple[list[float], int, float]] = []
        results = getattr(predictor, "results", [])
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or boxes.xyxy is None or boxes.cls is None or boxes.conf is None:
                continue
            coordinates = boxes.xyxy.cpu().tolist()
            classes = boxes.cls.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            candidates.extend(
                (xyxy, int(class_id), float(confidence))
                for xyxy, class_id, confidence in zip(
                    coordinates,
                    classes,
                    confidences,
                )
            )
        self._raw_detection_candidates = candidates

    @classmethod
    def _face_covering_class_for_person_prompt(cls, class_name: str) -> str | None:
        for prompt, covering_class in cls._FACE_COVERING_PERSON_PROMPTS:
            if sanitize_atom(prompt) == class_name:
                return covering_class
        return None

    @staticmethod
    def _associate_person_detection_with_person(
        covering_xyxy: list[float],
        person_boxes: list[tuple[int, list[float]]],
    ) -> int | None:
        covering_area = max(covering_xyxy[2] - covering_xyxy[0], 0.0) * max(
            covering_xyxy[3] - covering_xyxy[1],
            0.0,
        )
        if covering_area == 0:
            return None

        candidates: list[tuple[float, float, int]] = []
        for person_id, person_xyxy in person_boxes:
            intersection_width = max(
                min(covering_xyxy[2], person_xyxy[2])
                - max(covering_xyxy[0], person_xyxy[0]),
                0.0,
            )
            intersection_height = max(
                min(covering_xyxy[3], person_xyxy[3])
                - max(covering_xyxy[1], person_xyxy[1]),
                0.0,
            )
            intersection_area = intersection_width * intersection_height
            person_area = max(person_xyxy[2] - person_xyxy[0], 0.0) * max(
                person_xyxy[3] - person_xyxy[1],
                0.0,
            )
            overlap = intersection_area / max(min(covering_area, person_area), 1.0)
            if overlap < 0.5:
                continue

            covering_center_x = (covering_xyxy[0] + covering_xyxy[2]) / 2.0
            covering_center_y = (covering_xyxy[1] + covering_xyxy[3]) / 2.0
            person_center_x = (person_xyxy[0] + person_xyxy[2]) / 2.0
            person_center_y = (person_xyxy[1] + person_xyxy[3]) / 2.0
            person_width = max(person_xyxy[2] - person_xyxy[0], 1.0)
            person_height = max(person_xyxy[3] - person_xyxy[1], 1.0)
            distance = (
                ((covering_center_x - person_center_x) / person_width) ** 2
                + ((covering_center_y - person_center_y) / person_height) ** 2
            )
            candidates.append((overlap, -distance, person_id))

        return max(candidates)[2] if candidates else None

    @staticmethod
    def _box_iou(first: list[float], second: list[float]) -> float:
        intersection_width = max(min(first[2], second[2]) - max(first[0], second[0]), 0.0)
        intersection_height = max(min(first[3], second[3]) - max(first[1], second[1]), 0.0)
        intersection_area = intersection_width * intersection_height
        first_area = max(first[2] - first[0], 0.0) * max(first[3] - first[1], 0.0)
        second_area = max(second[2] - second[0], 0.0) * max(second[3] - second[1], 0.0)
        union_area = first_area + second_area - intersection_area
        return intersection_area / union_area if union_area > 0 else 0.0

    @classmethod
    def _entity_class_group(cls, class_name: str) -> str:
        normalized_class = sanitize_atom(class_name)
        if (
            normalized_class == "person"
            or cls._face_covering_class_for_person_prompt(normalized_class) is not None
        ):
            return "person"
        if normalized_class in cls._FIREARM_CLASSES:
            return "firearm"
        return normalized_class

    def _normalize_entity_id(
        self,
        class_name: str,
        raw_id: int | float | None,
        xyxy: list[float],
        frame_id: int,
        matched_entity_ids: set[int],
    ) -> int:
        class_group = self._entity_class_group(class_name)
        max_gap = max(30, round(self._fps * 2))
        stale_ids = {
            entity_id
            for entity_id, (_, _, last_frame_id) in self._entity_tracks.items()
            if frame_id - last_frame_id > max_gap
        }
        for entity_id in stale_ids:
            del self._entity_tracks[entity_id]
        self._tracker_entity_ids = {
            key: value
            for key, value in self._tracker_entity_ids.items()
            if frame_id - value[1] <= max_gap
        }

        entity_id: int | None = None
        same_frame_candidates = [
            (self._box_iou(xyxy, previous_box), candidate_id)
            for candidate_id, (candidate_group, previous_box, previous_frame) in (
                self._entity_tracks.items()
            )
            if candidate_group == class_group
            and previous_frame == frame_id
            and self._box_iou(xyxy, previous_box) >= 0.8
        ]
        if same_frame_candidates:
            entity_id = max(same_frame_candidates)[1]

        tracker_key = (
            class_group,
            str(int(raw_id)),
        ) if raw_id is not None else None
        if entity_id is None and tracker_key is not None:
            mapped_entity = self._tracker_entity_ids.get(tracker_key)
            if mapped_entity is not None and mapped_entity[0] not in matched_entity_ids:
                entity_id = mapped_entity[0]

        if entity_id is None:
            center_x = (xyxy[0] + xyxy[2]) / 2.0
            center_y = (xyxy[1] + xyxy[3]) / 2.0
            box_diagonal = max(
                ((xyxy[2] - xyxy[0]) ** 2 + (xyxy[3] - xyxy[1]) ** 2) ** 0.5,
                1.0,
            )
            frame_gap_candidates: list[tuple[float, float, int]] = []
            for candidate_id, (candidate_group, previous_box, previous_frame) in (
                self._entity_tracks.items()
            ):
                if (
                    candidate_group != class_group
                    or candidate_id in matched_entity_ids
                ):
                    continue
                frames_since_seen = max(1, frame_id - previous_frame)
                distance = (
                    (
                        center_x - (previous_box[0] + previous_box[2]) / 2.0
                    )
                    ** 2
                    + (
                        center_y - (previous_box[1] + previous_box[3]) / 2.0
                    )
                    ** 2
                ) ** 0.5
                max_distance = max(
                    32.0,
                    min(box_diagonal * 0.35, box_diagonal * 0.1 * frames_since_seen),
                )
                overlap = self._box_iou(xyxy, previous_box)
                if overlap >= 0.15 or distance <= max_distance:
                    frame_gap_candidates.append(
                        (overlap, -distance / box_diagonal, candidate_id)
                    )

            if frame_gap_candidates:
                entity_id = max(frame_gap_candidates)[2]

        if entity_id is None:
            entity_id = self._next_entity_id
            self._next_entity_id += 1

        self._entity_tracks[entity_id] = (class_group, xyxy, frame_id)
        if tracker_key is not None:
            self._tracker_entity_ids[tracker_key] = (entity_id, frame_id)
        matched_entity_ids.add(entity_id)
        return entity_id

    def _write_debug_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        xyxy_list: list[list[float]],
        cls_list: list[float],
        confidences: list[float],
        track_ids: list[int | float],
        areas: list[Area],
        facts: list[str],
        *,
        inference_skipped: bool,
    ) -> None:
        annotated = frame.copy()
        in_area_ids: set[str] = set()
        threat_ids: set[str] = set()
        persons_with_suspicious_tools: set[str] = set()
        postures: dict[str, str] = {}
        face_coverings: dict[str, list[str]] = {}
        for fact in facts:
            if fact.startswith("in_area(") and fact.endswith(")"):
                args = fact[len("in_area(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    in_area_ids.add(args[1])
            elif fact.startswith("threat_object(") and fact.endswith(")"):
                threat_ids.add(fact[len("threat_object(") : -1])
            elif fact.startswith("person_tool_overlap(") and fact.endswith(")"):
                args = fact[len("person_tool_overlap(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    persons_with_suspicious_tools.add(args[0])
            elif fact.startswith("has_posture(") and fact.endswith(")"):
                args = fact[len("has_posture(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    postures[args[0]] = args[1]
            elif fact.startswith("wearing_face_covering(") and fact.endswith(")"):
                args = fact[len("wearing_face_covering(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    face_coverings.setdefault(args[0], []).append(args[1])

        for area in areas:
            points = np.rint(np.asarray(area.polygon.exterior.coords)).astype(np.int32)
            cv2.polylines(annotated, [points], True, (0, 255, 255), 2)
            anchor_x, anchor_y = points[0]
            cv2.putText(
                annotated,
                f"{area.area_id}:{area.area_type}",
                (int(anchor_x), max(18, int(anchor_y) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for index, (xyxy, class_id) in enumerate(zip(xyxy_list, cls_list), start=1):
            class_name = sanitize_atom(self._resolve_class_name(int(class_id)))
            object_id = (
                int(track_ids[index - 1])
                if index - 1 < len(track_ids)
                else index
            )
            object_key = str(object_id)
            if (
                class_name in self._FACE_COVERING_CLASSES
            ):
                continue
            if self._face_covering_class_for_person_prompt(class_name) is not None:
                if object_key not in face_coverings:
                    continue
                class_name = "person"
            confidence = confidences[index - 1] if index - 1 < len(confidences) else 0.0
            if (
                object_key in threat_ids
                or object_key in persons_with_suspicious_tools
            ):
                color = (0, 0, 255)
            elif class_name == "person":
                if object_key in face_coverings:
                    color = (0, 255, 255)
                else:
                    color = (0, 165, 255) if object_key in in_area_ids else (255, 180, 0)
            else:
                color = (0, 255, 0) if "door" in class_name else (255, 255, 0)

            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} id={object_id} conf={confidence:.2f}"
            if inference_skipped:
                label += " cached"
            if object_key in postures:
                label += f" {postures[object_key]}"
            if object_key in face_coverings:
                label += f" wearing={','.join(face_coverings[object_key])}"
            cv2.putText(
                annotated,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

        if inference_skipped and not xyxy_list:
            for fact in facts:
                if not fact.startswith("object(") or not fact.endswith(")"):
                    continue
                args = fact[len("object(") : -1].split(",", maxsplit=3)
                if len(args) != 4:
                    continue
                object_id, class_name, x_value, y_value = args
                try:
                    center = (int(x_value), int(y_value))
                except ValueError:
                    continue
                color = (0, 165, 255) if object_id in in_area_ids else (255, 180, 0)
                if (
                    object_id in threat_ids
                    or object_id in persons_with_suspicious_tools
                ):
                    color = (0, 0, 255)
                if object_id in face_coverings:
                    color = (0, 255, 255)
                cv2.circle(annotated, center, 6, color, -1)
                cached_label = f"{class_name} id={object_id} cached"
                if object_id in face_coverings:
                    cached_label += f" wearing={','.join(face_coverings[object_id])}"
                cv2.putText(
                    annotated,
                    cached_label,
                    (center[0] + 8, max(18, center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        inference_label = "cached facts" if inference_skipped else "fresh inference"
        person_count = sum(
            sanitize_atom(self._resolve_class_name(int(class_id))) == "person"
            or self._face_covering_class_for_person_prompt(
                sanitize_atom(self._resolve_class_name(int(class_id)))
            )
            is not None
            for class_id in cls_list
        )
        detection_count = len(xyxy_list)
        if inference_skipped:
            person_count = sum(
                fact.startswith("object(") and ",person," in fact
                for fact in facts
            )
            detection_count = sum(fact.startswith("object(") for fact in facts)
        lines = [
            (
                f"frame={frame_id} time={frame_id / self._fps:.2f}s "
                f"{inference_label} detections={detection_count} persons={person_count}"
            ),
            *facts,
        ]
        if not facts:
            lines.append("No perception facts")
        max_lines = 12
        if len(lines) > max_lines:
            lines = lines[: max_lines - 1] + [f"... {len(lines) - max_lines + 1} more facts"]

        frame_height, frame_width = annotated.shape[:2]
        line_height = 18
        panel_width = min(frame_width, 520)
        panel_height = min(frame_height, 8 + len(lines) * line_height)
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)
        for line_index, line in enumerate(lines):
            cv2.putText(
                annotated,
                line[:72],
                (8, 18 + line_index * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if self._debug_video_writer is None:
            if self._debug_video_path is None:
                raise RuntimeError("Perception debug video path is not configured")
            self._debug_video_path.parent.mkdir(parents=True, exist_ok=True)
            self._debug_video_writer = cv2.VideoWriter(
                str(self._debug_video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                (frame_width, frame_height),
            )
            if not self._debug_video_writer.isOpened():
                self._debug_video_writer.release()
                self._debug_video_writer = None
                raise RuntimeError(
                    f"Cannot create perception debug video: {self._debug_video_path}"
                )
            if self._logger is not None:
                self._logger.info(
                    f"Perception debug video: {self._debug_video_path}",
                    console=False,
                )

        self._debug_video_writer.write(annotated)

    @property
    def fps(self) -> float:
        return self._fps

    def _resolve_class_name(self, class_id: int) -> str:
        if isinstance(self._class_names, dict):
            return str(self._class_names.get(class_id, class_id))
        if isinstance(self._class_names, list) and 0 <= class_id < len(self._class_names):
            return str(self._class_names[class_id])
        return str(class_id)

    def _log_detected_objects(
        self,
        frame_id: int,
        detected_by_class: dict[str, list[int]],
    ) -> None:
        total_objects = sum(len(object_ids) for object_ids in detected_by_class.values())

        if total_objects > 0:
            type_summaries = []
            for class_name, object_ids in sorted(detected_by_class.items()):
                formatted_ids = ", ".join(str(object_id) for object_id in object_ids)
                type_summaries.append(f"{class_name} ({len(object_ids)}; ids: {formatted_ids})")
            msg = f"frame: {frame_id} | Found {total_objects} objects, types: {', '.join(type_summaries)}."
        else:
            msg = f"frame: {frame_id} | Found {total_objects} objects."

        if self._logger is not None:
            self._logger.perception(msg, console=False, persist=True)

        if not sys.stdout.isatty():
            return

        terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns
        max_status_width = max(1, terminal_width - 1)
        status = f"[perception] {msg}"
        if len(status) > max_status_width:
            if max_status_width > 3:
                status = status[: max_status_width - 3] + "..."
            else:
                status = status[:max_status_width]

        sys.stdout.write(f"\r\033[2K{status}")
        sys.stdout.flush()

    @staticmethod
    def estimate_posture(keypoints_xy: np.ndarray) -> str:
        if keypoints_xy is None or len(keypoints_xy) < 17:
            return "unknown"

        shoulder_y = (keypoints_xy[5][1] + keypoints_xy[6][1]) / 2.0
        hip_y = (keypoints_xy[11][1] + keypoints_xy[12][1]) / 2.0
        knee_y = (keypoints_xy[13][1] + keypoints_xy[14][1]) / 2.0
        ankle_y = (keypoints_xy[15][1] + keypoints_xy[16][1]) / 2.0

        torso_height = abs(hip_y - shoulder_y)
        if torso_height < 15.0:
            return "unknown"

        has_legs = knee_y > 0 and ankle_y > 0 and hip_y > 0

        if has_legs:
            leg_vertical_extension = abs(ankle_y - hip_y)
            thigh_vertical = abs(knee_y - hip_y)

            if leg_vertical_extension < (torso_height * 0.85):
                return "crouched"

            if thigh_vertical < (torso_height * 0.35):
                return "crouched"

        return "upright"