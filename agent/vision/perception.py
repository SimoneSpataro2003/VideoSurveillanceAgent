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
    _INFERENCE_MAX_SIDE = 640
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
        frame_skip: int = 1,
        debug_video_path: str | Path | None = None,
    ) -> None:
        if frame_skip < 1:
            raise ValueError("Frame skip must be at least 1")

        self._manual_areas = list(areas) if areas else []
        self._last_known_door_polygons: list[Polygon] = []
        self._logged_dynamic_area_mode = False
        self._logger = logger
        self._door_locator_factory = (
            None if self._manual_areas else door_locator_factory
        )
        self._door_fallback_configured = self._door_locator_factory is not None
        self._door_fallback_attempted = False
        self._debug_video_path = (
            None if debug_video_path is None else Path(debug_video_path)
        )
        self._debug_video_writer: cv2.VideoWriter | None = None
        self._frame_skip = frame_skip
        self._video_path = str(video_path)
        self._cached_facts: tuple[str, ...] | None = None
        self._last_active_areas: list[Area] = []
        self._current_frame: np.ndarray | None = None
        self._explainer = None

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
        self._threat_prompts = ["baseball bat", "crowbar", "knife", "weapon", "mask"]

        self._model.set_classes(["person"] + self._door_prompts + self._threat_prompts)
        self._class_names = getattr(self._model, "names", {})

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
                self._write_debug_frame(
                    frame,
                    frame_id,
                    [],
                    [],
                    [],
                    [],
                    self._last_active_areas,
                    list(self._cached_facts),
                    inference_skipped=True,
                )
            return PerceptionFrame(frame_id=frame_id, facts=self._cached_facts)

        inference_frame, transform = self._prepare_inference_frame(frame)
        result = self._model.track(
            inference_frame,
            conf=0.08,
            device=self._yolo_device,
            verbose=False,
            persist=True,
        )[0]

        boxes = result.boxes
        detected_by_class: dict[str, list[int]] = defaultdict(list)
        xyxy_list: list[list[float]] = []
        cls_list: list[float] = []
        confidences = (
            boxes.conf.cpu().tolist()
            if boxes is not None and boxes.conf is not None
            else []
        )
        track_ids = (
            boxes.id.cpu().tolist()
            if boxes is not None and boxes.id is not None
            else []
        )

        # 1. Rilevamento automatico delle porte con YOLO-World
        current_door_polygons: list[Polygon] = []
        if boxes is not None and len(boxes) > 0:
            xyxy_list = [
                self._map_box_to_source(xyxy, transform)
                for xyxy in boxes.xyxy.cpu().tolist()
            ]
            cls_list = boxes.cls.cpu().tolist()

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
        if not target_polygons and not self._manual_areas:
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
        if not target_polygons and not self._manual_areas:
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
        if target_polygons:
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

        # 3. Elaborazione persone ed oggetti di minaccia
        if boxes is not None and len(boxes) > 0:
            for local_index, (xyxy, cls_id) in enumerate(zip(xyxy_list, cls_list), start=1):
                class_name = sanitize_atom(self._resolve_class_name(int(cls_id)))
                if "door" in class_name or class_name == "doorway":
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
                detected_by_class[class_name].append(object_id)

                if class_name == "person":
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
                        and box_area >= self._POSE_MIN_BOX_AREA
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

                else:
                    facts.append(f"threat_object({object_id})")
                    facts.append(f"object({object_id},{class_name},{centroid_x},{centroid_y})")

        self._log_detected_objects(frame_id, detected_by_class)
        self._last_active_areas = active_areas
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
        scale = cls._INFERENCE_MAX_SIDE / max(crop_width, crop_height)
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

    def explain_detection(
        self,
        target_class: str,
        *,
        output_path: str,
        num_samples: int = 50,
        frame_id: int | None = None,
    ) -> None:
        if frame_id is None:
            frame = self._current_frame
        else:
            frame = self._read_video_frame(frame_id)
        if frame is None:
            raise RuntimeError("No current frame is available for explanation")

        class_names = self._class_names
        if isinstance(class_names, dict):
            matching_ids = [
                class_id
                for class_id, class_name in class_names.items()
                if sanitize_atom(str(class_name)) == target_class
            ]
        elif isinstance(class_names, list):
            matching_ids = [
                class_id
                for class_id, class_name in enumerate(class_names)
                if sanitize_atom(str(class_name)) == target_class
            ]
        else:
            matching_ids = []

        if not matching_ids:
            raise ValueError(f"Unknown YOLO class for explanation: {target_class}")

        if self._explainer is None:
            from .explainability import YOLOExplainer

            self._explainer = YOLOExplainer(self._model)

        self._explainer.explain_detection(
            frame,
            int(matching_ids[0]),
            num_samples=num_samples,
            output_path=output_path,
        )

    def _read_video_frame(self, frame_id: int) -> np.ndarray:
        if frame_id < 0:
            raise ValueError("Frame ID cannot be negative")
        capture = cv2.VideoCapture(self._video_path)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"OpenCV cannot reopen video: {self._video_path}")
        try:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
                raise RuntimeError(
                    f"OpenCV cannot seek to frame_id={frame_id} in {self._video_path}"
                )
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    f"OpenCV cannot read frame_id={frame_id} from {self._video_path}"
                )
            return frame
        finally:
            capture.release()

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
        postures: dict[str, str] = {}
        for fact in facts:
            if fact.startswith("in_area(") and fact.endswith(")"):
                args = fact[len("in_area(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    in_area_ids.add(args[1])
            elif fact.startswith("threat_object(") and fact.endswith(")"):
                threat_ids.add(fact[len("threat_object(") : -1])
            elif fact.startswith("has_posture(") and fact.endswith(")"):
                args = fact[len("has_posture(") : -1].split(",", maxsplit=1)
                if len(args) == 2:
                    postures[args[0]] = args[1]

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
            confidence = confidences[index - 1] if index - 1 < len(confidences) else 0.0
            if object_key in threat_ids:
                color = (0, 0, 255)
            elif class_name == "person":
                color = (0, 165, 255) if object_key in in_area_ids else (255, 180, 0)
            else:
                color = (0, 255, 0) if "door" in class_name else (255, 255, 0)

            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} id={object_id} conf={confidence:.2f}"
            if object_key in postures:
                label += f" {postures[object_key]}"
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

        if inference_skipped:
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
                if object_id in threat_ids:
                    color = (0, 0, 255)
                cv2.circle(annotated, center, 6, color, -1)
                cv2.putText(
                    annotated,
                    f"{class_name} id={object_id} cached",
                    (center[0] + 8, max(18, center[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        inference_label = "cached facts" if inference_skipped else "fresh inference"
        lines = [
            f"frame={frame_id} time={frame_id / self._fps:.2f}s {inference_label}",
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