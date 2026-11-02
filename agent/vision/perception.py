from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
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
    from ..vlm.service import VisualReasoner


class Perception:
    def __init__(
        self,
        video_path: str,
        model_path: str,
        yolo_device: str,
        areas: list[Area] | None = None,
        logger: EventLogger | None = None,
        vlm: VisualReasoner | None = None,  # <--- VLM opzionale per fallback
    ) -> None:
        self._manual_areas = list(areas) if areas else []
        self._last_known_door_polygons: list[Polygon] = []
        self._logged_dynamic_area_mode = False
        self._logger = logger
        self._vlm = vlm
        self._vlm_fallback_attempted = False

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
        self._yolo_device = yolo_device.strip()
        if not self._yolo_device:
            self._capture.release()
            raise ValueError("YOLO device cannot be empty")
        self._next_frame_index = 0
        self._ended = False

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

        # Predict YOLO-World
        result = self._model.predict(
            frame,
            conf=0.08,
            device=self._yolo_device,
            verbose=False,
        )[0]

        boxes = result.boxes
        detected_by_class: dict[str, list[int]] = defaultdict(list)

        # 1. Rilevamento automatico delle porte con YOLO-World
        current_door_polygons: list[Polygon] = []
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for xyxy, cls_id in zip(xyxy_list, cls_list):
                class_name = sanitize_atom(self._resolve_class_name(int(cls_id)))
                if "door" in class_name or class_name == "doorway":
                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    current_door_polygons.append(box(x1, y1, x2, y2))

        # Se YOLO trova la porta, aggiorniamo la memoria di persistenza
        if current_door_polygons:
            self._last_known_door_polygons = current_door_polygons

        target_polygons = current_door_polygons or self._last_known_door_polygons

        # FALLBACK VLM (GEMINI): Se YOLO e JSON non individuano la porta
        if not target_polygons and not self._manual_areas:
            if self._vlm is not None and not self._vlm_fallback_attempted:
                self._vlm_fallback_attempted = True
                vlm_poly = self._detect_door_with_vlm(frame)
                if vlm_poly is not None:
                    target_polygons = [vlm_poly]
                    self._last_known_door_polygons = target_polygons
                    if self._logger is not None:
                        self._logger.info("Areas mode: VLM fallback detection.", console=True)
                    self._logged_dynamic_area_mode = True

        # CONTROLLO BLOCCANTE: Se neanche il VLM è riuscito a rilevare la porta
        if not target_polygons and not self._manual_areas:
            raise RuntimeError(
                f"Zero-Configuration Failure: Unable to detect door at frame_id={frame_id}."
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
            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for local_index, (xyxy, cls_id) in enumerate(zip(xyxy_list, cls_list), start=1):
                class_name = sanitize_atom(self._resolve_class_name(int(cls_id)))
                if "door" in class_name or class_name == "doorway":
                    continue

                x1, y1, x2, y2 = [float(v) for v in xyxy]
                centroid_x = int(round((x1 + x2) / 2.0))
                centroid_y = int(round((y1 + y2) / 2.0))

                object_id = local_index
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
                    if is_in_door_roi:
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

        return PerceptionFrame(
            frame_id=frame_id,
            facts=tuple(facts),
        )

    def _detect_door_with_vlm(self, frame: np.ndarray) -> Polygon | None:
        """Interroga il VLM (Gemini) come fallback di emergenza se YOLO fallisce."""
        if self._vlm is None:
            return None
        try:
            # Se il classifier è abilitato, proviamo a richiedere la posizione della porta
            classifier = getattr(self._vlm, "_classifier", None)
            if classifier is None or getattr(classifier, "is_disabled", False):
                return None

            h, w = frame.shape[:2]
            # Utilizza il modello Gemini per individuare la porta
            prompt = "Locate the main entrance or door in this image. Return normalized bounding box coordinates as [ymin, xmin, ymax, xmax]."
            response = classifier.analyze_image(frame, prompt) if hasattr(classifier, "analyze_image") else None

            if isinstance(response, (list, tuple)) and len(response) == 4:
                ymin, xmin, ymax, xmax = response
                x1, y1 = float(xmin * w), float(ymin * h)
                x2, y2 = float(xmax * w), float(ymax * h)
                return box(x1, y1, x2, y2)
        except Exception:
            pass
        return None

    def close(self) -> None:
        self._capture.release()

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

        sys.stdout.write(f"\r\033[K[perception] {msg}")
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