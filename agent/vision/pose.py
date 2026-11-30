from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class PoseAnalyzer:
    KEYPOINT_MIN_CONFIDENCE = 0.5
    MIN_TORSO_LENGTH = 15.0
    LEANING_TILT_DEGREES = 25.0
    LYING_TILT_DEGREES = 75.0
    ARM_PERPENDICULAR_TOLERANCE_DEGREES = 30.0

    @staticmethod
    def visible_point(
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray | None,
        indices: tuple[int, ...],
    ) -> np.ndarray | None:
        points = []
        for index in indices:
            if index >= len(keypoints_xy):
                return None
            if (
                keypoints_conf is not None
                and keypoints_conf[index] < PoseAnalyzer.KEYPOINT_MIN_CONFIDENCE
            ):
                return None
            points.append(np.asarray(keypoints_xy[index], dtype=float))
        return np.mean(points, axis=0)

    @staticmethod
    def match_person(
        person_xyxy: tuple[float, float, float, float] | list[float],
        pose_points: Sequence[np.ndarray],
        pose_confidences: Sequence[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        x1, y1, x2, y2 = person_xyxy
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for index, keypoints_xy in enumerate(pose_points):
            if len(keypoints_xy) < 17:
                continue
            keypoints_conf = (
                np.asarray(pose_confidences[index])
                if pose_confidences is not None
                else np.ones(len(keypoints_xy))
            )
            torso = keypoints_xy[[5, 6, 11, 12]]
            torso_x = float(torso[:, 0].mean())
            torso_y = float(torso[:, 1].mean())
            if not (x1 <= torso_x <= x2 and y1 <= torso_y <= y2):
                continue
            distance = (center_x - torso_x) ** 2 + (center_y - torso_y) ** 2
            if best is None or distance < best[0]:
                best = (distance, np.asarray(keypoints_xy), keypoints_conf)
        return None if best is None else (best[1], best[2])

    @staticmethod
    def firearm_arm(
        firearm_xyxy: tuple[float, float, float, float],
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray | None,
    ) -> tuple[str, bool] | None:
        if keypoints_conf is None or len(keypoints_xy) < 17 or len(keypoints_conf) < 17:
            return None
        indices = (5, 6, 9, 10, 11, 12)
        if not all(
            np.isfinite(keypoints_conf[index])
            and keypoints_conf[index] >= PoseAnalyzer.KEYPOINT_MIN_CONFIDENCE
            and np.isfinite(keypoints_xy[index]).all()
            for index in indices
        ):
            return None
        shoulders = (keypoints_xy[5] + keypoints_xy[6]) / 2
        hips = (keypoints_xy[11] + keypoints_xy[12]) / 2
        torso = hips - shoulders
        torso_length = float(np.linalg.norm(torso))
        if torso_length < PoseAnalyzer.MIN_TORSO_LENGTH:
            return None

        # Le distanze sono rapportate al busto per adattarsi alla scala della persona.
        x1, y1, x2, y2 = firearm_xyxy
        matches = []
        arm_angles = []
        for side, shoulder_index, wrist_index in (("left", 5, 9), ("right", 6, 10)):
            wrist = keypoints_xy[wrist_index]
            arm = wrist - keypoints_xy[shoulder_index]
            arm_length = float(np.linalg.norm(arm))
            perpendicular = None
            if arm_length >= torso_length * 0.2:
                # Il prodotto scalare misura lo scostamento dalla perpendicolare.
                projection = abs(float(np.dot(arm, torso)))
                limit = (
                    math.sin(math.radians(PoseAnalyzer.ARM_PERPENDICULAR_TOLERANCE_DEGREES))
                    * arm_length * torso_length
                )
                perpendicular = projection <= limit or math.isclose(projection, limit, rel_tol=1e-6)
            arm_angles.append(perpendicular)
            distance = math.hypot(
                max(x1 - wrist[0], 0, wrist[0] - x2),
                max(y1 - wrist[1], 0, wrist[1] - y2),
            )
            if distance <= torso_length * 0.25:
                matches.append((side, perpendicular))
        if len(matches) != 1:
            return (
                ("both", True)
                if matches and all(angle is True for angle in arm_angles)
                else None
            )
        side, perpendicular = matches[0]
        return None if perpendicular is None else (side, perpendicular)

    @staticmethod
    def estimate_posture(
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray | None = None,
    ) -> str:
        if keypoints_xy is None or len(keypoints_xy) < 17:
            return "unknown"
        shoulders = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (5, 6))
        hips = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (11, 12))
        if shoulders is None or hips is None:
            return "unknown"

        torso_length = float(np.linalg.norm(shoulders - hips))
        if torso_length < PoseAnalyzer.MIN_TORSO_LENGTH:
            return "unknown"

        # L'angolo è calcolato nella proiezione 2D, rispetto alla verticale.
        tilt = float(
            np.degrees(np.arctan2(abs(shoulders[0] - hips[0]), hips[1] - shoulders[1]))
        )
        if tilt >= PoseAnalyzer.LYING_TILT_DEGREES:
            return "lying"
        if tilt >= PoseAnalyzer.LEANING_TILT_DEGREES:
            return "leaning_forward"

        knees = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (13, 14))
        ankles = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (15, 16))
        if knees is not None and ankles is not None:
            if (
                abs(ankles[1] - hips[1]) < 0.5 * torso_length
                and abs(knees[1] - hips[1]) < 0.25 * torso_length
            ):
                return "crouched"
        return "upright"

    @staticmethod
    def has_extended_ankle_in_area(
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray | None,
        door_xyxy: tuple[float, float, float, float] | list[float],
    ) -> bool:
        # La posa suggerisce un calcio solo come euristica: un singolo frame
        # non dimostra né movimento né contatto con la porta.
        for hip_index, knee_index, ankle_index in (
            (11, 13, 15),
            (12, 14, 16),
        ):
            hip = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (hip_index,))
            knee = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (knee_index,))
            ankle = PoseAnalyzer.visible_point(keypoints_xy, keypoints_conf, (ankle_index,))
            if hip is None or knee is None or ankle is None:
                continue
            horizontally_extended = hip[0] < knee[0] < ankle[0] or ankle[0] < knee[0] < hip[0]
            raised_or_horizontal = (
                ankle[1] <= knee[1]
                or abs(ankle[1] - hip[1]) < abs(ankle[0] - hip[0])
            )
            if horizontally_extended and raised_or_horizontal:
                x1, y1, x2, y2 = door_xyxy
                if x1 <= ankle[0] <= x2 and y1 <= ankle[1] <= y2:
                    return True
        return False
