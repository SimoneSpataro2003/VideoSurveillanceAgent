from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
import torch
from shapely.geometry import Polygon

from agent.logging.events import EventLogger
from agent.model.types import Anomaly, Area, CandidateAnomaly, ReasoningResult, TrackAssignment
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.runtime.application import Agent
from agent.vision.experimental import ExperimentalPerception, _Detection, load_experimental_areas
from agent.vision.pose import PoseAnalyzer
from agent.vision.vocabulary import ScenarioVocabulary


class Keypoints:
    def __init__(self) -> None:
        points = torch.zeros((1, 17, 2))
        confidence = torch.zeros((1, 17))
        for joint, point in {5: (25, 30), 6: (35, 30), 11: (25, 55), 12: (35, 55)}.items():
            points[0, joint] = torch.tensor(point)
            confidence[0, joint] = 0.9
        self.xy = points
        self.conf = confidence

    def __len__(self) -> int:
        return len(self.xy)


def results(*, door: bool = True):
    rows = [[10, 10, 60, 90], [35, 40, 55, 60], [20, 12, 30, 20]]
    classes = [0, 1, 2]
    if door:
        rows.append([0, 0, 90, 100])
        classes.append(3)
    world = SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=torch.tensor(rows, dtype=torch.float32),
            cls=torch.tensor(classes),
            conf=torch.tensor([0.9] * len(rows)),
        ),
        names={0: "person", 1: "wrench", 2: "mask", 3: "door"},
    )
    pose = SimpleNamespace(
        boxes=SimpleNamespace(xyxy=torch.tensor([[10, 10, 60, 90]])),
        keypoints=Keypoints(),
        plot=lambda *, img, boxes, labels: img,
    )
    return world, pose


def video(path: Path, frame_count: int = 2) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 100))
    assert writer.isOpened()
    for _ in range(frame_count):
        writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
    writer.release()


def vocabulary() -> ScenarioVocabulary:
    return ScenarioVocabulary(
        doors=frozenset({"door"}),
        suspicious_tools=frozenset({"wrench"}),
        face_coverings=frozenset({"mask"}),
    )


def create_perception(
    tmp_path: Path, *, detected_door: bool = True, areas: list[Area] | None = None,
    factory=None, frame_count: int = 2, scenario_vocabulary: ScenarioVocabulary | None = None,
):
    source = tmp_path / "input.mp4"
    video(source, frame_count)
    world_result, pose_result = results(door=detected_door)
    world = mock.Mock()
    world.predict.return_value = [world_result]
    pose = mock.Mock()
    pose.predict.return_value = [pose_result]
    with mock.patch("agent.vision.experimental.YOLOWorld", return_value=world), \
         mock.patch("agent.vision.experimental.YOLO", return_value=pose):
        perception = ExperimentalPerception(
            video_path=source, output_path=tmp_path / "output.mp4", model_path="world.pt",
            device="cpu", vocabulary=scenario_vocabulary or vocabulary(), areas=areas or [], logger=mock.Mock(),
            door_locator_factory=factory,
        )
    return perception, world, pose


@pytest.mark.parametrize("both_arms", [False, True])
def test_guns_uses_person_and_holding_arm_in_perception(tmp_path: Path, both_arms: bool) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, pose = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, pose_result = results()
    gun_box = [90, 35, 100, 45] if both_arms else [76, 25, 84, 35]
    detection.boxes.xyxy = torch.tensor([[10, 10, 95, 95], gun_box], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1])
    detection.boxes.conf = torch.tensor([0.9, 0.15])
    detection.names = {0: "person", 1: "pistol"}
    for joint, point in {
        5: (40, 30), 6: (50, 30),
        9: (85, 44) if both_arms else (80, 44),
        10: (90, 30) if both_arms else (50, 65),
        11: (40, 70), 12: (50, 70),
    }.items():
        pose_result.keypoints.xy[0, joint] = torch.tensor(point)
        pose_result.keypoints.conf[0, joint] = 0.9
    world.predict.return_value = [detection]
    pose.predict.return_value = [pose_result]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()

    assert "person" in world.set_classes.call_args.args[0]
    assert {"assault rifle", "hunting rifle", "submachine gun"} <= set(
        world.set_classes.call_args.args[0]
    )
    assert world.predict.call_args.kwargs["conf"] == 0.1
    assert world.predict.call_args.kwargs["imgsz"] == 1280
    assert pose.predict.call_args.kwargs["imgsz"] == 960
    expected_fact = (
        "firearm_both_arms_perpendicular(object_1,1)" if both_arms
        else "firearm_held_perpendicular(object_1,1,left)"
    )
    assert expected_fact in frame.facts
    assert "firearm_arm_unresolved(object_1)" not in frame.facts

    logger = EventLogger(str(tmp_path / "reasoner.log"))
    reasoner = DpSrReasoner(
        config=DpSrConfig(
            rules_path=Path(__file__).resolve().parents[1] / "docs/examples/guns/rules.lp",
            read_timeout_s=0.02,
            startup_timeout_s=10.0,
            dpsr_debug=False,
        ),
        logger=logger,
    )
    try:
        reasoner.connect()
        outputs = reasoner.reason(frame)
        outputs.extend(reasoner.drain(max_idle_wait_s=2.0))
    finally:
        reasoner.close()
        logger.close()
    anomalies = [anomaly for output in outputs for anomaly in output.anomalies]
    reason = (
        "both_arms_perpendicular" if both_arms
        else "firearm_arm_perpendicular"
    )
    assert [(a.id, a.type, a.reasons) for a in anomalies] == [("object_1", "aiming", (reason,))]
    assert not [candidate for output in outputs for candidate in output.candidate_anomalies]


def test_firearm_arm_requires_unique_visible_holding_wrist_and_correct_angle() -> None:
    points = np.zeros((17, 2), dtype=float)
    points[5], points[6] = (40, 30), (50, 30)
    points[11], points[12] = (40, 70), (50, 70)
    points[9], points[10] = (80, 30), (50, 65)
    confidence = np.ones(17)
    gun = (76.0, 25.0, 84.0, 35.0)
    assert PoseAnalyzer.firearm_arm(gun, points, confidence) == ("left", True)

    points[9], points[10] = (40, 65), (80, 30)
    assert PoseAnalyzer.firearm_arm((36, 60, 44, 70), points, confidence) == ("left", False)
    points[9], points[10] = (80, 30), (80, 30)
    assert PoseAnalyzer.firearm_arm(gun, points, confidence) == ("both", True)
    assert PoseAnalyzer.firearm_arm((0, 0, 5, 5), points, confidence) is None
    points[10] = (80, 70)
    assert PoseAnalyzer.firearm_arm((76, 25, 84, 70), points, confidence) is None
    points[10] = (50, 65)
    confidence[10] = 0.1
    assert PoseAnalyzer.firearm_arm(gun, points, confidence) is None
    confidence[10] = float("nan")
    assert PoseAnalyzer.firearm_arm(gun, points, confidence) is None


def test_firearm_arm_angle_respects_30_degree_tolerance() -> None:
    points = np.zeros((17, 2), dtype=np.float32)
    points[5], points[6] = (40, 30), (50, 30)
    points[11], points[12] = (40, 70), (50, 70)
    points[10] = (50, 65)
    for direction in (-1, 1):
        for degrees, expected in (
            (-31, False), (-30, True), (-20, True),
            (0, True), (20, True), (30, True), (31, False),
        ):
            radians = np.radians(degrees)
            points[9] = (40 + direction * 40 * np.cos(radians), 30 + 40 * np.sin(radians))
            x, y = points[9]
            assert PoseAnalyzer.firearm_arm(
                (x - 2, y - 2, x + 2, y + 2), points, np.ones(17)
            ) == ("left", expected)


def test_both_arms_must_satisfy_30_degree_tolerance() -> None:
    points = np.zeros((17, 2), dtype=float)
    points[5], points[6] = (40, 30), (50, 30)
    points[11], points[12] = (40, 70), (50, 70)
    points[9] = (80, 30)
    for degrees, expected in (
        (-31, None), (-30, ("both", True)),
        (30, ("both", True)), (31, None),
    ):
        radians = np.radians(degrees)
        points[10] = (50 + 40 * np.cos(radians), 30 + 40 * np.sin(radians))
        x1 = min(points[9, 0], points[10, 0]) - 2
        y1 = min(points[9, 1], points[10, 1]) - 2
        x2 = max(points[9, 0], points[10, 0]) + 2
        y2 = max(points[9, 1], points[10, 1]) + 2
        assert PoseAnalyzer.firearm_arm(
            (x1, y1, x2, y2), points, np.ones(17)
        ) == expected


def test_firearm_pose_facts_treat_ambiguous_associations_as_unresolved() -> None:
    perception = ExperimentalPerception.__new__(ExperimentalPerception)
    perception._vocabulary = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    _, pose = results()
    for joint, point in {
        5: (40, 30), 6: (50, 30), 9: (80, 30), 10: (50, 65),
        11: (40, 70), 12: (50, 70),
    }.items():
        pose.keypoints.xy[0, joint] = torch.tensor(point)
        pose.keypoints.conf[0, joint] = 0.9
    firearm = _Detection("object_1", "pistol", 0.9, (76, 25, 84, 35))
    person = _Detection(1, "person", 0.9, (10, 10, 95, 95))
    other_overlapping = _Detection(2, "person", 0.9, (75, 20, 95, 90))
    other_pose_match = _Detection(2, "person", 0.9, (30, 20, 60, 90))
    unresolved = ["firearm_arm_unresolved(object_1)"]
    assert perception._firearm_pose_facts(pose, [firearm]) == unresolved
    assert perception._firearm_pose_facts(pose, [person, other_overlapping, firearm]) == unresolved
    assert perception._firearm_pose_facts(pose, [person, other_pose_match, firearm]) == unresolved

    pose.keypoints.xy[0, 10] = torch.tensor((80, 30))
    assert perception._firearm_pose_facts(pose, [person, other_overlapping, firearm]) == unresolved
    pose.keypoints.xy = torch.cat((pose.keypoints.xy, pose.keypoints.xy))
    pose.keypoints.conf = torch.cat((pose.keypoints.conf, pose.keypoints.conf))
    assert perception._firearm_pose_facts(pose, [person, firearm]) == unresolved
    pose.keypoints = None
    assert perception._firearm_pose_facts(pose, [person, firearm]) == unresolved


@pytest.mark.parametrize("fallback_resolves", [False, True])
def test_guns_retries_uncertain_arm_pose_at_alternate_scale(
    tmp_path: Path, fallback_resolves: bool,
) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, pose = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, primary = results()
    _, fallback = results()
    detection.boxes.xyxy = torch.tensor([[10, 10, 95, 95], [76, 25, 84, 35]], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1])
    detection.boxes.conf = torch.tensor([0.9, 0.9])
    detection.names = {0: "person", 1: "rifle"}
    for result in (primary, fallback):
        for joint, point in {
            5: (40, 30), 6: (50, 30), 9: (80, 30), 10: (50, 65),
            11: (40, 70), 12: (50, 70),
        }.items():
            result.keypoints.xy[0, joint] = torch.tensor(point)
            result.keypoints.conf[0, joint] = 0.9
    primary.keypoints.conf[0, 9] = 0.1
    if not fallback_resolves:
        fallback.keypoints.conf[0, 9] = 0.1
    world.predict.return_value = [detection]
    pose.predict.side_effect = [[primary], [fallback]]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()
    assert [call.kwargs["imgsz"] for call in pose.predict.call_args_list] == [960, 864]
    assert ("firearm_held_perpendicular(object_1,1,left)" in frame.facts) == fallback_resolves
    assert ("firearm_arm_unresolved(object_1)" in frame.facts) != fallback_resolves


def test_guns_does_not_retry_a_confident_non_perpendicular_arm(tmp_path: Path) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, pose = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, pose_result = results()
    detection.boxes.xyxy = torch.tensor([[10, 10, 95, 95], [36, 60, 44, 70]], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1])
    detection.boxes.conf = torch.tensor([0.9, 0.9])
    detection.names = {0: "person", 1: "rifle"}
    for joint, point in {
        5: (40, 30), 6: (50, 30), 9: (40, 65), 10: (80, 30),
        11: (40, 70), 12: (50, 70),
    }.items():
        pose_result.keypoints.xy[0, joint] = torch.tensor(point)
        pose_result.keypoints.conf[0, joint] = 0.9
    world.predict.return_value = [detection]
    pose.predict.return_value = [pose_result]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()
    assert pose.predict.call_count == 1
    assert not any(fact.startswith(("firearm_held_", "firearm_both_", "firearm_arm_")) for fact in frame.facts)


def test_guns_firearm_confidence_does_not_lower_person_threshold(tmp_path: Path) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, _ = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, _ = results()
    detection.boxes.xyxy = torch.tensor([
        [10, 10, 95, 95], [76, 25, 84, 35], [60, 25, 70, 35],
    ], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1, 1])
    detection.boxes.conf = torch.tensor([0.24, 0.15, 0.09])
    detection.names = {0: "person", 1: "pistol"}
    world.predict.return_value = [detection]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()
    assert "object(object_1,pistol,80,30)" in frame.facts
    assert "firearm_arm_unresolved(object_1)" in frame.facts
    assert not any(f.startswith("object(1,person,") for f in frame.facts)
    assert not any("pistol,65,30" in f for f in frame.facts)


def test_robbery_uses_configured_firearm_threshold_without_lowering_other_thresholds(
    tmp_path: Path,
) -> None:
    robbery = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/robbery/perception.json"
    )
    perception, world, _ = create_perception(tmp_path, scenario_vocabulary=robbery)
    detection, _ = results()
    detection.boxes.xyxy = torch.tensor([
        [10, 10, 95, 95], [40, 35, 55, 45], [60, 25, 70, 35],
        [20, 12, 30, 20], [70, 10, 90, 90], [35, 50, 55, 60], [25, 65, 45, 75],
    ], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1, 1, 2, 0, 3, 3])
    detection.boxes.conf = torch.tensor([0.9, 0.03, 0.019, 0.21, 0.24, 0.24, 0.30])
    detection.names = {0: "person", 1: "pistol", 2: "mask", 3: "knife"}
    world.predict.return_value = [detection]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()
    assert world.predict.call_args.kwargs["conf"] == 0.02
    assert "weapon_class(knife)" in frame.facts
    assert "firearm_class(pistol)" in frame.facts
    assert "face_covering_class(mask)" in frame.facts
    assert not any(fact.startswith("suspicious_tool_class(") for fact in frame.facts)
    assert "object(object_1,pistol,48,40)" in frame.facts
    assert "person_tool_overlap(1,object_1)" in frame.facts
    assert "object(object_3,knife,35,70)" in frame.facts
    assert "person_tool_overlap(1,object_3)" in frame.facts
    assert "person_face_covering(1,mask)" in frame.facts
    assert not any("pistol,65,30" in fact or "knife,45,55" in fact for fact in frame.facts)
    assert sum(",person," in fact for fact in frame.facts if fact.startswith("object(")) == 1


def test_guns_deduplicates_overlapping_firearm_labels_but_keeps_distinct_boxes(tmp_path: Path) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, _ = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, _ = results()
    detection.boxes.xyxy = torch.tensor([
        [10, 10, 95, 95], [40, 35, 75, 45], [42, 36, 74, 44], [10, 70, 30, 80],
    ], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 1, 2, 1])
    detection.boxes.conf = torch.tensor([0.9, 0.4, 0.8, 0.3])
    detection.names = {0: "person", 1: "rifle", 2: "submachine gun"}
    world.predict.return_value = [detection]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()
    assert "object(1,person,52,52)" in frame.facts
    assert "object(object_1,submachine_gun,58,40)" in frame.facts
    assert "object(object_2,rifle,20,75)" in frame.facts
    assert sum(f.startswith("threat_object(") for f in frame.facts) == 2


def test_person_tracking_preserves_other_detection_and_pose_facts(tmp_path: Path) -> None:
    perception, world, pose = create_perception(tmp_path)
    try:
        first = perception.next_frame()
        second = perception.next_frame()
    finally:
        perception.close()
    assert "untracked_frame" in first.facts
    assert "coordinate_scale(2)" in first.facts
    assert "object(1,person,35,50)" in first.facts
    assert "person_bbox(1,20,20,120,180)" in first.facts
    assert "person_at_entrance(1,door_roi_1)" in first.facts
    assert "object_bbox(object_1,70,80,110,120)" in first.facts
    assert "threat_object(object_1)" in first.facts
    assert "face_bbox(face_1,mask,40,24,60,40)" in first.facts
    assert not any(fact.startswith("face_bbox(object_") for fact in first.facts)
    assert "person_face_covering(1,mask)" in first.facts
    assert "pose_bbox(pose_1,20,20,120,180)" in first.facts
    assert "pose_keypoint(pose_1,5,50,60)" in first.facts
    mask_ids = [
        detection.identifier
        for record in perception._records
        for detection in record
        if detection.class_name == "mask"
    ]
    assert mask_ids == ["face_1", "face_1"]
    progress_calls = perception._logger.perception_progress.call_args_list
    assert [call.args[1]["mask"] for call in progress_calls] == [
        ["face_1"],
        ["face_1"],
    ]
    assert not any(f.startswith(("in_area(", "wearing_face_covering(")) for f in first.facts)
    assert "object(1,person,35,50)" in second.facts
    assert "object_bbox(object_4,70,80,110,120)" in second.facts
    assert "face_bbox(face_1,mask,40,24,60,40)" in second.facts
    assert not any(fact.startswith("face_bbox(object_") for fact in second.facts)
    assert "person_face_covering(1,mask)" in second.facts
    assert world.predict.call_count == pose.predict.call_count == 2
    assert "imgsz" not in world.predict.call_args.kwargs
    assert "imgsz" not in pose.predict.call_args.kwargs
    world.track.assert_not_called()
    pose.track.assert_not_called()


@pytest.mark.parametrize(("mask_confidence", "mask_detected"), [(0.19, False), (0.21, True), (0.24, True)])
def test_face_covering_confidence_does_not_lower_other_detection_thresholds(
    tmp_path: Path, mask_confidence: float, mask_detected: bool
) -> None:
    perception, world, pose = create_perception(tmp_path)
    perception._vocabulary = replace(perception._vocabulary, face_covering_min_confidence=0.20)
    detection, _ = results()
    detection.boxes.xyxy = torch.tensor([
        [10, 10, 60, 90], [20, 12, 30, 20], [35, 40, 55, 60],
        [35, 40, 55, 60], [0, 0, 90, 100], [0, 0, 90, 100], [70, 10, 90, 90],
    ], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0, 2, 1, 1, 3, 3, 0])
    detection.boxes.conf = torch.tensor([0.9, mask_confidence, 0.24, 0.26, 0.24, 0.9, 0.24])
    world.predict.return_value = [detection]
    try:
        frame = perception.next_frame()
    finally:
        perception.close()

    assert ("person_face_covering(1,mask)" in frame.facts) is mask_detected
    assert sum(fact.startswith("threat_object(") for fact in frame.facts) == 1
    assert sum(fact.startswith("object(") and ",person," in fact for fact in frame.facts) == 1
    assert sum(fact.startswith("area(") for fact in frame.facts) == 1
    assert world.predict.call_args.kwargs["conf"] == 0.20
    assert pose.predict.call_args.kwargs["conf"] == 0.25


def test_face_covering_is_associated_with_nearest_person_head(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    detections = [
        _Detection(1, "person", 0.9, (10, 10, 50, 90)),
        _Detection(2, "person", 0.9, (35, 10, 75, 90)),
        _Detection("object_1", "mask", 0.9, (48, 20, 58, 30)),
        _Detection("object_2", "mask", 0.9, (20, 70, 30, 80)),
    ]
    try:
        perception._scale = 2
        facts = perception._detection_facts(detections, [])
    finally:
        perception.close()
    assert [fact for fact in facts if fact.startswith("person_face_covering(")] == [
        "person_face_covering(2,mask)"
    ]


def test_person_at_entrance_identifies_each_overlapping_area(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    areas = [
        Area("first", "entrance_zone", Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])),
        Area("second", "entrance_zone", Polygon([(40, 0), (80, 0), (80, 50), (40, 50)])),
        Area("outside", "entrance_zone", Polygon([(80, 0), (100, 0), (100, 50), (80, 50)])),
    ]
    try:
        perception._scale = 2
        facts = perception._detection_facts(
            [_Detection(1, "person", 0.9, (20, 10, 60, 40))], areas
        )
    finally:
        perception.close()
    assert {fact for fact in facts if fact.startswith("person_at_entrance(")} == {
        "person_at_entrance(1,first)", "person_at_entrance(1,second)"
    }
    assert not any(fact.startswith("person_at_door(") for fact in facts)


def test_explain_event_selects_detection_for_frame_and_track_id(tmp_path: Path) -> None:
    perception, world, _ = create_perception(tmp_path)
    try:
        perception.next_frame()
        perception.record_track_assignments((TrackAssignment("object_1", "42", 0),))
        output = tmp_path / "explanation.png"
        with mock.patch("agent.vision.experimental.LimeDetectionExplainer") as explainer:
            explainer.return_value.explain.return_value = True
            assert perception.explain_event(0, "42", output)
            explainer.assert_called_once_with(world, "cpu")
            args = explainer.return_value.explain.call_args.args
            assert isinstance(args[0], np.ndarray) and args[0].shape == (100, 100, 3)
            assert args[2] == output
            assert (args[1].identifier, args[1].class_name, args[1].xyxy) == (
                "object_1", "wrench", (35.0, 40.0, 55.0, 60.0)
            )
            assert not perception.explain_event(0, "999", output)
            with pytest.raises(ValueError, match="Unknown frame"):
                perception.explain_event(-1, "42", output)
            explainer.return_value.explain.side_effect = OSError("read failed")
            with pytest.raises(OSError, match="read failed"):
                perception.explain_event(0, "42", output)
    finally:
        perception.close()


def test_guns_explanation_uses_firearm_detection_resolution(tmp_path: Path) -> None:
    guns = ScenarioVocabulary.from_config_file(
        Path(__file__).resolve().parents[1] / "docs/examples/guns/perception.json"
    )
    perception, world, _ = create_perception(tmp_path, scenario_vocabulary=guns)
    detection, _ = results()
    detection.boxes.xyxy = torch.tensor([[35, 40, 55, 60]], dtype=torch.float32)
    detection.boxes.cls = torch.tensor([0])
    detection.boxes.conf = torch.tensor([0.3])
    detection.names = {0: "rifle"}
    world.predict.return_value = [detection]
    try:
        perception.next_frame()
        with mock.patch("agent.vision.experimental.LimeDetectionExplainer") as explainer:
            explainer.return_value.explain.return_value = True
            assert perception.explain_event(0, "object_1", tmp_path / "explanation.png")
            explainer.assert_called_once_with(world, "cpu", image_size=1280)
            assert explainer.return_value.explain.call_args.args[1].class_name == "rifle"
    finally:
        perception.close()


def test_pose_facts_recognize_extended_leg_below_knee_at_door(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    points = np.zeros((1, 17, 2), dtype=np.float32)
    for index, point in {
        5: (541, 316), 6: (607, 314), 11: (541, 434), 12: (604, 434),
        13: (575, 423), 14: (729, 390), 15: (567, 489), 16: (799, 437),
    }.items():
        points[0, index] = point
    keypoints = Keypoints()
    keypoints.xy = torch.tensor(points)
    keypoints.conf = torch.ones((1, 17))
    pose = SimpleNamespace(
        boxes=SimpleNamespace(xyxy=torch.tensor([[507, 205, 872, 564]])),
        keypoints=keypoints,
    )
    detection = _Detection(1, "person", 0.9, (510, 210, 855, 562))
    area = Area("door", "entrance_zone", Polygon([(759, 0), (916, 0), (916, 671), (759, 671)]))
    try:
        perception._frame_size = (1280, 720)
        perception._scale = 2
        assert "kicking_at_door(1)" in perception._pose_facts(pose, [detection], [area])
    finally:
        perception.close()


def test_person_track_survives_30_missing_frames_and_expires_afterwards(tmp_path: Path) -> None:
    area = Area("door", "entrance_zone", Polygon([(0, 0), (90, 0), (90, 100), (0, 100)]))
    perception, world, _ = create_perception(tmp_path, areas=[area], frame_count=66)
    person, _ = results(door=False)
    empty, _ = results(door=False)
    empty.boxes.xyxy = torch.empty((0, 4))
    empty.boxes.cls = torch.empty(0)
    empty.boxes.conf = torch.empty(0)
    world.predict.side_effect = (
        [[person]] + [[empty]] * 30 + [[person]] + [[empty]] * 31 + [[person]] * 3
    )
    try:
        frames = [perception.next_frame() for _ in range(66)]
    finally:
        perception.close()

    def person_id(frame) -> str:
        return next(fact.split(",", 1)[0][7:] for fact in frame.facts if ",person," in fact)

    assert person_id(frames[0]) == person_id(frames[31]) == "1"
    assert person_id(frames[64]) == "2"
    assert person_id(frames[65]) == "2"
    assert perception._logger.warning.called


def test_people_keep_distinct_ids_when_detection_order_changes(tmp_path: Path) -> None:
    area = Area("door", "entrance_zone", Polygon([(0, 0), (90, 0), (90, 100), (0, 100)]))
    perception, world, _ = create_perception(tmp_path, areas=[area])
    first, _ = results(door=False)
    first.boxes.xyxy = torch.tensor([[10, 10, 35, 90], [60, 10, 85, 90]], dtype=torch.float32)
    first.boxes.cls = torch.tensor([0, 0])
    first.boxes.conf = torch.tensor([0.9, 0.9])
    second, _ = results(door=False)
    second.boxes.xyxy = first.boxes.xyxy.flip(0)
    second.boxes.cls = first.boxes.cls
    second.boxes.conf = first.boxes.conf
    world.predict.side_effect = [[first], [second]]
    try:
        frames = [perception.next_frame(), perception.next_frame()]
    finally:
        perception.close()
    people = [
        {fact.split(",")[2]: fact.split(",")[0] for fact in frame.facts if ",person," in fact}
        for frame in frames
    ]
    assert people[0] == people[1]
    assert len(set(people[0].values())) == 2


def test_frame_progress_reports_yolo_detections_as_they_are_processed(tmp_path: Path) -> None:
    area = Area("door", "entrance_zone", Polygon([(0, 0), (50, 0), (50, 50), (0, 50)]))
    perception, world, _ = create_perception(tmp_path, areas=[area])
    first_world, _ = results()
    second_world, _ = results(door=False)
    second_world.boxes.xyxy = torch.empty((0, 4))
    second_world.boxes.cls = torch.empty(0)
    second_world.boxes.conf = torch.empty(0)
    world.predict.side_effect = [[first_world], [second_world]]
    output = io.StringIO()
    logger = EventLogger(str(tmp_path / "agent.log"), console_stream=output)
    perception._logger = logger
    try:
        perception.next_frame()
        assert "frame: 0 | Found 4 objects" in output.getvalue()
        assert "person (1; ids: 1)" in output.getvalue()
        assert "wrench (1; ids: object_1)" in output.getvalue()
        perception.next_frame()
        assert "frame: 1 | Found 0 objects." in output.getvalue()
    finally:
        perception.close()
        logger.close()


def test_annotated_video_path_and_warnings_are_logged_not_printed(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    output = io.StringIO()
    path = tmp_path / "agent.log"
    with EventLogger(str(path), console_stream=output) as logger:
        perception._logger = logger
        try:
            perception.next_frame()
            perception.write_debug_video({}, {})
        finally:
            perception.close()
    assert "[warning]" not in output.getvalue()
    assert "Annotated video:" not in output.getvalue()
    assert "ASP geometry uses a coordinate step" in path.read_text()
    assert f"Annotated video: {tmp_path / 'output.mp4'}" in path.read_text()
    assert (tmp_path / "output.mp4").is_file()


def test_face_covering_labels_use_associated_person_ids(tmp_path: Path) -> None:
    perception, world, _ = create_perception(tmp_path, frame_count=2)
    first, _ = results()
    first.boxes.xyxy = torch.tensor([
        [10, 10, 35, 90], [60, 10, 85, 90],
        [15, 12, 25, 20], [65, 12, 75, 20], [40, 70, 50, 80], [0, 0, 100, 100],
    ], dtype=torch.float32)
    first.boxes.cls = torch.tensor([0, 0, 2, 2, 2, 3])
    first.boxes.conf = torch.tensor([0.9] * 6)
    second, _ = results()
    second.boxes.xyxy = first.boxes.xyxy[[1, 0, 2, 3, 4, 5]]
    second.boxes.cls = first.boxes.cls
    second.boxes.conf = first.boxes.conf
    world.predict.side_effect = [[first], [second]]
    try:
        frames = [perception.next_frame(), perception.next_frame()]
        perception.record_track_assignments((
            TrackAssignment("1", "42", 0), TrackAssignment("1", "42", 1),
        ))
        with mock.patch("agent.vision.experimental.cv2.putText", wraps=cv2.putText) as put_text, \
             mock.patch("agent.vision.experimental.cv2.rectangle", wraps=cv2.rectangle) as rectangle:
            perception.write_debug_video(
                {"42": {1}, "2": {1}},
                {
                    "object_1": {0},
                    "face_1": {0},
                    "face_2": {1},
                    "object_6": {1},
                    "object_7": {1},
                },
                {"42": {1}},
            )
    finally:
        perception.close()

    labels = [call.args[1] for call in put_text.call_args_list]
    assert labels.count("mask persona=42 0.90") == 2
    assert labels.count("mask persona=2 0.90") == 2
    assert labels.count("mask persona=non_associata 0.90") == 2
    assert all(not label.startswith("mask id=") for label in labels)
    assert "face_bbox(face_1,mask,30,24,50,40)" in frames[0].facts
    assert "face_bbox(face_1,mask,30,24,50,40)" in frames[1].facts
    assert "person_face_covering(1,mask)" in frames[0].facts
    assert "person_face_covering(1,mask)" in frames[1].facts
    mask_boxes = [
        call.args[3] for call in rectangle.call_args_list
        if call.args[1:3] == ((15, 12), (25, 20))
    ]
    assert mask_boxes == [(0, 165, 255), (0, 0, 255)]
    other_mask_boxes = [
        call.args[3] for call in rectangle.call_args_list
        if call.args[1:3] == ((65, 12), (75, 20))
    ]
    assert other_mask_boxes[-1] == (0, 165, 255)
    unassociated_boxes = [
        call.args[3] for call in rectangle.call_args_list
        if call.args[1:3] == ((40, 70), (50, 80))
    ]
    assert unassociated_boxes[-1] == (0, 165, 255)


def test_manual_area_and_detected_door_prevent_gemini_calls(tmp_path: Path) -> None:
    area = Area("door", "entrance_zone", Polygon([(0, 0), (50, 0), (70, 100), (0, 100)]))
    factory = mock.Mock()
    perception, _, _ = create_perception(tmp_path, detected_door=False, areas=[area], factory=factory)
    try:
        facts = perception.next_frame().facts
        assert "area_edge(door,1,100,0,140,200)" in facts
    finally:
        perception.close()
    factory.assert_not_called()

    perception, _, _ = create_perception(tmp_path, detected_door=True, factory=factory)
    try:
        perception.next_frame()
    finally:
        perception.close()
    factory.assert_not_called()


def test_missing_door_calls_gemini_once_and_closes_it(tmp_path: Path) -> None:
    locator = mock.Mock()
    locator.locate_door.return_value = (0.1, 0.2, 0.8, 0.9, 0.8)
    factory = mock.Mock(return_value=locator)
    perception, _, _ = create_perception(tmp_path, detected_door=False, factory=factory)
    try:
        first = perception.next_frame()
        second = perception.next_frame()
    finally:
        perception.close()
    assert "door_bbox(door_roi,20,40,160,180)" in first.facts
    assert "door_bbox(door_roi,20,40,160,180)" in second.facts
    factory.assert_called_once_with()
    locator.locate_door.assert_called_once_with(str(tmp_path / "input.mp4"))
    locator.close.assert_called_once_with()


def test_door_is_selected_per_frame_with_manual_fallback(tmp_path: Path) -> None:
    area = Area("manual", "entrance_zone", Polygon([(0, 0), (50, 0), (50, 50), (0, 50)]))
    factory = mock.Mock()
    perception, world, _ = create_perception(tmp_path, areas=[area], factory=factory)
    world.predict.side_effect = [[results(door=True)[0]], [results(door=False)[0]]]
    try:
        first = perception.next_frame()
        second = perception.next_frame()
        with mock.patch("agent.vision.experimental.cv2.polylines", wraps=cv2.polylines) as draw:
            perception.write_debug_video({}, {})
        assert draw.call_count == 2
        assert draw.call_args_list[0].args[1][0][:, 0].max() == 90
        assert draw.call_args_list[1].args[1][0][:, 0].max() == 50
    finally:
        perception.close()
    assert "door_bbox(door_roi_1,0,0,180,200)" in first.facts
    assert "door_bbox(manual,0,0,100,100)" in second.facts
    assert not any(f.startswith("door_bbox(door_roi_1,") for f in second.facts)
    factory.assert_not_called()


def test_gemini_is_lazily_called_if_door_disappears(tmp_path: Path) -> None:
    locator = mock.Mock()
    locator.locate_door.return_value = (0.1, 0.2, 0.8, 0.9, 0.8)
    factory = mock.Mock(return_value=locator)
    perception, world, _ = create_perception(tmp_path, factory=factory, frame_count=4)
    world.predict.side_effect = [
        [results(door=True)[0]], [results(door=False)[0]],
        [results(door=True)[0]], [results(door=False)[0]],
    ]
    try:
        first = perception.next_frame()
        factory.assert_not_called()
        second = perception.next_frame()
        third = perception.next_frame()
        fourth = perception.next_frame()
    finally:
        perception.close()
    assert "door_bbox(door_roi_1,0,0,180,200)" in first.facts
    assert "door_bbox(door_roi,20,40,160,180)" in second.facts
    assert "door_bbox(door_roi_1,0,0,180,200)" in third.facts
    assert "door_bbox(door_roi,20,40,160,180)" in fourth.facts
    factory.assert_called_once_with()
    locator.close.assert_called_once_with()


def test_missing_door_without_fallback_is_an_error(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path, detected_door=False)
    try:
        with pytest.raises(RuntimeError, match="did not detect a door"):
            perception.next_frame()
    finally:
        perception.close()


def test_invalid_areas_are_not_silently_discarded(tmp_path: Path) -> None:
    path = tmp_path / "areas.json"
    path.write_text('{"areas":[{"id":"door","polygon":[[0,0],[1,1],[2,2]]}]}')
    with pytest.raises(ValueError, match="Invalid polygon"):
        load_experimental_areas(path)


def test_delayed_reasoner_results_color_the_corresponding_frames(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    reasoner = mock.Mock()
    reasoner.reason.return_value = []
    reasoner.drain.return_value = [
        ReasoningResult(
            (Anomaly("42", 0, 0, "thief"),), (), (TrackAssignment("1", "42", 0),)
        )
    ]
    visual_reasoner = mock.Mock()
    agent = Agent(
        perception=perception, reasoner=reasoner, visual_language_model=visual_reasoner,
        logger=mock.Mock(), output_dir=tmp_path, video_name="input",
    )
    agent.run()
    assert reasoner.reason.call_count == 2
    capture = cv2.VideoCapture(str(tmp_path / "output.mp4"))
    try:
        ok, first = capture.read()
        assert ok
        ok, second = capture.read()
        assert ok
    finally:
        capture.release()
    # Sample the top of the person box away from the label.
    assert int(first[10, 50, 2]) > int(first[10, 50, 0]) + 50
    assert int(second[10, 50, 0]) > int(second[10, 50, 2]) + 50
    assert not (tmp_path / "frames").exists()


def test_agent_colors_face_only_for_confirmed_thief(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    reasoner = mock.Mock()
    reasoner.reason.return_value = []
    reasoner.drain.return_value = [
        ReasoningResult(
            (Anomaly("1", 0, 0, "thief", ("prolonged_posture",)),),
            (),
        ),
        ReasoningResult(
            (Anomaly("1", 1, 1, "other"),),
            (),
        ),
    ]
    agent = Agent(
        perception=perception, reasoner=reasoner, visual_language_model=mock.Mock(),
        logger=mock.Mock(), output_dir=tmp_path, video_name="input",
        explain_event=lambda *_: True,
    )
    with mock.patch("agent.vision.experimental.cv2.rectangle", wraps=cv2.rectangle) as rectangle:
        agent.run()

    face_colors = [
        call.args[3] for call in rectangle.call_args_list
        if call.args[1:3] == ((20, 12), (30, 20))
    ]
    assert face_colors == [(0, 0, 255), (255, 180, 0)]


def test_track_assignment_rejects_unknown_or_conflicting_detections(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    try:
        perception.next_frame()
        perception.record_track_assignments((TrackAssignment("1", "42", 0),))
        with pytest.raises(ValueError, match="Conflicting"):
            perception.record_track_assignments((TrackAssignment("1", "43", 0),))
        with pytest.raises(ValueError, match="Unknown detection"):
            perception.record_track_assignments((TrackAssignment("999", "42", 0),))
        with pytest.raises(ValueError, match="Unknown frame"):
            perception.record_track_assignments((TrackAssignment("1", "42", -1),))
    finally:
        perception.close()


def test_experimental_facts_drive_real_dpsr_anomalies(tmp_path: Path) -> None:
    perception, _, _ = create_perception(tmp_path)
    perception._vocabulary = replace(perception._vocabulary, prolonged_face_covering_frames=1)
    log = tmp_path / "agent.log"
    logger = EventLogger(str(log))
    rules = Path(__file__).resolve().parents[1] / "docs/examples/burglary/rules.lp"
    reasoner = DpSrReasoner(
        config=DpSrConfig(rules_path=rules, read_timeout_s=0.02, startup_timeout_s=10, dpsr_debug=False),
        logger=logger,
        require_frame_results=True,
    )
    try:
        reasoner.connect()
        Agent(
            perception=perception, reasoner=reasoner, visual_language_model=mock.Mock(),
            logger=logger, output_dir=tmp_path, video_name="input",
        ).run()
    finally:
        perception.close()
        reasoner.close()
        logger.close()
    text = log.read_text()
    assert "anomaly(1,thief,0,0)" in text
    assert "anomaly(1,thief,0,1)" in text
    assert "[anomaly] thief detected: 0.0s (frame 0) - 0.1s (frame 1) | reasons: prolonged_face_covering" in text
    assert "[potential-anomaly]" not in text
    assert not (tmp_path / "frames").exists()
    assert (tmp_path / "output.mp4").is_file()


def test_face_covering_facts_drive_real_dpsr_sequence(tmp_path: Path) -> None:
    perception, world, _ = create_perception(tmp_path, frame_count=4)
    perception._vocabulary = replace(perception._vocabulary, prolonged_face_covering_frames=3)
    masked, _ = results()
    masked.boxes.xyxy = masked.boxes.xyxy[[0, 2, 3]]
    masked.boxes.cls = masked.boxes.cls[[0, 2, 3]]
    masked.boxes.conf = masked.boxes.conf[[0, 2, 3]]
    unmasked, _ = results()
    unmasked.boxes.xyxy = unmasked.boxes.xyxy[[0, 3]]
    unmasked.boxes.cls = unmasked.boxes.cls[[0, 3]]
    unmasked.boxes.conf = unmasked.boxes.conf[[0, 3]]
    world.predict.side_effect = [[masked], [masked], [masked], [unmasked]]
    logger = EventLogger(str(tmp_path / "agent.log"))
    rules = Path(__file__).resolve().parents[1] / "docs/examples/burglary/rules.lp"
    reasoner = DpSrReasoner(
        config=DpSrConfig(rules_path=rules, read_timeout_s=0.02, startup_timeout_s=10, dpsr_debug=False),
        logger=logger,
        require_frame_results=True,
    )
    try:
        reasoner.connect()
        results_by_frame = []
        for _ in range(4):
            results_by_frame.extend(reasoner.reason(perception.next_frame()))
        results_by_frame.extend(reasoner.drain(max_idle_wait_s=30))
    finally:
        perception.close()
        reasoner.close()
        logger.close()

    events = [anomaly for result in results_by_frame for anomaly in result.anomalies if anomaly.type == "thief"]
    assert any(
        (event.id, event.start_frame_id, event.end_frame_id, event.reasons)
        == ("1", 0, 2, ("prolonged_face_covering",))
        for event in events
    )
    assert any(
        (event.id, event.start_frame_id, event.end_frame_id, event.reasons)
        == ("1", 3, 3, ("known_thief",))
        for event in events
    )


def test_agent_colors_face_red_after_real_dpsr_confirmation(tmp_path: Path) -> None:
    perception, world, _ = create_perception(tmp_path, frame_count=4)
    perception._vocabulary = replace(perception._vocabulary, prolonged_face_covering_frames=3)
    masked, _ = results()
    masked.boxes.xyxy = masked.boxes.xyxy[[0, 2, 3]]
    masked.boxes.cls = masked.boxes.cls[[0, 2, 3]]
    masked.boxes.conf = masked.boxes.conf[[0, 2, 3]]
    world.predict.return_value = [masked]
    logger = EventLogger(str(tmp_path / "agent.log"))
    explained_frames = []
    rules = Path(__file__).resolve().parents[1] / "docs/examples/burglary/rules.lp"
    reasoner = DpSrReasoner(
        config=DpSrConfig(rules_path=rules, read_timeout_s=0.02, startup_timeout_s=10, dpsr_debug=False),
        logger=logger,
        require_frame_results=True,
    )
    try:
        reasoner.connect()
        agent = Agent(
            perception=perception, reasoner=reasoner, visual_language_model=mock.Mock(),
            logger=logger, output_dir=tmp_path, video_name="input",
            explain_event=lambda frame_id, detection_id, _path: (
                explained_frames.append((frame_id, detection_id)) or True
            ),
        )
        with mock.patch("agent.vision.experimental.cv2.rectangle", wraps=cv2.rectangle) as rectangle:
            agent.run()
    finally:
        perception.close()
        reasoner.close()
        logger.close()

    face_colors = [
        call.args[3] for call in rectangle.call_args_list
        if call.args[1:3] == ((20, 12), (30, 20))
    ]
    assert face_colors == [(0, 0, 255)] * 4
    assert explained_frames == [(0, "1")]
    assert "thief detected: 0.0s (frame 0)" in (tmp_path / "agent.log").read_text()


def test_thief_stays_red_when_next_frame_has_no_evidence(tmp_path: Path) -> None:
    perception, world, _ = create_perception(tmp_path)
    perception._vocabulary = replace(perception._vocabulary, prolonged_face_covering_frames=1)
    first_world, _ = results()
    second_world, _ = results()
    second_world.boxes.xyxy = second_world.boxes.xyxy[[0, 3]]
    second_world.boxes.cls = second_world.boxes.cls[[0, 3]]
    second_world.boxes.conf = second_world.boxes.conf[[0, 3]]
    world.predict.side_effect = [[first_world], [second_world]]
    logger = EventLogger(str(tmp_path / "agent.log"))
    rules = Path(__file__).resolve().parents[1] / "docs/examples/burglary/rules.lp"
    reasoner = DpSrReasoner(
        config=DpSrConfig(rules_path=rules, read_timeout_s=0.02, startup_timeout_s=10, dpsr_debug=False),
        logger=logger,
        require_frame_results=True,
    )
    try:
        reasoner.connect()
        Agent(
            perception=perception, reasoner=reasoner, visual_language_model=mock.Mock(),
            logger=logger, output_dir=tmp_path, video_name="input",
        ).run()
    finally:
        perception.close()
        reasoner.close()
        logger.close()

    text = (tmp_path / "agent.log").read_text()
    assert "anomaly(1,thief,1)" in text
    assert "anomaly_reason(1,thief,known_thief)" in text
    capture = cv2.VideoCapture(str(tmp_path / "output.mp4"))
    try:
        assert capture.read()[0]
        ok, second = capture.read()
        assert ok
    finally:
        capture.release()
    assert int(second[10, 50, 2]) > int(second[10, 50, 0]) + 50
