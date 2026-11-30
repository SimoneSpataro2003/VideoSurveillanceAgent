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
    factory=None, frame_count: int = 2,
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
            device="cpu", vocabulary=vocabulary(), areas=areas or [], logger=mock.Mock(),
            door_locator_factory=factory,
        )
    return perception, world, pose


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
            (Anomaly("1", 0, 0, "thief", ("prolonged_posture_at_door",)),),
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
    assert "anomaly(1,thief,0)" in text
    assert "anomaly(1,thief,1)" in text
    assert "[anomaly] thief detected: 0.0s (frame 0) - 0.1s (frame 1) | reasons: person_with_tool_at_door" in text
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
        == ("1", 0, 2, ("prolonged_face_covering_at_door",))
        for event in events
    )
    assert any(
        (event.id, event.start_frame_id, event.end_frame_id, event.reasons)
        == ("1", 3, 3, ("previously_identified_thief",))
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
    assert "previously_identified_thief" in text
    capture = cv2.VideoCapture(str(tmp_path / "output.mp4"))
    try:
        assert capture.read()[0]
        ok, second = capture.read()
        assert ok
    finally:
        capture.release()
    assert int(second[10, 50, 2]) > int(second[10, 50, 0]) + 50
