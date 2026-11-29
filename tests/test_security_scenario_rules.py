from __future__ import annotations

import time
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import numpy as np
from shapely.geometry import Polygon, box

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.vision.vocabulary import ScenarioVocabulary
from agent.vision.geometry import box_overlaps_area
from agent.vision.pose import PoseAnalyzer


BURGLARY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "burglary"
    / "rules.lp"
)
BURGLARY_VOCABULARY = ScenarioVocabulary.from_config_file(
    BURGLARY_RULES_PATH.with_name("perception.json")
)

DOOR = ("area(door_roi,entrance_zone)", "door_bbox(door_roi,0,0,20000,20000)")
PERSON_AT_DOOR = (
    "object(1,person,10,10)",
    "person_bbox(1,10000,10000,30000,30000)",
)


def run_burglary(
    frames: list[tuple[str, ...]], pause_s: float = 0.0, rules_path: Path = BURGLARY_RULES_PATH,
    require_frame_results: bool = False,
):
    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=rules_path,
                read_timeout_s=0.02,
                startup_timeout_s=10.0,
                dpsr_debug=False,
            ),
            logger=logger,
            require_frame_results=require_frame_results,
        )
        results = []
        try:
            reasoner.connect()
            for frame_id, facts in enumerate(frames):
                scenario_facts = tuple(
                    [f"suspicious_tool_class({name})" for name in sorted(BURGLARY_VOCABULARY.suspicious_tools)]
                    + [f"face_covering_class({name})" for name in sorted(BURGLARY_VOCABULARY.face_coverings)]
                    + [f"suspicious_posture_class({name})" for name in sorted(BURGLARY_VOCABULARY.suspicious_postures)]
                    + [
                        f"prolonged_posture_frames({BURGLARY_VOCABULARY.prolonged_posture_frames})",
                        f"posture_gap_frames({BURGLARY_VOCABULARY.posture_gap_frames})",
                    ]
                )
                results.extend(reasoner.reason(PerceptionFrame(frame_id, scenario_facts + facts)))
                if pause_s:
                    time.sleep(pause_s)
            results.extend(reasoner.drain(max_idle_wait_s=30.0 if require_frame_results else 2.0))
        finally:
            reasoner.close()
            logger.close()
    return results


def anomalies(results, kind):
    return [a for r in results for a in r.anomalies if a.type == kind]


def candidates(results, kind):
    return [c for r in results for c in r.candidate_anomalies if c.type == kind]


TOOL_AT_DOOR_WITH_PERSON = DOOR + PERSON_AT_DOOR + (
    "threat_object(2)",
    "object(2,wrench,12,12)",
    "object_bbox(2,15000,15000,25000,25000)",
)


def test_tool_shared_by_person_and_door_identifies_thief_only_in_that_frame() -> None:
    quiet_frame = DOOR + ("object(1,person,10,10)", "object(3,person,30,30)")
    results = run_burglary(
        [DOOR, TOOL_AT_DOOR_WITH_PERSON, quiet_frame, DOOR, quiet_frame], 0.15
    )

    covered_frames = {
        frame
        for anomaly in anomalies(results, "thief")
        if anomaly.id == "1"
        for frame in range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
    }
    assert covered_frames == {1}
    assert all(a.reasons == ("person_with_tool_at_door",) for a in anomalies(results, "thief"))
    assert not any(a.id == "3" for a in anomalies(results, "thief"))


def test_tool_must_be_in_both_the_person_box_and_the_door_box() -> None:
    not_in_door = DOOR + PERSON_AT_DOOR + (
        "threat_object(2)",
        "object(2,wrench,12,12)",
        "object_bbox(2,22000,15000,25000,18000)",
    )
    not_on_person = DOOR + PERSON_AT_DOOR + (
        "threat_object(3)",
        "object(3,wrench,12,12)",
        "object_bbox(3,1000,1000,5000,5000)",
    )
    results = run_burglary([not_in_door, not_on_person])

    assert not anomalies(results, "thief")


def test_person_and_tool_must_overlap_the_same_door() -> None:
    facts = (
        "untracked_frame", "area(first,entrance_zone)", "area(second,entrance_zone)",
        "door_bbox(first,0,0,200,200)", "door_bbox(second,410,0,600,200)",
        "object(1,person,250,100)", "person_bbox(1,100,0,400,200)",
        "object(2,wrench,405,100)", "object_bbox(2,390,50,420,150)",
        "threat_object(2)",
    )
    assert not anomalies(run_burglary([facts]), "thief")


def test_tool_overlap_can_be_derived_from_bounding_boxes() -> None:
    base = DOOR + PERSON_AT_DOOR + (
        "threat_object(2)",
        "object(2,wrench,12,12)",
        "in_area(door_roi,2)",
    )
    overlap = base + ("object_bbox(2,15000,15000,25000,25000)",)
    touching = base + ("object_bbox(2,30000,15000,40000,25000)",)
    empty = base + ("object_bbox(2,15000,15000,15000,25000)",)

    assert any(a.id == "1" for a in anomalies(run_burglary([overlap]), "thief"))
    assert not anomalies(run_burglary([touching]), "thief")
    assert not anomalies(run_burglary([empty]), "thief")


def test_burglary_uses_the_door_bounding_box_even_for_polygonal_areas() -> None:
    area = (
        "area(door_roi,entrance_zone)",
        "door_bbox(door_roi,0,0,20000,20000)",
        "area_edge(door_roi,0,0,0,20000,0)",
        "area_edge(door_roi,1,20000,0,0,20000)",
        "area_edge(door_roi,2,0,20000,0,0)",
    )
    person = (
        "object(1,person,10,10)",
        "person_bbox(1,0,0,20000,20000)",
        "threat_object(2)",
        "object(2,wrench,10,10)",
    )
    inside = area + person + ("object_bbox(2,1000,1000,2000,2000)",)
    outside = area + person + ("object_bbox(2,15000,15000,19000,19000)",)
    assert anomalies(run_burglary([inside]), "thief")
    assert anomalies(run_burglary([outside]), "thief")


def test_polygon_overlap_matches_positive_area_intersection() -> None:
    polygons = {
        "triangle": [(0, 0), (100, 0), (0, 100)],
        "concave": [(0, 0), (90, 0), (90, 30), (30, 30), (30, 90), (0, 90)],
        "slanted": [(20, 0), (40, 0), (80, 100), (40, 100)],
    }
    boxes = [
        (0, 0, 100, 100), (100, 0, 110, 10), (99, 0, 110, 1),
        (30, 30, 40, 40), (10, 10, 20, 20), (0, 0, 10, 10),
        (95, 95, 115, 115),
        (-10, -10, 0, 0), (0, 0, 0, 10),
    ]
    rng = random.Random(42)
    for _ in range(90):
        x, y = rng.randrange(-20, 110), rng.randrange(-20, 110)
        boxes.append((x, y, x + rng.randrange(1, 50), y + rng.randrange(1, 50)))

    for index, coords in enumerate(boxes, 1):
        for name, points in polygons.items():
            polygon = Polygon(points)
            expected = coords[0] < coords[2] and coords[1] < coords[3] and polygon.intersection(box(*coords)).area > 0
            assert box_overlaps_area(polygon, coords) == expected, (index, name, coords)


@pytest.mark.parametrize("scenario", ["jaywalking", "u_turn", "wrong_way"])
def test_traffic_rules_evaluate_polygon_geometry(scenario: str, tmp_path: Path) -> None:
    rules = tmp_path / "rules.lp"
    original = BURGLARY_RULES_PATH.parent.parent / scenario / "rules.lp"
    rules.write_text(
        original.read_text()
        + "\n#temp anomaly(O, geometry_test, @now) :- in_area(a, O), object(O, car, _, _).\n"
    )
    facts = (
        "untracked_frame",
        "area(a,test_zone)",
        "area_edge(a,0,0,0,100,0)",
        "area_edge(a,1,100,0,0,100)",
        "area_edge(a,2,0,100,0,0)",
        "object(1,car,10,10)", "object_bbox(1,10,10,20,20)",
        "object(2,car,90,90)", "object_bbox(2,85,85,95,95)",
    )
    result = run_burglary([facts], rules_path=rules)
    assert {a.id for a in anomalies(result, "geometry_test")} == {"1"}


@pytest.mark.parametrize(
    ("scenario", "frames", "event_type", "reason", "candidate"),
    [
        ("jaywalking", [
            ("object(1,person,10,10)", "area(lane,traffic_lane)", "in_area(lane,1)"),
        ], "jaywalking", "pedestrian_outside_crosswalk", False),
        ("wrong_way", [
            ("object(1,car,10,100)", "in_area(area0,1)"),
            ("object(1,car,10,90)", "in_area(area0,1)"),
        ], "wrong_way", "wrong_way_direction", False),
        ("u_turn", [
            ("object(1,car,10,100)", "area(lane0,traffic_lane)", "in_area(lane0,1)"),
            ("object(1,car,10,90)", "area(lane1,traffic_lane)", "in_area(lane1,1)"),
        ], "u_turn", "lane_transition", True),
    ],
)
def test_traffic_scenario_emits_reason_for_its_event(
    scenario: str, frames: list[tuple[str, ...]], event_type: str, reason: str, candidate: bool
) -> None:
    rules = BURGLARY_RULES_PATH.parent.parent / scenario / "rules.lp"
    results = run_burglary(frames, pause_s=0.15, rules_path=rules)
    events = candidates(results, event_type) if candidate else anomalies(results, event_type)
    assert events
    assert all(event.reasons == (reason,) for event in events)


def test_pose_keypoints_are_interpreted_by_python() -> None:
    poses = (
        (100, 50, 100, 100, None),       # upright
        (150, 50, 100, 100, None),       # leaning at 45 degrees
        (150, 90, 100, 100, None),       # lying
        (100, 50, 100, 100, (110, 120)), # crouched
        None,                            # unknown
    )
    estimated = []
    for index, pose in enumerate(poses, 1):
        if pose is None:
            estimated.append("unknown")
            continue
        sx, sy, hx, hy, legs = pose
        keypoints = np.zeros((17, 2), dtype=float)
        keypoints[[5, 6], :] = (sx, sy)
        keypoints[[11, 12], :] = (hx, hy)
        if legs is not None:
            keypoints[[13, 14], :] = (hx, legs[0])
            keypoints[[15, 16], :] = (hx, legs[1])
        estimated.append(PoseAnalyzer.estimate_posture(keypoints, np.ones(17)))
    assert estimated == ["upright", "leaning_forward", "lying", "crouched", "unknown"]


def test_face_covering_relationship_is_derived_in_rules() -> None:
    person = DOOR + PERSON_AT_DOOR
    head = person + ("face_bbox(2,mask,12000,11000,14000,13000)",)
    feet = person + ("face_bbox(2,mask,12000,26000,14000,28000)",)
    assert candidates(run_burglary([head]), "covered_face")
    assert not anomalies(run_burglary([head]), "thief")
    assert not anomalies(run_burglary([feet]), "thief")


def test_untracked_frames_do_not_persist_thief_identity() -> None:
    first = ("untracked_frame", "in_area(door_roi,1)") + TOOL_AT_DOOR_WITH_PERSON
    second = ("untracked_frame",) + DOOR + (
        "object(1,person,10,10)",
        "object(3,person,10,10)",
    )
    results = run_burglary([first, second, second], 0.15)
    assert any(a.id == "1" and a.start_frame_id == 0 for a in anomalies(results, "thief"))
    assert not any(a.end_frame_id > 0 for a in anomalies(results, "thief"))


def test_person_at_door_is_derived_from_positive_bbox_overlap_in_rules() -> None:
    touching_door = DOOR + (
        "object(1,person,25,10)",
        "person_bbox(1,20000,5000,30000,15000)",
        "in_area(door_roi,1)",
        "has_posture(1,unknown)",
    )
    overlapping_door = DOOR + (
        "object(1,person,24,10)",
        "person_bbox(1,19500,5250,29500,15500)",
        "has_posture(1,unknown)",
    )

    assert not candidates(run_burglary([touching_door]), "unknown_posture")
    assert candidates(run_burglary([overlapping_door]), "unknown_posture")


def test_suspicious_posture_duration_is_per_person_and_resets_after_30_missing_frames() -> None:
    frames = []
    for frame_id in range(670):
        facts = list(DOOR)
        if frame_id < 80 or 109 <= frame_id <= 299 or frame_id >= 330:
            facts.extend(PERSON_AT_DOOR + ("has_posture(1,crouched)", "has_matched_pose(1)"))
        elif 80 <= frame_id < 90:
            facts.extend(PERSON_AT_DOOR + ("has_posture(1,upright)", "has_matched_pose(1)"))
        elif 90 <= frame_id < 100:
            facts.extend((
                "object(1,person,10,10)", "person_bbox(1,30000,30000,40000,40000)",
                "has_posture(1,crouched)", "has_matched_pose(1)",
            ))
        elif 100 <= frame_id <= 108 or 300 <= frame_id <= 329:
            facts.extend(PERSON_AT_DOOR + ("has_posture(1,unknown)", "has_matched_pose(1)"))
        if 100 <= frame_id <= 399:
            facts.extend((
                "object(2,person,10,10)", "person_bbox(2,10000,10000,30000,30000)",
                "has_posture(2,leaning_forward)", "has_matched_pose(2)",
            ))
        if frame_id <= 298 or frame_id == 301:
            facts.extend((
                "object(3,person,10,10)", "person_bbox(3,10000,10000,30000,30000)",
                "has_posture(3,lying)", "has_matched_pose(3)",
            ))
        elif frame_id in (299, 300):
            facts.extend((
                "object(3,person,10,10)", "person_bbox(3,0,0,8000,8000)",
                "has_posture(3,unknown)", "has_matched_pose(3)",
            ))
        if (frame_id <= 600 and frame_id % 30 == 0) or frame_id == 629:
            facts.extend((
                "object(4,person,10,10)", "person_bbox(4,10000,10000,30000,30000)",
                "has_posture(4,crouched)", "has_matched_pose(4)",
            ))
        if frame_id == 299:
            facts.extend(("object(10,wrench,10,10)", "object_bbox(10,15000,15000,25000,25000)", "threat_object(10)"))
        frames.append(tuple(facts))

    results = run_burglary(frames, require_frame_results=True)
    events = {(a.id, a.start_frame_id): set(a.reasons) for a in anomalies(results, "thief")}
    expected = {
        ("1", 299): {"prolonged_posture_at_door", "suspicious_posture_at_door", "person_with_tool_at_door"},
        ("2", 299): {"person_with_tool_at_door"},
        ("2", 399): {"prolonged_posture_at_door", "suspicious_posture_at_door"},
        ("3", 301): {"prolonged_posture_at_door", "suspicious_posture_at_door"},
    }
    expected.update({("1", frame): {"prolonged_posture_at_door", "suspicious_posture_at_door"} for frame in range(629, 670)})
    expected.update({("4", frame): {"prolonged_posture_at_door", "suspicious_posture_at_door"} for frame in (*range(300, 601, 30), 629)})
    assert events == expected
    unknown_events = {(c.id, c.start_frame_id) for c in candidates(results, "unknown_posture")}
    assert unknown_events == (
        {("1", frame) for frame in (*range(100, 109), *range(300, 330))}
        | {("3", 299), ("3", 300)}
    )


def test_partial_face_covering_overlap_is_only_a_candidate() -> None:
    partial = DOOR + ("face_bbox(2,mask,19000,5000,21000,10000)",)
    touching = DOOR + ("face_bbox(2,mask,20000,5000,21000,10000)",)
    result = run_burglary([partial, touching])
    assert [(c.id, c.start_frame_id, c.description) for c in candidates(result, "covered_face")] == [
        ("2", 0, "A face covering overlaps the entrance")
    ]
    assert candidates(result, "covered_face")[0].reasons == ("covered_face_at_door",)
    assert not anomalies(result, "thief")


def test_mask_outside_entrance_or_unrecognized_is_not_a_candidate() -> None:
    outside = DOOR + ("face_bbox(2,mask,21000,5000,22000,10000)",)
    unrecognized = DOOR + ("face_bbox(2,hood,1000,5000,3000,10000)",)
    assert not candidates(run_burglary([outside, unrecognized]), "covered_face")


def test_unknown_posture_never_identifies_the_thief() -> None:
    frame = DOOR + PERSON_AT_DOOR + ("has_posture(1,unknown)",)
    upright = DOOR + PERSON_AT_DOOR + ("has_posture(1,upright)", "has_matched_pose(1)")

    results = run_burglary([frame, upright], 0.15)
    assert not anomalies(results, "thief")
    events = candidates(results, "unknown_posture")
    assert any(c.id == "1" and c.start_frame_id == 0 and c.end_frame_id == 0 for c in events)
    assert all(c.description == "A person at the entrance has an unknown posture" for c in events)
    assert all(c.reasons == ("unknown_posture_at_door",) for c in events)
    assert not any(c.end_frame_id > 0 for c in events)


def test_missing_pose_at_entrance_is_reported_as_unknown() -> None:
    outside = DOOR + ("object(1,person,10,10)", "has_posture(1,unknown)")
    different_area = (
        "area(other,restricted)",
        "object(1,person,10,10)",
        "in_area(other,1)",
        "has_posture(1,unknown)",
    )
    no_posture = DOOR + PERSON_AT_DOOR
    for frame in (outside, different_area):
        assert not candidates(run_burglary([frame] * 2), "unknown_posture")
    assert candidates(run_burglary([no_posture]), "unknown_posture")


def test_posture_outside_the_door_or_upright_does_not_identify_the_thief() -> None:
    outside = DOOR + ("object(1,person,10,10)", "has_posture(1,crouched)")
    lying_outside = DOOR + ("object(1,person,10,10)", "has_posture(1,lying)")
    upright = DOOR + PERSON_AT_DOOR + ("has_posture(1,upright)",)
    for frame in (outside, lying_outside, upright):
        assert not anomalies(run_burglary([frame] * 2), "thief")


def test_raised_extended_leg_at_door_is_a_kick_pose_heuristic() -> None:
    def keypoints(knee_x: float, ankle_x: float, ankle_y: float) -> np.ndarray:
        points = np.zeros((17, 2), dtype=float)
        points[[11, 12], :] = (50, 80)
        points[[13, 14], :] = (knee_x, 75)
        points[[15, 16], :] = (ankle_x, ankle_y)
        return points

    door = (0, 0, 200, 200)
    confidence = np.ones(17)
    assert PoseAnalyzer.has_extended_ankle_in_area(keypoints(75, 100, 70), confidence, door)
    assert PoseAnalyzer.has_extended_ankle_in_area(keypoints(25, 0, 70), confidence, door)
    assert PoseAnalyzer.has_extended_ankle_in_area(keypoints(75, 100, 82), confidence, door)
    assert not PoseAnalyzer.has_extended_ankle_in_area(keypoints(51, 52, 160), confidence, door)
    assert not PoseAnalyzer.has_extended_ankle_in_area(keypoints(120, 220, 70), confidence, door)
    missing = keypoints(75, 100, 70)
    missing_confidence = np.ones(17)
    missing_confidence[[15, 16]] = 0.1
    assert not PoseAnalyzer.has_extended_ankle_in_area(missing, missing_confidence, door)


def test_torso_tilt_reaches_the_30_degree_threshold() -> None:
    for shoulder_x in (128, 129):
        points = np.zeros((17, 2), dtype=float)
        points[[5, 6], :] = (shoulder_x, 50)
        points[[11, 12], :] = (100, 100)
        assert PoseAnalyzer.estimate_posture(points, np.ones(17)) == "leaning_forward"
