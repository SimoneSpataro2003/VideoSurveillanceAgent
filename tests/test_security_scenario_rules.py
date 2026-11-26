from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner


BURGLARY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "burglary"
    / "rules.lp"
)

DOOR = ("area(door_roi,entrance_zone)", "door_bbox(door_roi,0,0,20000,20000)")
PERSON_AT_DOOR = (
    "object(1,person,10,10)",
    "person_bbox(1,10000,10000,30000,30000)",
)


def run_burglary(frames: list[tuple[str, ...]], pause_s: float = 0.0):
    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=BURGLARY_RULES_PATH,
                read_timeout_s=0.02,
                startup_timeout_s=10.0,
                dpsr_debug=False,
            ),
            logger=logger,
        )
        results = []
        try:
            reasoner.connect()
            for frame_id, facts in enumerate(frames):
                results.extend(reasoner.reason(PerceptionFrame(frame_id, facts)))
                if pause_s:
                    time.sleep(pause_s)
            results.extend(reasoner.drain(max_idle_wait_s=2.0))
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
    "object(2,pipe,12,12)",
    "in_area(door_roi,2)",
    "person_tool_overlap(1,2)",
)


def test_tool_shared_by_person_and_door_identifies_the_thief_for_the_rest_of_the_video() -> None:
    quiet_frame = DOOR + ("object(1,person,10,10)",)
    results = run_burglary([DOOR, TOOL_AT_DOOR_WITH_PERSON, quiet_frame, quiet_frame, quiet_frame], 0.15)

    covered_frames = {
        frame
        for anomaly in anomalies(results, "break_in_attempt")
        if anomaly.id == "1"
        for frame in range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
    }
    assert {1, 2, 3, 4} <= covered_frames
    assert 0 not in covered_frames


def test_tool_must_be_in_both_the_person_box_and_the_door_box() -> None:
    not_in_door = DOOR + PERSON_AT_DOOR + (
        "threat_object(2)",
        "object(2,crowbar,12,12)",
        "person_tool_overlap(1,2)",
    )
    not_on_person = DOOR + PERSON_AT_DOOR + (
        "threat_object(3)",
        "object(3,crowbar,12,12)",
        "in_area(door_roi,3)",
    )
    results = run_burglary([not_in_door, not_on_person])

    assert not anomalies(results, "break_in_attempt")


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


def test_suspicious_posture_at_door_identifies_the_thief_immediately() -> None:
    for posture in ("crouched", "leaning_forward", "lying"):
        frame = DOOR + PERSON_AT_DOOR + (f"has_posture(1,{posture})",)
        assert any(a.id == "1" for a in anomalies(run_burglary([frame] * 2), "break_in_attempt"))


def test_mask_at_door_identifies_thief_and_persists() -> None:
    for mask in ("mask", "face_mask", "balaclava", "ski_mask"):
        masked_frame = DOOR + PERSON_AT_DOOR + (f"wearing_face_covering(1,{mask})",)
        quiet_frame = DOOR + ("object(1,person,10,10)",)
        results = run_burglary([masked_frame, quiet_frame, quiet_frame], 0.15)
        covered_frames = {
            frame
            for anomaly in anomalies(results, "break_in_attempt")
            if anomaly.id == "1"
            for frame in range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
        }
        assert {0, 1, 2} <= covered_frames


def test_mask_requires_same_person_at_entrance() -> None:
    outside = DOOR + ("object(1,person,10,10)", "wearing_face_covering(1,mask)")
    other_person = DOOR + PERSON_AT_DOOR + (
        "object(2,person,20,20)",
        "wearing_face_covering(2,mask)",
    )
    unmasked = DOOR + PERSON_AT_DOOR
    unrecognized = DOOR + PERSON_AT_DOOR + ("wearing_face_covering(1,hood)",)
    for frame in (outside, other_person, unmasked, unrecognized):
        assert not anomalies(run_burglary([frame] * 2), "break_in_attempt")


def test_unknown_posture_never_identifies_the_thief() -> None:
    frame = DOOR + PERSON_AT_DOOR + ("has_posture(1,unknown)",)
    upright = DOOR + PERSON_AT_DOOR + ("has_posture(1,upright)",)

    results = run_burglary([frame, upright], 0.15)
    assert not anomalies(results, "break_in_attempt")
    events = candidates(results, "unknown_posture")
    assert any(c.id == "1" and c.start_frame_id == 0 and c.end_frame_id == 0 for c in events)
    assert not any(c.end_frame_id > 0 for c in events)


def test_unknown_posture_requires_same_person_at_entrance() -> None:
    outside = DOOR + ("object(1,person,10,10)", "has_posture(1,unknown)")
    other_person = DOOR + PERSON_AT_DOOR + (
        "object(2,person,20,20)",
        "has_posture(2,unknown)",
    )
    different_area = (
        "area(other,restricted)",
        "object(1,person,10,10)",
        "in_area(other,1)",
        "has_posture(1,unknown)",
    )
    no_posture = DOOR + PERSON_AT_DOOR
    for frame in (outside, other_person, different_area, no_posture):
        assert not candidates(run_burglary([frame] * 2), "unknown_posture")


def test_posture_outside_the_door_or_upright_or_kicking_does_not_identify_the_thief() -> None:
    outside = DOOR + ("object(1,person,10,10)", "has_posture(1,crouched)")
    lying_outside = DOOR + ("object(1,person,10,10)", "has_posture(1,lying)")
    upright = DOOR + PERSON_AT_DOOR + ("has_posture(1,upright)",)
    kicking = DOOR + PERSON_AT_DOOR + ("has_action(1,kicking)",)

    for frame in (outside, lying_outside, upright, kicking):
        assert not anomalies(run_burglary([frame] * 160), "break_in_attempt")
