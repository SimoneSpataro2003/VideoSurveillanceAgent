from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.vision.experimental import ExperimentalPerception, _Detection
from agent.vision.perception import Perception
from agent.vision.vocabulary import ScenarioVocabulary


GUNS_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "guns"
    / "rules.lp"
)


def test_firearm_rules_require_perpendicular_holding_arm_or_report_uncertainty() -> None:
    facts = [
        "object(1,person,100,100)",
        "object(2,gun,120,100)",
        "object(3,firearm,140,100)",
        "object(4,pistol,160,100)",
        "object(5,handgun,180,100)",
        "object(6,revolver,200,100)",
        "object(7,shotgun,220,100)",
        "object(8,rifle,240,100)",
        "object(9,knife,260,100)",
        "object(10,weapon,280,100)",
    ]
    vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES_PATH.with_name("perception.json"))
    facts.extend(f"firearm_class({name})" for name in sorted(vocabulary.firearms))
    facts.extend(f"threat_object({object_id})" for object_id in range(2, 11))
    facts.extend((
        "firearm_held_perpendicular(2,1,left)",
        "firearm_held_perpendicular(4,1,right)",
        "firearm_arm_unresolved(3)",
        "firearm_arm_unresolved(4)",
        "firearm_arm_unresolved(9)",
    ))

    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=GUNS_RULES_PATH,
                read_timeout_s=0.02,
                startup_timeout_s=10.0,
                dpsr_debug=False,
            ),
            logger=logger,
        )
        try:
            reasoner.connect()
            results = reasoner.reason(PerceptionFrame(0, tuple(facts)))
            results.extend(reasoner.drain(max_idle_wait_s=2.0))
        finally:
            reasoner.close()
            logger.close()

    anomalies = [anomaly for result in results for anomaly in result.anomalies]
    assert {(anomaly.id, anomaly.type) for anomaly in anomalies} == {
        ("2", "aiming"), ("4", "aiming"),
    }
    assert all(
        anomaly.start_frame_id == 0 and anomaly.end_frame_id == 0
        for anomaly in anomalies
    )
    assert all(anomaly.reasons == ("firearm_held_perpendicular_to_torso",) for anomaly in anomalies)
    candidates = [
        candidate
        for result in results
        for candidate in result.candidate_anomalies
    ]
    assert [(candidate.id, candidate.type, candidate.reasons) for candidate in candidates] == [
        ("3", "possible_firearm_use", ("firearm_arm_unresolved",))
    ]
    assert candidates[0].description == (
        "A firearm was detected but its association with an arm is uncertain"
    )
    assert (candidates[0].start_frame_id, candidates[0].end_frame_id) == (0, 0)


def test_all_configured_firearm_classes_can_produce_confirmed_and_potential_events() -> None:
    vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES_PATH.with_name("perception.json"))
    facts = []
    classes = sorted(vocabulary.firearms)
    facts.extend(f"firearm_class({name})" for name in classes)
    for index, name in enumerate(classes):
        confirmed_id, potential_id = 2 * index + 1, 2 * index + 2
        facts.extend((
            f"object({confirmed_id},{name},0,0)",
            f"threat_object({confirmed_id})",
            f"firearm_held_perpendicular({confirmed_id},100,left)",
            f"object({potential_id},{name},0,0)",
            f"threat_object({potential_id})",
            f"firearm_arm_unresolved({potential_id})",
        ))
    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=GUNS_RULES_PATH, read_timeout_s=0.02,
                startup_timeout_s=10.0, dpsr_debug=False,
            ),
            logger=logger,
        )
        try:
            reasoner.connect()
            results = reasoner.reason(PerceptionFrame(0, tuple(facts)))
            results.extend(reasoner.drain(max_idle_wait_s=2.0))
        finally:
            reasoner.close()
            logger.close()
    assert {event.id for result in results for event in result.anomalies} == {
        str(2 * index + 1) for index in range(len(classes))
    }
    assert {event.id for result in results for event in result.candidate_anomalies} == {
        str(2 * index + 2) for index in range(len(classes))
    }


def test_guns_rules_use_configured_firearm_classes(tmp_path: Path) -> None:
    config = tmp_path / "perception.json"
    config.write_text('{"firearms_only": true, "firearms": ["custom_rifle"]}')
    perception = ExperimentalPerception.__new__(ExperimentalPerception)
    perception._vocabulary = ScenarioVocabulary.from_config_file(config)
    perception._scale = 2
    detections = [
        _Detection("object_1", "custom_rifle", 0.9, (1, 1, 10, 10)),
        _Detection("object_2", "rifle", 0.9, (20, 1, 30, 10)),
        _Detection("object_3", "custom_rifle", 0.9, (40, 1, 50, 10)),
    ]
    facts = perception._detection_facts(detections, [])
    facts.extend((
        "firearm_held_perpendicular(object_1,1,left)",
        "threat_object(object_2)",
        "firearm_held_perpendicular(object_2,1,left)",
        "firearm_arm_unresolved(object_3)",
    ))

    logger = EventLogger(str(tmp_path / "agent.log"))
    reasoner = DpSrReasoner(
        config=DpSrConfig(
            rules_path=GUNS_RULES_PATH, read_timeout_s=0.02,
            startup_timeout_s=10.0, dpsr_debug=False,
        ),
        logger=logger,
    )
    try:
        reasoner.connect()
        results = reasoner.reason(PerceptionFrame(0, tuple(facts)))
        results.extend(reasoner.drain(max_idle_wait_s=2.0))
    finally:
        reasoner.close()
        logger.close()

    assert [(a.id, a.type) for result in results for a in result.anomalies] == [
        ("object_1", "aiming")
    ]
    assert [(a.id, a.type) for result in results for a in result.candidate_anomalies] == [
        ("object_3", "possible_firearm_use")
    ]


def test_guns_annotation_draws_only_firearm_boxes_in_red() -> None:
    perception = Perception.__new__(Perception)
    perception._vocabulary = ScenarioVocabulary.from_config_file(
        GUNS_RULES_PATH.with_name("perception.json")
    )
    perception._class_names = {0: "person", 1: "handgun"}
    perception._fps = 30.0
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    annotated = perception._render_debug_frame(
        frame,
        0,
        [[10, 10, 50, 50], [100, 100, 150, 150]],
        [0, 1],
        [0.9, 0.9],
        [1, 2],
        [],
        (),
        False,
        {"2"},
        set(),
    )

    assert annotated[10, 20].tolist() == [0, 0, 0]
    assert annotated[100, 110].tolist() == [0, 0, 255]
