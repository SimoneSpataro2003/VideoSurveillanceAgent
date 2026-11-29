from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.vision.perception import Perception
from agent.vision.vocabulary import ScenarioVocabulary


GUNS_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "guns"
    / "rules.lp"
)


def test_firearms_are_immediate_anomalies_without_person_or_candidate_anomalies() -> None:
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
    facts.extend(f"threat_object({object_id})" for object_id in range(2, 11))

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
        (str(object_id), "shooting") for object_id in range(2, 9)
    }
    assert all(
        anomaly.start_frame_id == 0 and anomaly.end_frame_id == 0
        for anomaly in anomalies
    )
    assert all(anomaly.reasons == ("firearm_class",) for anomaly in anomalies)
    assert not [
        candidate
        for result in results
        for candidate in result.candidate_anomalies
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
