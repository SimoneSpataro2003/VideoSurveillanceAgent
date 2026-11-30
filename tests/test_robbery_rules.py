from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.vision.vocabulary import ScenarioVocabulary


ROBBERY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "robbery"
    / "rules.lp"
)
ROBBERY_VOCABULARY = ScenarioVocabulary.from_config_file(
    ROBBERY_RULES_PATH.with_name("perception.json")
)


def run_robbery(
    frames: list[tuple[str, ...]],
    pause_s: float = 0.1,
    vocabulary: ScenarioVocabulary = ROBBERY_VOCABULARY,
):
    scenario_facts = tuple(
        [f"suspicious_tool_class({name})" for name in sorted(vocabulary.suspicious_tools)]
        + [f"weapon_class({name})" for name in sorted(vocabulary.weapons)]
        + [f"firearm_class({name})" for name in sorted(vocabulary.firearms)]
        + [f"face_covering_class({name})" for name in sorted(vocabulary.face_coverings)]
    )
    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=ROBBERY_RULES_PATH,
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
                results.extend(
                    reasoner.reason(PerceptionFrame(frame_id, scenario_facts + facts))
                )
                if pause_s:
                    time.sleep(pause_s)
            results.extend(reasoner.drain(max_idle_wait_s=2.0))
        finally:
            reasoner.close()
            logger.close()
    return results


def anomalies(results):
    return [
        anomaly
        for result in results
        for anomaly in result.anomalies
    ]


def candidates(results):
    return [
        candidate
        for result in results
        for candidate in result.candidate_anomalies
    ]


def anomaly_frames(results, object_id: str) -> set[int]:
    return {
        frame_id
        for anomaly in anomalies(results)
        if anomaly.id == object_id and anomaly.type == "thief"
        for frame_id in range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
    }


def test_face_covering_and_overlapping_suspicious_object_identify_persistent_thief() -> None:
    covered_person_with_crowbar = (
        "object(1,person,100,100)",
        "wearing_face_covering(1,mask)",
        "threat_object(2)",
        "object(2,crowbar,120,120)",
        "person_tool_overlap(1,2)",
    )
    person_without_suspicious_object = ("object(1,person,100,100)",)

    results = run_robbery(
        [
            covered_person_with_crowbar,
            person_without_suspicious_object,
            person_without_suspicious_object,
        ]
    )

    assert anomaly_frames(results, "1") >= {0, 1, 2}
    assert "person_with_suspicious_tool_and_face_covering" in next(
        a for a in anomalies(results) if a.start_frame_id == 0
    ).reasons
    assert "previously_identified_thief" in next(a for a in anomalies(results) if a.start_frame_id == 1).reasons
    assert {
        (candidate.id, candidate.type)
        for candidate in candidates(results)
    } == {("1", "suspicious_face_covering")}


def test_uncovered_person_with_overlapping_weapon_is_identified_as_thief() -> None:
    guns_vocabulary = ScenarioVocabulary.from_config_file(
        ROBBERY_RULES_PATH.parent.parent / "guns" / "perception.json"
    )
    weapons = (
        "knife",
        "baseball_bat",
        "crowbar",
        "axe",
        "machete",
        "sword",
    ) + tuple(sorted(guns_vocabulary.firearms))
    facts: list[str] = []
    expected_ids = set()
    for index, weapon in enumerate(weapons, start=1):
        weapon_id = index + 100
        expected_ids.add(str(index))
        facts.extend(
            (
                f"object({index},person,100,100)",
                f"threat_object({weapon_id})",
                f"object({weapon_id},{weapon},100,100)",
                f"person_tool_overlap({index},{weapon_id})",
            )
        )

    results = run_robbery([tuple(facts)])

    assert {
        anomaly.id
        for anomaly in anomalies(results)
        if anomaly.type == "thief"
    } == expected_ids
    assert not candidates(results)


def test_generic_weapon_not_in_guns_is_not_classified_as_firearm() -> None:
    facts = (
        "object(1,person,100,100)",
        "threat_object(2)",
        "object(2,weapon,100,100)",
        "person_tool_overlap(1,2)",
    )
    assert not anomalies(run_robbery([facts]))


def test_robbery_rules_use_configured_classes(tmp_path: Path) -> None:
    config = tmp_path / "perception.json"
    config.write_text(
        '{"weapons":["bat"],"suspicious_tools":["flashlight"],'
        '"firearms":["laser_gun"],"face_coverings":["hood"]}',
        encoding="utf-8",
    )
    vocabulary = ScenarioVocabulary.from_config_file(config)
    facts: list[str] = ["untracked_frame"]
    for person_id, class_name in (
        (1, "knife"), (2, "flashlight"), (3, "bat"),
        (4, "laser_gun"), (6, "flashlight"),
    ):
        tool_id = person_id + 100
        facts.extend((
            f"object({person_id},person,100,100)",
            f"object({tool_id},{class_name},100,100)",
            f"threat_object({tool_id})",
            f"person_tool_overlap({person_id},{tool_id})",
        ))
    facts.extend((
        "object(5,person,100,100)",
        "wearing_face_covering(5,mask)",
        "wearing_face_covering(6,hood)",
    ))
    results = run_robbery([tuple(facts)], vocabulary=vocabulary)
    assert {anomaly.id for anomaly in anomalies(results)} == {"3", "4", "6"}
    assert {candidate.id for candidate in candidates(results)} == {"6"}
    assert next(a for a in anomalies(results) if a.id == "6").reasons == (
        "person_with_suspicious_tool_and_face_covering",
    )


def test_weapon_overlap_can_be_derived_from_bounding_boxes() -> None:
    base = (
        "object(1,person,100,100)",
        "person_bbox(1,0,0,20000,20000)",
        "threat_object(2)",
        "object(2,knife,100,100)",
    )
    overlap = base + ("object_bbox(2,15000,15000,25000,25000)",)
    touching = base + ("object_bbox(2,20000,15000,25000,25000)",)

    assert anomaly_frames(run_robbery([overlap]), "1") == {0}
    assert not anomalies(run_robbery([touching]))


def test_face_covering_is_related_to_person_by_the_rules() -> None:
    facts = (
        "untracked_frame",
        "object(1,person,100,100)",
        "person_bbox(1,0,0,200,200)",
        "face_bbox(2,mask,50,10,90,30)",
    )
    results = run_robbery([facts])
    assert {(candidate.id, candidate.type) for candidate in candidates(results)} == {
        ("1", "suspicious_face_covering")
    }
    assert candidates(results)[0].reasons == ("wearing_face_covering",)
    assert candidates(results)[0].description == "Possible face covering detected"
    assert (candidates(results)[0].start_frame_id, candidates(results)[0].end_frame_id) == (0, 0)


def test_identified_thief_persists_across_disappearance_with_untracked_frame() -> None:
    first = (
        "untracked_frame",
        "object(1,person,100,100)",
        "threat_object(2)",
        "object(2,knife,100,100)",
        "person_tool_overlap(1,2)",
    )
    present = ("untracked_frame", "object(1,person,100,100)", "object(3,person,100,100)")
    absent = ("untracked_frame", "object(3,person,100,100)")
    wrong_class = ("untracked_frame", "object(1,car,100,100)")
    results = run_robbery([first, present, wrong_class, *([absent] * 31), present, first])
    assert anomaly_frames(results, "1") == {0, 1, 34, 35}
    assert not anomaly_frames(results, "3")
    assert next(a for a in anomalies(results) if a.start_frame_id == 34).reasons == (
        "previously_identified_thief",
    )
    assert next(a for a in anomalies(results) if a.start_frame_id == 35).reasons == (
        "person_with_weapon",
    )


def test_face_covering_without_suspicious_object_is_only_a_candidate() -> None:
    results = run_robbery(
        [
            (
                "object(1,person,100,100)",
                "wearing_face_covering(1,balaclava)",
            )
        ]
    )

    assert not anomalies(results)
    assert {
        (candidate.id, candidate.type)
        for candidate in candidates(results)
    } == {("1", "suspicious_face_covering")}


def test_uncovered_person_with_bag_or_non_overlapping_weapon_is_not_identified() -> None:
    results = run_robbery(
        [
            (
                "object(1,person,100,100)",
                "threat_object(2)",
                "object(2,backpack,100,100)",
                "person_tool_overlap(1,2)",
                "object(3,person,300,100)",
                "threat_object(4)",
                "object(4,knife,100,100)",
            )
        ]
    )

    assert not anomalies(results)
    assert not candidates(results)


def test_bags_no_longer_count_as_suspicious_objects() -> None:
    covered_person_with_bag = (
        "object(1,person,100,100)",
        "wearing_face_covering(1,mask)",
        "threat_object(2)",
        "object(2,duffel_bag,120,120)",
        "person_tool_overlap(1,2)",
    )

    results = run_robbery([covered_person_with_bag])

    assert not anomalies(results)
