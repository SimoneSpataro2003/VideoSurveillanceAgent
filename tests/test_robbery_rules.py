from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner


ROBBERY_RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "robbery"
    / "rules.lp"
)


def test_robbery_rules_require_person_for_potential_face_coverings() -> None:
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
        try:
            reasoner.connect()
            results = reasoner.reason(
                PerceptionFrame(
                    0,
                    (
                        "threat_object(1)",
                        "object(1,crowbar,100,200)",
                        "object(2,person,150,200)",
                        "wearing_face_covering(2,mask)",
                        "object(8,person,350,200)",
                        "wearing_face_covering(8,face_covering)",
                        "object(3,motorcycle_helmet,180,210)",
                        "object(4,hood,200,220)",
                        "threat_object(7)",
                        "object(7,handgun,240,230)",
                        "person_tool_overlap(2,7)",
                        "threat_object(9)",
                        "object(9,duffel_bag,400,250)",
                    ),
                )
            )
            time.sleep(0.15)
            results.extend(reasoner.drain(max_idle_wait_s=1.0))
        finally:
            reasoner.close()
            logger.close()

    anomalies = [
        anomaly
        for result in results
        for anomaly in result.anomalies
    ]
    assert {
        (anomaly.id, anomaly.type)
        for anomaly in anomalies
    } == {
        ("1", "suspicious_tool"),
        ("7", "suspicious_tool"),
        ("9", "suspicious_tool"),
    }
    candidates = [
        candidate
        for result in results
        for candidate in result.candidate_anomalies
    ]
    assert {
        (candidate.id, candidate.type)
        for candidate in candidates
    } == {
        ("2", "suspicious_face_covering"),
        ("8", "suspicious_face_covering"),
    }
