from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.logging.events import EventLogger
from agent.model.types import PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner


RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "examples"
    / "security_scenarios"
    / "rules.lp"
)


def test_security_scenario_rules_load_and_detect_all_three_cases() -> None:
    with TemporaryDirectory() as temp_dir:
        logger = EventLogger(str(Path(temp_dir) / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=RULES_PATH,
                read_timeout_s=0.02,
                startup_timeout_s=10.0,
                dpsr_debug=False,
            ),
            logger=logger,
        )
        results = []
        frames = (
            (
                "area(restricted_gate,restricted)",
                "object(1,person,10,10)",
                "in_area(restricted_gate,1)",
            ),
            (
                "area(restricted_gate,restricted)",
                "object(1,person,10,10)",
                "in_area(restricted_gate,1)",
            ),
            (
                "area(front_door,entrance)",
                "object(2,person,20,20)",
                "in_area(front_door,2)",
                "has_posture(2,crouched)",
            ),
            (
                "area(front_door,entrance)",
                "object(2,person,20,20)",
                "in_area(front_door,2)",
            ),
            (
                "area(front_door,entrance)",
                "object(2,person,20,20)",
                "in_area(front_door,2)",
            ),
        )

        try:
            reasoner.connect()
            for frame_id, facts in enumerate(frames):
                results.extend(reasoner.reason(PerceptionFrame(frame_id, facts)))
                time.sleep(0.15)
            results.extend(reasoner.drain(max_idle_wait_s=0.2))
        finally:
            reasoner.close()
            logger.close()

    restricted_entries = [
        anomaly
        for result in results
        for anomaly in result.anomalies
        if anomaly.type == "restricted_area_entry"
    ]
    assert len(restricted_entries) == 1
    assert any(
        candidate.type == "suspicious_crouching"
        for result in results
        for candidate in result.candidate_anomalies
    )
    assert any(
        candidate.type == "entrance_loitering"
        for result in results
        for candidate in result.candidate_anomalies
    )
