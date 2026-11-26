from __future__ import annotations

from agent.model.types import Anomaly, CandidateAnomaly, PerceptionFrame, ReasoningResult
from agent.runtime.application import Agent


class FakePerception:
    fps = 30.0

    def __init__(self, frames: list[PerceptionFrame]) -> None:
        self._frames = iter(frames)
        self._ended = False
        self.saved_frames: list[tuple[int, str]] = []
        self.explanations: list[tuple[str, str, int]] = []

    def has_ended(self) -> bool:
        return self._ended

    def next_frame(self) -> PerceptionFrame:
        try:
            return next(self._frames)
        except StopIteration:
            self._ended = True
            raise StopIteration

    def save_frame(self, *, frame_id: int, output_path: str) -> None:
        self.saved_frames.append((frame_id, output_path))

    def explain_detection(
        self,
        target_class: str,
        *,
        output_path: str,
        num_samples: int,
        frame_id: int | None = None,
    ) -> None:
        self.explanations.append((target_class, output_path, num_samples))

    def close(self) -> None:
        pass


class FakeReasoner:
    def __init__(self, results: list[ReasoningResult]) -> None:
        self._results = iter(results)

    def reason(self, _frame: PerceptionFrame) -> list[ReasoningResult]:
        return [next(self._results)]

    def drain(self) -> list[ReasoningResult]:
        return []

    def close(self) -> None:
        pass


class FakeVlm:
    def stop_accepting(self) -> None:
        pass

    def flush_pending(self, *, timeout_s: float) -> None:
        pass

    def close(self) -> None:
        pass


class FakeLogger:
    def __init__(self) -> None:
        self.anomalies: list[str] = []
        self.potential_anomalies: list[str] = []
        self.perception_messages: list[tuple[str, bool, bool]] = []

    def info(self, *_args, **_kwargs) -> None:
        pass

    def perception(self, message: str, *, console: bool, persist: bool) -> None:
        self.perception_messages.append((message, console, persist))

    def potential_anomaly(self, message: str, **_kwargs) -> None:
        self.potential_anomalies.append(message)

    def anomaly(self, message: str, **_kwargs) -> None:
        self.anomalies.append(message)


def build_agent(
    *,
    frames: list[PerceptionFrame],
    results: list[ReasoningResult],
    log_facts: bool = False,
) -> tuple[Agent, FakePerception, FakeLogger]:
    perception = FakePerception(frames)
    logger = FakeLogger()
    agent = Agent(
        perception=perception,
        reasoner=FakeReasoner(results),
        visual_language_model=FakeVlm(),
        logger=logger,
        log_facts=log_facts,
    )
    return agent, perception, logger


def test_enabled_fact_logging_preserves_frame_summary() -> None:
    agent, _, logger = build_agent(
        frames=[
            PerceptionFrame(
                4,
                ("object(7,person,100,200)", "area(door,entrance_zone)"),
            )
        ],
        results=[ReasoningResult((), ())],
        log_facts=True,
    )

    agent.run()

    expected_message = (
        "frame_id=4 facts_count=2 "
        "facts=object(7,person,100,200); area(door,entrance_zone)"
    )
    assert logger.perception_messages == [(expected_message, False, True)]


def test_confirmed_and_potential_anomalies_do_not_save_images() -> None:
    result = ReasoningResult(
        (Anomaly("7", 0, 0, "suspicious_tool"),),
        (
            CandidateAnomaly(
                "7",
                0,
                0,
                "Possible face covering detected",
                "suspicious_face_covering",
            ),
        ),
    )
    agent, perception, logger = build_agent(
        frames=[PerceptionFrame(0, ("object(7,person,100,200)",))],
        results=[result],
    )

    agent.run()

    assert logger.anomalies
    assert logger.potential_anomalies
    assert perception.saved_frames == []
    assert perception.explanations == []


def test_repeated_anomalies_are_logged_once_per_entity_type_episode() -> None:
    agent, _, logger = build_agent(frames=[], results=[])

    for frame_id in (10, 11, 12):
        agent._handle_reasoning_result(
            ReasoningResult(
                (Anomaly("1", frame_id, frame_id, "suspicious_tool"),),
                (
                    CandidateAnomaly(
                        "1",
                        frame_id,
                        frame_id,
                        "Possible face covering detected",
                        "suspicious_face_covering",
                    ),
                ),
            )
        )

    assert len(logger.anomalies) == 1
    assert len(logger.potential_anomalies) == 1
    assert "entity 1" in logger.anomalies[0]
    assert "entity 1" in logger.potential_anomalies[0]

    agent._handle_reasoning_result(
        ReasoningResult((Anomaly("1", 200, 200, "suspicious_tool"),), ())
    )
    assert len(logger.anomalies) == 2


def test_distinct_entities_with_same_anomaly_are_identifiable() -> None:
    agent, _, logger = build_agent(frames=[], results=[])
    agent._handle_reasoning_result(
        ReasoningResult(
            (
                Anomaly("1", 80, 80, "break_in_attempt"),
                Anomaly("2", 81, 81, "break_in_attempt"),
            ),
            (),
        )
    )

    assert len(logger.anomalies) == 2
    assert "entity 1" in logger.anomalies[0]
    assert "entity 2" in logger.anomalies[1]
