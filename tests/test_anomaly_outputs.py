from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.model.types import Anomaly, CandidateAnomaly, PerceptionFrame, ReasoningResult
from agent.runtime.application import Agent
from agent.vision.video import read_source_frame


class FakePerception:
    fps = 30.0

    def __init__(self, frames: list[PerceptionFrame]) -> None:
        self._frames = iter(frames)
        self._ended = False
        self.explanation_requests: list[tuple[int, str]] = []

    def has_ended(self) -> bool:
        return self._ended

    def next_frame(self) -> PerceptionFrame:
        try:
            return next(self._frames)
        except StopIteration:
            self._ended = True
            raise StopIteration

    def explain_event(self, frame_id: int, detection_id: str, output_path: Path) -> bool:
        self.explanation_requests.append((frame_id, str(output_path)))
        return True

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
        self.info_messages: list[tuple[str, bool]] = []

    def info(self, message: str, *, console: bool = False, **_kwargs) -> None:
        self.info_messages.append((message, console))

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
    output_dir: Path,
    video_name: str = "example",
    log_facts: bool = False,
) -> tuple[Agent, FakePerception, FakeLogger]:
    perception = FakePerception(frames)
    logger = FakeLogger()
    agent = Agent(
        perception=perception,
        reasoner=FakeReasoner(results),
        visual_language_model=FakeVlm(),
        logger=logger,
        output_dir=output_dir,
        video_name=video_name,
        log_facts=log_facts,
        explain_event=perception.explain_event,
    )
    return agent, perception, logger


def test_enabled_fact_logging_preserves_frame_summary(tmp_path: Path) -> None:
    agent, _, logger = build_agent(
        frames=[
            PerceptionFrame(
                4,
                ("object(7,person,100,200)", "area(door,entrance_zone)"),
            )
        ],
        results=[ReasoningResult((), ())],
        output_dir=tmp_path,
        log_facts=True,
    )

    agent.run()

    expected_message = (
        "frame_id=4 facts_count=2 "
        "facts=object(7,person,100,200); area(door,entrance_zone)"
    )
    assert logger.perception_messages == [(expected_message, False, True)]


def test_explains_only_confirmed_anomalies_even_when_frames_coincide(tmp_path: Path) -> None:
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
        frames=[
            PerceptionFrame(0, ("object(7,person,100,200)",)),
            PerceptionFrame(1, ()),
        ],
        results=[
            result,
            ReasoningResult(
                (Anomaly("8", 1, 1, "shooting"),),
                (CandidateAnomaly("8", 1, 1, "Possible", "test"),),
            ),
        ],
        output_dir=tmp_path,
        video_name="Burglary1",
    )

    agent.run()

    assert logger.anomalies
    assert logger.potential_anomalies
    assert perception.explanation_requests == [
        (0, str(tmp_path / "lime" / "Burglary1_frame_0_anomaly_1.png")),
        (1, str(tmp_path / "lime" / "Burglary1_frame_1_anomaly_2.png")),
    ]
    assert not (tmp_path / "frames").exists()


def test_lime_receives_event_frame_and_detection_ids(tmp_path: Path) -> None:
    result = ReasoningResult(
        (Anomaly("7", 0, 0, "thief"), Anomaly("8", 0, 0, "other")),
        (CandidateAnomaly("9", 0, 0, "Possible", "covered_face"),),
    )
    agent, _, logger = build_agent(
        frames=[PerceptionFrame(0, ())], results=[result], output_dir=tmp_path
    )
    calls = []

    def explain(frame_id: int, detection_id: str, output_path: Path) -> bool:
        calls.append((frame_id, detection_id, output_path))
        return detection_id == "7"

    agent._explain_event = explain
    agent.run()

    assert [(frame, identifier) for frame, identifier, _ in calls] == [(0, "7"), (0, "8")]
    assert all(output.parent == tmp_path / "lime" for _, _, output in calls)
    assert not (tmp_path / "frames").exists()
    assert ("LIME: explaining detection 7 in frame 0.", True) in logger.info_messages
    assert any("LIME explanation saved" in message and not console for message, console in logger.info_messages)
    assert not any("LIME explanation saved" in message and console for message, console in logger.info_messages)
    assert any("LIME unavailable" in message for message, _ in logger.info_messages)


def test_potential_anomaly_does_not_prevent_later_confirmed_frame(tmp_path: Path) -> None:
    agent, perception, _ = build_agent(
        frames=[PerceptionFrame(0, ()), PerceptionFrame(1, ())],
        results=[
            ReasoningResult((), (CandidateAnomaly("1", 0, 0, "Possible", "test"),)),
            ReasoningResult((Anomaly("1", 1, 1, "test"),), ()),
        ],
        output_dir=tmp_path,
    )
    agent.run()
    assert perception.explanation_requests == [
        (1, str(tmp_path / "lime" / "example_frame_1_anomaly_1.png")),
    ]


def test_candidate_and_confirmed_in_same_result_explain_earliest_confirmed(
    tmp_path: Path,
) -> None:
    agent, perception, _ = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("2", 12, 12, "test"), Anomaly("3", 9, 9, "test")),
            (
                CandidateAnomaly("1", 5, 5, "Possible", "test"),
                CandidateAnomaly("4", 7, 7, "Possible", "test"),
            ),
        )
    )
    agent._flush_events()
    assert perception.explanation_requests == [
        (9, str(tmp_path / "lime" / "example_frame_9_anomaly_1.png")),
    ]


def test_confirmed_anomaly_does_not_prevent_later_potential_frame(tmp_path: Path) -> None:
    agent, perception, _ = build_agent(
        frames=[PerceptionFrame(0, ()), PerceptionFrame(1, ())],
        results=[
            ReasoningResult((Anomaly("1", 0, 0, "test"),), ()),
            ReasoningResult((), (CandidateAnomaly("1", 1, 1, "Possible", "test"),)),
        ],
        output_dir=tmp_path,
    )
    agent.run()
    assert perception.explanation_requests == [
        (0, str(tmp_path / "lime" / "example_frame_0_anomaly_1.png")),
    ]


def test_only_confirmed_image_is_written_from_the_source_frame(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64)
    )
    assert writer.isOpened()
    for value in (20, 100, 220):
        writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
    writer.release()

    agent, _, _ = build_agent(frames=[], results=[], output_dir=tmp_path)

    def explain(frame_id: int, detection_id: str, output_path: Path) -> bool:
        image = read_source_frame(video_path=str(source), frame_id=frame_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(output_path), image)

    agent._explain_event = explain
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("1", 2, 2, "test"),),
            (CandidateAnomaly("1", 1, 1, "Possible", "test"),),
        )
    )
    agent._flush_events()
    confirmed = cv2.imread(str(tmp_path / "lime" / "example_frame_2_anomaly_1.png"))
    assert confirmed is not None and abs(float(confirmed.mean()) - 220) < 10
    assert list((tmp_path / "lime").glob("*.png")) == [
        tmp_path / "lime" / "example_frame_2_anomaly_1.png"
    ]


def test_delayed_results_save_the_earliest_confirmed_frame(tmp_path: Path) -> None:
    agent, perception, _ = build_agent(
        frames=[PerceptionFrame(20, ())],
        results=[ReasoningResult((), ())],
        output_dir=tmp_path / "custom-output",
        video_name="Guns2",
    )
    agent.reasoner.drain = lambda: [
        ReasoningResult(
            (Anomaly("2", 12, 12, "shooting"), Anomaly("1", 5, 5, "shooting")),
            (),
        )
    ]
    agent.run()
    assert perception.explanation_requests == [
        (5, str(tmp_path / "custom-output" / "lime" / "Guns2_frame_5_anomaly_1.png"))
    ]


def test_failed_save_does_not_mark_frame_as_saved(tmp_path: Path) -> None:
    agent, perception, _ = build_agent(frames=[], results=[], output_dir=tmp_path)
    result = ReasoningResult((Anomaly("1", 3, 3, "thief"),), ())

    def fail_save(frame_id: int, detection_id: str, output_path: Path) -> bool:
        raise OSError("cannot write")

    original_save = agent._explain_event
    agent._explain_event = fail_save
    agent._handle_reasoning_result(result)
    with pytest.raises(OSError, match="cannot write"):
        agent._flush_events()
    agent._explain_event = original_save
    agent._flush_events()
    assert perception.explanation_requests == [(3, str(tmp_path / "lime" / "example_frame_3_anomaly_1.png"))]


def test_suspicious_only_event_does_not_generate_lime(tmp_path: Path) -> None:
    agent, perception, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult((), (CandidateAnomaly("1", 4, 4, "Possible", "test"),))
    )
    agent._flush_events()
    assert logger.potential_anomalies
    assert not perception.explanation_requests
    assert not (tmp_path / "lime").exists()


def test_events_close_after_30_empty_frames_without_extending_the_interval(tmp_path: Path) -> None:
    agent, perception, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    for frame_id, entity in ((10, "1"), (40, "2")):
        agent._handle_reasoning_result(
            ReasoningResult(
                (Anomaly(entity, frame_id, frame_id, "suspicious_tool"),),
                (CandidateAnomaly(entity, frame_id, frame_id, "Possible", "covered_face"),),
                frame_id=frame_id,
            )
        )
    agent._handle_reasoning_result(ReasoningResult((), (), frame_id=69))
    assert not logger.anomalies
    agent._handle_reasoning_result(ReasoningResult((), (), frame_id=70))
    assert logger.anomalies == [
        "suspicious_tool detected: 0.3s (frame 10) - 1.3s (frame 40) | reasons: not specified by rules"
    ]
    assert logger.potential_anomalies == [
        "covered_face detected: 0.3s (frame 10) - 1.3s (frame 40) | reasons: not specified by rules"
    ]
    agent._handle_reasoning_result(ReasoningResult((Anomaly("3", 71, 71, "suspicious_tool"),), (), frame_id=71))
    agent._flush_events()
    assert logger.anomalies[-1] == (
        "suspicious_tool detected: 2.4s (frame 71) - 2.4s (frame 71) | reasons: not specified by rules"
    )
    assert [frame for frame, _ in perception.explanation_requests] == [10, 71]


def test_simultaneous_events_in_same_category_save_distinct_images(tmp_path: Path) -> None:
    agent, perception, _ = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("1", 10, 10, "first"), Anomaly("1", 10, 10, "second")),
            (),
            frame_id=10,
        )
    )
    agent._flush_events()
    assert perception.explanation_requests == [
        (10, str(tmp_path / "lime" / "example_frame_10_anomaly_1.png")),
        (10, str(tmp_path / "lime" / "example_frame_10_anomaly_2.png")),
    ]


def test_distinct_entities_of_same_type_form_one_scene_interval(tmp_path: Path) -> None:
    agent, _, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult(
            (
                Anomaly("1", 80, 80, "break_in_attempt"),
                Anomaly("2", 81, 81, "break_in_attempt"),
            ),
            (),
        )
    )

    agent._flush_events()
    assert logger.anomalies == [
        "break_in_attempt detected: 2.7s (frame 80) - 2.7s (frame 81) | reasons: not specified by rules",
    ]


def test_event_range_reports_both_frames_and_seconds(tmp_path: Path) -> None:
    agent, _, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("123", 60, 65, "thief"),),
            (CandidateAnomaly("456", 75, 80, "Possible", "unknown_posture"),),
        )
    )

    agent._flush_events()
    assert logger.anomalies == [
        "thief detected: 2.0s (frame 60) - 2.2s (frame 65) | reasons: not specified by rules"
    ]
    assert logger.potential_anomalies == [
        "unknown_posture detected: 2.5s (frame 75) - 2.7s (frame 80) | reasons: not specified by rules"
    ]


def test_out_of_order_results_are_grouped_in_frame_order(tmp_path: Path) -> None:
    agent, perception, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._next_result_frame = 0
    agent._receive_reasoning_result(ReasoningResult((Anomaly("2", 2, 2, "thief"),), (), frame_id=2))
    agent._receive_reasoning_result(ReasoningResult((Anomaly("1", 0, 0, "thief"),), (), frame_id=0))
    assert not logger.anomalies
    agent._receive_reasoning_result(ReasoningResult((), (), frame_id=1))
    agent._flush_events()
    assert logger.anomalies == [
        "thief detected: 0.0s (frame 0) - 0.1s (frame 2) | reasons: not specified by rules"
    ]
    assert agent._confirmed_frames == {"1": {0}, "2": {2}}
    assert [frame for frame, _ in perception.explanation_requests] == [0]


def test_interval_collects_reasons_from_all_matching_events(tmp_path: Path) -> None:
    agent, perception, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("1", 0, 0, "thief", ("suspicious_posture_at_door",)),), (),
            frame_id=0,
        )
    )
    agent._handle_reasoning_result(
        ReasoningResult(
            (Anomaly("2", 1, 1, "thief", ("kicking_at_door",)),), (),
            frame_id=1,
        )
    )
    agent._handle_reasoning_result(ReasoningResult((), (), frame_id=31))
    agent._handle_reasoning_result(
        ReasoningResult((Anomaly("3", 32, 32, "thief", ("person_with_tool_at_door",)),), ())
    )
    agent._flush_events()
    assert logger.anomalies == [
        "thief detected: 0.0s (frame 0) - 0.0s (frame 1) | reasons: "
        "kicking_at_door, suspicious_posture_at_door",
        "thief detected: 1.1s (frame 32) - 1.1s (frame 32) | reasons: person_with_tool_at_door",
    ]
    assert [frame for frame, _ in perception.explanation_requests] == [0, 32]


def test_candidate_interval_collects_reasons_independently(tmp_path: Path) -> None:
    agent, _, logger = build_agent(frames=[], results=[], output_dir=tmp_path)
    for frame, reason in ((0, "first_fact"), (1, "second_fact")):
        agent._handle_reasoning_result(
            ReasoningResult(
                (), (CandidateAnomaly("1", frame, frame, "Possible", "test", (reason,)),),
                frame_id=frame,
            )
        )
    agent._flush_events()
    assert logger.potential_anomalies == [
        "test detected: 0.0s (frame 0) - 0.0s (frame 1) | reasons: first_fact, second_fact"
    ]
