from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from agent.model.types import Anomaly, CandidateAnomaly, PerceptionFrame, ReasoningResult
from agent.runtime.application import Agent
from agent.runtime.cli import build_parser
from agent.vision.explainability import YOLOExplainer


class FakePerception:
    fps = 30.0

    def __init__(self, frames: list[PerceptionFrame]) -> None:
        self._frames = iter(frames)
        self._ended = False
        self.explanations: list[tuple[str, str, int]] = []
        self.explanation_frame_ids: list[int | None] = []

    def has_ended(self) -> bool:
        return self._ended

    def next_frame(self) -> PerceptionFrame:
        try:
            return next(self._frames)
        except StopIteration:
            self._ended = True
            raise StopIteration

    def explain_detection(
        self,
        target_class: str,
        *,
        output_path: str,
        num_samples: int,
        frame_id: int | None = None,
    ) -> None:
        self.explanations.append((target_class, output_path, num_samples))
        self.explanation_frame_ids.append(frame_id)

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
    def info(self, *_args, **_kwargs) -> None:
        pass

    def perception(self, *_args, **_kwargs) -> None:
        pass

    def potential_anomaly(self, *_args, **_kwargs) -> None:
        pass

    def anomaly(self, *_args, **_kwargs) -> None:
        pass

    def warning(self, *_args, **_kwargs) -> None:
        pass


def build_agent(
    *,
    frames: list[PerceptionFrame],
    results: list[ReasoningResult],
    explain_lime: bool = False,
) -> tuple[Agent, FakePerception]:
    perception = FakePerception(frames)
    agent = Agent(
        perception=perception,
        reasoner=FakeReasoner(results),
        visual_language_model=FakeVlm(),
        logger=FakeLogger(),
        explain_lime=explain_lime,
        lime_num_samples=37,
        output_dir=Path("/tmp/lime-tests"),
    )
    return agent, perception


def test_lime_is_not_run_on_standard_frames_by_default() -> None:
    frame = PerceptionFrame(0, ("object(7,person,100,200)",))
    result = ReasoningResult((), ())
    agent, perception = build_agent(frames=[frame], results=[result])

    agent.run()

    assert perception.explanations == []


def test_lime_runs_once_for_a_candidate_object(tmp_path: Path) -> None:
    frames = [
        PerceptionFrame(0, ("object(7,person,100,200)",)),
        PerceptionFrame(1, ("object(8,person,105,200)",)),
    ]
    candidates = [
        CandidateAnomaly(
            id=object_id,
            start_frame_id=frame_id,
            end_frame_id=frame_id,
            description="suspicious posture",
            type="posture_anomaly",
        )
        for object_id, frame_id in (("7", 0), ("8", 1))
    ]
    agent, perception = build_agent(
        frames=frames,
        results=[ReasoningResult((), (candidate,)) for candidate in candidates],
    )
    agent._output_dir = tmp_path

    agent.run()

    assert len(perception.explanations) == 1
    assert perception.explanations[0][0] == "person"
    assert perception.explanations[0][2] == 37


def test_lime_saves_again_only_after_configured_quiet_interval(tmp_path: Path) -> None:
    facts = ("object(7,person,100,200)",)
    frames = [PerceptionFrame(frame_id, facts) for frame_id in (0, 1, 180)]
    candidates = [
        CandidateAnomaly("7", frame_id, frame_id, "suspicious posture", "posture_anomaly")
        for frame_id in (0, 1, 180)
    ]
    results = [ReasoningResult((), (candidate,)) for candidate in candidates]
    agent, perception = build_agent(frames=frames, results=results)
    agent._output_dir = tmp_path

    agent.run()

    assert len(perception.explanations) == 2
    assert "frame_0_" in perception.explanations[0][1]
    assert "frame_180_" in perception.explanations[1][1]


def test_candidate_and_confirmed_anomalies_in_same_incident_share_one_image(
    tmp_path: Path,
) -> None:
    facts = ("object(7,person,100,200)",)
    candidate = CandidateAnomaly("7", 0, 0, "suspicious posture", "posture_anomaly")
    confirmed = Anomaly("7", 30, 30, "break_in_attempt")
    agent, perception = build_agent(
        frames=[PerceptionFrame(0, facts), PerceptionFrame(30, facts)],
        results=[
            ReasoningResult((), (candidate,)),
            ReasoningResult((confirmed,), ()),
        ],
        explain_lime=True,
    )
    agent._output_dir = tmp_path

    agent.run()

    assert len(perception.explanations) == 1


def test_cli_can_enable_confirmed_anomaly_explanations() -> None:
    defaults = build_parser().parse_args([])
    args = build_parser().parse_args(
        [
            "--explain-lime",
            "--lime-num-samples",
            "25",
            "--lime-event-gap-seconds",
            "3.5",
        ]
    )

    assert defaults.explain_lime is False
    assert defaults.lime_num_samples == 50
    assert defaults.lime_event_gap_seconds == 5.0
    assert args.explain_lime is True
    assert args.lime_num_samples == 25
    assert args.lime_event_gap_seconds == 3.5


def test_explicit_lime_explains_confirmed_anomaly_once_per_episode(tmp_path: Path) -> None:
    facts = ("object(7,person,100,200)",)
    frames = [PerceptionFrame(0, facts), PerceptionFrame(1, facts)]
    anomaly = Anomaly("7", 0, 0, "break_in")
    continued_anomaly = Anomaly("7", 1, 1, "break_in")
    agent, perception = build_agent(
        frames=frames,
        results=[
            ReasoningResult((anomaly,), ()),
            ReasoningResult((continued_anomaly,), ()),
        ],
        explain_lime=True,
    )
    agent._output_dir = tmp_path

    agent.run()

    assert len(perception.explanations) == 1
    assert "break_in" in perception.explanations[0][1]
    assert Path(perception.explanations[0][1]).parent.name == "explanations"


def test_confirmed_lime_uses_event_frame_if_object_is_absent_from_current_frame(
    tmp_path: Path,
) -> None:
    frames = [
        PerceptionFrame(0, ("object(7,person,100,200)",)),
        PerceptionFrame(1, ("object(8,person,105,200)",)),
    ]
    anomaly = Anomaly("7", 0, 0, "break_in_attempt")
    agent, perception = build_agent(
        frames=frames,
        results=[ReasoningResult((), ()), ReasoningResult((anomaly,), ())],
        explain_lime=True,
    )
    agent._output_dir = tmp_path

    agent.run()

    assert len(perception.explanations) == 1
    assert perception.explanation_frame_ids == [0]


def test_explain_detection_defaults_to_50_samples_and_targets_requested_class() -> None:
    explainer = YOLOExplainer(yolo_model=object())
    explanation = Mock()
    explanation.get_image_and_mask.return_value = (
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.ones((2, 2), dtype=bool),
    )
    explainer._explainer = Mock()
    explainer._explainer.explain_instance.return_value = explanation

    with patch(
        "skimage.segmentation.mark_boundaries",
        side_effect=lambda image, _mask: image,
    ):
        explainer.explain_detection(np.zeros((2, 2, 3), dtype=np.uint8), 3)

    kwargs = explainer._explainer.explain_instance.call_args.kwargs
    assert kwargs["num_samples"] == 50
    assert kwargs["labels"] == (3,)
    assert kwargs["top_labels"] is None
