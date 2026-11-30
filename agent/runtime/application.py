from __future__ import annotations

import sys
from collections import deque
from dataclasses import replace
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..logging.events import (
    EventLogger,
    format_anomaly,
    format_candidate_anomaly,
)
from ..model.types import Anomaly, CandidateAnomaly, ReasoningResult

if TYPE_CHECKING:
    from ..model.types import PerceptionFrame
    from ..reasoning.reasoner import DpSrReasoner
    from ..vision.experimental import ExperimentalPerception
    from ..vision.perception import Perception
    from ..vlm import VisualReasoner


class Agent:
    _EVENT_GAP_FRAMES = 30

    def __init__(
        self,
        *,
        perception: Perception | ExperimentalPerception,
        reasoner: DpSrReasoner,
        visual_language_model: VisualReasoner,
        logger: EventLogger,
        output_dir: str | Path,
        video_name: str,
        log_facts: bool = False,
        explain_event: Callable[[int, str, Path], bool] | None = None,
    ) -> None:
        self._log_facts_enabled = log_facts
        self._logger = logger
        self.perception = perception
        self.reasoner = reasoner
        self.visual_language_model = visual_language_model
        self._output_dir = Path(output_dir)
        self._video_name = video_name
        self._saved_event_count = 0
        self._explain_event = explain_event
        self._pending_explanations: deque[Anomaly] = deque()

        self._events: dict[tuple[str, str], Anomaly | CandidateAnomaly] = {}
        self._pending_results: dict[int, ReasoningResult] = {}
        self._next_result_frame: int | None = None
        self._confirmed_frames: dict[str, set[int]] = {}
        self._potential_frames: dict[str, set[int]] = {}
        self._thief_frames: dict[str, set[int]] = {}

    def run(self) -> None:
        self._logger.info("Agent started", console=True)
        try:
            while not self.perception.has_ended():
                try:
                    frame = self.perception.next_frame()
                except StopIteration:
                    break

                if self._log_facts_enabled:
                    self._log_frame_facts(frame)

                if self._next_result_frame is None:
                    self._next_result_frame = frame.frame_id
                for result in self.reasoner.reason(frame):
                    self._receive_reasoning_result(result)

            for pending in self.reasoner.drain():
                self._receive_reasoning_result(pending)
            if self._pending_results:
                raise RuntimeError(f"Missing DP-SR result for frame {self._next_result_frame}")
            self._flush_events()

            # Cancella l'ultima riga di stato della percezione a fine video
            if sys.stdout.isatty():
                sys.stdout.write("\r\033[2K")
                sys.stdout.flush()

            self._generate_explanations()

            write_debug_video = getattr(self.perception, "write_debug_video", None)
            if write_debug_video is not None:
                write_debug_video(self._confirmed_frames, self._potential_frames, self._thief_frames)

        finally:
            self.visual_language_model.stop_accepting()
            self.visual_language_model.flush_pending(timeout_s=30.0)
            self.perception.close()
            self.reasoner.close()
            self.visual_language_model.close()

    def _log_frame_facts(self, frame: PerceptionFrame) -> None:
        serialized_facts = "; ".join(frame.facts)
        self._logger.perception(
            (
                f"frame_id={frame.frame_id} "
                f"facts_count={len(frame.facts)} "
                f"facts={serialized_facts}"
            ),
            console=False,
            persist=True,
        )

    def _handle_reasoning_result(
        self,
        result: ReasoningResult,
    ) -> None:
        if result.track_assignments:
            record_assignments = getattr(self.perception, "record_track_assignments", None)
            if record_assignments is None:
                raise RuntimeError("Perception cannot apply DP-SR track assignments")
            record_assignments(result.track_assignments)

        events: list[tuple[str, Anomaly | CandidateAnomaly]] = []
        for anomaly in result.anomalies:
            self._confirmed_frames.setdefault(str(anomaly.id), set()).update(
                range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
            )
            if anomaly.type == "thief":
                self._thief_frames.setdefault(str(anomaly.id), set()).update(
                    range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
                )
            events.append(("anomaly", anomaly))

        for candidate in result.candidate_anomalies:
            self._potential_frames.setdefault(str(candidate.id), set()).update(
                range(candidate.start_frame_id, candidate.end_frame_id + 1)
            )
            events.append(("candidate", candidate))
        for kind, event in sorted(
            events, key=lambda item: (item[1].start_frame_id, item[0] != "candidate")
        ):
            self._record_event((kind, event.type), event)
        if result.frame_id is not None:
            for key, event in list(self._events.items()):
                if result.frame_id - event.end_frame_id >= self._EVENT_GAP_FRAMES:
                    del self._events[key]
                    self._emit_event(event)

    def _receive_reasoning_result(self, result: ReasoningResult) -> None:
        if result.frame_id is None:
            self._handle_reasoning_result(result)
            return
        if self._next_result_frame is None or result.frame_id < self._next_result_frame:
            raise ValueError(f"Unexpected DP-SR result for frame {result.frame_id}")
        if result.frame_id in self._pending_results:
            raise ValueError(f"Duplicate DP-SR result for frame {result.frame_id}")
        self._pending_results[result.frame_id] = result
        while self._next_result_frame is not None and self._next_result_frame in self._pending_results:
            frame_id = self._next_result_frame
            self._handle_reasoning_result(self._pending_results.pop(frame_id))
            self._next_result_frame = frame_id + 1

    def _record_event(self, key: tuple[str, str], event: Anomaly | CandidateAnomaly) -> None:
        previous = self._events.get(key)
        if previous is not None:
            if event.start_frame_id - previous.end_frame_id > self._EVENT_GAP_FRAMES:
                self._emit_event(previous)
                previous = None
            else:
                event = replace(
                    previous,
                    id=event.id if event.start_frame_id < previous.start_frame_id else previous.id,
                    start_frame_id=min(event.start_frame_id, previous.start_frame_id),
                    end_frame_id=max(event.end_frame_id, previous.end_frame_id),
                    reasons=tuple(sorted(set(previous.reasons) | set(event.reasons))),
                )
        self._events[key] = event
        if previous is None:
            self._emit_event(event, in_progress=True)

    def _emit_event(
        self, event: Anomaly | CandidateAnomaly, *, in_progress: bool = False
    ) -> None:
        if isinstance(event, Anomaly):
            message = format_anomaly(event, self._fps)
            if in_progress:
                message += " | in progress"
            self._logger.anomaly(message, console=True)
        else:
            message = format_candidate_anomaly(event, self._fps)
            if in_progress:
                message += " | in progress"
            self._logger.potential_anomaly(message, console=True)
        if not in_progress and isinstance(event, Anomaly) and self._explain_event is not None:
            self._pending_explanations.append(event)

    def _generate_explanations(self) -> None:
        if self._explain_event is None:
            return
        while self._pending_explanations:
            event = self._pending_explanations[0]
            event_number = self._saved_event_count + 1
            explanation_path = self._output_dir / "lime" / (
                f"{self._video_name}_frame_{event.start_frame_id}_anomaly_{event_number}.png"
            )
            self._logger.info(
                f"LIME: explaining detection {event.id} in frame {event.start_frame_id}.",
                console=True,
            )
            if self._explain_event(event.start_frame_id, str(event.id), explanation_path):
                self._logger.info(f"LIME explanation saved: {explanation_path}")
            else:
                self._logger.info(
                    f"LIME unavailable: detection {event.id} in frame {event.start_frame_id} "
                    "is not a matching YOLO detection.",
                    console=True,
                )
            self._saved_event_count = event_number
            self._pending_explanations.popleft()

    def _flush_events(self) -> None:
        events = list(self._events.values())
        self._events.clear()
        for event in sorted(
            events,
            key=lambda item: (
                item.start_frame_id,
                0 if isinstance(item, CandidateAnomaly) else 1,
                item.end_frame_id,
            ),
        ):
            self._emit_event(event)

    @property
    def _fps(self) -> float:
        return getattr(self.perception, "fps", 30.0)
