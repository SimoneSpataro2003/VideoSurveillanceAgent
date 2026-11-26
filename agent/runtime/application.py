from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from ..logging.events import (
    EventLogger,
    format_anomaly,
    format_candidate_anomaly,
)
from ..model.types import ReasoningResult

if TYPE_CHECKING:
    from ..model.types import PerceptionFrame
    from ..reasoning.reasoner import DpSrReasoner
    from ..vision.perception import Perception
    from ..vlm import VisualReasoner


class Agent:
    _EVENT_LOG_GAP_SECONDS = 5.0

    def __init__(
        self,
        *,
        perception: Perception,
        reasoner: DpSrReasoner,
        visual_language_model: VisualReasoner,
        logger: EventLogger,
        log_facts: bool = False,
    ) -> None:
        self._log_facts_enabled = log_facts
        self._logger = logger
        self.perception = perception
        self.reasoner = reasoner
        self.visual_language_model = visual_language_model

        self._logged_event_end_frames: dict[tuple[str, str, str], int] = {}
        self._confirmed_frames: dict[str, set[int]] = {}
        self._potential_frames: dict[str, set[int]] = {}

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

                for result in self.reasoner.reason(frame):
                    self._handle_reasoning_result(result)

            for pending in self.reasoner.drain():
                self._handle_reasoning_result(pending)

            # Cancella l'ultima riga di stato della percezione a fine video
            if sys.stdout.isatty():
                sys.stdout.write("\r\033[2K")
                sys.stdout.flush()

            write_debug_video = getattr(self.perception, "write_debug_video", None)
            if write_debug_video is not None:
                write_debug_video(self._confirmed_frames, self._potential_frames)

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
        # 1. ANOMALIA CONFERMATA (ROSSO)
        for anomaly in result.anomalies:
            self._confirmed_frames.setdefault(str(anomaly.id), set()).update(
                range(anomaly.start_frame_id, anomaly.end_frame_id + 1)
            )
            signature = ("anomaly", str(anomaly.id), str(anomaly.type))
            if self._should_log_event(
                signature,
                anomaly.start_frame_id,
                anomaly.end_frame_id,
            ):
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
                self._logger.anomaly(
                    format_anomaly(anomaly, self._fps),
                    console=True,
                )

        # 2. ANOMALIA POTENZIALE (GIALLO)
        for candidate in result.candidate_anomalies:
            self._potential_frames.setdefault(str(candidate.id), set()).update(
                range(candidate.start_frame_id, candidate.end_frame_id + 1)
            )
            signature = ("candidate", str(candidate.id), str(candidate.type))
            if self._should_log_event(
                signature,
                candidate.start_frame_id,
                candidate.end_frame_id,
            ):
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
                self._logger.potential_anomaly(
                    format_candidate_anomaly(candidate, self._fps),
                    console=True,
                )

    @property
    def _fps(self) -> float:
        return getattr(self.perception, "fps", 30.0)

    def _should_log_event(
        self,
        signature: tuple[str, str, str],
        start_frame_id: int,
        end_frame_id: int,
    ) -> bool:
        previous_end_frame_id = self._logged_event_end_frames.get(signature)
        fps = self._fps
        event_gap_frames = max(1, round(fps * self._EVENT_LOG_GAP_SECONDS))

        if (
            previous_end_frame_id is not None
            and start_frame_id <= previous_end_frame_id + event_gap_frames
        ):
            self._logged_event_end_frames[signature] = max(
                previous_end_frame_id,
                end_frame_id,
            )
            return False

        self._logged_event_end_frames[signature] = end_frame_id
        return True