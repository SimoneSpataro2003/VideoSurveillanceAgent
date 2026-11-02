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
    from ..reasoning.reasoner import DpSrReasoner
    from ..vision.perception import Perception
    from ..vlm import VisualReasoner


class Agent:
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

        # Memorizza l'ultimo evento stampato per evitare duplicati continui a schermo
        self._last_event_signature: tuple[str, str, str] | None = None
        self._last_event_frame_id: int = -1

    def run(self) -> None:
        self._logger.info("Agent started", console=True)
        try:
            while not self.perception.has_ended():
                try:
                    frame = self.perception.next_frame()
                except StopIteration:
                    break

                if self._log_facts_enabled:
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

                for result in self.reasoner.reason(frame):
                    self._handle_reasoning_result(result)

            for pending in self.reasoner.drain():
                self._handle_reasoning_result(pending)

            # Va a capo solo quando il video termina regolarmente
            sys.stdout.write("\n")
            sys.stdout.flush()

        finally:
            self.visual_language_model.stop_accepting()
            self.visual_language_model.flush_pending(timeout_s=30.0)
            self.perception.close()
            self.reasoner.close()
            self.visual_language_model.close()

    def _handle_reasoning_result(self, result: ReasoningResult) -> None:
        # 1 Secondo espresso in numero di frame (ricavato dinamicamente dal video)
        fps = getattr(self.perception, "fps", 30.0)
        min_frame_gap = max(1, int(fps))

        # 1. ANOMALIA CONFERMATA (ROSSO)
        for anomaly in result.anomalies:
            signature = ("anomaly", str(anomaly.id), str(anomaly.type))
            current_frame = anomaly.start_frame_id

            is_different = (signature != self._last_event_signature)
            time_passed = (current_frame - self._last_event_frame_id >= min_frame_gap)

            if is_different or time_passed:
                self._last_event_signature = signature
                self._last_event_frame_id = current_frame

                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
                self._logger.anomaly(
                    format_anomaly(anomaly),
                    console=True,
                )

        # 2. ANOMALIA POTENZIALE (GIALLO)
        for candidate in result.candidate_anomalies:
            signature = ("candidate", str(candidate.id), str(candidate.type))
            current_frame = candidate.start_frame_id

            is_different = (signature != self._last_event_signature)
            time_passed = (current_frame - self._last_event_frame_id >= min_frame_gap)

            if is_different or time_passed:
                self._last_event_signature = signature
                self._last_event_frame_id = current_frame

                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
                self._logger.potential_anomaly(
                    format_candidate_anomaly(candidate),
                    console=True,
                )