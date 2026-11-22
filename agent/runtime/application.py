from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ..logging.events import (
    EventLogger,
    format_anomaly,
    format_candidate_anomaly,
)
from ..model.types import Anomaly, CandidateAnomaly, PerceptionFrame, ReasoningResult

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
        explain_lime: bool = False,
        lime_num_samples: int = 50,
        lime_event_gap_seconds: float = 5.0,
        output_dir: Path = Path("outputs"),
    ) -> None:
        if lime_num_samples < 1:
            raise ValueError("LIME sample count must be at least 1")
        if lime_event_gap_seconds <= 0:
            raise ValueError("LIME event gap must be greater than 0 seconds")

        self._log_facts_enabled = log_facts
        self._explain_confirmed_anomalies = explain_lime
        self._lime_num_samples = lime_num_samples
        self._lime_event_gap_seconds = lime_event_gap_seconds
        self._output_dir = output_dir
        self._logger = logger
        self.perception = perception
        self.reasoner = reasoner
        self.visual_language_model = visual_language_model

        # Memorizza l'ultimo evento stampato per evitare duplicati continui a schermo
        self._last_event_signature: tuple[str, str, str] | None = None
        self._last_event_frame_id: int = -1
        self._explained_event_end_frame: int | None = None
        self._object_classes: dict[str, str] = {}

    def run(self) -> None:
        self._logger.info("Agent started", console=True)
        last_frame: PerceptionFrame | None = None
        try:
            while not self.perception.has_ended():
                try:
                    frame = self.perception.next_frame()
                except StopIteration:
                    break
                last_frame = frame
                self._record_object_classes(frame)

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
                    self._handle_reasoning_result(result, frame)

            for pending in self.reasoner.drain():
                self._handle_reasoning_result(pending, last_frame)

            # Va a capo solo quando il video termina regolarmente
            sys.stdout.write("\n")
            sys.stdout.flush()

        finally:
            self.visual_language_model.stop_accepting()
            self.visual_language_model.flush_pending(timeout_s=30.0)
            self.perception.close()
            self.reasoner.close()
            self.visual_language_model.close()

    def _handle_reasoning_result(
        self,
        result: ReasoningResult,
        frame: PerceptionFrame | None,
    ) -> None:
        # 1 Secondo espresso in numero di frame (ricavato dinamicamente dal video)
        fps = getattr(self.perception, "fps", 30.0)
        min_frame_gap = max(1, int(fps))

        # 1. ANOMALIA CONFERMATA (ROSSO)
        for anomaly in result.anomalies:
            if self._explain_confirmed_anomalies and frame is not None:
                self._explain_anomaly(anomaly, frame)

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
            if frame is not None:
                self._explain_candidate(candidate, frame)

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

    def _explain_candidate(
        self,
        candidate: CandidateAnomaly,
        frame: PerceptionFrame,
    ) -> None:
        if not self._is_new_explanation_episode(
            candidate.start_frame_id,
            candidate.end_frame_id,
        ):
            return
        saved = self._explain_objects(
            frame,
            object_id=str(candidate.id),
            event_id=str(candidate.id),
            event_type=str(candidate.type),
            event_frame_id=candidate.start_frame_id,
        )
        if saved:
            self._mark_explained_event(candidate.end_frame_id)

    def _explain_anomaly(self, anomaly: Anomaly, frame: PerceptionFrame) -> None:
        if not self._is_new_explanation_episode(
            anomaly.start_frame_id,
            anomaly.end_frame_id,
        ):
            return
        saved = self._explain_objects(
            frame,
            object_id=str(anomaly.id),
            event_id=str(anomaly.id),
            event_type=str(anomaly.type),
            event_frame_id=anomaly.start_frame_id,
        )
        if saved:
            self._mark_explained_event(anomaly.end_frame_id)

    def _is_new_explanation_episode(
        self,
        start_frame_id: int,
        end_frame_id: int,
    ) -> bool:
        previous_end_frame_id = self._explained_event_end_frame
        fps = getattr(self.perception, "fps", 30.0)
        episode_gap_frames = max(1, round(fps * self._lime_event_gap_seconds))

        if (
            previous_end_frame_id is not None
            and start_frame_id <= previous_end_frame_id + episode_gap_frames
        ):
            self._explained_event_end_frame = max(
                previous_end_frame_id,
                end_frame_id,
            )
            return False

        return True

    def _explain_objects(
        self,
        frame: PerceptionFrame,
        *,
        object_id: str | None = None,
        event_id: str,
        event_type: str,
        event_frame_id: int,
    ) -> bool:
        classes: set[str] = set()
        for fact in frame.facts:
            if not fact.startswith("object(") or not fact.endswith(")"):
                continue
            args = fact[len("object(") : -1].split(",", maxsplit=2)
            if len(args) != 3 or (object_id is not None and args[0].strip() != object_id):
                continue
            classes.add(args[1].strip())

        if not classes and object_id is not None:
            known_class = self._object_classes.get(object_id)
            if known_class is not None:
                classes.add(known_class)
        if not classes:
            self._logger.warning(
                (
                    "LIME explanation skipped: no class is known for "
                    f"object_id={object_id} event_frame={event_frame_id}."
                ),
                console=True,
            )
            return False

        for class_name in sorted(classes):
            safe_event_id = "".join(
                character if character.isalnum() or character in "._-" else "_"
                for character in event_id
            )
            safe_event_type = "".join(
                character if character.isalnum() or character in "._-" else "_"
                for character in event_type
            )
            output_path = (
                self._output_dir
                / "explanations"
                / (
                    f"event_{safe_event_id}_{safe_event_type}_"
                    f"frame_{event_frame_id}_{class_name}.jpg"
                )
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.perception.explain_detection(
                class_name,
                output_path=str(output_path),
                num_samples=self._lime_num_samples,
                frame_id=event_frame_id,
            )
            self._logger.info(
                f"LIME explanation saved: {output_path}",
                console=True,
            )
        return True

    def _record_object_classes(self, frame: PerceptionFrame) -> None:
        for fact in frame.facts:
            if not fact.startswith("object(") or not fact.endswith(")"):
                continue
            args = fact[len("object(") : -1].split(",", maxsplit=2)
            if len(args) == 3:
                self._object_classes[args[0].strip()] = args[1].strip()

    def _mark_explained_event(self, end_frame_id: int) -> None:
        previous_end_frame_id = self._explained_event_end_frame
        self._explained_event_end_frame = (
            end_frame_id
            if previous_end_frame_id is None
            else max(previous_end_frame_id, end_frame_id)
        )