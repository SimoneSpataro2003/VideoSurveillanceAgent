from __future__ import annotations

from typing import Protocol

import numpy as np

from ..model.types import CandidateAnomaly, VLMResult
from .models import ExtractedClip


class VisualLanguageClassifier(Protocol):
    """Callable interface implemented by VLM validation backends."""

    def __call__(
        self,
        candidate_anomaly: CandidateAnomaly,
        clip: ExtractedClip,
    ) -> VLMResult:
        """Classify whether the clip visually confirms a candidate anomaly."""
        ...


class DoorLocator(Protocol):
    """Optional VLM capability used only when YOLO cannot find a door."""

    def locate_door(
        self,
        frame: np.ndarray,
    ) -> tuple[float, float, float, float, float] | None:
        """Return normalized xyxy coordinates and confidence, if a door is found."""
        ...


ClipClassifier = VisualLanguageClassifier
