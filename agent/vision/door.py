from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import Polygon, box

if TYPE_CHECKING:
    from ..logging.events import EventLogger
    from ..vlm.protocols import DoorLocator


def locate_door(
    *,
    video_path: str,
    frame: np.ndarray,
    factory: Callable[[], DoorLocator],
    logger: EventLogger | None,
    min_confidence: float,
) -> Polygon | None:
    if logger is not None:
        logger.info(
            "YOLO did not detect a door; requesting one Gemini fallback analysis of the whole video.",
            console=True,
        )
    locator = factory()
    try:
        location = locator.locate_door(video_path)
    finally:
        close_method = getattr(locator, "close", None)
        if callable(close_method):
            close_method()
    if location is None:
        return None

    xmin, ymin, xmax, ymax, confidence = location
    if confidence < min_confidence:
        if logger is not None:
            logger.warning(
                f"Gemini door detection rejected: confidence={confidence:.2f} "
                f"is below {min_confidence:.2f}.",
                console=True,
            )
        return None
    height, width = frame.shape[:2]
    # Gemini restituisce coordinate normalizzate; le aree usano pixel del frame.
    polygon = box(xmin * width, ymin * height, xmax * width, ymax * height)
    if polygon.is_empty or polygon.area <= 0:
        raise RuntimeError("Gemini returned an invalid door bounding box")
    return polygon
