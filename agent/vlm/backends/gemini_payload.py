from __future__ import annotations

import json
from typing import Any, TypedDict

from ...model.types import CandidateAnomaly


class ParsedGeminiResponse(TypedDict):
    """Validated Gemini response payload used by the classifier."""

    anomalous: bool
    reason: str


GEMINI_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "anomalous": {
            "type": "boolean",
            "description": "Whether the candidate event is visually confirmed as anomalous.",
        },
        "reason": {
            "type": "string",
            "description": "A short explanation grounded in the observed frames.",
        },
    },
    "required": ["anomalous", "reason"],
}
GEMINI_GENERATION_CONFIG = {
    "response_mime_type": "application/json",
    "response_json_schema": GEMINI_RESPONSE_SCHEMA,
}
_DOOR_BBOX_COORDINATE_TOLERANCE = 0.1
GEMINI_DOOR_LOCATION_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "bbox": {
            "type": "array",
            "items": {
                "type": "number",
                "minimum": -_DOOR_BBOX_COORDINATE_TOLERANCE,
                "maximum": 1 + _DOOR_BBOX_COORDINATE_TOLERANCE,
            },
            "minItems": 4,
            "maxItems": 4,
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["found", "bbox", "confidence"],
}
GEMINI_DOOR_LOCATION_CONFIG = {
    "response_mime_type": "application/json",
    "response_json_schema": GEMINI_DOOR_LOCATION_SCHEMA,
}


class InvalidGeminiDoorBox(RuntimeError):
    """A door bounding box cannot be used without guessing its coordinates."""


def parse_gemini_door_location(
    response_payload: Any,
) -> tuple[float, float, float, float, float] | None:
    prompt_feedback = getattr(response_payload, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    if isinstance(block_reason, str) and block_reason.strip():
        raise RuntimeError(f"Gemini door-location response blocked: {block_reason}")

    parsed = getattr(response_payload, "parsed", None)
    if isinstance(parsed, dict):
        raw_payload = parsed
    else:
        raw_text = getattr(response_payload, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise RuntimeError("Gemini door-location response is empty")
        try:
            raw_payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Gemini door-location response returned invalid JSON"
            ) from exc

    found = raw_payload.get("found")
    if not isinstance(found, bool):
        raise RuntimeError("Gemini door-location response is missing boolean 'found'")
    if not found:
        return None

    bbox = raw_payload.get("bbox")
    confidence = raw_payload.get("confidence")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(not isinstance(value, (int, float)) for value in bbox)
        or not isinstance(confidence, (int, float))
    ):
        raise RuntimeError(
            "Gemini door-location response must include a 4-value bbox and confidence"
        )

    xmin, ymin, xmax, ymax = (float(value) for value in bbox)
    confidence = float(confidence)
    if not 0 <= confidence <= 1:
        raise RuntimeError(
            f"Gemini door-location confidence is out of range: {confidence}"
        )

    coordinates = (xmin, ymin, xmax, ymax)
    if any(
        not -_DOOR_BBOX_COORDINATE_TOLERANCE
        <= coordinate
        <= 1 + _DOOR_BBOX_COORDINATE_TOLERANCE
        for coordinate in coordinates
    ):
        raise InvalidGeminiDoorBox(
            f"Gemini door-location bbox exceeds frame bounds: {coordinates}"
        )

    if xmin > xmax or ymin > ymax:
        raise InvalidGeminiDoorBox(
            f"Gemini door-location bbox is inverted: {coordinates}"
        )

    # Una piccola uscita dai bordi è tollerata e riportata nel frame;
    # inversioni o scostamenti maggiori sono errori espliciti.
    xmin, ymin, xmax, ymax = (
        min(1.0, max(0.0, coordinate)) for coordinate in coordinates
    )
    # Un box ridotto a un bordo non contiene un'area utilizzabile.
    if xmin >= xmax or ymin >= ymax:
        return None

    return xmin, ymin, xmax, ymax, confidence


def build_gemini_prompt(
    *,
    candidate_anomaly: CandidateAnomaly,
    sampled_frames: int,
    input_mode: str,
) -> str:
    """Build the text prompt that frames Gemini's binary validation task."""
    visual_input = "video clip" if input_mode == "video" else "sampled frames"
    return (
        "You are validating a candidate anomaly. "
        "Inspect the provided visual evidence and determine whether it matches the candidate description. "
        "Respond only with JSON matching the provided schema.\n"
        f"Candidate description: {candidate_anomaly.description}\n"
        f"Frame range: {candidate_anomaly.start_frame_id} to {candidate_anomaly.end_frame_id}\n"
        f"Visual input: {visual_input}\n"
        f"Sampled frames: {sampled_frames}\n"
        "Set anomalous to true only if the visual evidence clearly supports the described anomaly. "
        "Set anomalous to false if the description is not visually supported, is ambiguous, "
        "or cannot be verified from the provided visual evidence. "
        "Keep the reason concise and grounded in the visible evidence."
    )


def parse_gemini_response(response_payload: Any) -> ParsedGeminiResponse:
    """Validate and normalize Gemini's JSON response payload."""
    prompt_feedback = getattr(response_payload, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    if isinstance(block_reason, str) and block_reason.strip():
        raise RuntimeError(f"Gemini response blocked: {block_reason}")

    parsed = getattr(response_payload, "parsed", None)
    if isinstance(parsed, dict):
        raw_payload = parsed
    else:
        raw_text = getattr(response_payload, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise RuntimeError("Gemini response does not contain a JSON payload")
        try:
            raw_payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Gemini response returned invalid JSON payload") from exc

    anomalous = raw_payload.get("anomalous")
    reason = raw_payload.get("reason")
    if not isinstance(anomalous, bool):
        raise RuntimeError("Gemini response JSON is missing boolean 'anomalous'")
    if not isinstance(reason, str) or not reason.strip():
        raise RuntimeError("Gemini response JSON is missing non-empty 'reason'")
    return {
        "anomalous": anomalous,
        "reason": reason.strip(),
    }
