from __future__ import annotations

import cv2
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from agent.vlm.backends import gemini
from agent.vlm.backends.gemini import GeminiVLMClassifier
from agent.vlm.backends.gemini_payload import parse_gemini_door_location


def test_gemini_door_locator_sends_image_with_structured_response_config() -> None:
    image_part = object()
    part_factory = mock.Mock(return_value=image_part)
    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._model = "test-model"

    with mock.patch.object(
        gemini,
        "genai_types",
        SimpleNamespace(Part=SimpleNamespace(from_bytes=part_factory)),
    ), mock.patch.object(
        classifier,
        "_generate_content",
        return_value=SimpleNamespace(
            parsed={
                "found": True,
                "bbox": [0.1, 0.2, 0.8, 0.9],
                "confidence": 0.87,
            },
            prompt_feedback=None,
        ),
    ) as generate:
        result = classifier.locate_door(np.zeros((20, 40, 3), dtype=np.uint8))

    assert result == (0.1, 0.2, 0.8, 0.9, 0.87)
    part_factory.assert_called_once()
    contents = generate.call_args.args[0]
    assert "main physical entrance door" in contents[0]
    assert "40 pixels wide and 20 pixels high" in contents[0]
    assert "normalized relative to this full frame" in contents[0]
    assert "overhead, from the side, tilted, diagonal" in contents[0]
    assert "Do not assume the door is vertical" in contents[0]
    encoded_image = np.frombuffer(part_factory.call_args.kwargs["data"], dtype=np.uint8)
    assert cv2.imdecode(encoded_image, cv2.IMREAD_COLOR).shape == (20, 40, 3)
    assert contents[1] is image_part
    assert generate.call_args.kwargs["config"]["response_mime_type"] == "application/json"


def test_gemini_door_parser_returns_none_when_no_door_is_found() -> None:
    response = SimpleNamespace(
        parsed={"found": False, "bbox": [0, 0, 0, 0], "confidence": 0.0},
        prompt_feedback=None,
    )

    assert parse_gemini_door_location(response) is None


@pytest.mark.parametrize(
    "bbox, confidence",
    [
        ([0.8, 0.1, 0.2, 0.9], 0.9),
        ([-0.2, 0.1, 0.8, 0.9], 0.9),
        ([0.1, 0.1, 0.8, 0.9], 1.1),
    ],
)
def test_gemini_door_parser_rejects_invalid_coordinates(
    bbox: list[float],
    confidence: float,
) -> None:
    response = SimpleNamespace(
        parsed={"found": True, "bbox": bbox, "confidence": confidence},
        prompt_feedback=None,
    )

    with pytest.raises(RuntimeError, match="out of range|bbox"):
        parse_gemini_door_location(response)


def test_gemini_door_parser_clips_bbox_slightly_outside_frame() -> None:
    response = SimpleNamespace(
        parsed={
            "found": True,
            "bbox": [-0.05, 0.2, 0.8, 1.05],
            "confidence": 0.8,
        },
        prompt_feedback=None,
    )

    assert parse_gemini_door_location(response) == (0.0, 0.2, 0.8, 1.0, 0.8)
