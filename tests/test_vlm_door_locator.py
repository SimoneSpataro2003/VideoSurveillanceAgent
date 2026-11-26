from __future__ import annotations

import cv2
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from agent.vlm.backends import gemini
from agent.vlm.backends.gemini import GeminiVLMClassifier
from agent.vlm.backends.gemini_payload import parse_gemini_door_location


def test_gemini_retries_unavailable_request_and_reports_retry() -> None:
    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._model = "test-model"
    classifier._client = mock.Mock()
    classifier._logger = mock.Mock()
    unavailable = gemini.genai_errors.ServerError(503, {"error": {"status": "UNAVAILABLE"}})
    response = object()
    classifier._client.models.generate_content.side_effect = [unavailable, unavailable, response]

    with mock.patch.object(gemini.time, "sleep") as sleep:
        assert classifier._generate_content(["video"]) is response

    assert classifier._client.models.generate_content.call_count == 3
    assert sleep.call_args_list == [mock.call(2), mock.call(4)]
    assert classifier._logger.warning.call_count == 2


def test_gemini_reports_persistent_unavailability_after_retries() -> None:
    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._model = "test-model"
    classifier._client = mock.Mock()
    classifier._logger = mock.Mock()
    unavailable = gemini.genai_errors.ServerError(503, {"error": {"status": "UNAVAILABLE"}})
    classifier._client.models.generate_content.side_effect = unavailable

    with mock.patch.object(gemini.time, "sleep"), pytest.raises(
        RuntimeError, match="failed after 3 attempts.*503"
    ):
        classifier._generate_content(["video"])

    assert classifier._client.models.generate_content.call_count == 3


def test_door_video_is_cleaned_up_after_persistent_unavailability() -> None:
    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._model = "test-model"
    classifier._client = mock.Mock()
    classifier._logger = mock.Mock()
    classifier._client.models.generate_content.side_effect = gemini.genai_errors.ServerError(
        503, {"error": {"status": "UNAVAILABLE"}}
    )
    capture = mock.Mock()
    capture.get.side_effect = [40, 20]
    cleanup = mock.Mock()
    classifier._video_file_part = mock.Mock(return_value=(object(), cleanup))

    with (
        mock.patch.object(gemini.cv2, "VideoCapture", return_value=capture),
        mock.patch.object(gemini.time, "sleep"),
        pytest.raises(RuntimeError, match="503"),
    ):
        classifier.locate_door("clip.mp4")

    cleanup.assert_called_once()


def test_gemini_does_not_retry_other_api_errors() -> None:
    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._model = "test-model"
    classifier._client = mock.Mock()
    classifier._logger = mock.Mock()
    classifier._client.models.generate_content.side_effect = gemini.genai_errors.ClientError(
        429, {"error": {"status": "RESOURCE_EXHAUSTED"}}
    )

    with mock.patch.object(gemini.time, "sleep") as sleep, pytest.raises(
        RuntimeError, match="429"
    ):
        classifier._generate_content(["video"])

    classifier._client.models.generate_content.assert_called_once()
    sleep.assert_not_called()
    classifier._logger.warning.assert_not_called()


def test_gemini_door_locator_sends_whole_video_with_structured_response_config(tmp_path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (40, 20))
    for _ in range(3):
        writer.write(np.zeros((20, 40, 3), dtype=np.uint8))
    writer.release()

    classifier = GeminiVLMClassifier.__new__(GeminiVLMClassifier)
    classifier._inline_video_max_bytes = 10 * 1024 * 1024
    classifier._client = mock.Mock()
    types = SimpleNamespace(
        Part=lambda **kwargs: SimpleNamespace(**kwargs),
        Blob=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    with mock.patch.object(gemini, "genai_types", types), mock.patch.object(
        classifier,
        "_generate_content",
        return_value=SimpleNamespace(
            parsed={"found": True, "bbox": [0.1, 0.2, 0.8, 0.9], "confidence": 0.87},
            prompt_feedback=None,
        ),
    ) as generate:
        result = classifier.locate_door(str(video_path))

    assert result == (0.1, 0.2, 0.8, 0.9, 0.87)
    contents = generate.call_args.args[0]
    assert "40 pixels wide and 20 pixels high" in contents[0]
    assert "watch the whole video" in contents[0]
    assert contents[1].inline_data.mime_type == "video/mp4"
    assert contents[1].inline_data.data == video_path.read_bytes()
    assert not hasattr(contents[1], "video_metadata")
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


def test_gemini_door_parser_treats_a_degenerate_box_as_not_found() -> None:
    response = SimpleNamespace(
        parsed={"found": True, "bbox": [1.0, 1.0, 1.0, 1.0], "confidence": 0.9},
        prompt_feedback=None,
    )

    assert parse_gemini_door_location(response) is None
