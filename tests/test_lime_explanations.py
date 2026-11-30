from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from agent.vision.explain import LimeDetectionExplainer
from agent.vision.experimental import _Detection


class FakeDetector:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.confidences: list[float] = []
        self.image_sizes: list[int | None] = []

    def predict(self, images, **kwargs):
        self.batch_sizes.append(len(images))
        self.image_sizes.append(kwargs.get("imgsz"))
        results = []
        for image in images:
            confidence = float(image[8:24, 8:24, 2].mean() / 255)
            self.confidences.append(confidence)
            results.append(SimpleNamespace(
                names={0: "person", 1: "wrench"},
                boxes=SimpleNamespace(
                    xyxy=torch.tensor([[8, 8, 24, 24], [40, 40, 56, 56], [8, 8, 24, 24]]),
                    cls=torch.tensor([0, 0, 1]),
                    conf=torch.tensor([confidence, 0.99, 0.99]),
                ),
            ))
        return results


def test_lime_explains_the_matching_detection(tmp_path: Path) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:24, 8:24, 2] = 128
    target = _Detection(7, "person", 0.9, (8, 8, 24, 24))
    detector = FakeDetector()
    output = tmp_path / "lime" / "frame.png"

    assert LimeDetectionExplainer(detector, "cpu", num_samples=20).explain(image, target, output)
    assert output.is_file()
    assert not output.with_suffix(".json").exists()
    assert detector.batch_sizes == [1, 10, 10]
    assert detector.confidences[0] == pytest.approx(128 / 255)


def test_lime_does_not_explain_a_different_detection(tmp_path: Path) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    detector = FakeDetector()
    target = _Detection(7, "person", 0.9, (8, 8, 24, 24))
    output = tmp_path / "lime" / "frame.png"

    assert not LimeDetectionExplainer(detector, "cpu", num_samples=20).explain(image, target, output)
    assert not output.exists()
    assert detector.batch_sizes == [1]


def test_lime_uses_detection_resolution_for_baseline_and_perturbations(tmp_path: Path) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:24, 8:24, 2] = 128
    target = _Detection(7, "person", 0.9, (8, 8, 24, 24))
    detector = FakeDetector()

    assert LimeDetectionExplainer(
        detector, "cpu", num_samples=20, image_size=1280
    ).explain(image, target, tmp_path / "frame.png")
    assert detector.image_sizes == [1280, 1280, 1280]


def test_lime_score_ignores_higher_confidence_wrong_class_and_location(tmp_path: Path) -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:24, 8:24, 2] = 128
    target = _Detection(7, "person", 0.5, (8, 8, 24, 24))
    explanation = SimpleNamespace(local_exp={1: [(0, 0.1)]}, segments=np.zeros((64, 64)))
    with mock.patch("agent.vision.explain.LimeImageExplainer") as lime:
        def explain_instance(image, score, **kwargs):
            assert score([image])[0, 1] == pytest.approx(128 / 255)
            return explanation

        lime.return_value.explain_instance.side_effect = explain_instance
        assert LimeDetectionExplainer(FakeDetector(), "cpu").explain(image, target, tmp_path / "out.png")
