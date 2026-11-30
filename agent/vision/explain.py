from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic
from ultralytics import YOLOWorld

from ..common.text import sanitize_atom


class Detection(Protocol):
    @property
    def class_name(self) -> str: ...

    @property
    def xyxy(self) -> tuple[float, float, float, float]: ...


def _intersection_over_union(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


class LimeDetectionExplainer:
    """Explain one YOLO-World detection, not a DP-SR inference or a pose."""

    def __init__(
        self, model: YOLOWorld, device: str, *,
        num_samples: int = 200, image_size: int | None = None,
    ) -> None:
        if num_samples < 2:
            raise ValueError("LIME requires at least two samples")
        self._model = model
        self._device = device
        self._num_samples = num_samples
        self._image_size = image_size

    def explain(self, bgr: np.ndarray, target: Detection, output_path: Path) -> bool:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        def score(images: list[np.ndarray]) -> np.ndarray:
            options = {"imgsz": self._image_size} if self._image_size is not None else {}
            results = self._model.predict(
                [cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR) for image in images],
                conf=0.001,
                device=self._device,
                verbose=False,
                **options,
            )
            if len(results) != len(images):
                raise RuntimeError("YOLO returned an unexpected number of LIME predictions")
            scores = []
            for result in results:
                best = 0.0
                # LIME spiega la stessa classe e posizione della rilevazione
                # originale, non un'altra rilevazione più sicura nello stesso frame.
                if result.boxes is not None:
                    for coords, cls, confidence in zip(
                        result.boxes.xyxy.cpu().tolist(),
                        result.boxes.cls.cpu().tolist(),
                        result.boxes.conf.cpu().tolist(),
                    ):
                        if (
                            sanitize_atom(result.names[int(cls)]) == target.class_name
                            and _intersection_over_union(target.xyxy, tuple(coords)) >= 0.5
                        ):
                            best = max(best, float(confidence))
                scores.append([1.0 - best, best])
            return np.asarray(scores)

        baseline = float(score([rgb])[0, 1])
        if baseline == 0.0:
            return False
        explanation = LimeImageExplainer(random_state=0).explain_instance(
            rgb,
            score,
            labels=(1,),
            top_labels=None,
            num_samples=self._num_samples,
            batch_size=10,
            hide_color=0,
            segmentation_fn=lambda image: slic(
                image, n_segments=80, compactness=10, start_label=0
            ),
            random_seed=0,
        )
        weights = explanation.local_exp[1]
        overlay = bgr.copy()
        for segment, weight in weights[:10]:
            if weight == 0:
                continue
            color = (0, 180, 0) if weight > 0 else (0, 0, 220)
            mask = explanation.segments == segment
            overlay[mask] = (0.5 * bgr[mask] + 0.5 * np.asarray(color)).astype(np.uint8)
        x1, y1, x2, y2 = (round(value) for value in target.xyxy)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), overlay):
            raise OSError(f"Cannot write LIME explanation: {output_path}")
        return True
