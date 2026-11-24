from __future__ import annotations

import io
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import cv2
from shapely.geometry import Polygon

from agent.model.types import Area
from agent.vision.perception import Perception


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def cpu(self):
        return self

    def tolist(self):
        return self._values


class FakeBoxes:
    def __init__(self, detections):
        self.xyxy = FakeTensor([detection[0] for detection in detections])
        self.cls = FakeTensor([0 for _ in detections])
        self.conf = FakeTensor([detection[1] for detection in detections])
        self.id = FakeTensor([detection[2] for detection in detections])

    def __len__(self):
        return len(self.xyxy.tolist())


class FakeCapture:
    def __init__(self, frame_count):
        self._frames = [
            np.full((480, 640, 3), 100, dtype=np.uint8)
            for _ in range(frame_count)
        ]

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self):
        pass


class FakeModel:
    names = {0: "person"}

    def __init__(self, detections):
        self._detections = detections
        self.track_calls = []

    def track(self, frame, **kwargs):
        self.track_calls.append(kwargs)
        return [SimpleNamespace(boxes=FakeBoxes(self._detections))]


class FakePoseModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, frame, **kwargs):
        self.calls += 1
        return [SimpleNamespace(keypoints=None)]


def make_perception(*, detections, frame_count=1, frame_skip=1):
    perception = Perception.__new__(Perception)
    perception._manual_areas = [
        Area(
            area_id="door_roi",
            area_type="entrance_zone",
            polygon=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        )
    ]
    perception._last_known_door_polygons = []
    perception._logged_dynamic_area_mode = False
    perception._logger = None
    perception._door_locator_factory = None
    perception._door_fallback_configured = False
    perception._door_fallback_attempted = False
    perception._frame_skip = frame_skip
    perception._debug_video_path = None
    perception._debug_video_writer = None
    perception._last_active_areas = []
    perception._fps = 30.0
    perception._cached_facts = None
    perception._capture = FakeCapture(frame_count)
    perception._model = FakeModel(detections)
    perception._class_names = FakeModel.names
    perception._pose_model = FakePoseModel()
    perception._pose_model_path = "unused.pt"
    perception._yolo_device = "cpu"
    perception._next_frame_index = 0
    perception._ended = False
    perception._log_detected_objects = lambda *_args: None
    return perception


class TestPerceptionPipeline:
    def test_debug_video_writes_annotated_full_resolution_frames(self, tmp_path):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7)],
        )
        debug_path = tmp_path / "perception_debug.mp4"
        perception._debug_video_path = debug_path
        perception._logger = mock.Mock()
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ) as writer_factory, redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        writer_factory.assert_called_once()
        writer.write.assert_called_once()
        annotated = writer.write.call_args.args[0]
        assert annotated.shape == (480, 640, 3)
        assert not np.array_equal(
            annotated,
            np.full((480, 640, 3), 100, dtype=np.uint8),
        )
        assert any(fact.startswith("object(7,person,") for fact in frame.facts)
        assert debug_path.parent.is_dir()
        perception._logger.info.assert_called_once_with(
            f"Perception debug video: {debug_path}",
            console=False,
        )
        perception.close()
        writer.release.assert_called_once()

    def test_debug_video_includes_cached_frames_without_changing_frame_skip(
        self,
        tmp_path,
    ):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7)],
            frame_count=3,
            frame_skip=3,
        )
        perception._debug_video_path = tmp_path / "perception_debug.mp4"
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ), redirect_stdout(io.StringIO()):
            frames = [perception.next_frame() for _ in range(3)]

        assert len(frames) == 3
        assert len(perception._model.track_calls) == 1
        assert writer.write.call_count == 3
        assert frames[1].facts == frames[0].facts
        assert frames[2].facts == frames[0].facts

    def test_vlm_fallback_runs_once_when_yolo_does_not_find_a_door(self):
        perception = make_perception(detections=[], frame_count=2)
        perception._manual_areas = []
        door_locator = mock.Mock(
            locate_door=mock.Mock(return_value=(0.2, 0.1, 0.8, 0.9, 0.4))
        )
        locator_factory = mock.Mock(return_value=door_locator)
        perception._door_locator_factory = locator_factory
        perception._door_fallback_configured = True

        with redirect_stdout(io.StringIO()):
            frames = [perception.next_frame(), perception.next_frame()]

        door_locator.locate_door.assert_called_once()
        locator_factory.assert_called_once()
        door_locator.close.assert_called_once()
        assert perception._door_locator_factory is None
        assert "area(door_roi,entrance_zone)" in frames[0].facts
        assert "area(door_roi,entrance_zone)" in frames[1].facts

    def test_vlm_fallback_is_not_called_when_yolo_detects_a_door(self):
        perception = make_perception(
            detections=[([100, 50, 500, 400], 0.9, 1)],
        )
        perception._manual_areas = []
        perception._class_names = {0: "door"}
        door_locator = mock.Mock()
        locator_factory = mock.Mock(return_value=door_locator)
        perception._door_locator_factory = locator_factory

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        door_locator.locate_door.assert_not_called()
        locator_factory.assert_not_called()
        assert perception._door_locator_factory is None
        assert "area(door_roi,entrance_zone)" in frame.facts

    def test_vlm_fallback_is_not_called_when_manual_area_is_configured(self):
        perception = make_perception(detections=[])
        door_locator = mock.Mock()
        locator_factory = mock.Mock(return_value=door_locator)
        perception._door_locator_factory = locator_factory

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        door_locator.locate_door.assert_not_called()
        locator_factory.assert_not_called()
        assert "area(door_roi,entrance_zone)" in frame.facts

    def test_missing_vlm_door_detection_keeps_configuration_error_explicit(self):
        perception = make_perception(detections=[])
        perception._manual_areas = []
        perception._door_locator_factory = lambda: mock.Mock(
            locate_door=mock.Mock(return_value=None)
        )
        perception._door_fallback_configured = True

        with redirect_stdout(io.StringIO()):
            with pytest.raises(RuntimeError, match="Neither YOLO nor Gemini"):
                perception.next_frame()

    def test_low_confidence_vlm_door_box_is_rejected(self):
        perception = make_perception(detections=[])
        perception._manual_areas = []
        perception._door_locator_factory = lambda: mock.Mock(
            locate_door=mock.Mock(return_value=(0.2, 0.1, 0.8, 0.9, 0.2))
        )
        perception._door_fallback_configured = True

        with redirect_stdout(io.StringIO()):
            with pytest.raises(RuntimeError, match="Neither YOLO nor Gemini"):
                perception.next_frame()

    @pytest.mark.parametrize(
        "frame_shape, expected_bounds",
        [
            ((720, 1280, 3), (256.0, 72.0, 1024.0, 648.0)),
            ((480, 640, 3), (128.0, 48.0, 512.0, 432.0)),
        ],
    )
    def test_vlm_box_scales_proportionally_to_full_frame_resolution(
        self,
        frame_shape,
        expected_bounds,
    ):
        perception = Perception.__new__(Perception)
        locator = mock.Mock(
            locate_door=mock.Mock(return_value=(0.2, 0.1, 0.8, 0.9, 0.8))
        )
        perception._door_locator_factory = lambda: locator
        perception._logger = None

        polygon = perception._detect_door_with_vlm(
            np.zeros(frame_shape, dtype=np.uint8)
        )

        assert polygon.bounds == expected_bounds
        locator.close.assert_called_once()

    def test_inference_preprocessing_trims_letterbox_and_restores_coordinates(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, 160:1120] = 100

        normalized, transform = Perception._prepare_inference_frame(frame)

        assert normalized.shape[:2] == (480, 640)
        assert transform == (160, 0, 1.5, 1.5)
        assert Perception._map_box_to_source(
            [10, 20, 100, 200],
            transform,
        ) == [175, 30, 310, 300]

    def test_explanation_reads_the_requested_video_frame(self):
        perception = Perception.__new__(Perception)
        perception._video_path = "source.mp4"
        perception._class_names = {0: "person"}
        perception._explainer = mock.Mock()
        frame = np.full((2, 3, 3), 10, dtype=np.uint8)
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.set.return_value = True
        capture.read.return_value = (True, frame)

        with mock.patch(
            "agent.vision.perception.cv2.VideoCapture",
            return_value=capture,
        ):
            perception.explain_detection(
                "person",
                output_path="explanation.jpg",
                frame_id=12,
            )

        capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 12)
        capture.release.assert_called_once()
        perception._explainer.explain_detection.assert_called_once_with(
            frame,
            0,
            num_samples=50,
            output_path="explanation.jpg",
        )

    def test_overlapping_door_labels_produce_one_area(self):
        detections = [
            (Polygon([(0, 0), (100, 0), (100, 200), (0, 200)]), 0.9),
            (Polygon([(2, 0), (98, 0), (98, 200), (2, 200)]), 0.8),
            (Polygon([(200, 0), (300, 0), (300, 200), (200, 200)]), 0.7),
        ]

        areas = Perception._deduplicate_door_polygons(detections)

        assert len(areas) == 2

    def test_progress_status_is_cleared_and_kept_to_one_terminal_line(self):
        class TtyCapture(io.StringIO):
            def isatty(self):
                return True

        perception = Perception.__new__(Perception)
        perception._logger = None
        output = TtyCapture()

        with mock.patch("agent.vision.perception.sys.stdout", output), mock.patch(
            "agent.vision.perception.shutil.get_terminal_size",
            return_value=SimpleNamespace(columns=40, lines=24),
        ):
            perception._log_detected_objects(1, {"person": list(range(20))})

        status = output.getvalue().split("\x1b[2K", 1)[1]
        assert output.getvalue().startswith("\r\x1b[2K")
        assert len(status) <= 39

    def test_frame_skip_reuses_facts_and_tracking_ids(self):
        perception = make_perception(
            detections=[([100, 100, 200, 300], 0.9, 17)],
            frame_count=4,
            frame_skip=3,
        )

        with redirect_stdout(io.StringIO()):
            frames = [perception.next_frame() for _ in range(4)]

        assert [frame.frame_id for frame in frames] == [0, 1, 2, 3]
        assert frames[0].facts == frames[1].facts == frames[2].facts == frames[3].facts
        assert "object(17,person,150,200)" in frames[0].facts
        assert len(perception._model.track_calls) == 2
        assert all(call["persist"] is True for call in perception._model.track_calls)

    def test_pose_model_runs_once_for_multiple_eligible_people(self):
        perception = make_perception(
            detections=[
                ([100, 100, 200, 300], 0.9, 1),
                ([300, 100, 400, 300], 0.9, 2),
            ]
        )

        with redirect_stdout(io.StringIO()):
            perception.next_frame()

        assert perception._pose_model.calls == 1

    def test_pose_model_skips_low_confidence_or_small_people(self):
        perception = make_perception(
            detections=[
                ([100, 100, 200, 300], 0.2, 1),
                ([300, 100, 310, 120], 0.9, 2),
            ]
        )

        with redirect_stdout(io.StringIO()):
            perception.next_frame()

        assert perception._pose_model.calls == 0
