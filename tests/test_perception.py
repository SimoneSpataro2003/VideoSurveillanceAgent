from __future__ import annotations

import io
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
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
        self.cls = FakeTensor(
            [detection[3] if len(detection) > 3 else 0 for detection in detections]
        )
        self.conf = FakeTensor([detection[1] for detection in detections])
        self.id = FakeTensor([detection[2] for detection in detections])

    def __len__(self):
        return len(self.xyxy.tolist())


class FakeCapture:
    def __init__(self, frame_count, frame_size=(640, 480)):
        width, height = frame_size
        self._frames = [
            np.full((height, width, 3), 100, dtype=np.uint8)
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


def make_perception(
    *,
    detections,
    frame_count=1,
    frame_skip=1,
    frame_size=(640, 480),
):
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
    perception._door_detection_enabled = True
    perception._door_locator_factory = None
    perception._door_fallback_configured = False
    perception._door_fallback_attempted = False
    perception._frame_skip = frame_skip
    perception._debug_video_path = None
    perception._debug_video_writer = None
    perception._last_active_areas = []
    perception._fps = 30.0
    perception._cached_facts = None
    perception._raw_detection_candidates = []
    perception._entity_tracks = {}
    perception._tracker_entity_ids = {}
    perception._next_entity_id = 1
    perception._capture = FakeCapture(frame_count, frame_size)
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
    def test_disabling_door_detection_preserves_regular_object_detections(self):
        perception = make_perception(
            detections=[
                ([100, 50, 200, 300], 0.9, 1, 0),
                ([250, 80, 320, 260], 0.8, 2, 1),
            ]
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "crowbar"}
        locator_factory = mock.Mock()
        perception._door_locator_factory = locator_factory

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        locator_factory.assert_not_called()
        assert not any(fact.startswith("area(") for fact in frame.facts)
        assert "object(1,person,150,175)" in frame.facts
        assert "threat_object(2)" in frame.facts
        assert "object(2,crowbar,285,170)" in frame.facts

    def test_entity_ids_stay_compact_when_tracker_id_changes(self):
        perception = make_perception(detections=[])
        matched_ids: set[int] = set()

        first_id = perception._normalize_entity_id(
            "person",
            54,
            [100, 50, 300, 400],
            0,
            matched_ids,
        )
        matched_ids.clear()
        second_id = perception._normalize_entity_id(
            "person",
            812,
            [106, 52, 306, 402],
            1,
            matched_ids,
        )
        matched_ids.clear()
        third_id = perception._normalize_entity_id(
            "person",
            900,
            [500, 50, 700, 400],
            2,
            matched_ids,
        )

        assert first_id == second_id == 1
        assert third_id == 2

    def test_overlapping_same_frame_detections_share_entity_id(self):
        perception = make_perception(detections=[])
        matched_ids: set[int] = set()

        person_id = perception._normalize_entity_id(
            "person",
            54,
            [100, 50, 300, 400],
            0,
            matched_ids,
        )
        duplicate_id = perception._normalize_entity_id(
            "person with face covered",
            812,
            [102, 52, 298, 398],
            0,
            matched_ids,
        )

        assert duplicate_id == person_id

    def test_face_covering_is_associated_with_person_without_duplicate_box(
        self,
        tmp_path,
    ):
        perception = make_perception(
            detections=[
                ([100, 50, 300, 400], 0.9, 7, 0),
                ([150, 100, 220, 180], 0.8, 8, 1),
                ([400, 350, 500, 450], 0.8, 9, 2),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "hood",
            2: "motorcycle_helmet",
        }
        perception._debug_video_path = tmp_path / "face_covering_debug.mp4"
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ), mock.patch(
            "agent.vision.perception.cv2.rectangle",
            wraps=cv2.rectangle,
        ) as draw_rectangle, mock.patch(
            "agent.vision.perception.cv2.putText",
            wraps=cv2.putText,
        ) as draw_text, redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(1,person,200,225)" in frame.facts
        assert "wearing_face_covering(1,hood)" in frame.facts
        assert not any("object(8," in fact or "object(9," in fact for fact in frame.facts)
        assert not any(fact in {"threat_object(8)", "threat_object(9)"} for fact in frame.facts)
        assert len(draw_rectangle.call_args_list) == 2
        assert draw_rectangle.call_args_list[0].args[1:3] == (
            (100, 50),
            (300, 400),
        )
        assert sum(
            "wearing=hood" in str(call.args[1])
            for call in draw_text.call_args_list
        ) == 1
        writer.release.assert_not_called()
        perception.close()

    def test_only_most_confident_face_covering_is_reported_per_person(self):
        person_box = [100, 50, 300, 400]
        head_box = [150, 80, 200, 130]
        perception = make_perception(
            detections=[
                (person_box, 0.9, 7, 0),
                (head_box, 0.75, 8, 1),
                (head_box, 0.70, 9, 2),
                (head_box, 0.72, 10, 3),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "hood",
            2: "motorcycle_helmet",
            3: "mask",
            4: "person with face covered",
        }
        perception._raw_detection_candidates = [
            (person_box, 4, 0.65),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        covering_facts = [
            fact
            for fact in frame.facts
            if fact.startswith("wearing_face_covering(")
        ]
        assert covering_facts == ["wearing_face_covering(1,hood)"]

    def test_isolated_face_covering_does_not_create_perception_facts(self):
        perception = make_perception(
            detections=[([400, 350, 500, 450], 0.8, 9, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "motorcycle_helmet"}

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert not any(fact.startswith("object(") for fact in frame.facts)
        assert not any(fact.startswith("threat_object(") for fact in frame.facts)
        assert not any(fact.startswith("wearing_face_covering(") for fact in frame.facts)

    def test_untracked_specific_firearm_detection_still_generates_anomaly_facts(self):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "handgun", 2: "gun"}
        perception._raw_detection_candidates = [
            ([200, 200, 250, 240], 1, 0.036),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "threat_object(2)" in frame.facts
        assert "object(2,handgun,225,220)" in frame.facts

    def test_weak_generic_gun_detection_is_filtered(self):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "gun"}
        perception._raw_detection_candidates = [
            ([200, 200, 250, 240], 1, 0.038),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert not any(fact.startswith("threat_object(") for fact in frame.facts)

    def test_helmet_detection_without_person_is_not_reported_or_drawn(
        self,
        tmp_path,
    ):
        perception = make_perception(
            detections=[
                ([400, 350, 500, 450], 0.8, 8, 0),
                ([400, 350, 500, 450], 0.8, 9, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "motorcycle_helmet",
            1: "person wearing a helmet",
        }
        perception._raw_detection_candidates = [
            ([400, 350, 500, 450], 1, 0.0251),
        ]
        perception._debug_video_path = tmp_path / "isolated_helmet_debug.mp4"
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ), mock.patch(
            "agent.vision.perception.cv2.rectangle",
            wraps=cv2.rectangle,
        ) as draw_rectangle, redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert not any(fact.startswith("object(") for fact in frame.facts)
        assert not any(
            fact.startswith("wearing_face_covering(") for fact in frame.facts
        )
        assert not any(
            call.args[1:3] == ((400, 350), (500, 450))
            for call in draw_rectangle.call_args_list
        )
        perception.close()

    def test_semantic_hood_detection_marks_an_associated_person(self):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "person wearing a hood",
        }
        perception._raw_detection_candidates = [
            ([100, 50, 300, 400], 1, 0.8),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(1,person,200,225)" in frame.facts
        assert "wearing_face_covering(1,hood)" in frame.facts

    def test_confident_semantic_covering_recovers_person_without_person_class(self):
        perception = make_perception(detections=[])
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person with face covered"}
        perception._raw_detection_candidates = [
            ([100, 50, 300, 400], 0, 0.68),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(1,person,200,225)" in frame.facts
        assert "wearing_face_covering(1,face_covering)" in frame.facts

    @pytest.mark.parametrize(
        (
            "frame_size",
            "inference_size",
            "detection_confidence",
            "firearm_confidence",
            "generic_firearm_confidence",
            "suspicious_tool_confidence",
        ),
        [
            ((640, 480), 640, 0.06, 0.003, 0.04, 0.04),
            ((960, 720), 960, 0.07, 0.015, 0.05, 0.05),
            ((1280, 720), 1280, 0.08, 0.015, 0.05, 0.06),
        ],
    )
    def test_resolution_adjusts_inference_size_and_class_confidence(
        self,
        frame_size,
        inference_size,
        detection_confidence,
        firearm_confidence,
        generic_firearm_confidence,
        suspicious_tool_confidence,
    ):
        perception = make_perception(
            detections=[
                ([100, 100, 300, 400], 0.9, 1, 0),
                ([320, 100, 420, 200], firearm_confidence + 0.001, 2, 1),
                (
                    [440, 100, 540, 200],
                    generic_firearm_confidence - 0.001,
                    3,
                    2,
                ),
                ([560, 100, 620, 200], detection_confidence - 0.001, 4, 3),
                (
                    [100, 300, 150, 360],
                    suspicious_tool_confidence - 0.001,
                    5,
                    4,
                ),
            ],
            frame_size=frame_size,
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "handgun",
            2: "firearm",
            3: "cup",
            4: "crowbar",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(1,person,200,250)" in frame.facts
        assert "object(2,handgun,370,150)" in frame.facts
        assert "threat_object(2)" in frame.facts
        assert not any("firearm" in fact for fact in frame.facts)
        assert not any("cup" in fact for fact in frame.facts)
        assert not any("crowbar" in fact for fact in frame.facts)
        call = perception._model.track_calls[0]
        assert call["conf"] == min(
            firearm_confidence,
            generic_firearm_confidence,
        )
        assert call["imgsz"] == inference_size
        assert call["iou"] == 0.45
        assert call["tracker"] == str(Perception._TRACKER_CONFIG_PATH)

    def test_lower_threshold_keeps_weak_suspicious_tool_detections(self):
        perception = make_perception(
            detections=[
                ([100, 100, 300, 400], 0.9, 1, 0),
                ([200, 200, 250, 240], 0.05, 2, 1),
                ([320, 100, 370, 180], 0.045, 3, 2),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "crowbar",
            2: "firearm",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(2,crowbar,225,220)" in frame.facts
        assert "object(3,firearm,345,140)" in frame.facts
        assert "threat_object(2)" in frame.facts
        assert "threat_object(3)" in frame.facts

    def test_duffel_bag_is_detected_as_a_suspicious_object(self):
        perception = make_perception(
            detections=[
                ([100, 100, 300, 400], 0.9, 1, 0),
                ([240, 280, 290, 350], 0.045, 2, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "duffel bag",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "threat_object(2)" in frame.facts
        assert "object(2,duffel_bag,265,315)" in frame.facts
        assert "person_tool_overlap(1,2)" in frame.facts

    def test_debug_video_draws_each_detected_person_box(self, tmp_path):
        perception = make_perception(
            detections=[
                ([100, 50, 300, 400], 0.9, 7),
                ([350, 60, 550, 410], 0.8, 8),
            ],
        )
        perception._debug_video_path = tmp_path / "two_people.mp4"
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ), mock.patch(
            "agent.vision.perception.cv2.rectangle",
            wraps=cv2.rectangle,
        ) as draw_rectangle, redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        person_facts = [
            fact for fact in frame.facts if fact.startswith("object(") and ",person," in fact
        ]
        assert len(person_facts) == 2
        assert "object(1,person,200,225)" in person_facts
        assert "object(2,person,450,235)" in person_facts
        assert draw_rectangle.call_args_list[0].args[1:3] == ((100, 50), (300, 400))
        assert draw_rectangle.call_args_list[1].args[1:3] == ((350, 60), (550, 410))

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
        assert any(fact.startswith("object(1,person,") for fact in frame.facts)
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
        ), mock.patch(
            "agent.vision.perception.cv2.rectangle",
            wraps=cv2.rectangle,
        ) as draw_rectangle, redirect_stdout(io.StringIO()):
            frames = [perception.next_frame() for _ in range(3)]

        assert len(frames) == 3
        assert len(perception._model.track_calls) == 1
        assert writer.write.call_count == 3
        assert frames[1].facts == frames[0].facts
        assert frames[2].facts == frames[0].facts
        assert sum(
            call.args[1:3] == ((100, 50), (300, 400))
            for call in draw_rectangle.call_args_list
        ) == 3

    def test_debug_video_colors_potential_confirmed_and_default_detections(
        self,
        tmp_path,
    ):
        perception = make_perception(
            detections=[
                ([100, 50, 300, 400], 0.9, 7, 0),
                ([290, 150, 330, 200], 0.8, 8, 1),
                ([350, 50, 450, 400], 0.9, 9, 0),
                ([500, 50, 620, 400], 0.9, 10, 0),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "handgun",
            2: "person wearing a hood",
        }
        perception._raw_detection_candidates = [
            ([500, 50, 620, 400], 2, 0.8),
        ]
        perception._debug_video_path = tmp_path / "colored_detections.mp4"
        writer = mock.Mock()
        writer.isOpened.return_value = True

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter",
            return_value=writer,
        ), mock.patch(
            "agent.vision.perception.cv2.rectangle",
            wraps=cv2.rectangle,
        ) as draw_rectangle, redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        colors_by_box = {
            call.args[1:3]: call.args[3]
            for call in draw_rectangle.call_args_list
        }
        assert colors_by_box[((100, 50), (300, 400))] == (0, 0, 255)
        assert colors_by_box[((290, 150), (330, 200))] == (0, 0, 255)
        assert colors_by_box[((350, 50), (450, 400))] == (255, 180, 0)
        assert colors_by_box[((500, 50), (620, 400))] == (0, 255, 255)
        assert "person_tool_overlap(1,2)" in frame.facts
        assert "person_tool_overlap(3,2)" not in frame.facts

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

        assert normalized.shape[:2] == (720, 960)
        assert transform == (160, 0, 1.0, 1.0)
        assert Perception._map_box_to_source(
            [10, 20, 100, 200],
            transform,
        ) == [170, 20, 260, 200]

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
        assert "object(1,person,150,200)" in frames[0].facts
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
