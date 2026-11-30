from __future__ import annotations

import io
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon

from agent.logging.events import EventLogger
from agent.model.types import Area, PerceptionFrame
from agent.reasoning.config import DpSrConfig
from agent.reasoning.reasoner import DpSrReasoner
from agent.vision.perception import Perception
from agent.vision.vocabulary import ScenarioVocabulary

ROBBERY_RULES = Path(__file__).resolve().parents[1] / "docs/examples/robbery/rules.lp"
BURGLARY_RULES = (
    Path(__file__).resolve().parents[1] / "docs/examples/burglary/rules.lp"
)
GUNS_RULES = (
    Path(__file__).resolve().parents[1] / "docs/examples/guns/rules.lp"
)
TEST_VOCABULARY = replace(
    ScenarioVocabulary.from_config_file(ROBBERY_RULES.with_name("perception.json")),
    doors=frozenset({"door", "doorway"}),
)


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
    perception._manual_door_locked = False
    perception._logged_dynamic_area_mode = False
    perception._logger = None
    perception._door_detection_enabled = True
    perception._door_locator_factory = None
    perception._door_fallback_configured = False
    perception._door_fallback_attempted = False
    perception._frame_skip = frame_skip
    perception._vocabulary = TEST_VOCABULARY
    perception._debug_video_path = None
    perception._debug_records = []
    perception._video_path = "unused.mp4"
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


def render_debug_video(perception, tmp_path, *, frames=1, confirmed=None, potential=None):
    source = tmp_path / "source.mp4"
    source_writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
    )
    for _ in range(frames):
        source_writer.write(np.full((480, 640, 3), 100, dtype=np.uint8))
    source_writer.release()
    perception._video_path = str(source)

    writer = mock.Mock()
    writer.isOpened.return_value = True
    with mock.patch(
        "agent.vision.perception.cv2.VideoWriter", return_value=writer
    ) as writer_factory, mock.patch(
        "agent.vision.perception.cv2.rectangle", wraps=cv2.rectangle
    ) as draw_rectangle, mock.patch(
        "agent.vision.perception.cv2.putText", wraps=cv2.putText
    ) as draw_text, redirect_stdout(io.StringIO()):
        facts = [perception.next_frame() for _ in range(frames)]
        assert not writer_factory.called, "no video must be written while processing"
        perception.write_debug_video(confirmed or {}, potential or {})
    return facts, writer, writer_factory, draw_rectangle, draw_text


def test_save_frame_reads_requested_source_frame_and_reports_errors(tmp_path):
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64)
    )
    assert writer.isOpened()
    for value in (20, 100, 220):
        writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
    writer.release()

    perception = Perception.__new__(Perception)
    perception._video_path = str(source)
    output = tmp_path / "frame.jpg"
    perception.save_frame(frame_id=1, output_path=str(output))
    image = cv2.imread(str(output))
    assert image is not None
    assert abs(float(image.mean()) - 100) < 10
    with pytest.raises(RuntimeError, match="frame_id=3"):
        perception.save_frame(frame_id=3, output_path=str(output))
    with mock.patch("agent.vision.perception.cv2.imwrite", return_value=False):
        with pytest.raises(OSError, match="Could not write"):
            perception.save_frame(frame_id=0, output_path=str(output))


class TestPerceptionPipeline:
    @pytest.mark.parametrize("semantic", [False, True])
    @pytest.mark.parametrize("confidence, expected", [(0.49, False), (0.50, True)])
    def test_face_covering_requires_higher_confidence(self, semantic, confidence, expected):
        person_box = [100, 50, 300, 400]
        detections = [(person_box, 0.9, 7, 0)]
        if not semantic:
            detections.append(([150, 100, 220, 180], confidence, 8, 1))
        perception = make_perception(detections=detections)
        perception._class_names = {
            0: "person",
            1: "person wearing a mask" if semantic else "mask",
        }
        if semantic:
            perception._raw_detection_candidates = [(person_box, 1, confidence)]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert ("wearing_face_covering(1,mask)" in frame.facts) is expected
        perception.close()

    def test_low_confidence_semantic_covering_does_not_create_person(self):
        perception = make_perception(detections=[])
        perception._class_names = {0: "person wearing a mask"}
        perception._raw_detection_candidates = [([100, 50, 300, 400], 0, 0.49)]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert not any(fact.startswith("object(") for fact in frame.facts)
        assert not any(fact.startswith("wearing_face_covering(") for fact in frame.facts)
        perception.close()

    def test_semantic_covering_fragment_does_not_mark_or_create_person(self):
        perception = make_perception(
            detections=[([100, 50, 500, 450], 0.9, 7, 0)],
        )
        perception._class_names = {0: "person", 1: "person wearing a balaclava"}
        perception._raw_detection_candidates = [
            ([320, 220, 380, 260], 1, 0.8),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert [fact for fact in frame.facts if fact.startswith("object(")] == [
            "object(1,person,300,250)"
        ]
        assert not any(fact.startswith("wearing_face_covering(") for fact in frame.facts)
        perception.close()

    @pytest.mark.parametrize("semantic", [False, True])
    def test_burglary_mask_detection_is_associated_with_person_at_door(self, semantic):
        person_box = [100, 50, 300, 400]
        detections = [(person_box, 0.9, 7, 0)]
        if not semantic:
            detections.append(([150, 100, 220, 180], 0.8, 8, 1))
        perception = make_perception(detections=detections)
        perception._vocabulary = ScenarioVocabulary.from_config_file(
            BURGLARY_RULES.with_name("perception.json")
        )
        perception._class_names = {
            0: "person",
            1: "person wearing a mask" if semantic else "mask",
        }
        if semantic:
            perception._raw_detection_candidates = [(person_box, 1, 0.8)]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(1,person,200,225)" in frame.facts
        assert "in_area(door_roi,1)" in frame.facts
        assert "person_at_entrance(1,door_roi)" in frame.facts
        assert not any(fact.startswith("person_at_door(") for fact in frame.facts)
        assert ("wearing_face_covering(1,mask)" in frame.facts) is not semantic
        perception.close()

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
        perception._vocabulary = ScenarioVocabulary(
            face_coverings=frozenset({"face_covering"}),
            face_covering_person_prompts=(("person with face covered", "face_covering"),),
        )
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

        (frame,), writer, _, draw_rectangle, draw_text = render_debug_video(
            perception, tmp_path
        )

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

    def test_untracked_firearm_detection_still_generates_anomaly_facts(self):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "handgun", 2: "gun"}
        perception._raw_detection_candidates = [
            ([200, 200, 250, 240], 1, 0.35),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "threat_object(2)" in frame.facts
        assert "object(2,handgun,225,220)" in frame.facts
        assert "object_bbox(2,200000,200000,250000,240000)" in frame.facts

    def test_firearm_below_configured_threshold_is_filtered(self):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7, 0)],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "gun"}
        perception._raw_detection_candidates = [
            ([200, 200, 250, 240], 1, 0.019),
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
        perception._vocabulary = ScenarioVocabulary(
            face_coverings=frozenset({"face_covering"}),
            face_covering_person_prompts=(("person with face covered", "face_covering"),),
        )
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
                ([320, 100, 420, 200], 0.31, 2, 1),
                ([440, 100, 540, 200], 0.019, 3, 2),
                ([560, 100, 620, 200], detection_confidence - 0.001, 4, 3),
                ([100, 300, 150, 360], 0.24, 5, 4),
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
        assert not any(fact.startswith("object(") and ",firearm," in fact for fact in frame.facts)
        assert not any(fact.startswith("object(") and ",cup," in fact for fact in frame.facts)
        assert not any(fact.startswith("object(") and ",crowbar," in fact for fact in frame.facts)
        call = perception._model.track_calls[0]
        assert call["conf"] == min(
            firearm_confidence,
            generic_firearm_confidence,
        )
        assert call["imgsz"] == inference_size
        assert call["iou"] == 0.45
        assert call["tracker"] == str(Perception._TRACKER_CONFIG_PATH)

    def test_suspicious_tools_need_a_confident_detection(self):
        perception = make_perception(
            detections=[
                ([100, 100, 300, 400], 0.9, 1, 0),
                ([200, 200, 250, 240], 0.30, 2, 1),
                ([320, 100, 370, 180], 0.35, 3, 2),
                ([400, 100, 450, 180], 0.019, 4, 3),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "crowbar",
            2: "firearm",
            3: "handgun",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert not any("handgun" in fact for fact in frame.facts)
        assert "object(2,crowbar,225,220)" in frame.facts
        assert "object(3,firearm,345,140)" in frame.facts
        assert "threat_object(2)" in frame.facts
        assert "threat_object(3)" in frame.facts

    def test_robbery_accepts_a_firearm_at_the_lower_confidence_threshold(self):
        perception = make_perception(
            detections=[
                ([193, 107, 468, 528], 0.9, 1, 0),
                ([390, 344, 466, 396], 0.0359, 2, 1),
                ([472, 218, 510, 238], 0.0391, 3, 2),
            ],
            frame_size=(1280, 720),
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "handgun",
            2: "firearm",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(2,handgun,428,370)" in frame.facts
        assert "threat_object(2)" in frame.facts
        assert "object_bbox(2,390000,344000,466000,396000)" in frame.facts
        assert "person_tool_overlap(1,2)" in frame.facts
        assert "object(3,firearm,491,228)" in frame.facts

    def test_non_firearm_tool_uses_its_own_confidence_threshold(self):
        perception = Perception.__new__(Perception)
        perception._vocabulary = ScenarioVocabulary(suspicious_tools=frozenset({"wrench"}))

        assert perception._confidence_threshold_for_class(
            "wrench",
            detection_min_confidence=0.06,
        ) == 0.25

    def test_guns_requires_at_least_ten_percent_firearm_confidence(self):
        perception = Perception.__new__(Perception)
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))

        for class_name in ("firearm", "gun", "handgun", "pistol"):
            assert perception._confidence_threshold_for_class(
                class_name,
                detection_min_confidence=0.08,
            ) == 0.10

    def test_robbery_uses_configured_threshold_for_all_firearms(self):
        perception = Perception.__new__(Perception)
        perception._vocabulary = ScenarioVocabulary.from_config_file(
            ROBBERY_RULES.with_name("perception.json")
        )

        for class_name in ("firearm", "gun", "handgun", "pistol"):
            assert perception._confidence_threshold_for_class(
                class_name,
                detection_min_confidence=0.06,
            ) == 0.02

    def test_guns_filters_firearms_below_its_confidence_threshold(self):
        perception = make_perception(
            detections=[
                ([100, 100, 150, 150], 0.099, 1, 1),
                ([300, 100, 350, 150], 0.10, 2, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))
        perception._class_names = {0: "person", 1: "handgun"}

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert sum(fact.startswith("threat_object(") for fact in frame.facts) == 1
        assert "object(1,handgun,325,125)" in frame.facts

    def test_guns_deduplicates_overlapping_labels_but_keeps_distinct_firearms(self):
        perception = make_perception(
            detections=[
                ([110, 110, 130, 130], 0.2, 1, 0),
                ([102, 102, 152, 152], 0.4, 2, 1),
                ([300, 100, 350, 150], 0.3, 3, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))
        perception._class_names = {0: "gun", 1: "handgun"}
        perception._raw_detection_candidates = [
            ([110, 110, 130, 130], 0, 0.2),
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert sum(fact.startswith("threat_object(") for fact in frame.facts) == 2
        assert "object(1,handgun,127,127)" in frame.facts
        assert "object(2,handgun,325,125)" in frame.facts

    def test_guns_reidentifies_fast_firearm_without_merging_simultaneous_objects(self):
        perception = make_perception(detections=[])
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))
        first = perception._normalize_entity_id(
            "gun", None, [100, 100, 120, 120], 0, set()
        )
        matched = set()
        moved = perception._normalize_entity_id(
            "handgun", None, [150, 100, 170, 120], 1, matched
        )
        second = perception._normalize_entity_id(
            "gun", None, [180, 100, 200, 120], 1, matched
        )

        assert moved == first
        assert second != first

    def test_guns_interpolates_only_short_confirmed_overlapping_gaps(self):
        perception = make_perception(detections=[])
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))
        perception._class_names = {0: "gun"}

        def record(frame_id, box):
            return (frame_id, [box], [0], [0.2], [1], [], (), False)

        perception._debug_records = [
            record(0, [100, 100, 150, 150]),
            record(3, [106, 100, 156, 150]),
            record(11, [110, 100, 160, 150]),
            record(13, [400, 100, 450, 150]),
            record(15, [402, 100, 452, 150]),
        ]
        estimates = perception._interpolate_firearm_boxes(
            {"1": {0, 3, 11, 13}}
        )

        assert set(estimates) == {1, 2}
        assert estimates[1][0][0] == [102, 100, 152, 150]
        assert estimates[2][0][0] == [104, 100, 154, 150]

        perception._debug_records = [
            record(0, [100, 100, 150, 150]),
            record(2, [102, 100, 152, 150]),
            record(4, [104, 100, 154, 150]),
        ]
        assert perception._interpolate_firearm_boxes({"1": {0, 4}}) == {}
        perception._fps = 4.0
        perception._debug_records = [
            record(0, [100, 100, 150, 150]),
            record(2, [102, 100, 152, 150]),
        ]
        assert perception._interpolate_firearm_boxes({"1": {0, 2}}) == {}

    def test_guns_video_labels_interpolated_boxes_without_adding_facts(self, tmp_path):
        perception = make_perception(detections=[])
        perception._vocabulary = ScenarioVocabulary.from_config_file(GUNS_RULES.with_name("perception.json"))
        perception._class_names = {0: "gun"}
        perception._debug_video_path = tmp_path / "annotated.mp4"
        perception._debug_records = [
            (0, [[100, 100, 150, 150]], [0], [0.2], [1], [], ("object(1,gun,125,125)",), False),
            (1, [], [], [], [], [], (), False),
            (2, [[102, 100, 152, 150]], [0], [0.2], [1], [], ("object(1,gun,127,125)",), False),
        ]
        source = tmp_path / "source.mp4"
        source_writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480)
        )
        for _ in range(3):
            source_writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
        source_writer.release()
        perception._video_path = str(source)
        writer = mock.Mock()
        writer.isOpened.return_value = True
        with mock.patch("agent.vision.perception.cv2.VideoWriter", return_value=writer), \
             mock.patch("agent.vision.perception.cv2.putText", wraps=cv2.putText) as text:
            perception.write_debug_video({"1": {0, 2}}, {})

        labels = [call.args[1] for call in text.call_args_list]
        assert "gun id=1 estimated" in labels
        assert "frame=1 time=0.03s fresh inference firearms=0" in labels
        assert perception._debug_records[1][6] == ()
        assert writer.write.call_count == 3

    def test_suspicious_weapon_box_is_emitted_for_reasoning(self):
        perception = make_perception(
            detections=[
                ([100, 100, 300, 400], 0.9, 1, 0),
                ([240, 280, 290, 350], 0.30, 2, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {
            0: "person",
            1: "knife",
        }

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "threat_object(2)" in frame.facts
        assert "object(2,knife,265,315)" in frame.facts
        assert "object_bbox(2,240000,280000,290000,350000)" in frame.facts
        assert not any(fact.startswith("person_tool_overlap(") for fact in frame.facts)

    def test_normal_detections_drive_rule_based_weapon_overlap(self, tmp_path):
        frames = []
        for weapon_box in ([300, 200, 350, 240], [299, 200, 350, 240]):
            perception = make_perception(
                detections=[
                    ([100, 100, 300, 400], 0.9, 1, 0),
                    (weapon_box, 0.35, 2, 1),
                ]
            )
            perception._door_detection_enabled = False
            perception._manual_areas = []
            perception._class_names = {0: "person", 1: "handgun"}
            with redirect_stdout(io.StringIO()):
                detected = perception.next_frame()
            frames.append(PerceptionFrame(len(frames), detected.facts))

        logger = EventLogger(str(tmp_path / "agent.log"))
        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=ROBBERY_RULES, read_timeout_s=0.02,
                startup_timeout_s=10.0, dpsr_debug=False,
            ),
            logger=logger,
            require_frame_results=True,
        )
        try:
            reasoner.connect()
            results = []
            for frame in frames:
                results.extend(reasoner.reason(frame))
            results.extend(reasoner.drain())
        finally:
            reasoner.close()
            logger.close()

        events = [anomaly for result in results for anomaly in result.anomalies]
        assert {(event.id, event.start_frame_id) for event in events} == {("1", 1)}

    def test_debug_video_draws_each_detected_person_box(self, tmp_path):
        perception = make_perception(
            detections=[
                ([100, 50, 300, 400], 0.9, 7),
                ([350, 60, 550, 410], 0.8, 8),
            ],
        )
        perception._debug_video_path = tmp_path / "two_people.mp4"

        (frame,), _, _, draw_rectangle, _ = render_debug_video(perception, tmp_path)

        person_facts = [
            fact for fact in frame.facts if fact.startswith("object(") and ",person," in fact
        ]
        assert len(person_facts) == 2
        assert draw_rectangle.call_args_list[0].args[1:3] == ((100, 50), (300, 400))
        assert draw_rectangle.call_args_list[1].args[1:3] == ((350, 60), (550, 410))

    def test_debug_video_is_written_only_after_processing(self, tmp_path):
        perception = make_perception(
            detections=[([100, 50, 300, 400], 0.9, 7)],
        )
        debug_path = tmp_path / "out" / "perception_debug.mp4"
        perception._debug_video_path = debug_path
        perception._logger = mock.Mock()

        _, writer, writer_factory, _, _ = render_debug_video(perception, tmp_path)

        writer_factory.assert_called_once()
        writer.write.assert_called_once()
        annotated = writer.write.call_args.args[0]
        assert annotated.shape == (480, 640, 3)
        assert not np.array_equal(
            annotated,
            np.full((480, 640, 3), 100, dtype=np.uint8),
        )
        assert debug_path.parent.is_dir()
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

        frames, writer, _, draw_rectangle, _ = render_debug_video(
            perception, tmp_path, frames=3
        )

        assert len(perception._model.track_calls) == 1
        assert writer.write.call_count == 3
        assert frames[1].facts == frames[0].facts
        assert sum(
            call.args[1:3] == ((100, 50), (300, 400))
            for call in draw_rectangle.call_args_list
        ) == 3

    def test_debug_video_colors_follow_reasoning_results(self, tmp_path):
        perception = make_perception(
            detections=[
                ([100, 50, 300, 400], 0.9, 7, 0),
                ([350, 50, 450, 400], 0.9, 9, 0),
                ([500, 50, 620, 400], 0.9, 10, 0),
                ([20, 10, 80, 40], 0.9, 11, 1),
            ],
        )
        perception._door_detection_enabled = False
        perception._manual_areas = []
        perception._class_names = {0: "person", 1: "knife"}
        perception._debug_video_path = tmp_path / "colored_detections.mp4"

        _, _, _, draw_rectangle, _ = render_debug_video(
            perception,
            tmp_path,
            confirmed={"1": {0}},
            potential={"3": {0}, "2": {5}},
        )

        colors_by_box = {
            call.args[1:3]: call.args[3] for call in draw_rectangle.call_args_list
        }
        assert colors_by_box[((100, 50), (300, 400))] == (0, 0, 255)
        assert colors_by_box[((350, 50), (450, 400))] == (0, 165, 255)
        assert colors_by_box[((500, 50), (620, 400))] == (255, 180, 0)
        assert colors_by_box[((20, 10), (80, 40))] == (0, 255, 255)

    def test_no_debug_video_is_created_when_the_door_cannot_be_found(self, tmp_path):
        perception = make_perception(detections=[], frame_count=2)
        perception._manual_areas = []
        perception._debug_video_path = tmp_path / "never.mp4"

        with mock.patch(
            "agent.vision.perception.cv2.VideoWriter"
        ) as writer_factory, pytest.raises(RuntimeError, match="Zero-Configuration"):
            perception.next_frame()
        assert perception.write_debug_video({}, {}) is None

        writer_factory.assert_not_called()
        assert not perception._debug_video_path.exists()

    def test_door_location_stays_fixed_once_found(self):
        perception = make_perception(detections=[([300, 100, 400, 300], 0.9, 0, 0)], frame_count=2)
        perception._class_names = {0: "door"}
        first = Polygon([(10, 10), (50, 10), (50, 90), (10, 90)])
        perception._last_known_door_polygons = [first]
        perception._manual_areas = []

        with redirect_stdout(io.StringIO()):
            frames = [perception.next_frame(), perception.next_frame()]

        assert perception._last_known_door_polygons == [first]
        assert all("area(door_roi,entrance_zone)" in f.facts for f in frames)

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
        perception._video_path = "video.mp4"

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

    def test_burglary_configuration_preserves_pose_facts(self):
        perception = make_perception(detections=[([100, 100, 300, 400], 0.9, 1)])
        perception._vocabulary = ScenarioVocabulary.from_config_file(
            BURGLARY_RULES.with_name("perception.json")
        )
        pose = keypoints(ls=(200, 150), rs=(240, 150))

        with mock.patch.object(perception, "_match_keypoints", return_value=(pose, None)), \
             redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert perception._pose_model.calls == 1
        assert "has_posture(1,leaning_forward)" in frame.facts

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

    def test_low_confidence_person_such_as_a_distant_tree_is_ignored(self):
        perception = make_perception(
            detections=[
                ([100, 100, 200, 300], 0.2, 1),
                ([300, 100, 400, 300], 0.8, 2),
            ]
        )

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert [f for f in frame.facts if ",person," in f] == [
            "object(1,person,350,200)"
        ]

    def test_person_is_in_area_only_when_box_overlaps_it(self):
        perception = make_perception(
            detections=[
                ([100, 100, 200, 300], 0.9, 1),
                ([300, 100, 400, 300], 0.9, 2),
            ]
        )
        perception._manual_areas = [
            Area(
                area_id="door_roi",
                area_type="entrance_zone",
                polygon=Polygon([(0, 0), (150, 0), (150, 500), (0, 500)]),
            )
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "in_area(door_roi,1)" in frame.facts
        assert "person_bbox(1,100000,100000,200000,300000)" in frame.facts
        assert "door_bbox(door_roi,0,0,150000,500000)" in frame.facts
        assert not any(f.startswith("in_area(door_roi,2") for f in frame.facts)

    def test_suspicious_tool_overlapping_the_door_gets_in_area_fact(self):
        perception = make_perception(
            detections=[
                ([100, 100, 150, 150], 0.9, 1, 1),
                ([900, 900, 950, 950], 0.9, 2, 1),
            ]
        )
        perception._class_names = {0: "person", 1: "crowbar"}
        perception._manual_areas = [
            Area(
                area_id="door_roi",
                area_type="entrance_zone",
                polygon=Polygon([(0, 0), (500, 0), (500, 500), (0, 500)]),
            )
        ]

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "in_area(door_roi,1)" in frame.facts
        assert "in_area(door_roi,2)" not in frame.facts

    def test_generic_objects_in_areas_are_not_suspicious_tools(self):
        perception = make_perception(
            detections=[
                ([80, 80, 160, 160], 0.9, 1, 0),
                ([140, 100, 180, 140], 0.9, 2, 1),
                ([200, 100, 240, 140], 0.9, 3, 1),
                ([110, 110, 130, 130], 0.9, 4, 2),
            ]
        )
        perception._door_detection_enabled = False
        perception._manual_areas = [
            Area(
                area_id="entrance",
                area_type="entrance_zone",
                polygon=Polygon([(0, 0), (150, 0), (150, 200), (0, 200)]),
            )
        ]
        perception._vocabulary = ScenarioVocabulary(
            detectable=frozenset({"cell_phone"}),
            suspicious_tools=frozenset({"wrench"}),
        )
        perception._class_names = {0: "person", 1: "cell phone", 2: "wrench"}

        with redirect_stdout(io.StringIO()):
            frame = perception.next_frame()

        assert "object(2,cell_phone,160,120)" in frame.facts
        assert "in_area(entrance,2)" in frame.facts
        assert "object(3,cell_phone,220,120)" in frame.facts
        assert "in_area(entrance,3)" not in frame.facts
        assert "threat_object(2)" not in frame.facts
        assert "threat_object(3)" not in frame.facts
        assert "person_tool_overlap(1,2)" not in frame.facts
        assert "object(4,wrench,120,120)" in frame.facts
        assert "in_area(entrance,4)" in frame.facts
        assert "threat_object(4)" in frame.facts
        assert "object_bbox(4,110000,110000,130000,130000)" in frame.facts
        assert not any(fact.startswith("person_tool_overlap(") for fact in frame.facts)


def keypoints(**points):
    """Build a 17x2 COCO keypoint array from named overrides."""
    names = {
        "ls": 5, "rs": 6, "le": 7, "re": 8, "lw": 9, "rw": 10,
        "lh": 11, "rh": 12, "lk": 13, "rk": 14, "la": 15, "ra": 16,
    }
    default = {
        "ls": (100, 100), "rs": (140, 100), "le": (95, 150), "re": (145, 150),
        "lw": (95, 200), "rw": (145, 200), "lh": (105, 200), "rh": (135, 200),
        "lk": (105, 265), "rk": (135, 265), "la": (105, 330), "ra": (135, 330),
    }
    default.update(points)
    array = np.zeros((17, 2))
    for name, index in names.items():
        array[index] = default[name]
    return array


class TestPosture:
    def test_straight_person_is_upright(self):
        assert Perception.estimate_posture(keypoints()) == "upright"

    @pytest.mark.parametrize(
        "angle, expected",
        [(24.99, "upright"), (25, "leaning_forward"), (74.99, "leaning_forward"),
         (75, "lying"), (90, "lying")],
    )
    def test_torso_tilt_boundaries(self, angle, expected):
        radians = np.radians(angle)
        shoulders = (100 * np.sin(radians), 0)
        hips = (0, 100 * np.cos(radians))
        pose = keypoints(ls=shoulders, rs=shoulders, lh=hips, rh=hips)

        assert Perception.estimate_posture(pose) == expected

    def test_torso_tilted_at_least_25_degrees_is_leaning_forward(self):
        kp = keypoints(ls=(200, 150), rs=(240, 150))
        assert Perception.estimate_posture(kp) == "leaning_forward"
        moderate = keypoints(ls=(158, 100), rs=(198, 100))
        assert Perception.estimate_posture(moderate) == "leaning_forward"
        slight = keypoints(ls=(120, 100), rs=(160, 100))
        assert Perception.estimate_posture(slight) == "upright"

    def test_crouched_requires_folded_legs(self):
        kp = keypoints(lk=(105, 215), rk=(135, 215), la=(105, 240), ra=(135, 240))
        assert Perception.estimate_posture(kp) == "crouched"
        bent_walk = keypoints(lk=(105, 240), rk=(135, 240), la=(105, 300), ra=(135, 300))
        assert Perception.estimate_posture(bent_walk) == "upright"

    def test_unreliable_keypoints_give_unknown(self):
        conf = np.full(17, 0.9)
        conf[5] = 0.1
        assert Perception.estimate_posture(keypoints(), conf) == "unknown"


