from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.logging.events import EventLogger
from agent.model.predicates import parse_reasoning_result
from agent.model.types import PerceptionFrame, TrackAssignment
from agent.reasoning.line_reader import _NonBlockingLineReader
from agent.reasoning.reasoner import DpSrReasoner
from agent.reasoning.serialization import serialize_perception_frame
from agent.reasoning.config import DpSrConfig, PACKAGED_DP_SR_JAR_PATH
from agent.reasoning.source_socket import _SourceSocket
from agent.reasoning.state import _State


def make_config() -> DpSrConfig:
    return DpSrConfig(
        rules_path="unused.lp",
        read_timeout_s=0.02,
        startup_timeout_s=10.0,
        dpsr_debug=False,
    )


class ReasonerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.logger = EventLogger(str(Path(self._tmp_dir.name) / "agent.log"))
        self.addCleanup(self.logger.close)

    def make_reasoner(self) -> DpSrReasoner:
        return DpSrReasoner(
            config=make_config(),
            logger=self.logger,
        )


class SourceSocketTests(unittest.TestCase):
    def test_endpoint_returns_host_and_port(self) -> None:
        source_socket = _SourceSocket()
        self.addCleanup(source_socket.close)

        host, port = source_socket.endpoint

        self.assertEqual("127.0.0.1", host)
        self.assertGreater(port, 0)

    def test_accept_timeout_returns_false(self) -> None:
        source_socket = _SourceSocket()
        self.addCleanup(source_socket.close)

        self.assertFalse(source_socket.accept(timeout_s=0.0))

    def test_close_does_not_raise(self) -> None:
        source_socket = _SourceSocket()

        source_socket.close()
        source_socket.close()


class DpSrConfigTests(unittest.TestCase):
    def test_config_uses_packaged_dp_sr_jar(self) -> None:
        config = DpSrConfig(
            rules_path="rules.lp",
            read_timeout_s=0.02,
            startup_timeout_s=10.0,
            dpsr_debug=False,
        )

        self.assertEqual(PACKAGED_DP_SR_JAR_PATH, config.jar_path)
        self.assertEqual(Path("rules.lp").resolve(), config.rules_path)
        self.assertIn(
            str(PACKAGED_DP_SR_JAR_PATH),
            config.build_command(dp_src_endpoint=("127.0.0.1", 12345)),
        )


class SerializationTests(unittest.TestCase):
    def test_event_reasons_match_id_type_and_category(self) -> None:
        result = parse_reasoning_result(
            'anomaly(1,thief,3), anomaly(2,thief,3), '
            'candidate_anomaly(1,covered_face,"Face covered",3), '
            'anomaly_reason(1,thief,kicking_at_door), '
            'anomaly_reason(1,thief,suspicious_posture_at_door), '
            'anomaly_reason(2,thief,person_with_tool_at_door), '
            'anomaly_reason(1,other,unrelated), '
            'candidate_reason(1,covered_face,covered_face_at_door)'
        )
        self.assertEqual(
            ("kicking_at_door", "suspicious_posture_at_door"), result.anomalies[0].reasons
        )
        self.assertEqual(("person_with_tool_at_door",), result.anomalies[1].reasons)
        self.assertEqual(("covered_face_at_door",), result.candidate_anomalies[0].reasons)
        with self.assertRaisesRegex(ValueError, "Invalid anomaly_reason"):
            parse_reasoning_result("anomaly_reason(1,thief,)")

    def test_parse_tracking_assignments_with_frame_and_anomaly(self) -> None:
        result = parse_reasoning_result(
            '{"answers":["track_assignment(8,3,7), anomaly(3,thief,7)"],"timestamp":"7"}'
        )
        self.assertEqual((TrackAssignment("8", "3", 7),), result.track_assignments)
        self.assertEqual("3", result.anomalies[0].id)
        self.assertEqual(7, result.frame_id)

    def test_candidate_interval_uses_separate_description(self) -> None:
        result = parse_reasoning_result(
            '{"answers":["candidate_anomaly(2,covered_face,3,7), '
            'candidate_context(covered_face,\\"Face covered\\")"],"timestamp":"7"}'
        )
        candidate = result.candidate_anomalies[0]
        self.assertEqual((3, 7, "Face covered"), (
            candidate.start_frame_id, candidate.end_frame_id, candidate.description
        ))
        with self.assertRaisesRegex(ValueError, "Missing candidate_description"):
            parse_reasoning_result("candidate_anomaly(2,covered_face,3,7)")

    def test_candidate_single_frame_uses_separate_description(self) -> None:
        result = parse_reasoning_result(
            '{"answers":["candidate_anomaly(2,covered_face,7), '
            'candidate_context(covered_face,\\"Face covered\\"), '
            'candidate_reason(2,covered_face,wearing_face_covering)"],"timestamp":"7"}'
        )
        candidate = result.candidate_anomalies[0]
        self.assertEqual((7, 7, "Face covered", ("wearing_face_covering",)), (
            candidate.start_frame_id, candidate.end_frame_id,
            candidate.description, candidate.reasons,
        ))
        with self.assertRaisesRegex(ValueError, "Missing candidate_description"):
            parse_reasoning_result("candidate_anomaly(2,covered_face,7)")
        result = parse_reasoning_result(
            'candidate_description(covered_face,"Face covered"), '
            'candidate_anomaly(2,covered_face,7)'
        )
        self.assertEqual("Face covered", result.candidate_anomalies[0].description)
        with self.assertRaises(ValueError):
            parse_reasoning_result(
                'candidate_description(covered_face,"Face covered"), '
                'candidate_anomaly(2,covered_face,not_a_frame)'
            )

    def test_legacy_candidate_with_embedded_description(self) -> None:
        for fact, frames in (
            ('candidate_anomaly(2,covered_face,"Face covered",7)', (7, 7)),
            ('candidate_anomaly(2,covered_face,"Face covered",3,7)', (3, 7)),
        ):
            with self.subTest(fact=fact):
                candidate = parse_reasoning_result(fact).candidate_anomalies[0]
                self.assertEqual("Face covered", candidate.description)
                self.assertEqual(frames, (candidate.start_frame_id, candidate.end_frame_id))

    def test_reject_invalid_tracking_assignments(self) -> None:
        for value in ("track_assignment(,3,7)", "track_assignment(8,3,-1)", "track_assignment(8,3)"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_reasoning_result(value)

    def test_serialize_perception_frame_preserves_dp_sr_payload_format(self) -> None:
        self.assertEqual(
            "7 object(car_1,car,10,20); speed(car_1,fast);",
            serialize_perception_frame(
                PerceptionFrame(
                    frame_id=7,
                    facts=("object(car_1,car,10,20)", "speed(car_1,fast)"),
                )
            ),
        )

    def test_serialize_empty_perception_frame_preserves_trailing_separator(self) -> None:
        self.assertEqual(
            "7 ;",
            serialize_perception_frame(PerceptionFrame(frame_id=7, facts=())),
        )


class NonBlockingLineReaderTests(unittest.TestCase):
    def test_read_available_lines_preserves_partial_line_between_reads(self) -> None:
        read_fd, write_fd = os.pipe()
        stream = os.fdopen(read_fd, "rb", buffering=0)
        try:
            reader = _NonBlockingLineReader(stream)

            os.write(write_fd, b"first\nsec")
            self.assertEqual(["first"], reader.read_available_lines(timeout_s=0.0))

            os.write(write_fd, b"ond\n")
            self.assertEqual(["second"], reader.read_available_lines(timeout_s=0.0))
        finally:
            os.close(write_fd)
            stream.close()


class DpSrReasonerStateTests(ReasonerTestCase):
    def test_debug_log_lines_are_not_treated_as_frame_results(self) -> None:
        reasoner = DpSrReasoner(config=make_config(), logger=self.logger, require_frame_results=True)
        reasoner._pending_frame_ids = {0}
        lines = [
            "[INFO][1795885897726][SCOPE: System Initialization] -> Start DP-sr initialization",
            "[INFO][1795885982398][SCOPE: Input Processing][SUB-TASK INDEX: 0] -> Received input",
            "[INFO][1795886015382][SCOPE: Interaction][MACRO-NODE: [anomaly/3]] -> operation",
            '{"answers":["untracked_frame"],"timestamp":"0"}',
        ]
        with mock.patch.object(reasoner, "_read_available_lines", return_value=lines):
            results = reasoner._read_results(read_timeout_s=0.0)
        self.assertEqual([0], [result.frame_id for result in results])
        self.assertFalse(reasoner._pending_frame_ids)

    def test_drain_waits_for_each_experimental_frame_even_out_of_order(self) -> None:
        reasoner = DpSrReasoner(config=make_config(), logger=self.logger, require_frame_results=True)
        reasoner._state = _State.CONNECTED
        reasoner._pending_frame_ids = {0, 1}
        lines = [
            ['{"answers":["untracked_frame"],"timestamp":"1"}'],
            ['{"answers":["anomaly(1,thief,0)"],"timestamp":"0"}'],
        ]
        with mock.patch.object(reasoner, "_ensure_process_running"), \
             mock.patch.object(reasoner, "_read_available_lines", side_effect=lines):
            results = reasoner.drain(max_idle_wait_s=0.1)
        self.assertEqual("1", results[1].anomalies[0].id)
        self.assertFalse(reasoner._pending_frame_ids)

    def test_drain_reports_missing_experimental_frames(self) -> None:
        reasoner = DpSrReasoner(config=make_config(), logger=self.logger, require_frame_results=True)
        reasoner._state = _State.CONNECTED
        reasoner._pending_frame_ids = {2}
        with mock.patch.object(reasoner, "_ensure_process_running"), \
             mock.patch.object(reasoner, "_read_available_lines", return_value=[]):
            with self.assertRaisesRegex(TimeoutError, "first missing frame_id=2"):
                reasoner.drain(max_idle_wait_s=0.01)

    def test_connect_failure_cleans_up_without_closing_reasoner(self) -> None:
        reasoner = self.make_reasoner()
        frame = PerceptionFrame(frame_id=1, facts=())

        try:
            with mock.patch.object(
                DpSrReasoner,
                "_start_dp_sr",
                side_effect=RuntimeError("boom"),
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    reasoner.connect()

            self.assertIs(reasoner._state, _State.IDLE)
            self.assertIsNone(reasoner._source_socket)
            with self.assertRaisesRegex(RuntimeError, "DP-SR reasoner is not connected"):
                reasoner.reason(frame)
        finally:
            reasoner.close()

    def test_close_marks_reasoner_closed(self) -> None:
        reasoner = self.make_reasoner()

        reasoner.close()

        self.assertIs(reasoner._state, _State.CLOSED)

    def test_reason_before_connect_raises_not_connected(self) -> None:
        reasoner = self.make_reasoner()
        try:
            with self.assertRaisesRegex(RuntimeError, "DP-SR reasoner is not connected"):
                reasoner.reason(PerceptionFrame(frame_id=1, facts=()))
        finally:
            reasoner.close()

    def test_reason_after_close_raises_closed(self) -> None:
        reasoner = self.make_reasoner()

        reasoner.close()

        with self.assertRaisesRegex(RuntimeError, "DP-SR reasoner is closed"):
            reasoner.reason(PerceptionFrame(frame_id=1, facts=()))


if __name__ == "__main__":
    unittest.main()
