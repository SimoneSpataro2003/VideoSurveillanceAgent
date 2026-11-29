from __future__ import annotations

import io

import pytest
from rich.console import Console
from rich.text import Text

from agent.logging.events import EventLogger


class TtyCapture(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_console_log_clears_active_progress_line(tmp_path) -> None:
    output = TtyCapture()
    logger = EventLogger(
        str(tmp_path / "agent.log"),
        console_stream=output,
    )
    try:
        output.write("[perception] frame: 149 | Found 1 objects.")
        logger.info("Analysis video saved: outputs/video/Robbery1.mp4", console=True)
    finally:
        logger.close()

    text = output.getvalue()
    assert "[perception] frame: 149 | Found 1 objects.\r\033[2K" in text
    assert "info" in text
    assert "Analysis video saved: outputs/video/Robbery1.mp4" in text


def test_terminal_progress_updates_one_line_and_keeps_full_log(tmp_path) -> None:
    output = TtyCapture()
    logger = EventLogger(str(tmp_path / "agent.log"), console_stream=output)
    try:
        logger.perception_progress(0, {"person": [1], "knife": [2]})
        logger.perception_progress(1, {})
        logger.info("Finished", console=True)
    finally:
        logger.close()

    text = output.getvalue()
    assert "\r\033[2K[perception] frame: 0 | Found 2 objects" in text
    assert "\r\033[2K[perception] frame: 1 | Found 0 objects." in text
    assert "[perception] frame: 1 | Found 0 objects.\r\033[2K" in text
    log = (tmp_path / "agent.log").read_text()
    assert "knife (1; ids: 2), person (1; ids: 1)" in log
    assert "frame: 1 | Found 0 objects." in log


def test_redirected_progress_prints_each_frame(tmp_path) -> None:
    output = io.StringIO()
    logger = EventLogger(str(tmp_path / "agent.log"), console_stream=output)
    try:
        logger.perception_progress(0, {"person": [1]})
        assert "frame: 0 | Found 1 objects" in output.getvalue()
        logger.perception_progress(1, {})
    finally:
        logger.close()

    assert "frame: 1 | Found 0 objects." in output.getvalue()
    assert "\033" not in output.getvalue()


def test_warnings_are_logged_without_hiding_anomalies_or_errors(tmp_path) -> None:
    output = io.StringIO()
    path = tmp_path / "agent.log"
    with EventLogger(str(path), console_stream=output) as logger:
        logger.warning("Tracking warning", console=True)
        logger.log("[warning]", "Other warning", console=True, persist=False)
        logger.potential_anomaly("Suspicious event", console=True)
        logger.error("Failure", console=True)

    console = output.getvalue()
    assert "warning" not in console.lower()
    assert "Suspicious event" in console
    assert "Failure" in console
    log = path.read_text()
    assert "[warning] Tracking warning" in log
    assert "[warning] Other warning" in log


@pytest.mark.parametrize("channel", ["anomaly", "potential_anomaly"])
def test_event_seconds_have_uniform_color(tmp_path, channel: str) -> None:
    output = TtyCapture()
    with EventLogger(str(tmp_path / "agent.log"), console_stream=output) as logger:
        getattr(logger, channel)("thief detected: 12.3s (frame 369) - 13.7s (frame 411)", console=True)

    text = Text.from_ansi(output.getvalue())
    console = Console()
    for seconds in ("12.3", "13.7"):
        start = text.plain.index(seconds)
        assert text.get_style_at_offset(console, start).color is not None
        assert all(
            text.get_style_at_offset(console, start + offset)
            == text.get_style_at_offset(console, start)
            for offset in range(1, len(seconds))
        )
