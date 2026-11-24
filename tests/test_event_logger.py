from __future__ import annotations

import io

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
