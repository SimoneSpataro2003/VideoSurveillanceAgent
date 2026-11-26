from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from agent.runtime.cli import (
    _choose_scenario,
    _choose_scenario_video,
    _configure_quick_start,
    build_parser,
    resolve_runtime_paths,
)


def test_quick_start_uses_selected_scenario_and_video(
    tmp_path: Path,
) -> None:
    scenario_dir = tmp_path / "thief"
    scenario_dir.mkdir()
    selected_video = scenario_dir / "Burglary1_excerpt.mp4"
    args = build_parser().parse_args([])

    with mock.patch(
        "agent.runtime.cli._choose_scenario",
        return_value=scenario_dir,
    ), mock.patch(
        "agent.runtime.cli._choose_scenario_video",
        return_value=selected_video,
    ):
        result = _configure_quick_start(args)

    assert result == selected_video
    assert args.scenario == str(scenario_dir)
    assert args.video_path == str(selected_video)


def test_default_gemini_model_uses_current_flash_model() -> None:
    args = build_parser().parse_args([])

    assert args.vlm_model == "gemini-3.5-flash-lite"
    assert args.frame_skip == 1


def test_cli_no_longer_exposes_anomaly_image_options() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--explain-lime"])


def test_scenario_picker_lists_runnable_use_cases_and_uses_selection(
    tmp_path: Path,
) -> None:
    thief = tmp_path / "thief"
    thief.mkdir()
    (thief / "rules.lp").touch()
    (thief / "Burglary.mp4").touch()
    (tmp_path / "rules-only").mkdir()
    (tmp_path / "no-rules").mkdir()
    (tmp_path / "no-rules" / "video.mp4").touch()

    class InteractiveInput:
        def isatty(self) -> bool:
            return True

    with mock.patch("agent.runtime.cli.sys.stdin", InteractiveInput()), mock.patch(
        "builtins.input",
        return_value="1",
    ):
        selected = _choose_scenario(tmp_path)

    assert selected == thief


def test_selected_scenario_uses_its_own_rules_file(tmp_path: Path) -> None:
    burglary = tmp_path / "burglary"
    wrong_way = tmp_path / "wrong_way"
    burglary.mkdir()
    wrong_way.mkdir()
    burglary_video = burglary / "burglary.mp4"
    burglary_video.touch()
    (wrong_way / "wrong_way.mp4").touch()
    burglary_rules = burglary / "rules.lp"
    burglary_rules.write_text("burglary_rule.", encoding="utf-8")
    (wrong_way / "rules.lp").write_text("wrong_way_rule.", encoding="utf-8")

    args = build_parser().parse_args(["--scenario", str(burglary)])
    paths = resolve_runtime_paths(args)

    assert paths.video_path == burglary_video
    assert paths.rules_path == burglary_rules


def test_selected_scenario_does_not_fall_back_to_another_scenarios_rules(
    tmp_path: Path,
) -> None:
    burglary = tmp_path / "burglary"
    wrong_way = tmp_path / "wrong_way"
    burglary.mkdir()
    wrong_way.mkdir()
    (burglary / "burglary.mp4").touch()
    (wrong_way / "wrong_way.mp4").touch()
    (wrong_way / "rules.lp").touch()

    args = build_parser().parse_args(["--scenario", str(burglary)])

    with pytest.raises(FileNotFoundError, match="burglary.*rules.lp"):
        resolve_runtime_paths(args)


def test_scenario_picker_can_be_cancelled(tmp_path: Path) -> None:
    scenario = tmp_path / "thief"
    scenario.mkdir()
    (scenario / "rules.lp").touch()
    (scenario / "Burglary.mp4").touch()

    class InteractiveInput:
        def isatty(self) -> bool:
            return True

    with mock.patch("agent.runtime.cli.sys.stdin", InteractiveInput()), mock.patch(
        "builtins.input",
        return_value="q",
    ):
        assert _choose_scenario(tmp_path) is None


def test_scenario_picker_requires_terminal_without_explicit_scenario(
    tmp_path: Path,
) -> None:
    scenario = tmp_path / "thief"
    scenario.mkdir()
    (scenario / "rules.lp").touch()
    (scenario / "Burglary.mp4").touch()

    class NonInteractiveInput:
        def isatty(self) -> bool:
            return False

    with mock.patch("agent.runtime.cli.sys.stdin", NonInteractiveInput()):
        with pytest.raises(ValueError, match="--scenario"):
            _choose_scenario(tmp_path)


def test_video_picker_uses_selected_menu_entry(tmp_path: Path) -> None:
    first = tmp_path / "Burglary1_excerpt.mp4"
    second = tmp_path / "Burglary1_original.mp4"
    first.touch()
    second.touch()

    class InteractiveInput:
        def isatty(self) -> bool:
            return True

    with mock.patch("agent.runtime.cli.sys.stdin", InteractiveInput()), mock.patch(
        "builtins.input",
        side_effect=["invalid", "2"],
    ):
        selected = _choose_scenario_video(tmp_path)

    assert selected == second


def test_video_picker_requires_explicit_path_when_not_interactive(
    tmp_path: Path,
) -> None:
    (tmp_path / "one.mp4").touch()
    (tmp_path / "two.mp4").touch()

    class NonInteractiveInput:
        def isatty(self) -> bool:
            return False

    with mock.patch("agent.runtime.cli.sys.stdin", NonInteractiveInput()):
        with pytest.raises(ValueError, match="--video-path"):
            _choose_scenario_video(tmp_path)


def test_video_picker_prompts_even_when_there_is_one_video(tmp_path: Path) -> None:
    video = tmp_path / "one.mp4"
    video.touch()

    class InteractiveInput:
        def isatty(self) -> bool:
            return True

    with mock.patch("agent.runtime.cli.sys.stdin", InteractiveInput()), mock.patch(
        "builtins.input",
        return_value="1",
    ) as prompt:
        assert _choose_scenario_video(tmp_path) == video

    prompt.assert_called_once()


def test_quick_start_cancel_does_not_set_scenario_or_video(
    tmp_path: Path,
) -> None:
    args = Namespace(scenario=None, video_path=None)

    with mock.patch(
        "agent.runtime.cli._choose_scenario",
        return_value=None,
    ):
        assert _configure_quick_start(args) is None

    assert args.scenario is None
    assert not hasattr(args, "video_path") or args.video_path is None


def test_per_video_areas_file_overrides_scenario_areas(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "burglary"
    scenario_dir.mkdir()
    (scenario_dir / "rules.lp").write_text("", encoding="utf-8")
    (scenario_dir / "areas.json").write_text("{}", encoding="utf-8")
    video = scenario_dir / "Burglary2.mp4"
    video.write_bytes(b"")
    video_areas = scenario_dir / "Burglary2.areas.json"
    video_areas.write_text("{}", encoding="utf-8")
    args = build_parser().parse_args(["--video", str(video), "--scenario", str(scenario_dir)])

    assert resolve_runtime_paths(args).areas_path == video_areas
