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
    main,
    resolve_runtime_paths,
)
from agent.vision.vocabulary import ScenarioVocabulary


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
    (burglary / "perception.json").write_text("{}", encoding="utf-8")
    (wrong_way / "rules.lp").write_text("wrong_way_rule.", encoding="utf-8")

    args = build_parser().parse_args(["--scenario", str(burglary)])
    paths = resolve_runtime_paths(args)

    assert paths.video_path == burglary_video
    assert paths.rules_path == burglary_rules


def test_perception_config_follows_rules_and_can_be_overridden(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario"
    other = tmp_path / "other"
    scenario.mkdir()
    other.mkdir()
    video = scenario / "video.mp4"
    video.touch()
    (scenario / "rules.lp").touch()
    (scenario / "perception.json").write_text('{"doors": ["door"]}', encoding="utf-8")
    other_rules = other / "rules.lp"
    other_rules.touch()
    other_config = other / "perception.json"
    other_config.write_text("{}", encoding="utf-8")
    args = build_parser().parse_args(["--scenario", str(scenario), "--rules", str(other_rules)])

    assert resolve_runtime_paths(args).perception_config_path == other_config
    assert not ScenarioVocabulary.from_config_file(other_config).doors
    other_rules.write_text("door_class(door).", encoding="utf-8")
    assert resolve_runtime_paths(args).perception_config_path == other_config
    assert not ScenarioVocabulary.from_config_file(other_config).doors
    override = scenario / "perception.json"
    args.perception_config = str(override)
    assert resolve_runtime_paths(args).perception_config_path == override
    args.perception_config = str(scenario / "missing.json")
    with pytest.raises(FileNotFoundError, match="Perception configuration"):
        resolve_runtime_paths(args)


def test_missing_perception_config_does_not_use_another_scenario(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario"
    other = tmp_path / "other"
    scenario.mkdir()
    other.mkdir()
    (scenario / "video.mp4").touch()
    (scenario / "rules.lp").touch()
    (other / "perception.json").write_text("{}", encoding="utf-8")
    args = build_parser().parse_args(["--scenario", str(scenario)])

    with pytest.raises(FileNotFoundError, match="Perception configuration.*perception.json"):
        resolve_runtime_paths(args)


def test_main_loads_scenario_perception_not_rules(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    (scenario / "video.mp4").touch()
    (scenario / "rules.lp").write_text("suspicious_tool_class(wrench).", encoding="utf-8")
    (scenario / "perception.json").write_text(
        '{"suspicious_tools": ["hammer"]}', encoding="utf-8"
    )

    with mock.patch("agent.logging.events.EventLogger"), \
         mock.patch("agent.reasoning.reasoner.DpSrReasoner"), \
         mock.patch("agent.vision.experimental.ExperimentalPerception") as perception, \
         mock.patch("agent.vlm.VisualReasoner"), \
         mock.patch("agent.runtime.application.Agent"):
        assert main([
            "--scenario", str(scenario), "--yolo-device", "cpu",
            "--output-dir", str(tmp_path / "output"),
        ]) == 0

    vocabulary = perception.call_args.kwargs["vocabulary"]
    assert vocabulary.suspicious_tools == {"hammer"}


@pytest.mark.parametrize(
    "scenario,rules",
    [("guns", "guns"), ("burglary", "burglary"), ("robbery", "robbery"),
     ("guns", "burglary"), ("burglary", "guns")],
)
def test_scenarios_use_default_event_reporting(
    tmp_path: Path, scenario: str, rules: str
) -> None:
    examples = Path(__file__).resolve().parents[1] / "docs" / "examples"
    video = tmp_path / "input.mp4"
    video.touch()
    with mock.patch("agent.logging.events.EventLogger"), \
         mock.patch("agent.reasoning.reasoner.DpSrReasoner"), \
         mock.patch("agent.vision.experimental.ExperimentalPerception"), \
         mock.patch("agent.vlm.VisualReasoner"), \
         mock.patch("agent.runtime.application.Agent") as agent:
        assert main([
            "--scenario", str(examples / scenario),
            "--rules", str(examples / rules / "rules.lp"),
            "--video-path", str(video), "--yolo-device", "cpu",
            "--output-dir", str(tmp_path / "output"),
        ]) == 0

    assert "announce_events_immediately" not in agent.call_args.kwargs


def test_quick_start_uses_independent_frame_pipeline(tmp_path: Path) -> None:
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    video = scenario / "video.mp4"
    video.touch()
    (scenario / "rules.lp").touch()
    (scenario / "perception.json").write_text("{}", encoding="utf-8")

    def select_video(args):
        args.scenario = str(scenario)
        args.video_path = str(video)
        args.output_dir = str(tmp_path / "output")
        return video

    with mock.patch("agent.runtime.cli._configure_quick_start", side_effect=select_video), \
         mock.patch("agent.runtime.cli._default_yolo_device", return_value="cpu"), \
         mock.patch("agent.logging.events.EventLogger"), \
         mock.patch("agent.reasoning.reasoner.DpSrReasoner") as reasoner, \
         mock.patch("agent.vision.experimental.ExperimentalPerception") as perception, \
         mock.patch("agent.vlm.VisualReasoner"), \
         mock.patch("agent.runtime.application.Agent") as agent:
        assert main([]) == 0

    assert perception.call_args.kwargs["video_path"] == video
    assert reasoner.call_args.kwargs["require_frame_results"] is True
    agent.return_value.run.assert_called_once_with()


@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("flag", [None, "--experimental", "--yolo-only"])
def test_default_pipeline_connects_reasoning_without_anomaly_classification(
    tmp_path: Path, device: str, flag: str | None
) -> None:
    scenario = tmp_path / "burglary"
    scenario.mkdir()
    video = scenario / "video.mp4"
    video.touch()
    (scenario / "rules.lp").touch()
    (scenario / "perception.json").write_text('{"doors":["door"]}', encoding="utf-8")
    output = tmp_path / "output"
    with mock.patch("agent.logging.events.EventLogger"), \
         mock.patch("agent.reasoning.reasoner.DpSrReasoner") as reasoner, \
         mock.patch("agent.vlm.VisualReasoner") as vlm, \
         mock.patch("agent.vlm.factory.build_gemini_door_locator") as locator, \
         mock.patch("agent.runtime.cli._default_yolo_device", return_value="cpu"), \
         mock.patch("agent.vision.experimental.ExperimentalPerception") as perception, \
         mock.patch("agent.runtime.application.Agent") as agent, \
         mock.patch("agent.vlm.backends.disabled.DisabledVLMClassifier") as classifier:
        args = [
            "--scenario", str(scenario), "--video-path", str(video),
            "--yolo-device", device, "--output-dir", str(output),
        ]
        if flag:
            args.append(flag)
        assert main(args) == 0

    reasoner.return_value.connect.assert_called_once_with()
    assert reasoner.call_args.kwargs["require_frame_results"] is True
    locator.assert_not_called()
    assert vlm.call_args.kwargs["classifier"] is classifier.return_value
    assert agent.call_args.kwargs["reasoner"] is reasoner.return_value
    agent.return_value.run.assert_called_once_with()
    assert perception.call_args.kwargs["video_path"] == video
    assert perception.call_args.kwargs["output_path"] == output / "video" / "video_yolo.mp4"
    assert perception.call_args.kwargs["vocabulary"].doors == {"door"}
    assert perception.call_args.kwargs["device"] == "cpu"


@pytest.mark.parametrize("flag", [None, "--experimental", "--yolo-only"])
def test_independent_pipeline_rejects_frame_skipping(tmp_path: Path, flag: str | None) -> None:
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    (scenario / "video.mp4").touch()
    (scenario / "rules.lp").touch()
    (scenario / "perception.json").write_text("{}", encoding="utf-8")
    with mock.patch("agent.logging.events.EventLogger") as logger:
        args = [
            "--scenario", str(scenario), "--frame-skip", "2",
            "--output-dir", str(tmp_path / "output"),
        ]
        if flag:
            args.append(flag)
        assert main(args) == 1
    assert "requires --frame-skip 1" in str(logger.return_value.error.call_args)


@pytest.mark.parametrize(
    "scenario,rules,doors,manual_area,api_key,enabled",
    [
        ("burglary", "burglary", True, False, True, True),
        (None, "burglary", True, False, True, True),
        ("robbery", "robbery", True, False, True, False),
        (None, "copy", True, False, True, False),
        ("burglary", "robbery", True, False, True, False),
        ("robbery", "burglary", True, False, True, False),
        ("burglary", "burglary", False, False, True, False),
        ("burglary", "burglary", True, True, True, False),
        ("burglary", "burglary", True, False, False, False),
    ],
)
@pytest.mark.parametrize("use_alias", [False, True])
def test_gemini_door_fallback_is_restricted_to_project_burglary(
    tmp_path: Path, monkeypatch, scenario, rules, doors, manual_area, api_key, enabled, use_alias
) -> None:
    project = tmp_path / "project"
    burglary = project / "burglary"
    robbery = project / "robbery"
    copy = tmp_path / "copy" / "burglary"
    directories = {"burglary": burglary, "robbery": robbery, "copy": copy}
    for directory in directories.values():
        directory.mkdir(parents=True)
        (directory / "rules.lp").touch()
        (directory / "perception.json").write_text(
            '{"doors": ["door"]}' if doors else "{}", encoding="utf-8"
        )
    video = tmp_path / "video.mp4"
    video.touch()
    args = [
        "--video-path", str(video), "--rules", str(directories[rules] / "rules.lp"),
        "--yolo-device", "cpu", "--output-dir", str(tmp_path / "output"),
    ]
    if scenario is not None:
        args.extend(["--scenario", str(directories[scenario])])
    if use_alias:
        args.append("--yolo-only")
    if api_key:
        args.extend(["--vlm-api-key", "test-key"])
    if manual_area:
        areas_path = tmp_path / "areas.json"
        areas_path.write_text("{}", encoding="utf-8")
        args.extend(["--areas", str(areas_path)])
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with mock.patch("agent.runtime.cli.BURGLARY_SCENARIO_DIR", burglary), \
         mock.patch("agent.logging.events.EventLogger"), \
         mock.patch("agent.reasoning.reasoner.DpSrReasoner"), \
         mock.patch("agent.vision.experimental.ExperimentalPerception") as perception, \
         mock.patch("agent.vision.experimental.load_experimental_areas") as load_areas, \
         mock.patch("agent.vlm.VisualReasoner") as visual_reasoner, \
         mock.patch("agent.vlm.backends.disabled.DisabledVLMClassifier") as classifier, \
         mock.patch("agent.vlm.factory.build_gemini_door_locator") as locator, \
         mock.patch("agent.runtime.application.Agent"):
        load_areas.return_value = [mock.Mock()] if manual_area else []
        assert main(args) == 0

    factory = perception.call_args.kwargs["door_locator_factory"]
    assert (factory is not None) is enabled
    assert visual_reasoner.call_args.kwargs["classifier"] is classifier.return_value
    locator.assert_not_called()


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
    (scenario_dir / "perception.json").write_text("{}", encoding="utf-8")
    (scenario_dir / "areas.json").write_text("{}", encoding="utf-8")
    video = scenario_dir / "Burglary2.mp4"
    video.write_bytes(b"")
    video_areas = scenario_dir / "Burglary2.areas.json"
    video_areas.write_text("{}", encoding="utf-8")
    args = build_parser().parse_args(["--video", str(video), "--scenario", str(scenario_dir)])

    assert resolve_runtime_paths(args).areas_path == video_areas
