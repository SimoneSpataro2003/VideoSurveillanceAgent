from __future__ import annotations

import os
os.environ["CUDA_MODULE_LOADING"] = "LAZY"

import argparse
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from ..common.text import sanitize_filename_component

if TYPE_CHECKING:
    from ..model.types import Area


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_YOLO_MODEL = "./models/yolov8s-worldv2.pt"
DEFAULT_VLM_MAX_FRAMES = 32
BURGLARY_SCENARIO_DIR = Path(__file__).resolve().parents[2] / "docs" / "examples" / "burglary"


@dataclass(frozen=True)
class RuntimePaths:
    video_path: Path
    areas_path: Path | None
    rules_path: Path
    perception_config_path: Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream reasoning agent for object-based anomaly detection."
    )
    parser.add_argument(
        "--scenario",
        help=(
            "Scenario directory containing one input video file, 'rules.lp', "
            "and optionally 'areas.json'."
        ),
    )
    parser.add_argument(
        "--video-path",
        help="Path to the input video file. Overrides scenario video discovery.",
    )
    parser.add_argument(
        "--areas",
        help="Optional path to the areas JSON file. Overrides scenario areas.json.",
    )
    parser.add_argument(
        "--rules",
        help="Path to the rules LP file. Overrides scenario rules.lp.",
    )
    parser.add_argument(
        "--perception-config",
        help="Path to perception JSON configuration. Overrides perception.json next to the rules.",
    )
    parser.add_argument(
        "--yolo-model",
        default=DEFAULT_YOLO_MODEL,
        help="Path to the YOLO weights file.",
    )
    parser.add_argument(
        "--yolo-device",
        default=None,
        help="YOLO inference device. Defaults to 'cuda' when available, otherwise 'cpu'.",
    )
    parser.add_argument(
        "--frame-skip",
        type=_positive_int,
        default=1,
        help="Must be 1: every frame is analyzed.",
    )
    parser.add_argument(
        "--yolo-only", "--experimental",
        action="store_true",
        help="Compatibility aliases; the current pipeline is now the default.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory in which runtime logs and generated artifacts are stored.",
    )
    parser.add_argument(
        "--vlm-api-key",
        default=None,
        help=(
            "Google AI Studio Gemini API key for one-shot door fallback only. "
            "Falls back to GEMINI_API_KEY or GOOGLE_API_KEY."
        ),
    )
    parser.add_argument(
        "--vlm-model",
        default=DEFAULT_GEMINI_MODEL,
        help="Google AI Studio Gemini model used only for door fallback.",
    )
    parser.add_argument(
        "--vlm-input-mode",
        choices=("video", "frames"),
        default="video",
        help="Visual evidence format sent to the VLM backend.",
    )
    parser.add_argument(
        "--save-vlm-input",
        action="store_true",
        help="Save sampled frames or video clips sent to the VLM under <output-dir>/vlm_input/.",
    )
    parser.add_argument(
        "--save-vlm-debug-clips",
        action="store_true",
        dest="save_vlm_input",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--vlm-workers",
        type=_positive_int,
        default=1,
        help="Number of background VLM workers.",
    )
    parser.add_argument(
        "--vlm-max-frames",
        type=_positive_int,
        default=DEFAULT_VLM_MAX_FRAMES,
        help="Maximum sampled frames per candidate when input mode chosen is frames.",
    )
    parser.add_argument(
        "--dpsr-debug",
        "--dp-sr-debug",
        action="store_true",
        dest="dpsr_debug",
        help="Enable verbose DP-SR process output in agent.log.",
    )
    return parser


def resolve_runtime_paths(args: argparse.Namespace) -> RuntimePaths:
    scenario_dir = _resolve_scenario_dir(args.scenario)
    scenario_video = None
    if scenario_dir is not None and not args.video_path:
        scenario_video = _discover_scenario_video(scenario_dir)
    scenario_areas = _scenario_file(scenario_dir, "areas.json")
    if args.video_path:
        video_areas = Path(args.video_path).with_name(
            f"{Path(args.video_path).stem}.areas.json"
        )
    elif scenario_video is not None:
        video_areas = Path(scenario_video).with_name(
            f"{Path(scenario_video).stem}.areas.json"
        )
    else:
        video_areas = None
    if video_areas is not None and video_areas.is_file():
        scenario_areas = video_areas
    scenario_rules = _scenario_file(scenario_dir, "rules.lp")

    video_path = _pick_required_path(
        cli_value=args.video_path,
        discovered_value=scenario_video,
        label="video file",
        scenario_dir=scenario_dir,
        expected_name=None,
    )
    areas_path = _pick_optional_path(
        cli_value=args.areas,
        discovered_value=scenario_areas,
        label="Areas file",
    )
    rules_path = _pick_required_path(
        cli_value=args.rules,
        discovered_value=scenario_rules,
        label="rules file",
        scenario_dir=scenario_dir,
        expected_name="rules.lp",
    )
    rules_path = _require_file(rules_path, label="Rules file")
    perception_config_path = _require_file(
        Path(args.perception_config) if args.perception_config
        else rules_path.parent / "perception.json",
        label="Perception configuration",
    )
    return RuntimePaths(
        video_path=_require_file(video_path, label="Video file"),
        areas_path=areas_path,
        rules_path=rules_path,
        perception_config_path=perception_config_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(cli_args)
    quick_start = not cli_args or cli_args in (["--yolo-only"], ["--experimental"])
    from ..logging.events import EventLogger
    from ..reasoning.config import DpSrConfig
    from ..reasoning.reasoner import DpSrReasoner
    from ..vision.experimental import ExperimentalPerception, load_experimental_areas
    from ..vision.vocabulary import ScenarioVocabulary
    from ..vlm import (
        VLMConfig,
        VisualReasoner,
    )
    from ..vlm.backends.disabled import DisabledVLMClassifier
    from ..vlm.factory import build_gemini_door_locator
    from .application import Agent

    event_logger = None
    reasoner = None
    perception = None
    visual_language_model = None
    reasoner_thread = None
    try:
        if quick_start:
            selected_video = _configure_quick_start(args)
            if selected_video is None:
                return 0

        runtime_paths = resolve_runtime_paths(args)
        output_dir = Path(args.output_dir)
        video_name = sanitize_filename_component(runtime_paths.video_path.stem)
        output_dir.mkdir(parents=True, exist_ok=True)
        event_logger = EventLogger(log_path=str(output_dir / "agent.log"))
        areas_text = (
            "<none>" if runtime_paths.areas_path is None else str(runtime_paths.areas_path)
        )
        event_logger.agent(
            (
                "startup "
                f"video={runtime_paths.video_path} "
                f"areas={areas_text} "
                f"rules={runtime_paths.rules_path} "
                f"perception_config={runtime_paths.perception_config_path} "
                f"output_dir={output_dir} "
                f"vlm_input_mode={args.vlm_input_mode} "
                f"vlm_max_frames={args.vlm_max_frames} "
                f"vlm_workers={args.vlm_workers} "
                f"save_vlm_input={args.save_vlm_input} "
                f"dpsr_debug={args.dpsr_debug}"
            ),
        )

        vocabulary = ScenarioVocabulary.from_config_file(runtime_paths.perception_config_path)

        if args.frame_skip != 1:
            raise ValueError("This pipeline requires --frame-skip 1")

        if runtime_paths.areas_path is None:
            areas = []
        else:
            areas = load_experimental_areas(runtime_paths.areas_path)
            if areas:
                message = _format_loaded_areas(areas)
                if vocabulary.doors:
                    message += " (used only if YOLO does not detect the door)"
                event_logger.info(message, console=True)

        reasoner = DpSrReasoner(
            config=DpSrConfig(
                rules_path=runtime_paths.rules_path,
                read_timeout_s=0.02,
                startup_timeout_s=10.0,
                dpsr_debug=args.dpsr_debug,
            ),
            logger=event_logger,
            require_frame_results=True,
        )

        reasoner_exception: list[Exception] = []

        def _connect_reasoner_async() -> None:
            try:
                if reasoner is not None:
                    reasoner.connect()
            except Exception as exc:
                reasoner_exception.append(exc)

        # Start DP-SR first so its JVM initializes while PyTorch loads.
        reasoner_thread = threading.Thread(target=_connect_reasoner_async, daemon=True)
        reasoner_thread.start()

        yolo_device = args.yolo_device or _default_yolo_device()
        if yolo_device.strip().lower() == "auto":
            yolo_device = _default_yolo_device()

        burglary_dir = BURGLARY_SCENARIO_DIR.resolve()
        is_burglary = (
            runtime_paths.rules_path.resolve().parent == burglary_dir
            and (args.scenario is None or Path(args.scenario).resolve() == burglary_dir)
        )
        gemini_api_key = (
            _resolve_vlm_api_key(args.vlm_api_key)
            if is_burglary and vocabulary.doors and not areas
            else None
        )
        door_locator_factory = None
        if gemini_api_key is not None:
            api_key = gemini_api_key
            door_locator_factory = lambda: build_gemini_door_locator(
                gemini_api_key=api_key,
                gemini_model=args.vlm_model,
                logger=event_logger,
            )
        gemini_api_key = None

        examples_dir = BURGLARY_SCENARIO_DIR.resolve().parent
        known_rules = {
            examples_dir / scenario / "rules.lp"
            for scenario in ("burglary", "robbery", "guns", "jaywalking", "u_turn", "wrong_way")
        }
        selected_rules = runtime_paths.rules_path.resolve()
        if selected_rules not in known_rules:
            event_logger.warning(
                "Custom rules must handle untracked_frame and the bounding-box, "
                "area-edge, and pose facts; temporal identity is unavailable.",
                console=True,
            )
        if selected_rules in {
            examples_dir / "u_turn" / "rules.lp",
            examples_dir / "wrong_way" / "rules.lp",
        }:
            event_logger.warning(
                "This scenario requires tracked identities across frames; its motion anomalies "
                "cannot be detected reliably without vehicle tracking.",
                console=True,
            )
        perception = ExperimentalPerception(
            video_path=runtime_paths.video_path,
            output_path=output_dir / "video" / f"{video_name}_yolo.mp4",
            model_path=args.yolo_model,
            device=yolo_device,
            areas=areas,
            logger=event_logger,
            door_locator_factory=door_locator_factory,
            vocabulary=vocabulary,
        )

        visual_language_model = VisualReasoner(
            config=VLMConfig(
                video_path=runtime_paths.video_path,
                vlm_input_mode=args.vlm_input_mode,
                save_vlm_input=args.save_vlm_input,
                output_dir=output_dir,
                max_workers=args.vlm_workers,
                max_frames_per_clip=args.vlm_max_frames,
            ),
            classifier=DisabledVLMClassifier(input_mode=args.vlm_input_mode),
            logger=event_logger,
        )

        reasoner_thread.join()
        if reasoner_exception:
            raise reasoner_exception[0]

        agent = Agent(
            perception=perception,
            reasoner=reasoner,
            visual_language_model=visual_language_model,
            logger=event_logger,
            output_dir=output_dir,
            video_name=video_name,
            log_facts=True,
            explain_event=perception.explain_event,
        )
        agent.run()
        return 0
    except Exception as exc:
        # Pulisce l'eventuale riga di percezione prima di stampare l'errore
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()
        
        if event_logger is not None:
            try:
                event_logger.error(str(exc), console=True)
            except RuntimeError:
                print(f"[error] {exc}", file=sys.stderr)
        else:
            print(f"[error] {exc}", file=sys.stderr)
        return 1
    finally:
        if reasoner_thread is not None and reasoner_thread.is_alive():
            reasoner_thread.join()
        if visual_language_model is not None:
            visual_language_model.close()
        if perception is not None:
            perception.close()
        if reasoner is not None:
            reasoner.close()
        if event_logger is not None:
            event_logger.close()


def _resolve_scenario_dir(raw_path: str | None) -> Path | None:
    if raw_path is None:
        return None

    scenario_dir = Path(raw_path)
    if not scenario_dir.exists():
        raise FileNotFoundError(f"Scenario directory not found: {scenario_dir}")
    if not scenario_dir.is_dir():
        raise ValueError(f"Scenario path is not a directory: {scenario_dir}")
    return scenario_dir


def _scenario_file(scenario_dir: Path | None, filename: str) -> Path | None:
    if scenario_dir is None:
        return None
    path = scenario_dir / filename
    return path if path.is_file() else None


def _pick_required_path(
    *,
    cli_value: str | None,
    discovered_value: Path | None,
    label: str,
    scenario_dir: Path | None,
    expected_name: str | None,
) -> Path:
    if cli_value:
        return Path(cli_value)
    if discovered_value is not None:
        return discovered_value

    if scenario_dir is not None and expected_name is not None:
        raise FileNotFoundError(
            f"Scenario '{scenario_dir}' is missing required file '{expected_name}'."
        )
    raise ValueError(
        f"Missing required {label}. Provide it explicitly or use --scenario."
    )


def _pick_optional_path(
    *,
    cli_value: str | None,
    discovered_value: Path | None,
    label: str,
) -> Path | None:
    if cli_value:
        return _require_file(Path(cli_value), label=label)
    return discovered_value


def _require_file(path: Path, *, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {path}")
    return path


def _discover_scenario_video(scenario_dir: Path) -> Path:
    scenario_metadata = {"areas.json", "rules.lp", "perception.json"}
    candidates = sorted(
        path
        for path in scenario_dir.iterdir()
        if path.is_file() and path.name not in scenario_metadata
    )
    if not candidates:
        raise FileNotFoundError(
            f"Scenario '{scenario_dir}' must contain exactly one input video file; "
            "found none."
        )
    if len(candidates) > 1:
        candidate_names = ", ".join(path.name for path in candidates)
        raise ValueError(
            f"Scenario '{scenario_dir}' must contain exactly one input video file; "
            f"found multiple candidates: {candidate_names}."
        )
    return candidates[0]


def _choose_scenario_video(scenario_dir: Path) -> Path | None:
    candidates = sorted(scenario_dir.glob("*.mp4"))
    if not candidates:
        raise FileNotFoundError(f"No MP4 videos found in scenario: {scenario_dir}")
    if not sys.stdin.isatty():
        candidate_names = ", ".join(path.name for path in candidates)
        raise ValueError(
            "Interactive video selection requires a terminal. "
            f"Choose a video with --video-path. Available: {candidate_names}"
        )

    print(f"Video nello scenario {scenario_dir}:")
    for index, path in enumerate(candidates, start=1):
        print(f"  {index}. {path.name}")
    print("  q. Esci")

    while True:
        choice = input("Seleziona il video: ").strip() or "1"
        if choice.lower() == "q":
            return None
        if choice.isdecimal() and 1 <= int(choice) <= len(candidates):
            return candidates[int(choice) - 1]
        print(f"Scelta non valida. Inserisci un numero da 1 a {len(candidates)} o q.")


def _choose_scenario(examples_dir: Path) -> Path | None:
    candidates = sorted(
        scenario_dir
        for scenario_dir in examples_dir.iterdir()
        if scenario_dir.is_dir()
        and (scenario_dir / "rules.lp").is_file()
        and any(scenario_dir.glob("*.mp4"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No runnable use cases found under {examples_dir} "
            "(expected a folder with rules.lp and at least one MP4 video)."
        )
    if not sys.stdin.isatty():
        candidate_names = ", ".join(path.name for path in candidates)
        raise ValueError(
            "Interactive use-case selection requires a terminal. "
            f"Choose a use case with --scenario. Available: {candidate_names}"
        )

    print(f"Casi d'uso disponibili in {examples_dir}:")
    for index, path in enumerate(candidates, start=1):
        print(f"  {index}. {path.name}")
    print("  q. Esci")

    while True:
        choice = input("Seleziona il caso d'uso: ").strip()
        if choice.lower() == "q":
            return None
        if choice.isdecimal() and 1 <= int(choice) <= len(candidates):
            return candidates[int(choice) - 1]
        print(f"Scelta non valida. Inserisci un numero da 1 a {len(candidates)} o q.")


def _configure_quick_start(args: argparse.Namespace) -> Path | None:
    scenario_dir = _choose_scenario(Path("docs/examples"))
    if scenario_dir is None:
        return None

    selected_video = _choose_scenario_video(scenario_dir)
    if selected_video is None:
        return None

    args.scenario = str(scenario_dir)
    args.video_path = str(selected_video)
    return selected_video


def _resolve_vlm_api_key(cli_value: str | None) -> str | None:
    return cli_value or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _format_loaded_areas(areas: Sequence[Area]) -> str:
    if not areas:
        return "No static areas loaded from configuration"

    area_text = ", ".join(
        f"{area.area_id} ({area.area_type})"
        for area in areas
    )
    return f"Loaded {len(areas)} static areas: {area_text}"


def _default_yolo_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    try:
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _positive_int(raw_value: str) -> int:
    value = int(raw_value)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return value
