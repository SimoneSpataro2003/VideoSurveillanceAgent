from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..common.text import sanitize_atom

@dataclass(frozen=True, slots=True)
class ScenarioVocabulary:
    """Object classes and options used by a scenario's perception module."""

    detectable: frozenset[str] = frozenset()
    suspicious_tools: frozenset[str] = frozenset()
    firearms: frozenset[str] = frozenset()
    specific_firearms: frozenset[str] = frozenset()
    firearm_min_confidence: float | None = None
    firearms_only: bool = False
    face_coverings: frozenset[str] = frozenset()
    face_covering_min_confidence: float = 0.25
    doors: frozenset[str] = frozenset()
    suspicious_postures: frozenset[str] = frozenset()
    face_covering_person_prompts: tuple[tuple[str, str], ...] = ()
    prolonged_posture_frames: int = 300
    posture_gap_frames: int = 30
    prolonged_face_covering_frames: int = 300
    face_covering_gap_frames: int = 30
    weapons: frozenset[str] = frozenset()

    @classmethod
    def from_config_file(cls, path: str | Path) -> ScenarioVocabulary:
        config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Perception configuration must be a JSON object")

        class_keys = (
            "detectable", "suspicious_tools", "weapons", "firearms", "specific_firearms",
            "face_coverings", "doors", "suspicious_postures",
        )
        allowed = set(class_keys) | {
            "firearm_min_confidence_percent", "firearms_only",
            "face_covering_person_prompts", "prolonged_posture_frames",
            "posture_gap_frames", "prolonged_face_covering_frames",
            "face_covering_gap_frames", "face_covering_min_confidence_percent",
        }
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"Unknown perception configuration keys: {sorted(unknown)}")

        classes = {}
        for key in class_keys:
            values = config.get(key, [])
            if not isinstance(values, list) or not all(
                isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value)
                for value in values
            ):
                raise ValueError(f"{key} must be a list of lowercase class names")
            classes[key] = frozenset(values)

        percent = config.get("firearm_min_confidence_percent")
        if "firearm_min_confidence_percent" in config and (
            type(percent) is not int or not 0 <= percent <= 100
        ):
            raise ValueError("firearm_min_confidence_percent must be an integer from 0 to 100")
        face_percent = config.get("face_covering_min_confidence_percent", 25)
        if type(face_percent) is not int or not 1 <= face_percent <= 100:
            raise ValueError("face_covering_min_confidence_percent must be an integer from 1 to 100")
        firearms_only = config.get("firearms_only", False)
        if not isinstance(firearms_only, bool):
            raise ValueError("firearms_only must be a boolean")
        prompts = config.get("face_covering_person_prompts", [])
        if not isinstance(prompts, list) or not all(
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], str)
            and bool(item[0].strip())
            and isinstance(item[1], str)
            and re.fullmatch(r"[a-z][a-z0-9_]*", item[1])
            for item in prompts
        ):
            raise ValueError("face_covering_person_prompts must contain [text, class] pairs")
        prolonged_posture_frames = config.get("prolonged_posture_frames", 300)
        posture_gap_frames = config.get("posture_gap_frames", 30)
        # Le vecchie configurazioni senza soglie del volto ereditano quelle
        # della postura, mantenendo il comportamento precedente.
        prolonged_face_covering_frames = config.get(
            "prolonged_face_covering_frames", prolonged_posture_frames
        )
        face_covering_gap_frames = config.get("face_covering_gap_frames", posture_gap_frames)
        for key, value in (
            ("prolonged_posture_frames", prolonged_posture_frames),
            ("posture_gap_frames", posture_gap_frames),
            ("prolonged_face_covering_frames", prolonged_face_covering_frames),
            ("face_covering_gap_frames", face_covering_gap_frames),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")

        specific = classes["specific_firearms"]
        firearms = classes["firearms"] | specific
        return cls(
            detectable=classes["detectable"],
            suspicious_tools=classes["suspicious_tools"] | classes["weapons"] | firearms,
            weapons=classes["weapons"],
            firearms=firearms,
            specific_firearms=specific,
            firearm_min_confidence=percent / 100 if percent is not None else None,
            firearms_only=firearms_only,
            face_coverings=classes["face_coverings"],
            face_covering_min_confidence=face_percent / 100,
            doors=classes["doors"],
            suspicious_postures=classes["suspicious_postures"],
            face_covering_person_prompts=tuple((item[0], item[1]) for item in prompts),
            prolonged_posture_frames=prolonged_posture_frames,
            posture_gap_frames=posture_gap_frames,
            prolonged_face_covering_frames=prolonged_face_covering_frames,
            face_covering_gap_frames=face_covering_gap_frames,
        )

    @property
    def non_firearm_tools(self) -> frozenset[str]:
        return self.suspicious_tools - self.firearms

    @property
    def prompts(self) -> list[str]:
        """Open-vocabulary prompts for every class except the person itself."""
        names = sorted(
            self.detectable
            | self.suspicious_tools
            | self.face_coverings
            | self.doors
        )
        texts = [name.replace("_", " ") for name in names]
        texts += [prompt for prompt, _ in self.face_covering_person_prompts]
        return list(dict.fromkeys(texts))

    def face_covering_for_person_prompt(self, class_name: str) -> str | None:
        for prompt, covering_class in self.face_covering_person_prompts:
            if sanitize_atom(prompt) == class_name:
                return covering_class
        return None
