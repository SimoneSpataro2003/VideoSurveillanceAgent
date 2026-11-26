from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..common.text import sanitize_atom

_CLASS_FACT = re.compile(
    r"^\s*([a-z_]+_class)\(\s*([a-z0-9_]+)\s*\)\s*\."
)
_PROMPT_FACT = re.compile(
    r'^\s*face_covering_person_prompt\('
    r'\s*"([^"]+)"\s*,\s*([a-z0-9_]+)\s*\)\s*\.'
)


@dataclass(frozen=True, slots=True)
class ScenarioVocabulary:
    """Object classes a scenario can detect, declared as facts in its rules.lp.

    Recognized facts (all optional, one per line):
      detectable_class(Class).         generic object reported as object/4
      suspicious_tool_class(Class).    object reported as a suspicious tool
      firearm_class(Class).            suspicious tool treated as a firearm
      specific_firearm_class(Class).   firearm detected with a stricter model score
      face_covering_class(Class).      object worn on the face
      door_class(Class).               object used to locate the door area
      suspicious_posture_class(Posture).
                                       posture highlighted in the debug video
      face_covering_person_prompt("text", Class).
                                       person description implying a face covering

    Firearms are also suspicious tools. Only facts written verbatim are read, so
    a class derived by a rule must also be declared as a fact to be detected.
    """

    detectable: frozenset[str] = frozenset()
    suspicious_tools: frozenset[str] = frozenset()
    firearms: frozenset[str] = frozenset()
    specific_firearms: frozenset[str] = frozenset()
    face_coverings: frozenset[str] = frozenset()
    doors: frozenset[str] = frozenset()
    suspicious_postures: frozenset[str] = frozenset()
    face_covering_person_prompts: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_rules_file(cls, path: str | Path) -> ScenarioVocabulary:
        return cls.from_rules_text(Path(path).read_text(encoding="utf-8-sig"))

    @classmethod
    def from_rules_text(cls, text: str) -> ScenarioVocabulary:
        classes: dict[str, set[str]] = {}
        prompts: list[tuple[str, str]] = []
        for raw_line in text.splitlines():
            line = raw_line.split("%", 1)[0]
            prompt_match = _PROMPT_FACT.match(line)
            if prompt_match:
                prompts.append((prompt_match.group(1), prompt_match.group(2)))
                continue
            class_match = _CLASS_FACT.match(line)
            if class_match:
                classes.setdefault(class_match.group(1), set()).add(
                    class_match.group(2)
                )

        specific = classes.get("specific_firearm_class", set())
        firearms = classes.get("firearm_class", set()) | specific
        return cls(
            detectable=frozenset(classes.get("detectable_class", set())),
            suspicious_tools=frozenset(
                classes.get("suspicious_tool_class", set()) | firearms
            ),
            firearms=frozenset(firearms),
            specific_firearms=frozenset(specific),
            face_coverings=frozenset(classes.get("face_covering_class", set())),
            doors=frozenset(classes.get("door_class", set())),
            suspicious_postures=frozenset(
                classes.get("suspicious_posture_class", set())
            ),
            face_covering_person_prompts=tuple(prompts),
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
