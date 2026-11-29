from __future__ import annotations

from pathlib import Path

import pytest

from agent.vision.vocabulary import ScenarioVocabulary

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_vocabulary_is_read_from_perception_config(tmp_path: Path) -> None:
    config = tmp_path / "perception.json"
    config.write_text(
        '{"doors":["front_door"],"suspicious_tools":["crowbar"],'
        '"firearms":["gun"],"specific_firearms":["pistol"],'
        '"face_coverings":["ski_mask"],'
        '"face_covering_person_prompts":[["hooded person","hood"]]}',
        encoding="utf-8",
    )
    vocabulary = ScenarioVocabulary.from_config_file(config)

    assert vocabulary.doors == {"front_door"}
    assert vocabulary.suspicious_tools == {"crowbar", "gun", "pistol"}
    assert vocabulary.non_firearm_tools == {"crowbar"}
    assert vocabulary.specific_firearms == {"pistol"}
    assert vocabulary.face_covering_for_person_prompt("hooded_person") == "hood"
    assert set(vocabulary.prompts) == {
        "front door", "crowbar", "gun", "pistol", "ski mask", "hooded person",
    }


def test_scenario_configurations_are_isolated() -> None:
    burglary = ScenarioVocabulary.from_config_file(EXAMPLES / "burglary" / "perception.json")
    robbery = ScenarioVocabulary.from_config_file(EXAMPLES / "robbery" / "perception.json")
    guns = ScenarioVocabulary.from_config_file(EXAMPLES / "guns" / "perception.json")

    assert burglary.doors == {"door"}
    assert not any("bag" in name for name in burglary.suspicious_tools)
    assert burglary.suspicious_tools == {"wrench", "hammer", "bolt_cutter"}
    assert burglary.face_coverings == {"mask"}
    assert burglary.suspicious_postures == {"leaning_forward", "lying", "crouched"}
    assert burglary.prolonged_posture_frames == 300
    assert burglary.posture_gap_frames == 30
    assert burglary.face_covering_for_person_prompt("person_wearing_a_mask") is None
    assert not robbery.doors
    assert burglary.firearm_min_confidence == 0.15
    assert robbery.firearm_min_confidence == 0.02
    assert guns.firearm_min_confidence == 0.10
    assert guns.firearms_only
    assert guns.firearms == {
        "firearm",
        "gun",
        "handgun",
        "pistol",
        "revolver",
        "rifle",
        "shotgun",
    }
    assert robbery.face_covering_for_person_prompt("person_with_face_covered") is None
    assert (
        robbery.face_covering_for_person_prompt("person_wearing_a_face_covering")
        == "face_covering"
    )
    assert not any("bag" in name for name in robbery.suspicious_tools)
    assert {"knife", "baseball_bat", "crowbar", "axe", "machete", "sword"} <= (
        robbery.suspicious_tools
    )


@pytest.mark.parametrize("scenario", ["burglary", "robbery"])
def test_every_prompt_class_comes_from_the_configuration(scenario: str) -> None:
    vocabulary = ScenarioVocabulary.from_config_file(EXAMPLES / scenario / "perception.json")
    declared = (
        vocabulary.suspicious_tools | vocabulary.face_coverings | vocabulary.doors
    )

    assert {name.replace(" ", "_") for name in vocabulary.prompts} - declared == {
        prompt.replace(" ", "_")
        for prompt, _ in vocabulary.face_covering_person_prompts
    }


@pytest.mark.parametrize(
    "config",
    [
        '{"door": ["door"]}',
        '{"doors": "door"}',
        '{"doors": ["front door"]}',
        '{"firearm_min_confidence_percent": true}',
        '{"firearm_min_confidence_percent": null}',
        '{"firearm_min_confidence_percent": 101}',
        '{"firearms_only": "yes"}',
        '{"face_covering_person_prompts": [["mask"]]}',
    ],
)
def test_invalid_perception_config_is_rejected(tmp_path: Path, config: str) -> None:
    path = tmp_path / "perception.json"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError):
        ScenarioVocabulary.from_config_file(path)
