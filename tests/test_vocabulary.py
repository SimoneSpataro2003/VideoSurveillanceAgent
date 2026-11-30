from __future__ import annotations

from pathlib import Path

import pytest

from agent.vision.vocabulary import ScenarioVocabulary

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_vocabulary_is_read_from_perception_config(tmp_path: Path) -> None:
    config = tmp_path / "perception.json"
    config.write_text(
        '{"doors":["front_door"],"suspicious_tools":["crowbar"],"weapons":["knife"],'
        '"firearms":["gun"],"specific_firearms":["pistol"],'
        '"face_coverings":["balaclava"],'
        '"face_covering_person_prompts":[["hooded person","hood"]]}',
        encoding="utf-8",
    )
    vocabulary = ScenarioVocabulary.from_config_file(config)

    assert vocabulary.doors == {"front_door"}
    assert vocabulary.suspicious_tools == {"crowbar", "knife", "gun", "pistol"}
    assert vocabulary.weapons == {"knife"}
    assert vocabulary.non_firearm_tools == {"crowbar", "knife"}
    assert vocabulary.specific_firearms == {"pistol"}
    assert vocabulary.face_covering_for_person_prompt("hooded_person") == "hood"
    assert set(vocabulary.prompts) == {
        "front door", "crowbar", "knife", "gun", "pistol", "balaclava", "hooded person",
    }


def test_scenario_configurations_are_isolated() -> None:
    burglary = ScenarioVocabulary.from_config_file(EXAMPLES / "burglary" / "perception.json")
    robbery = ScenarioVocabulary.from_config_file(EXAMPLES / "robbery" / "perception.json")
    guns = ScenarioVocabulary.from_config_file(EXAMPLES / "guns" / "perception.json")
    assert "ski_mask" not in burglary.face_coverings | robbery.face_coverings

    assert burglary.doors == {"door"}
    assert not any("bag" in name for name in burglary.suspicious_tools)
    assert burglary.suspicious_tools == {"wrench", "hammer", "bolt_cutter"}
    assert burglary.face_coverings == {"mask", "face_mask", "balaclava", "hood"}
    assert burglary.face_covering_min_confidence == 0.20
    assert burglary.suspicious_postures == {"leaning_forward", "lying", "crouched"}
    assert burglary.prolonged_posture_frames == 300
    assert burglary.posture_gap_frames == 30
    assert burglary.prolonged_face_covering_frames == 300
    assert burglary.face_covering_gap_frames == 30
    assert burglary.face_covering_for_person_prompt("person_wearing_a_mask") is None
    assert not robbery.doors
    assert burglary.firearm_min_confidence is None
    assert robbery.firearm_min_confidence == 0.02
    assert guns.firearm_min_confidence == 0.10
    assert guns.firearms_only
    assert not guns.specific_firearms
    assert guns.firearms == {
        "firearm",
        "gun",
        "handgun",
        "pistol",
        "revolver",
        "rifle",
        "shotgun",
        "assault_rifle",
        "automatic_rifle",
        "hunting_rifle",
        "sniper_rifle",
        "carbine",
        "long_gun",
        "machine_gun",
        "submachine_gun",
    }
    assert robbery.firearms == guns.firearms
    assert robbery.face_coverings == burglary.face_coverings
    assert robbery.face_covering_min_confidence == burglary.face_covering_min_confidence
    assert robbery.face_covering_person_prompts == burglary.face_covering_person_prompts
    assert not any("bag" in name for name in robbery.suspicious_tools)
    assert {"knife", "baseball_bat", "crowbar", "axe", "machete", "sword"} <= (
        robbery.suspicious_tools
    )


def test_face_covering_limits_are_independent_and_preserve_legacy_defaults(tmp_path: Path) -> None:
    config = tmp_path / "perception.json"
    config.write_text('{"prolonged_posture_frames": 45, "posture_gap_frames": 6}')
    legacy = ScenarioVocabulary.from_config_file(config)
    assert (legacy.prolonged_face_covering_frames, legacy.face_covering_gap_frames) == (45, 6)

    config.write_text(
        '{"prolonged_posture_frames": 45, "posture_gap_frames": 6, '
        '"prolonged_face_covering_frames": 20, "face_covering_gap_frames": 3}'
    )
    independent = ScenarioVocabulary.from_config_file(config)
    assert (independent.prolonged_posture_frames, independent.posture_gap_frames) == (45, 6)
    assert (independent.prolonged_face_covering_frames, independent.face_covering_gap_frames) == (20, 3)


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
        '{"weapons": ["not a class"]}',
        '{"firearm_min_confidence_percent": true}',
        '{"firearm_min_confidence_percent": null}',
        '{"firearm_min_confidence_percent": 101}',
        '{"firearms_only": "yes"}',
        '{"face_covering_person_prompts": [["mask"]]}',
        '{"prolonged_face_covering_frames": 0}',
        '{"prolonged_face_covering_frames": true}',
        '{"face_covering_gap_frames": 0}',
        '{"face_covering_gap_frames": 1.5}',
        '{"face_covering_min_confidence_percent": 0}',
        '{"face_covering_min_confidence_percent": true}',
        '{"face_covering_min_confidence_percent": 101}',
    ],
)
def test_invalid_perception_config_is_rejected(tmp_path: Path, config: str) -> None:
    path = tmp_path / "perception.json"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError):
        ScenarioVocabulary.from_config_file(path)
