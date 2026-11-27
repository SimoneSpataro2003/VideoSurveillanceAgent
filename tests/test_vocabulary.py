from __future__ import annotations

from pathlib import Path

import pytest

from agent.vision.vocabulary import ScenarioVocabulary

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_vocabulary_is_read_from_declared_facts_and_ignores_comments() -> None:
    vocabulary = ScenarioVocabulary.from_rules_text(
        """
        door_class(front_door).
        suspicious_tool_class(crowbar).
        firearm_class(gun).
        specific_firearm_class(pistol).
        face_covering_class(ski_mask).
        face_covering_person_prompt("hooded person", hood).
        % suspicious_tool_class(ignored).
        suspicious_tool_class(Class) :- firearm_class(Class).
        """
    )

    assert vocabulary.doors == {"front_door"}
    assert vocabulary.suspicious_tools == {"crowbar", "gun", "pistol"}
    assert vocabulary.non_firearm_tools == {"crowbar"}
    assert vocabulary.specific_firearms == {"pistol"}
    assert vocabulary.face_covering_for_person_prompt("hooded_person") == "hood"
    assert set(vocabulary.prompts) == {
        "front door", "crowbar", "gun", "pistol", "ski mask", "hooded person",
    }


def test_burglary_declares_doors_but_no_bags_and_robbery_has_no_doors() -> None:
    burglary = ScenarioVocabulary.from_rules_file(EXAMPLES / "burglary" / "rules.lp")
    robbery = ScenarioVocabulary.from_rules_file(EXAMPLES / "robbery" / "rules.lp")
    guns = ScenarioVocabulary.from_rules_file(EXAMPLES / "guns" / "rules.lp")

    assert {"door", "doorway"} <= burglary.doors
    assert not any("bag" in name for name in burglary.suspicious_tools)
    assert {"crowbar", "knife", "pistol"} <= burglary.suspicious_tools
    assert {"pipe", "iron_bar"} <= burglary.suspicious_tools
    assert {"mask", "face_mask", "balaclava", "ski_mask"} <= burglary.face_coverings
    assert burglary.face_covering_for_person_prompt("person_wearing_a_mask") == "mask"
    assert not robbery.doors
    assert burglary.firearm_min_confidence is None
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
def test_every_prompt_class_comes_from_the_rules_file(scenario: str) -> None:
    vocabulary = ScenarioVocabulary.from_rules_file(EXAMPLES / scenario / "rules.lp")
    declared = (
        vocabulary.suspicious_tools | vocabulary.face_coverings | vocabulary.doors
    )

    assert {name.replace(" ", "_") for name in vocabulary.prompts} - declared == {
        prompt.replace(" ", "_")
        for prompt, _ in vocabulary.face_covering_person_prompts
    }
