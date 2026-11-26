% Suspicious objects currently exclude all types of bags.
firearm_min_confidence_percent(2).
suspicious_tool_class(knife).
suspicious_tool_class(baseball_bat).
suspicious_tool_class(crowbar).
suspicious_tool_class(axe).
suspicious_tool_class(machete).
suspicious_tool_class(sword).

firearm_class(weapon).
firearm_class(gun).
firearm_class(firearm).
specific_firearm_class(pistol).
specific_firearm_class(handgun).
specific_firearm_class(revolver).
specific_firearm_class(shotgun).
specific_firearm_class(rifle).
suspicious_tool_class(Class) :- firearm_class(Class).
suspicious_tool_class(Class) :- specific_firearm_class(Class).

% Firearms and melee weapons can identify a thief without a face covering.
weapon_class(Class) :- firearm_class(Class).
weapon_class(Class) :- specific_firearm_class(Class).
weapon_class(knife).
weapon_class(baseball_bat).
weapon_class(crowbar).
weapon_class(axe).
weapon_class(machete).
weapon_class(sword).

face_covering_class(mask).
face_covering_class(face_mask).
face_covering_class(balaclava).
face_covering_class(ski_mask).
face_covering_class(helmet).
face_covering_class(motorcycle_helmet).
face_covering_class(hood).
face_covering_class(face_covering).

% A person described as wearing a face covering also counts as that covering.
face_covering_person_prompt("hooded person", hood).
face_covering_person_prompt("person wearing a hood", hood).
face_covering_person_prompt("person wearing a mask", mask).
face_covering_person_prompt("person wearing a face mask", face_mask).
face_covering_person_prompt("person wearing a balaclava", balaclava).
face_covering_person_prompt("person wearing a ski mask", ski_mask).
face_covering_person_prompt("person wearing a helmet", helmet).
face_covering_person_prompt("person wearing a motorcycle helmet", motorcycle_helmet).
face_covering_person_prompt("person wearing a face covering", face_covering).

% Perception emits person_tool_overlap for any positive-area box intersection.
#temp person_with_suspicious_tool(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), suspicious_tool_class(Class).
#temp person_with_weapon(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), weapon_class(Class).
#temp thief_evidence(PersonID) :- person_with_suspicious_tool(PersonID), wearing_face_covering(PersonID, Class), face_covering_class(Class).

thief(PersonID) :- thief_evidence(PersonID).
thief(PersonID) :- person_with_weapon(PersonID).
thief(PersonID) :- thief(PersonID) at least 1 in {1}.

anomaly(PersonID, thief, @now) :- thief(PersonID).

candidate_anomaly(
    PersonID,
    suspicious_face_covering,
    "Possible face covering detected",
    @now
) :- object(PersonID, person, _, _), wearing_face_covering(PersonID, Class), face_covering_class(Class).
