% Confirmed suspicious-object signals for the robbery scenario.
suspicious_tool_class(baseball_bat).
suspicious_tool_class(crowbar).
suspicious_tool_class(knife).
suspicious_tool_class(bag).
suspicious_tool_class(backpack).
suspicious_tool_class(handbag).
suspicious_tool_class(purse).
suspicious_tool_class(suitcase).
suspicious_tool_class(luggage).
suspicious_tool_class(duffel_bag).
suspicious_tool_class(sports_bag).
suspicious_tool_class(gym_bag).
suspicious_tool_class(travel_bag).
suspicious_tool_class(tote_bag).
suspicious_tool_class(shoulder_bag).
suspicious_tool_class(messenger_bag).
suspicious_tool_class(briefcase).
suspicious_tool_class(shopping_bag).
suspicious_tool_class(waist_bag).
suspicious_tool_class(fanny_pack).

% Firearms are suspicious tools. Specific names are trusted at a lower score
% than the generic ones.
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

% Face coverings are potential signals only; they do not prove a robbery.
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
face_covering_person_prompt("person with face covered", face_covering).

person_with_suspicious_tool(PersonID) :-
    object(PersonID, person, _, _),
    person_tool_overlap(PersonID, ToolID),
    threat_object(ToolID),
    object(ToolID, Class, _, _),
    suspicious_tool_class(Class).

anomaly(ID, suspicious_tool, @now) :-
    threat_object(ID),
    object(ID, Class, _, _),
    suspicious_tool_class(Class).

candidate_anomaly(
    ID,
    suspicious_face_covering,
    "Possible face covering detected",
    @now
) :-
    object(ID, person, _, _),
    wearing_face_covering(ID, Class),
    face_covering_class(Class).
