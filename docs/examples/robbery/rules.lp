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
suspicious_tool_class(weapon).
suspicious_tool_class(gun).
suspicious_tool_class(pistol).
suspicious_tool_class(handgun).
suspicious_tool_class(firearm).
suspicious_tool_class(revolver).
suspicious_tool_class(shotgun).
suspicious_tool_class(rifle).

% Face coverings are potential signals only; they do not prove a robbery.
face_covering_class(mask).
face_covering_class(face_mask).
face_covering_class(balaclava).
face_covering_class(ski_mask).
face_covering_class(helmet).
face_covering_class(motorcycle_helmet).
face_covering_class(hood).
face_covering_class(face_covering).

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
