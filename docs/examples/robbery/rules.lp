% Gli oggetti sospetti escludono attualmente tutti i tipi di borse.
% Le impostazioni di percezione sono configurate separatamente in perception.json.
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

% Armi da fuoco e armi bianche possono identificare un ladro anche senza copertura del volto.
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

% Il centro della copertura nella regione della testa della persona costituisce una corrispondenza nello stesso frame.
#temp wearing_face_covering(P, C) :- prompt_covering(P, C).
#temp wearing_face_covering(P, C) :- person_bbox(P, X1, Y1, X2, Y2), face_bbox(_, C, FX1, FY1, FX2, FY2), X1 < X2, Y1 < Y2, FX1 < FX2, FY1 < FY2, 10*(FX1+FX2) >= 20*X1-2*(X2-X1), 10*(FX1+FX2) <= 20*X2+2*(X2-X1), 10*(FY1+FY2) >= 20*Y1-(Y2-Y1), 10*(FY1+FY2) <= 20*Y1+8*(Y2-Y1).

% Le bounding box possono essere correlate direttamente in ASP mediante intersezione positiva dell'area.
#temp person_tool_overlap(P, T) :- object(P, person, _, _), person_bbox(P, PX1, PY1, PX2, PY2), threat_object(T), object_bbox(T, TX1, TY1, TX2, TY2), PX1 < PX2, PY1 < PY2, TX1 < TX2, TY1 < TY2, PX1 < TX2, TX1 < PX2, PY1 < TY2, TY1 < PY2.
#temp person_with_suspicious_tool(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), suspicious_tool_class(Class).
#temp person_with_weapon(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), weapon_class(Class).
#temp person_with_suspicious_tool_and_face_covering(PersonID) :- person_with_suspicious_tool(PersonID), wearing_face_covering(PersonID, Class), face_covering_class(Class).
#temp thief_evidence(PersonID) :- person_with_suspicious_tool_and_face_covering(PersonID).

thief(PersonID) :- thief_evidence(PersonID).
thief(PersonID) :- person_with_weapon(PersonID).
thief(PersonID) :- thief(PersonID) at least 1 in {1}, not untracked_frame.

anomaly(PersonID, thief, @now) :- thief(PersonID).
#temp anomaly_reason(PersonID, thief, person_with_suspicious_tool_and_face_covering) :- anomaly(PersonID, thief, @now), person_with_suspicious_tool_and_face_covering(PersonID).
#temp anomaly_reason(PersonID, thief, person_with_weapon) :- anomaly(PersonID, thief, @now), person_with_weapon(PersonID).
#temp anomaly_reason(PersonID, thief, previously_identified_thief) :- anomaly(PersonID, thief, @now), thief(PersonID) at least 1 in {1}, not untracked_frame.

candidate_anomaly(
    PersonID,
    suspicious_face_covering,
    "Possible face covering detected",
    @now
) :- object(PersonID, person, _, _), wearing_face_covering(PersonID, Class), face_covering_class(Class).
#temp candidate_reason(PersonID, suspicious_face_covering, wearing_face_covering) :- candidate_anomaly(PersonID, suspicious_face_covering, _, @now).
