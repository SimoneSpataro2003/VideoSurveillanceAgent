weapon_class(Class) :- firearm_class(Class).

% Il centro della copertura nella regione della testa della persona costituisce una corrispondenza nello stesso frame.
#temp wearing_face_covering(P, C) :- prompt_covering(P, C).
#temp wearing_face_covering(P, C) :- person_bbox(P, X1, Y1, X2, Y2), face_bbox(_, C, FX1, FY1, FX2, FY2), X1 < X2, Y1 < Y2, FX1 < FX2, FY1 < FY2, 10*(FX1+FX2) >= 20*X1-2*(X2-X1), 10*(FX1+FX2) <= 20*X2+2*(X2-X1), 10*(FY1+FY2) >= 20*Y1-(Y2-Y1), 10*(FY1+FY2) <= 20*Y1+8*(Y2-Y1).

% Le bounding box possono essere correlate direttamente in ASP mediante intersezione positiva dell'area.
#temp person_tool_overlap(P, T) :- object(P, person, _, _), person_bbox(P, PX1, PY1, PX2, PY2), threat_object(T), object_bbox(T, TX1, TY1, TX2, TY2), PX1 < PX2, PY1 < PY2, TX1 < TX2, TY1 < TY2, PX1 < TX2, TX1 < PX2, PY1 < TY2, TY1 < PY2.
#temp person_with_suspicious_tool(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), suspicious_tool_class(Class).
#temp person_with_weapon(PersonID) :- object(PersonID, person, _, _), person_tool_overlap(PersonID, ToolID), threat_object(ToolID), object(ToolID, Class, _, _), weapon_class(Class).
#temp person_with_suspicious_tool_and_face_covering(PersonID) :- person_with_suspicious_tool(PersonID), wearing_face_covering(PersonID, Class), face_covering_class(Class).
#temp thief_evidence(PersonID) :- person_with_suspicious_tool_and_face_covering(PersonID).
#temp thief_evidence(PersonID) :- person_with_weapon(PersonID).

% Memorizza l'identificativo anche nei frame in cui non viene rilevato;
% l'anomalia precedente riappare solo quando la persona è nuovamente presente.
known_thief(PersonID) :- thief_evidence(PersonID).
known_thief(PersonID) :- known_thief(PersonID) at least 1 in {1}.
#temp previously_identified_thief(PersonID) :- known_thief(PersonID) at least 1 in {1}, object(PersonID, person, _, _).
#temp thief(PersonID) :- thief_evidence(PersonID).
#temp thief(PersonID) :- previously_identified_thief(PersonID).

#temp anomaly(PersonID, thief, @now) :- thief(PersonID).
#temp anomaly_reason(PersonID, thief, person_with_suspicious_tool_and_face_covering) :- anomaly(PersonID, thief, @now), person_with_suspicious_tool_and_face_covering(PersonID).
#temp anomaly_reason(PersonID, thief, person_with_weapon) :- anomaly(PersonID, thief, @now), person_with_weapon(PersonID).
#temp anomaly_reason(PersonID, thief, previously_identified_thief) :- anomaly(PersonID, thief, @now), previously_identified_thief(PersonID), not thief_evidence(PersonID).

candidate_description(suspicious_face_covering, "Possible face covering detected").
candidate_anomaly(PersonID, suspicious_face_covering, @now) :- object(PersonID, person, _, _), wearing_face_covering(PersonID, Class), face_covering_class(Class).
#temp candidate_reason(PersonID, suspicious_face_covering, wearing_face_covering) :- candidate_anomaly(PersonID, suspicious_face_covering, @now).
#temp candidate_context(Type, Description) :- candidate_anomaly(_, Type, _), candidate_description(Type, Description).
