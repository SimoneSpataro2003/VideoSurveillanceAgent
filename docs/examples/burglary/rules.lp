% Scenario furto con scasso (DP-SR / ASP).
% La percezione Python produce già le relazioni geometriche e posturali.
% Questo file combina le evidenze e gestisce la durata temporale.

% Strumenti sospetti.
#temp suspicious_tool(T) :- threat_object(T), object(T, Class, _, _), suspicious_tool_class(Class).

% Fatti geometrici prodotti dalla percezione Python:
% person_at_door(P)
% person_tool_overlap(P, T)
% tool_at_entrance(T, A)
% person_with_tool_at_door(P)
% kicking_at_door(P)
% covered_face_at_door(P)

% Compatibilità con fatti espliciti inviati nei test:
#temp person_at_door(P) :- person_bbox(P, PX1, PY1, PX2, PY2), area(A, entrance_zone), door_bbox(A, DX1, DY1, DX2, DY2), PX1 < PX2, PY1 < PY2, DX1 < DX2, DY1 < DY2, PX1 < DX2, DX1 < PX2, PY1 < DY2, DY1 < PY2.
#temp person_at_entrance(P, A) :- person_bbox(P, PX1, PY1, PX2, PY2), area(A, entrance_zone), door_bbox(A, DX1, DY1, DX2, DY2), PX1 < PX2, PY1 < PY2, DX1 < DX2, DY1 < DY2, PX1 < DX2, DX1 < PX2, PY1 < DY2, DY1 < PY2.
#temp person_tool_overlap(P, T) :- object(P, person, _, _), person_bbox(P, PX1, PY1, PX2, PY2), object_bbox(T, TX1, TY1, TX2, TY2), PX1 < PX2, PY1 < PY2, TX1 < TX2, TY1 < TY2, PX1 < TX2, TX1 < PX2, PY1 < TY2, TY1 < PY2.
#temp tool_at_entrance(T, A) :- suspicious_tool(T), object_bbox(T, TX1, TY1, TX2, TY2), area(A, entrance_zone), door_bbox(A, DX1, DY1, DX2, DY2), TX1 < TX2, TY1 < TY2, DX1 < DX2, DY1 < DY2, TX1 < DX2, DX1 < TX2, TY1 < DY2, DY1 < TY2.
#temp person_with_tool_at_door(P) :- person_at_entrance(P, A), person_tool_overlap(P, T), tool_at_entrance(T, A).

% Una persona alla porta con una postura sospetta.
#temp suspicious_posture_at_door(P) :- person_at_door(P), has_posture(P, Posture), suspicious_posture_class(Posture).

% Conserva l'inizio più precoce e l'ultima osservazione per ogni persona.
#temp previous_posture_sequence(P, Start, Last) :- posture_sequence(P, Start, Last) at least 1 in {1}.
#temp earliest_posture_start(P, Start) :- previous_posture_sequence(P, _, _), Start = #min { S : previous_posture_sequence(P, S, _) }.
posture_sequence(P, Start, Last) :- suspicious_posture_at_door(P), Start = @now, Last = @now.
posture_sequence(P, Start, Last) :- previous_posture_sequence(P, Start, _), earliest_posture_start(P, Start), suspicious_posture_at_door(P), Last = @now.
posture_sequence(P, Start, Last) :- previous_posture_sequence(P, Start, Last), earliest_posture_start(P, Start), not suspicious_posture_at_door(P), posture_gap_frames(Gap), @now - Last < Gap.
#temp prolonged_posture_at_door(P) :- posture_sequence(P, Start, _), suspicious_posture_at_door(P), prolonged_posture_frames(Duration), @now - Start >= Duration - 1.

% Identificazione del ladro.
#temp thief_evidence(P) :- person_with_tool_at_door(P).
#temp thief_evidence(P) :- prolonged_posture_at_door(P).
#temp thief_evidence(P) :- kicking_at_door(P).
#temp thief(P) :- thief_evidence(P).

% Anomalia confermata.
#temp anomaly(P, thief, @now) :- thief(P).
#temp anomaly_reason(P, thief, person_with_tool_at_door) :- anomaly(P, thief, @now), person_with_tool_at_door(P).
#temp anomaly_reason(P, thief, prolonged_posture_at_door) :- anomaly(P, thief, @now), prolonged_posture_at_door(P).
#temp anomaly_reason(P, thief, suspicious_posture_at_door) :- anomaly(P, thief, @now), prolonged_posture_at_door(P).
#temp anomaly_reason(P, thief, kicking_at_door) :- anomaly(P, thief, @now), kicking_at_door(P).

% Anomalie sospette.
candidate_description(unknown_posture, "A person at the entrance has an unknown posture").
candidate_description(covered_face, "A face covering overlaps the entrance").
#temp unknown_posture_at_door(P) :- person_at_door(P), has_posture(P, unknown).
#temp unknown_posture_at_door(P) :- person_at_door(P), not has_posture(P, upright), not has_posture(P, leaning_forward), not has_posture(P, lying), not has_posture(P, crouched), not has_posture(P, unknown).
#temp covered_face_at_door(F) :- face_bbox(F, C, FX1, FY1, FX2, FY2), face_covering_class(C), area(A, entrance_zone), door_bbox(A, DX1, DY1, DX2, DY2), FX1 < FX2, FY1 < FY2, DX1 < DX2, DY1 < DY2, FX1 < DX2, DX1 < FX2, FY1 < DY2, DY1 < FY2.
#temp candidate_anomaly(P, unknown_posture, @now, @now) :- unknown_posture_at_door(P), candidate_description(unknown_posture, _).
#temp candidate_anomaly(P, covered_face, @now, @now) :- covered_face_at_door(P), candidate_description(covered_face, _).
#temp candidate_reason(P, unknown_posture, unknown_posture_at_door) :- candidate_anomaly(P, unknown_posture, @now, @now).
#temp candidate_reason(P, covered_face, covered_face_at_door) :- candidate_anomaly(P, covered_face, @now, @now).
#temp candidate_context(Type, Description) :- candidate_anomaly(_, Type, _, _), candidate_description(Type, Description).
