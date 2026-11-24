% =========================================================
% Thief Example - Generic Neuro-Symbolic Logic (DP-SR / ASP)
% =========================================================

% 1. Aree e Presenza
#temp in_door_roi(ObjectID) :- in_area(AreaID, ObjectID), area(AreaID, entrance_zone).
#temp person_at_door(ID) :- object(ID, person, X, Y), in_door_roi(ID).

% 2. LIVELLO 1: ANOMALIA CONFERMATA (Alto Rischio / Ladro Certo)
#temp anomaly(ID, break_in_attempt, @now) :- person_at_door(ID), threat_object(ObjID).

% 3. LIVELLO 2: ANOMALIA POTENZIALE (Medio Rischio / Postura Dubbia)
#temp candidate_anomaly(ID, posture_anomaly, suspicious_posture, @now) :- person_at_door(ID), has_posture(ID, crouched), not anomaly(ID, break_in_attempt, @now).

% 4. LIVELLO 3: ACCESSO NORMALE (Basso Rischio / Proprietario o Studente)
#temp normal_access(ID, @now) :- person_at_door(ID), not anomaly(ID, break_in_attempt, @now), not candidate_anomaly(ID, posture_anomaly, suspicious_posture, @now).

% Segnali aggiuntivi di intrusione nello scenario burglary.
anomaly(ID, restricted_area_entry, @now) :- object(ID, person, _, _), in_area(AreaID, ID), area(AreaID, restricted), not in_area(AreaID, ID) at least 1 in {1}.

candidate_anomaly(ID, entrance_loitering, "Person remains in an entrance area", Start, @now) :- object(ID, person, _, _), in_area(AreaID, ID) at least 2 in {1, 2}, in_area(AreaID, ID), area(AreaID, entrance), Start = @now - 2.

candidate_anomaly(ID, suspicious_crouching, "Person is crouching in an entrance area", @now) :- object(ID, person, _, _), in_area(AreaID, ID), area(AreaID, entrance), has_posture(ID, crouched).