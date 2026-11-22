% Input predicates: object/4, area/2, in_area/2, threat_object/1, has_posture/2.
% Area types "restricted" and "entrance" are supplied by the scenario.

% A new restricted-area entry is reported only if the same person was not
% inside that area in the previous frame.
anomaly(ID, restricted_area_entry, @now) :- object(ID, person, _, _), in_area(AreaID, ID), area(AreaID, restricted), not in_area(AreaID, ID) at least 1 in {1}.

% Two previous consecutive observations and the current one establish
% three consecutive frames in the same entrance area.
candidate_anomaly(ID, entrance_loitering, "Person remains in an entrance area", Start, @now) :- object(ID, person, _, _), in_area(AreaID, ID) at least 2 in {1, 2}, in_area(AreaID, ID), area(AreaID, entrance), Start = @now - 2.

candidate_anomaly(ID, suspicious_crouching, "Person is crouching in an entrance area", @now) :- object(ID, person, _, _), in_area(AreaID, ID), area(AreaID, entrance), has_posture(ID, crouched).
