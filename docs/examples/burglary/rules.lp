% Burglary scenario.
% Python perception already produces the geometric and posture relations.
% This file combines the evidence and manages its duration.

% Geometric facts produced by Python perception:
% person_at_entrance(P, A).
% kicking_at_door(P).
% person_face_covering(P, Class).

% Support for explicit facts sent by the tests:
#temp person_at_entrance(P, A) :- person_bbox(P, PX1, PY1, PX2, PY2), area(A, entrance_zone), door_bbox(A, DX1, DY1, DX2, DY2), PX1 < PX2, PY1 < PY2, DX1 < DX2, DY1 < DY2, PX1 < DX2, DX1 < PX2, PY1 < DY2, DY1 < PY2.

% A person at the door with a suspicious posture.
#temp suspicious_posture_at_door(P) :- person_at_entrance(P, _), has_posture(P, Posture), suspicious_posture_class(Posture).

% A suspicious or unknown posture starts or continues the sequence at the door.
% Keep the earliest start and the last observation for each person.
% A gap shorter than Gap keeps the sequence, but confirmation needs new evidence.
% The time from the start includes any gaps.
#temp previous_posture_sequence(P, Start, Last) :- posture_sequence(P, Start, Last) at least 1 in {1}.
#temp earliest_posture_start(P, Start) :- previous_posture_sequence(P, _, _), Start = #min { S : previous_posture_sequence(P, S, _) }.
#temp posture_evidence_at_door(P) :- suspicious_posture_at_door(P).
#temp posture_evidence_at_door(P) :- unknown_posture_at_door(P).
posture_sequence(P, Start, Last) :- posture_evidence_at_door(P), Start = @now, Last = @now.
posture_sequence(P, Start, Last) :- previous_posture_sequence(P, Start, _), earliest_posture_start(P, Start), posture_evidence_at_door(P), Last = @now.
posture_sequence(P, Start, Last) :- previous_posture_sequence(P, Start, Last), earliest_posture_start(P, Start), not posture_evidence_at_door(P), posture_gap_frames(Gap), @now - Last < Gap.
#temp prolonged_posture_at_door(P) :- posture_sequence(P, Start, _), posture_evidence_at_door(P), prolonged_posture_frames(Duration), @now - Start >= Duration - 1.

% The face covering is linked to the person and has its own time thresholds.
#temp person_with_face_covering_at_door(P) :- person_at_entrance(P, _), person_face_covering(P, Class), face_covering_class(Class).
#temp person_with_face_covering_at_door(P) :- person_at_entrance(P, _), wearing_face_covering(P, Class), face_covering_class(Class).
#temp person_with_face_covering_at_door(P) :- person_at_entrance(P, _), prompt_covering(P, Class), face_covering_class(Class).
#temp previous_face_sequence(P, Start, Last) :- face_sequence(P, Start, Last) at least 1 in {1}.
#temp earliest_face_start(P, Start) :- previous_face_sequence(P, _, _), Start = #min { S : previous_face_sequence(P, S, _) }.
face_sequence(P, Start, Last) :- person_with_face_covering_at_door(P), Start = @now, Last = @now.
face_sequence(P, Start, Last) :- previous_face_sequence(P, Start, _), earliest_face_start(P, Start), person_with_face_covering_at_door(P), Last = @now.
face_sequence(P, Start, Last) :- previous_face_sequence(P, Start, Last), earliest_face_start(P, Start), not person_with_face_covering_at_door(P), face_covering_gap_frames(Gap), @now - Last < Gap.
#temp prolonged_face_covering_at_door(P) :- face_sequence(P, Start, _), person_with_face_covering_at_door(P), prolonged_face_covering_frames(Duration), @now - Start >= Duration - 1.

% Identify the thief.
#temp thief_evidence(P) :- prolonged_posture_at_door(P).
#temp thief_evidence(P) :- prolonged_face_covering_at_door(P).
#temp thief_evidence(P) :- kicking_at_door(P).
% Remember the ID until the end of the video, even when it is not detected.
known_thief(P) :- thief_evidence(P).
known_thief(P) :- known_thief(P) at least 1 in {1}.
#temp previously_identified_thief(P) :- known_thief(P) at least 1 in {1}, object(P, person, _, _).
#temp thief(P) :- thief_evidence(P).
#temp thief(P) :- previously_identified_thief(P).

% Anomalies:
% For prolonged evidence, use the start of the sequence; otherwise use @now.
#temp anomaly(P, thief, Start, @now) :- prolonged_posture_at_door(P), posture_sequence(P, Start, _).
#temp anomaly(P, thief, Start, @now) :- prolonged_face_covering_at_door(P), face_sequence(P, Start, _).
#temp anomaly(P, thief, @now) :- kicking_at_door(P).
#temp anomaly(P, thief, @now) :- previously_identified_thief(P), not thief_evidence(P).
#temp anomaly_reason(P, thief, prolonged_posture) :- thief(P), prolonged_posture_at_door(P).
#temp anomaly_reason(P, thief, unknown_posture_at_door) :- thief(P), prolonged_posture_at_door(P), unknown_posture_at_door(P).
#temp anomaly_reason(P, thief, prolonged_face_covering) :- thief(P), prolonged_face_covering_at_door(P).
#temp anomaly_reason(P, thief, kicking_at_door) :- thief(P), kicking_at_door(P).
#temp anomaly_reason(P, thief, known_thief) :- thief(P), previously_identified_thief(P), not thief_evidence(P).

% Candidate anomalies:
candidate_description(unknown_posture, "A person at the entrance has an unknown posture").
#temp unknown_posture_at_door(P) :- person_at_entrance(P, _), has_posture(P, unknown).
#temp unknown_posture_at_door(P) :- person_at_entrance(P, _), not has_posture(P, upright), not has_posture(P, leaning_forward), not has_posture(P, lying), not has_posture(P, crouched), not has_posture(P, unknown).
#temp candidate_anomaly(P, unknown_posture, @now) :- unknown_posture_at_door(P), not prolonged_posture_at_door(P), candidate_description(unknown_posture, _).
#temp candidate_reason(P, unknown_posture, unknown_posture_at_door) :- candidate_anomaly(P, unknown_posture, @now).
#temp candidate_context(Type, Description) :- candidate_anomaly(_, Type, _), candidate_description(Type, Description).
