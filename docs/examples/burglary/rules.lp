% =========================================================
% Burglary scenario (DP-SR / ASP)
% Perception detects ONLY the classes declared in this file.
% =========================================================

% --- Detectable vocabulary ---------------------------------

% Door types used to locate the entrance area (first frame; Gemini only as fallback).
door_class(door).
door_class(entrance).
door_class(front_door).
door_class(doorway).

% Masks that cover the face.
face_covering_class(mask).
face_covering_class(face_mask).
face_covering_class(balaclava).
face_covering_class(ski_mask).
face_covering_person_prompt("person wearing a mask", mask).
face_covering_person_prompt("person wearing a face mask", face_mask).
face_covering_person_prompt("person wearing a balaclava", balaclava).
face_covering_person_prompt("person wearing a ski mask", ski_mask).

% Suspicious tools. Bags are intentionally not handled in this scenario.
suspicious_tool_class(crowbar).
suspicious_tool_class(knife).
suspicious_tool_class(hammer).
suspicious_tool_class(screwdriver).
suspicious_tool_class(bolt_cutter).
suspicious_tool_class(pipe).
suspicious_tool_class(metal_pipe).
suspicious_tool_class(tube).
suspicious_tool_class(iron_bar).
suspicious_tool_class(metal_rod).
suspicious_tool_class(pry_bar).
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

% Postures estimated by YOLO-Pose that count as suspicious.
% Torso tilt of at least 25 degrees is leaning_forward or lying.
suspicious_posture_class(leaning_forward).
suspicious_posture_class(lying).
suspicious_posture_class(crouched).

% --- Evidence ----------------------------------------------

% Positive-area overlap between the person's and entrance's bounding boxes.
#temp person_at_door(P) :- object(P, person, _, _), person_bbox(P, PX1, PY1, PX2, PY2), door_bbox(A, DX1, DY1, DX2, DY2), PX1 < DX2, DX1 < PX2, PY1 < DY2, DY1 < PY2.

#temp suspicious_tool(T) :- threat_object(T), object(T, Class, _, _), suspicious_tool_class(Class).

% A suspicious tool inside the door bounding box and inside the person bounding box.
#temp tool_at_door(T) :- suspicious_tool(T), in_area(A, T), area(A, entrance_zone).
#temp person_with_tool_at_door(P) :- person_at_door(P), person_tool_overlap(P, T), tool_at_door(T).

% A person at the door with a suspicious posture.
#temp suspicious_posture_at_door(P) :- person_at_door(P), has_posture(P, Posture), suspicious_posture_class(Posture).

% --- Thief identification ----------------------------------

% Evidence 1: a suspicious tool shared by the person and the door.
#temp thief_evidence(P) :- person_with_tool_at_door(P).

% Evidence 2: a suspicious posture at the door is enough on its own.
#temp thief_evidence(P) :- suspicious_posture_at_door(P).

% Evidence 3: a person wearing a mask at the door.
#temp thief_evidence(P) :- person_at_door(P), wearing_face_covering(P, Class), face_covering_class(Class).

% Once identified, a person stays the thief for the rest of the video.
thief(P) :- thief_evidence(P).
thief(P) :- thief(P) at least 1 in {1}.

anomaly(P, break_in_attempt, @now) :- thief(P).

% Unknown posture at the entrance is a potential anomaly, not proof of theft.
#temp candidate_anomaly(P, unknown_posture, "Person at entrance has an unknown posture", @now) :- person_at_door(P), has_posture(P, unknown).
