% The anomaly represents a position compatible with aiming:
% one frame is enough, but it does not prove that a shot was fired.
#temp anomaly(ID, aiming, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_held_perpendicular(ID, _, _).
#temp anomaly(ID, aiming, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_both_arms_perpendicular(ID, _).
#temp anomaly_reason(ID, aiming, firearm_arm_perpendicular) :- anomaly(ID, aiming, @now), firearm_held_perpendicular(ID, _, _).
#temp anomaly_reason(ID, aiming, both_arms_perpendicular) :- anomaly(ID, aiming, @now), firearm_both_arms_perpendicular(ID, _).

% If the link between the weapon and the arm is uncertain, report only a candidate.
candidate_description(possible_firearm_use, "A firearm was detected but its association with an arm is uncertain").
#temp candidate_anomaly(ID, possible_firearm_use, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_arm_unresolved(ID), not anomaly(ID, aiming, @now).
#temp candidate_reason(ID, possible_firearm_use, firearm_arm_unresolved) :- candidate_anomaly(ID, possible_firearm_use, @now).
#temp candidate_context(Type, Description) :- candidate_anomaly(_, Type, _), candidate_description(Type, Description).
