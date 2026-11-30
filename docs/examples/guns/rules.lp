% L'anomalia rappresenta una configurazione compatibile con il puntamento:
% basta un frame, ma non si deduce che sia stato esploso un colpo.
#temp anomaly(ID, aiming, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_held_perpendicular(ID, _, _).
#temp anomaly(ID, aiming, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_both_arms_perpendicular(ID, _).
#temp anomaly_reason(ID, aiming, firearm_held_perpendicular_to_torso) :- anomaly(ID, aiming, @now), firearm_held_perpendicular(ID, _, _).
#temp anomaly_reason(ID, aiming, both_arms_perpendicular_to_torso) :- anomaly(ID, aiming, @now), firearm_both_arms_perpendicular(ID, _).

% Se l'associazione dell'arma al braccio è incerta, si segnala solo un candidato.
candidate_description(possible_firearm_use, "A firearm was detected but its association with an arm is uncertain").
#temp candidate_anomaly(ID, possible_firearm_use, @now) :- threat_object(ID), object(ID, Class, _, _), firearm_class(Class), firearm_arm_unresolved(ID), not anomaly(ID, aiming, @now).
#temp candidate_reason(ID, possible_firearm_use, firearm_arm_unresolved) :- candidate_anomaly(ID, possible_firearm_use, @now).
#temp candidate_context(Type, Description) :- candidate_anomaly(_, Type, _), candidate_description(Type, Description).
