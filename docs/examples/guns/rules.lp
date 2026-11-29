% Le impostazioni di percezione sono configurate separatamente in perception.json.

firearm_class(gun).
firearm_class(firearm).
specific_firearm_class(pistol).
specific_firearm_class(handgun).
specific_firearm_class(revolver).
specific_firearm_class(shotgun).
specific_firearm_class(rifle).

firearm_class(Class) :- specific_firearm_class(Class).

anomaly(ID, shooting, @now) :-
    threat_object(ID),
    object(ID, Class, _, _),
    firearm_class(Class).

#temp anomaly_reason(ID, shooting, firearm_class) :- anomaly(ID, shooting, @now).
