firearms_only.
firearm_min_confidence_percent(10).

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
