% Un'area è descritta dai bordi orientati del suo poligono. Bounding box e
% coordinate del poligono usano la stessa scala intera.
#temp box_center(O, X, Y) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2, X = X1 + X2, Y = Y1 + Y2.
#temp box_x_boundary(O, X1) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_x_boundary(O, X2) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_y_boundary(O, Y1) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_y_boundary(O, Y2) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.

#temp in_area(A, O) :- area_edge(A, _, X, Y, _, _), object_bbox(O, X1, Y1, X2, Y2), X1 < X, X < X2, Y1 < Y, Y < Y2.

% Un bordo che inizia sul perimetro della bounding box può entrare nel suo interno.
#temp directed_edge(A, E, 0, X1, Y1, X2, Y2) :- area_edge(A, E, X1, Y1, X2, Y2).
#temp directed_edge(A, E, 1, X2, Y2, X1, Y1) :- area_edge(A, E, X1, Y1, X2, Y2).
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, X, _, _, _), object_bbox(O, L, _, R, _), L < X, X < R.
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, L, _, X2, _), object_bbox(O, L, _, R, _), L < R, L < X2.
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, R, _, X2, _), object_bbox(O, L, _, R, _), L < R, X2 < R.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, Y, _, _), object_bbox(O, _, T, _, B), T < Y, Y < B.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, T, _, Y2), object_bbox(O, _, T, _, B), T < B, T < Y2.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, B, _, Y2), object_bbox(O, _, T, _, B), T < B, Y2 < B.
#temp in_area(A, O) :- enters_x(A, O, E, D), enters_y(A, O, E, D).

% Ray casting pari/dispari per il centro della bounding box, con estremi dei bordi semaperti.
#temp center_crossing(A, O, E) :- box_center(O, X, Y), area_edge(A, E, X1, Y1, X2, Y2), 2*Y1 <= Y, Y < 2*Y2, (X2-X1)*(Y-2*Y1) > (X-2*X1)*(Y2-Y1).
#temp center_crossing(A, O, E) :- box_center(O, X, Y), area_edge(A, E, X1, Y1, X2, Y2), 2*Y2 <= Y, Y < 2*Y1, (X1-X2)*(Y-2*Y2) > (X-2*X2)*(Y1-Y2).
#temp center_crossing_count(A, O, N) :- area(A, _), box_center(O, _, _), N = #count { E : center_crossing(A, O, E) }.
#temp center_crossing_parity(A, O, R) :- center_crossing_count(A, O, N), R = N \ 2.
#temp in_area(A, O) :- center_crossing_parity(A, O, 1).

% Il centro può anche trovarsi esattamente su un bordo del poligono.
#temp in_area(A, O) :- box_center(O, X, Y), area_edge(A, _, X1, Y1, X2, Y2), (X2-X1)*(Y-2*Y1) = (Y2-Y1)*(X-2*X1), 2*X1 <= X, X <= 2*X2, 2*Y1 <= Y, Y <= 2*Y2.
#temp in_area(A, O) :- box_center(O, X, Y), area_edge(A, _, X1, Y1, X2, Y2), (X2-X1)*(Y-2*Y1) = (Y2-Y1)*(X-2*X1), 2*X2 <= X, X <= 2*X1, 2*Y2 <= Y, Y <= 2*Y1.
#temp in_area(A, O) :- box_center(O, X, Y), area_edge(A, _, X1, Y1, X2, Y2), (X2-X1)*(Y-2*Y1) = (Y2-Y1)*(X-2*X1), 2*X1 <= X, X <= 2*X2, 2*Y2 <= Y, Y <= 2*Y1.
#temp in_area(A, O) :- box_center(O, X, Y), area_edge(A, _, X1, Y1, X2, Y2), (X2-X1)*(Y-2*Y1) = (Y2-Y1)*(X-2*X1), 2*X2 <= X, X <= 2*X1, 2*Y1 <= Y, Y <= 2*Y2.

#temp x_edge(A, E, X1, Y1, X2, Y2) :- area_edge(A, E, X1, Y1, X2, Y2), X1 < X2.
#temp x_edge(A, E, X2, Y2, X1, Y1) :- area_edge(A, E, X1, Y1, X2, Y2), X2 < X1.
#temp y_edge(A, E, X1, Y1, X2, Y2) :- area_edge(A, E, X1, Y1, X2, Y2), Y1 < Y2.
#temp y_edge(A, E, X2, Y2, X1, Y1) :- area_edge(A, E, X1, Y1, X2, Y2), Y2 < Y1.
#temp in_area(A, O) :- x_edge(A, _, X1, Y1, X2, Y2), box_x_boundary(O, X), object_bbox(O, _, B1, _, B2), X1 < X, X < X2, V = (Y1-B1)*(X2-X1)+(Y2-Y1)*(X-X1), 0 < V, V < (B2-B1)*(X2-X1).
#temp in_area(A, O) :- y_edge(A, _, X1, Y1, X2, Y2), box_y_boundary(O, Y), object_bbox(O, B1, _, B2, _), Y1 < Y, Y < Y2, V = (X1-B1)*(Y2-Y1)+(X2-X1)*(Y-Y1), 0 < V, V < (B2-B1)*(Y2-Y1).



% =========================
% Conoscenza statica
% =========================

vehicle(car). vehicle(truck). vehicle(motorcycle). vehicle(bus).

% Un oggetto è un veicolo se la classe rilevata appartiene
% all'insieme delle classi dei veicoli.
#temp is_vehicle(ID) :- object(ID, Class, _, _), vehicle(Class).

vehicle_in_traffic_lane(ID, LaneID) :- is_vehicle(ID), in_area(LaneID, ID), area(LaneID, traffic_lane).

% Una transizione di corsia si verifica quando un veicolo è stato osservato
% in una corsia nel passato recente e attualmente è osservato in una corsia diversa.
%
% L'insieme {1, 2} verifica gli ultimi due frame precedenti,
% invece del solo frame immediatamente precedente, perché il rilevamento
% degli oggetti può essere rumoroso e il veicolo potrebbe non essere stato rilevato
% nel frame precedente.
#temp lane_transition(ID) :- vehicle_in_traffic_lane(ID, FromLane) at least 1 in {1, 2}, vehicle_in_traffic_lane(ID, ToLane), FromLane != ToLane.

#temp candidate_anomaly(ID, u_turn, "A vehicle may be performing a u-turn", Start, End) :- lane_transition(ID), Start = @now - 10, End = @now + 10.
#temp candidate_reason(ID, u_turn, lane_transition) :- lane_transition(ID), candidate_anomaly(ID, u_turn, _, _, _).