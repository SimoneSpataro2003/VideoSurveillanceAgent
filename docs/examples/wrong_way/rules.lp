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

allowed_direction(area0, south). 
allowed_direction(area1, north).

vehicle(car). vehicle(truck). vehicle(motorcycle). vehicle(bus).

% =========================
% Rilevamento dei veicoli
% =========================
#temp is_vehicle(ID) :- object(ID, Class, _, _), vehicle(Class).
#temp vehicle_in_area(ID, AreaID) :- is_vehicle(ID), in_area(AreaID, ID).

% =========================
% Stima del movimento
% =========================

% Calcola lo spostamento verticale di un veicolo confrontando
% la sua coordinata Y attuale con una coordinata Y precedente osservata
% nell'ultimo intervallo temporale.
#temp delta_y(ID, DY) :- object(ID, Class, _, Y1) at least 1 in {1}, object(ID, Class, _, Y2), vehicle(Class), DY = Y2 - Y1.

#temp direction(ID, north) :- delta_y(ID, DY), DY < 0.
#temp direction(ID, south) :- delta_y(ID, DY), DY > 0.

% Guida contromano
#temp wrong_way_direction(ID) :- vehicle_in_area(ID, AreaID), direction(ID, Dir), allowed_direction(AreaID, AllowedDir), Dir != AllowedDir.
anomaly(ID, wrong_way, @now) :- wrong_way_direction(ID).
#temp anomaly_reason(ID, wrong_way, wrong_way_direction) :- anomaly(ID, wrong_way, @now), wrong_way_direction(ID).
