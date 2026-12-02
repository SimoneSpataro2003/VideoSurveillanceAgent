% An area is described by the directed edges of its polygon. Bounding box and
% polygon coordinates use the same integer scale.
#temp box_center(O, X, Y) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2, X = X1 + X2, Y = Y1 + Y2.
#temp box_x_boundary(O, X1) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_x_boundary(O, X2) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_y_boundary(O, Y1) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.
#temp box_y_boundary(O, Y2) :- object_bbox(O, X1, Y1, X2, Y2), X1 < X2, Y1 < Y2.

#temp in_area(A, O) :- area_edge(A, _, X, Y, _, _), object_bbox(O, X1, Y1, X2, Y2), X1 < X, X < X2, Y1 < Y, Y < Y2.

% An edge that starts on the bounding box boundary can enter the box.
#temp directed_edge(A, E, 0, X1, Y1, X2, Y2) :- area_edge(A, E, X1, Y1, X2, Y2).
#temp directed_edge(A, E, 1, X2, Y2, X1, Y1) :- area_edge(A, E, X1, Y1, X2, Y2).
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, X, _, _, _), object_bbox(O, L, _, R, _), L < X, X < R.
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, L, _, X2, _), object_bbox(O, L, _, R, _), L < R, L < X2.
#temp enters_x(A, O, E, D) :- directed_edge(A, E, D, R, _, X2, _), object_bbox(O, L, _, R, _), L < R, X2 < R.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, Y, _, _), object_bbox(O, _, T, _, B), T < Y, Y < B.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, T, _, Y2), object_bbox(O, _, T, _, B), T < B, T < Y2.
#temp enters_y(A, O, E, D) :- directed_edge(A, E, D, _, B, _, Y2), object_bbox(O, _, T, _, B), T < B, Y2 < B.
#temp in_area(A, O) :- enters_x(A, O, E, D), enters_y(A, O, E, D).

% Use odd/even ray casting for the box center, with half-open edge endpoints.
#temp center_crossing(A, O, E) :- box_center(O, X, Y), area_edge(A, E, X1, Y1, X2, Y2), 2*Y1 <= Y, Y < 2*Y2, (X2-X1)*(Y-2*Y1) > (X-2*X1)*(Y2-Y1).
#temp center_crossing(A, O, E) :- box_center(O, X, Y), area_edge(A, E, X1, Y1, X2, Y2), 2*Y2 <= Y, Y < 2*Y1, (X1-X2)*(Y-2*Y2) > (X-2*X2)*(Y1-Y2).
#temp center_crossing_count(A, O, N) :- area(A, _), box_center(O, _, _), N = #count { E : center_crossing(A, O, E) }.
#temp center_crossing_parity(A, O, R) :- center_crossing_count(A, O, N), R = N \ 2.
#temp in_area(A, O) :- center_crossing_parity(A, O, 1).

% The center can also be exactly on a polygon edge.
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
% Jaywalking example
% =========================
%
% This is a simple example of jaywalking detection.
% The legal definition can change by country or local law.
% In this example, jaywalking means that a pedestrian crosses or stays
% in a traffic lane outside a crosswalk.
%


% =========================
% Area membership
% =========================

% Note: the current example has no crosswalk area, but the model keeps it
% to show how to represent overlapping areas with different meanings.
% For example, a crosswalk can overlap a lane, and the reasoning layer
% can tell a pedestrian in the crosswalk from one outside it.
#temp in_crosswalk(ObjectID) :- in_area(AreaID, ObjectID), area(AreaID, crosswalk).
#temp in_traffic_lane(ObjectID) :- in_area(AreaID, ObjectID), area(AreaID, traffic_lane).

% =========================
% Jaywalking condition
% =========================

#temp pedestrian(ID) :- object(ID, person, _, _).
#temp pedestrian_outside_crosswalk(ID) :- pedestrian(ID), in_traffic_lane(ID), not in_crosswalk(ID).
#temp anomaly(ID, jaywalking, @now) :- pedestrian_outside_crosswalk(ID).
#temp anomaly_reason(ID, jaywalking, pedestrian_outside_crosswalk) :- anomaly(ID, jaywalking, @now), pedestrian_outside_crosswalk(ID).