from __future__ import annotations

from shapely.geometry import Polygon, box


def boxes_intersect(first: tuple[float, float, float, float] | list[float], second: tuple[float, float, float, float] | list[float]) -> bool:
    first_x1, first_y1, first_x2, first_y2 = first
    second_x1, second_y1, second_x2, second_y2 = second
    return (
        first_x1 < first_x2
        and first_y1 < first_y2
        and second_x1 < second_x2
        and second_y1 < second_y2
        and first_x1 < second_x2
        and second_x1 < first_x2
        and first_y1 < second_y2
        and second_y1 < first_y2
    )


def box_overlaps_area(area: Polygon, xyxy: tuple[float, float, float, float] | list[float]) -> bool:
    x1, y1, x2, y2 = xyxy
    if x1 >= x2 or y1 >= y2:
        return False
    return area.intersection(box(x1, y1, x2, y2)).area > 0


def point_in_box(point: tuple[float, float], xyxy: tuple[float, float, float, float] | list[float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = xyxy
    return x1 <= x <= x2 and y1 <= y <= y2
