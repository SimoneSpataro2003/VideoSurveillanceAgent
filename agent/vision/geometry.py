from __future__ import annotations

from typing import Sequence, TypeVar

from shapely.geometry import Polygon, box


PersonId = TypeVar("PersonId", bound=int | str)


def boxes_intersect(first: tuple[float, float, float, float] | list[float], second: tuple[float, float, float, float] | list[float]) -> bool:
    first_x1, first_y1, first_x2, first_y2 = first
    second_x1, second_y1, second_x2, second_y2 = second
    # Il solo contatto tra bordi non costituisce un'intersezione di area positiva.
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


def firearm_boxes_duplicate(first: Sequence[float], second: Sequence[float]) -> bool:
    intersection = max(min(first[2], second[2]) - max(first[0], second[0]), 0.0) * max(
        min(first[3], second[3]) - max(first[1], second[1]), 0.0
    )
    first_area = max(first[2] - first[0], 0.0) * max(first[3] - first[1], 0.0)
    second_area = max(second[2] - second[0], 0.0) * max(second[3] - second[1], 0.0)
    union = first_area + second_area - intersection
    smaller_area = min(first_area, second_area)
    # La copertura del box più piccolo riconosce duplicati anche quando
    # una classe più generica produce un box molto più grande.
    return (
        (union > 0 and intersection / union >= 0.5)
        or (smaller_area > 0 and intersection / smaller_area >= 0.8)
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


def associate_face_covering(
    covering_xyxy: Sequence[float],
    person_boxes: Sequence[tuple[PersonId, Sequence[float]]],
) -> PersonId | None:
    covering_center_x = (covering_xyxy[0] + covering_xyxy[2]) / 2.0
    covering_center_y = (covering_xyxy[1] + covering_xyxy[3]) / 2.0
    matches: list[tuple[float, PersonId]] = []
    # La testa è stimata dalla parte superiore del box: è un'associazione
    # geometrica approssimata, non una verifica visiva del volto coperto.
    for person_id, person_xyxy in person_boxes:
        person_x1, person_y1, person_x2, person_y2 = person_xyxy
        person_width = max(person_x2 - person_x1, 1.0)
        person_height = max(person_y2 - person_y1, 1.0)
        if (
            person_x1 - 0.1 * person_width <= covering_center_x <= person_x2 + 0.1 * person_width
            and person_y1 - 0.05 * person_height <= covering_center_y <= person_y1 + 0.4 * person_height
        ):
            normalized_x = (covering_center_x - (person_x1 + person_x2) / 2.0) / person_width
            normalized_y = (covering_center_y - (person_y1 + 0.2 * person_height)) / person_height
            matches.append((normalized_x**2 + normalized_y**2, person_id))
    if not matches:
        return None

    # A parità di distanza, il tipo e l'ID garantiscono una scelta deterministica.
    closest = min(
        matches,
        key=lambda match: (match[0], isinstance(match[1], str), match[1]),
    )
    return closest[1]
