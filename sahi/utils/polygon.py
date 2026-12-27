"""Geometry for COCO polygons: cleaning, bounds, exact areas and clipping to a box.

A shape is a list of flat COCO polygons, ``[[x1, y1, x2, y2, ...], ...]``. Polygons are read with the even-odd rule that
sahi also uses to fill masks: a polygon inside another one is a hole, and so is the part where a polygon covers itself.
"""

from collections.abc import Sequence
from itertools import chain

import numpy as np

Point = tuple[float, float]


def _has_area(points: list[Point]) -> bool:
    """Return whether the points do not all lie on one line. Stops at the first point that is off the line."""
    if len(points) < 3:
        return False
    x, y = points[0]
    dx = dy = 0.0
    for px, py in points:
        if dx == dy == 0:
            dx, dy = px - x, py - y
        elif dx * (py - y) != dy * (px - x):
            return True
    return False


def clean_polygons(segmentation: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the polygons with float coords, without a repeated last point and without points and lines."""
    polygons = []
    for polygon in segmentation:
        coords = list(map(float, polygon[: len(polygon) // 2 * 2]))
        while len(coords) > 2 and coords[:2] == coords[-2:]:
            del coords[-2:]
        if _has_area(list(zip(coords[::2], coords[1::2]))):
            polygons.append(coords)
    return polygons


def polygon_bounds(polygons: list[list[float]]) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) of a shape that has at least one polygon."""
    return (
        min(min(polygon[::2]) for polygon in polygons),
        min(min(polygon[1::2]) for polygon in polygons),
        max(max(polygon[::2]) for polygon in polygons),
        max(max(polygon[1::2]) for polygon in polygons),
    )


def polygon_areas(shapes: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Return the exact even-odd area of each shape. Many shapes in one call are faster than one at a time."""
    areas = np.zeros(len(shapes))
    group: list[int] = []
    size = 0
    for index, shape in enumerate(shapes):
        group.append(index)
        size += sum(map(len, shape))
        # small groups keep the arrays in the CPU cache
        if size > 8192 or index == len(shapes) - 1:
            if size:
                areas[group] = _group_areas([shapes[i] for i in group])
            group, size = [], 0
    return areas


def _group_areas(shapes: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Cut every shape into horizontal bands at its points and add up the trapezoids.

    Inside a band the edges do not end, so sorted from left to right they enclose trapezoids in pairs. A shape with
    edges that cross inside a band is measured again with one more cut at each crossing.
    """
    owners = [index for index, shape in enumerate(shapes) for _ in shape]
    polygons = [polygon for shape in shapes for polygon in shape]
    sizes = np.array([len(polygon) // 2 for polygon in polygons])
    points = np.fromiter(chain.from_iterable(polygons), dtype=np.float64, count=2 * int(sizes.sum())).reshape(-1, 2)
    x, y = points.T
    owner = np.repeat(owners, sizes)
    following = np.arange(1, len(x) + 1)
    last = np.cumsum(sizes) - 1
    following[last] = last - sizes + 1
    tolerance = 1e-9 * max(1.0, float(np.abs(points).max()))

    areas = np.zeros(len(shapes))
    cut_y, cut_owner = y, owner
    while True:
        # number the distinct heights of every shape, in order
        order = np.lexsort((cut_y, cut_owner))
        heights, height_owner = cut_y[order], cut_owner[order]
        is_new = np.ones(len(order), dtype=bool)
        is_new[1:] = (heights[1:] != heights[:-1]) | (height_owner[1:] != height_owner[:-1])
        level = np.empty(len(order), dtype=np.intp)
        level[order] = np.cumsum(is_new) - 1
        heights = heights[is_new]

        # repeat each edge for the bands it passes through
        start = level[: len(x)]
        end = start[following]
        count = np.abs(end - start)
        edge = np.repeat(np.arange(len(x)), count)
        band = np.arange(len(edge)) - np.repeat(np.cumsum(count) - count, count) + np.minimum(start, end)[edge]
        bottom, height = heights[band], (heights[1:] - heights[:-1])[band]
        slope = np.zeros(len(x))
        np.divide(x[following] - x, y[following] - y, out=slope, where=count > 0)
        x_bottom = x[edge] + (bottom - y[edge]) * slope[edge]
        x_top = x_bottom + height * slope[edge]
        x_sum = x_bottom + x_top

        order = np.lexsort((x_sum, band))
        # every band holds an even number of edges, so the signs alternate over the whole array
        area = (x_sum * height / 2)[order]
        area[::2] *= -1
        band_owner = owner[edge[order]]

        gap_bottom, gap_top = np.diff(x_bottom[order]), np.diff(x_top[order])
        is_crossing = (np.minimum(gap_bottom, gap_top) < -tolerance) & (np.maximum(gap_bottom, gap_top) > tolerance)
        is_crossing &= band[order[1:]] == band[order[:-1]]
        index = np.flatnonzero(is_crossing)
        low, tall = bottom[order[index]], height[order[index]]
        new_y = low + tall * gap_bottom[index] / (gap_bottom - gap_top)[index]
        is_inside = (new_y > low) & (new_y < low + tall)

        again = np.zeros(len(shapes), dtype=bool)
        again[band_owner[index[is_inside]]] = True
        measured = np.bincount(band_owner, weights=area, minlength=len(shapes))
        areas = np.where(again, areas, areas + measured)
        if not again.any():
            return areas
        cut_y = np.concatenate([cut_y[len(x) :], new_y[is_inside]])
        cut_owner = np.concatenate([cut_owner[len(x) :], band_owner[index[is_inside]]])
        keep = again[owner]
        following = (np.cumsum(keep) - 1)[following[keep]]
        x, y, owner = x[keep], y[keep], owner[keep]
        keep = again[cut_owner]
        cut_y, cut_owner = np.concatenate([y, cut_y[keep]]), np.concatenate([owner, cut_owner[keep]])


def _clip_side(rings: list[list[Point]], axis: int, limit: float, sign: int) -> list[list[Point]]:
    """Keep the part of the rings where ``sign * (coordinate - limit)`` is positive."""

    def crossing(a: Point, b: Point) -> Point:
        other = a[1 - axis] + (b[1 - axis] - a[1 - axis]) * (limit - a[axis]) / (b[axis] - a[axis])
        return (limit, other) if axis == 0 else (other, limit)

    kept: list[list[Point]] = []
    chains: list[list[Point]] = []  # the pieces inside, each from one crossing to the next
    for ring in rings:
        inside = [sign * (point[axis] - limit) > 0 for point in ring]
        if all(inside):
            kept.append(ring)
        elif any(inside):
            first = next(i for i in range(len(ring)) if inside[i] and not inside[i - 1])
            for i in chain(range(first, len(ring)), range(first)):
                if inside[i]:
                    if not inside[i - 1]:
                        chains.append([crossing(ring[i - 1], ring[i])])
                    chains[-1].append(ring[i])
                elif inside[i - 1]:
                    chains[-1].append(crossing(ring[i - 1], ring[i]))

    # along the cut the shape lies between the 1st and 2nd crossing, the 3rd and 4th, and so on
    ends = [(chains[i][-at_end][1 - axis], i, at_end) for i in range(len(chains)) for at_end in (0, 1)]
    ends.sort()
    partner = {}
    for (_, i, at_end), (_, j, other_end) in zip(ends[::2], ends[1::2]):
        partner[i, at_end], partner[j, other_end] = (j, other_end), (i, at_end)
    unused = set(range(len(chains)))
    while unused:
        first = min(unused)
        i, enter = first, 0
        ring = []
        while i in unused:
            unused.remove(i)
            ring += reversed(chains[i]) if enter else chains[i]
            i, enter = partner[i, 1 - enter]
        kept.append(ring)
    return kept


def clip_polygons(polygons: list[list[float]], box: Sequence[float]) -> list[list[float]]:
    """Return the part of a shape inside the box [xmin, ymin, xmax, ymax]. Separate parts become separate polygons."""
    if not polygons:
        return []
    xmin, ymin, xmax, ymax = polygon_bounds(polygons)
    sides = [
        (0, box[0], 1, xmin >= box[0]),
        (1, box[1], 1, ymin >= box[1]),
        (0, box[2], -1, xmax <= box[2]),
        (1, box[3], -1, ymax <= box[3]),
    ]
    if all(fits for *_, fits in sides):
        return polygons
    rings = [list(zip(polygon[::2], polygon[1::2])) for polygon in polygons]
    for axis, limit, sign, fits in sides:
        if not fits:
            rings = _clip_side(rings, axis, float(limit), sign)
    clipped = []
    for ring in rings:
        points = [point for i, point in enumerate(ring) if point != ring[i - 1]]
        if _has_area(points):
            clipped.append(list(chain.from_iterable(points)))
    return clipped
