"""Compatibility utilities for version handling."""

from collections.abc import Sequence


def fix_shift_amount_list(shift_amount_list: Sequence | None) -> list[list[int | float]]:
    """Ensure shift_amount_list is in the expected nested list format.

    Compatibility for sahi v0.8.15 and earlier versions.
    """
    if shift_amount_list is None:
        return [[0, 0]]
    if shift_amount_list and isinstance(shift_amount_list[0], (int, float)):
        return [list(shift_amount_list)]
    return list(shift_amount_list)


def fix_full_shape_list(full_shape_list: Sequence | None) -> list[list[int | float]] | None:
    """Ensure full_shape_list is in the expected nested list format.

    Compatibility for sahi v0.8.15 and earlier versions.
    """
    if full_shape_list is None:
        return None
    if full_shape_list and isinstance(full_shape_list[0], (int, float)):
        return [list(full_shape_list)]
    return list(full_shape_list)
