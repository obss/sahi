"""A small progress bar, so SAHI does not need tqdm."""

import sys
import time
from collections.abc import Iterable, Iterator, Sized
from typing import TypeVar

T = TypeVar("T")


def progress(iterable: Iterable[T], desc: str = "", total: int | None = None) -> Iterator[T]:
    """Yield the items of ``iterable`` and show on stderr how many are done.

    Args:
        iterable: The items to go through.
        desc: Text shown before the count.
        total: Number of items, taken from ``len(iterable)`` when not given.
    """
    if total is None and isinstance(iterable, Sized):
        total = len(iterable)
    label = f"{desc}: " if desc else ""
    start = last_shown = time.perf_counter()
    done = 0

    def show(end: str = "") -> None:
        count = f"{100 * done // total}% {done}/{total}" if total else str(done)
        sys.stderr.write(f"\r{label}{count} [{time.perf_counter() - start:.1f}s]{end}")
        sys.stderr.flush()

    show()
    try:
        for item in iterable:
            yield item
            done += 1
            # redraw at most 10 times a second so fast loops are not slowed down
            if time.perf_counter() - last_shown >= 0.1:
                show()
                last_shown = time.perf_counter()
    finally:
        show("\n")
