"""A small progress bar, so SAHI does not need tqdm."""

import contextlib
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
    done = shown = 0

    def show(end: str = "") -> None:
        # a video can report a wrong frame count, then only the count is shown
        count = f"{100 * done // total}% {done}/{total}" if total and 0 < total >= done else str(done)
        # print() output written before the bar comes out first, also in notebooks
        with contextlib.suppress(AttributeError, OSError, ValueError):  # stdout can be closed or missing
            sys.stdout.flush()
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
                last_shown, shown = time.perf_counter(), done
    finally:
        if shown == done:
            sys.stderr.write("\n")
        else:
            show("\n")


def write(message: str) -> None:
    """Print a message on its own line while a progress bar is shown.

    The message goes to stderr like the bar, so a notebook keeps both in one output and replaces the bar line.
    """
    sys.stderr.write(f"\r\033[K{message}\n")
    sys.stderr.flush()
