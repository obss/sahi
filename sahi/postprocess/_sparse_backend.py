"""Sparse postprocessing path for large prediction counts.

The greedy loops only need ``metric >= threshold``, never the metric itself, so
this module skips the dense ``N x N`` matrix and builds the thresholded
adjacency directly from the pairs of boxes that intersect. The adjacency is CSR: row ``i`` is
``indices[indptr[i]:indptr[i + 1]]``, sorted ascending.

Storing every pair is only a saving while boxes are spread out. Boxes piled on
top of each other intersect nearly everything, so the pair count approaches
``N ^ 2`` and the CSR gets as expensive as the matrix it replaced. The loops
read one row at a time, so ``MatchQuery`` answers rows from sorted boxes on demand
instead, which holds peak memory at ``O(N + max_degree)`` whatever the layout.
Each loop also hands boxes back to the query as it finishes with them, so a
crowded input shrinks the list it is searching as it goes.
"""

from collections.abc import Iterator

import numpy as np

# Below this many boxes the dense path wins: finding the pairs costs more than
# the N x N matrix it saves.
SPARSE_MIN_BOXES = 1000

# NMM reads a row for every box, not just for the survivors, so answering its
# rows from a stored pair list is worth the memory while boxes have few
# neighbours. Past this many the list costs more to build than the queries it
# saves, and keeps growing with the square of the crowding. The measured
# crossover barely moves with N, so it is a degree and not a pair budget.
NMM_MAX_DEGREE = 40.0

# NMS and greedy NMM only ever read rows of boxes that survived, so they settle
# far fewer rows than NMM and the stored list keeps paying off much longer. Both
# measure the same crossover, around degree 175; staying under it keeps the pair
# list bounded on the crowded inputs streaming exists to protect.
SURVIVOR_MAX_DEGREE = 150.0

# Pairs are read in parts of about this many candidates, which bounds the memory
# on crowded boxes.
PAIR_CHUNK = 1_000_000


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide where the denominator is positive, yielding zero elsewhere.

    Degenerate boxes have zero area, so the denominator can be zero. Masking the
    division rather than the result keeps numpy from evaluating ``0 / 0`` and
    warning about it.
    """
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(
            np.broadcast(numerator, denominator).shape,
            dtype=np.result_type(numerator, denominator, np.float32),
        ),
        where=denominator > 0,
    )


def _overlap_metric(
    boxes: np.ndarray, areas: np.ndarray, left: int | np.ndarray, right: np.ndarray, match_metric: str
) -> np.ndarray:
    """Overlap of each ``left`` box against the ``right`` box paired with it.

    ``left`` may be a single index, which broadcasts against ``right``. Holding the
    IOU and IOS rule in one place keeps a row read on demand and a stored pair from
    drifting apart.
    """
    inter_x1 = np.maximum(boxes[left, 0], boxes[right, 0])
    inter_y1 = np.maximum(boxes[left, 1], boxes[right, 1])
    inter_x2 = np.minimum(boxes[left, 2], boxes[right, 2])
    inter_y2 = np.minimum(boxes[left, 3], boxes[right, 3])
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)

    if match_metric == "IOU":
        denom = areas[left] + areas[right] - inter
    else:  # IOS
        denom = np.minimum(areas[left], areas[right])
    return _safe_ratio(inter, denom)


def _dominates(left: int | np.ndarray, right: np.ndarray, scores: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Whether each ``left`` box may claim the ``right`` box paired with it.

    A box claims another when the other scores lower, or scores equal and does not
    sort before it lexicographically by coordinates. ``left`` may be a single index,
    which broadcasts against ``right``. Same rule as the dense ``dominates`` matrix.
    """
    lower_score = scores[left] > scores[right]
    score_equal = scores[left] == scores[right]

    right_lt = np.zeros(len(right), dtype=bool)
    still_equal = np.ones(len(right), dtype=bool)
    for col in range(4):
        col_lt = boxes[right, col] < boxes[left, col]
        col_eq = boxes[right, col] == boxes[left, col]
        right_lt |= still_equal & col_lt
        still_equal &= col_eq

    return lower_score | (score_equal & ~right_lt)


def should_stream(boxes: np.ndarray, max_degree: float) -> bool:
    """Return whether to answer rows on demand instead of storing pairs.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        max_degree: Mean degree above which streaming wins, per caller.

    Returns:
        True when the boxes intersect each other often enough that reading rows
        on demand beats storing them.
    """
    return estimate_mean_degree(boxes) > max_degree


def should_stream_nmm(boxes: np.ndarray) -> bool:
    """Return whether NMM should answer rows on demand instead of storing pairs."""
    return should_stream(boxes, NMM_MAX_DEGREE)


def should_stream_survivor(boxes: np.ndarray) -> bool:
    """Return whether NMS and greedy NMM should read rows on demand.

    Both settle a row only for a box that survived, so they share a crossover.
    """
    return should_stream(boxes, SURVIVOR_MAX_DEGREE)


def should_use_sparse(n: int, match_threshold: float) -> bool:
    """Return whether the sparse path applies to this input.

    A non-positive threshold matches every pair, including disjoint ones, which
    the intersection-based prefilter would never enumerate. Those inputs must
    stay on the dense path to preserve behaviour.

    Args:
        n: Number of predictions.
        match_threshold: Overlap threshold used for matching.

    Returns:
        True when the sparse path is both applicable and worthwhile.
    """
    return n >= SPARSE_MIN_BOXES and match_threshold > 0


class MatchQuery:
    """Answers 'which boxes match box i' from sorted boxes, without storing pairs.

    Every loop below settles each box exactly once, as a keeper or into a group,
    and never revisits that decision, so a settled box is dropped from later
    rows. It can still be asked for its own row when its turn arrives. The boxes
    are sorted by their left side, so only those that start close enough to reach
    box ``i`` are compared. Settled boxes are masked out and leave the sorted
    arrays once the live population has halved.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        areas: Precomputed areas of shape (N,).
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum metric value counted as a match.
    """

    def __init__(self, boxes: np.ndarray, areas: np.ndarray, match_metric: str, match_threshold: float) -> None:
        self.boxes = boxes
        self.areas = areas
        self.match_metric = match_metric
        self.match_threshold = match_threshold
        self.active = np.ones(len(boxes), dtype=bool)
        self.active_count = len(boxes)
        self.max_width = float((boxes[:, 2] - boxes[:, 0]).max(initial=0))
        self._keep(np.argsort(boxes[:, 0]))

    def _keep(self, order: np.ndarray) -> None:
        """Search only these boxes from now on. They have to be sorted by their left side."""
        self.order = order
        self.x1, self.y1, self.x2, self.y2 = self.boxes[order].T

    def deactivate(self, index: int) -> None:
        """Drop one settled box from every later row."""
        if self.active[index]:
            self.active[index] = False
            self.active_count -= 1

    def deactivate_row(self, indices: np.ndarray) -> None:
        """Drop a whole settled row. Its entries are active by construction."""
        if len(indices):
            self.active[indices] = False
            self.active_count -= len(indices)

    def row(self, i: int) -> np.ndarray:
        """Return the unsettled matches of box ``i``, ascending, excluding ``i``.

        With nothing deactivated yet this is one row of the CSR
        ``build_sparse_matches`` would build.
        """
        candidates = self._candidate_indices(i)
        candidates = candidates[candidates != i]
        if len(candidates) == 0:
            return candidates.astype(np.intp)

        metric = _overlap_metric(self.boxes, self.areas, i, candidates, self.match_metric)
        return np.sort(candidates[metric >= self.match_threshold]).astype(np.intp)

    def _candidate_indices(self, i: int) -> np.ndarray:
        """Return the active box indices that intersect or touch box ``i``."""
        if self.active_count * 2 <= len(self.order):
            self._keep(self.order[self.active[self.order]])

        x1, y1, x2, y2 = self.boxes[i]
        start, end = np.searchsorted(self.x1, x1 - self.max_width), np.searchsorted(self.x1, x2, side="right")
        near = slice(start, end)
        candidates = self.order[near][(self.x2[near] >= x1) & (self.y1[near] <= y2) & (self.y2[near] >= y1)]
        return candidates[self.active[candidates]]


def _overlapping_pairs(boxes: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield every pair of boxes that intersect or touch once, a part at a time.

    The image is cut into horizontal strips. Inside a strip the boxes are sorted by
    their left side, so the boxes that can reach a box are the ones right after it.
    """
    n = len(boxes)
    boxes = boxes.astype(np.float64)
    boxes[:, [0, 2]] -= boxes[:, 0].min()
    boxes[:, [1, 3]] -= boxes[:, 1].min()
    strip_height = 2 * (boxes[:, 3] - boxes[:, 1]).mean() or 1.0
    row_length = boxes[:, 2].max() + 1

    # a box goes into every strip it covers
    first = (boxes[:, 1] // strip_height).astype(np.intp)
    count = (boxes[:, 3] // strip_height).astype(np.intp) - first + 1
    box = np.repeat(np.arange(n), count)
    strip = np.arange(len(box)) - np.repeat(np.cumsum(count) - count, count) + first[box]
    position = strip * row_length + boxes[box, 0]
    order = np.argsort(position)
    position, box, strip = position[order], box[order], strip[order]

    reach = np.searchsorted(position, strip * row_length + boxes[box, 2], side="right")
    count = reach - np.arange(len(box)) - 1
    total = np.concatenate([[0], np.cumsum(count)])
    start = 0
    while start < len(box):
        end = max(start + 1, int(np.searchsorted(total, total[start] + PAIR_CHUNK, side="right")) - 1)
        entry = np.repeat(np.arange(start, end), count[start:end])
        other = np.arange(len(entry)) + total[start] - total[entry] + entry + 1
        left, right = box[entry], box[other]
        overlaps = (boxes[left, 1] <= boxes[right, 3]) & (boxes[right, 1] <= boxes[left, 3])
        # two boxes can share several strips, the first shared one counts
        overlaps &= strip[entry] == np.maximum(first[left], first[right])
        yield left[overlaps], right[overlaps]
        start = end


def nms_streaming(
    boxes: np.ndarray,
    areas: np.ndarray,
    match_metric: str,
    match_threshold: float,
    sorted_idxs: np.ndarray,
) -> list[int]:
    """NMS reading match rows on demand. Same result as ``nms_from_matrix``.

    Only boxes that survive are ever queried, and suppressed boxes leave the
    query, so on crowded inputs this touches a small fraction of the pairs the
    CSR would have stored.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        areas: Precomputed areas of shape (N,).
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum metric value counted as a match.
        sorted_idxs: Indices sorted by score descending.

    Returns:
        List of kept indices sorted by score descending.
    """
    matches = MatchQuery(boxes, areas, match_metric, match_threshold)
    keep: list[int] = []

    for idx in sorted_idxs:
        if matches.active_count == 0:
            break

        current_idx = int(idx)
        if not matches.active[current_idx]:
            continue
        keep.append(current_idx)

        # A survivor can never be suppressed afterwards. The metrics are
        # symmetric, so any box able to suppress it was suppressed by it first.
        matches.deactivate(current_idx)
        matches.deactivate_row(matches.row(current_idx))

    return keep


def greedy_nmm_streaming(
    boxes: np.ndarray,
    areas: np.ndarray,
    match_metric: str,
    match_threshold: float,
    sorted_idxs: np.ndarray,
) -> dict[int, list[int]]:
    """Greedy NMM reading match rows on demand. Same result as ``greedy_nmm_from_matrix``.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        areas: Precomputed areas of shape (N,).
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum metric value counted as a match.
        sorted_idxs: Indices sorted by score descending.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    n = len(boxes)
    matches = MatchQuery(boxes, areas, match_metric, match_threshold)

    # The dense loop only considers candidates that come later in score order,
    # and emits them in that order. A row cannot return an earlier one, since
    # every box before this position has been settled and left the query, so
    # only that order is left to reproduce.
    rank = np.empty(n, dtype=np.intp)
    rank[sorted_idxs] = np.arange(n)

    keep_to_merge_list: dict[int, list[int]] = {}
    for idx in sorted_idxs:
        if matches.active_count == 0:
            break

        current_idx = int(idx)
        if not matches.active[current_idx]:
            continue

        matches.deactivate(current_idx)
        merge_indices = matches.row(current_idx)
        merge_indices = merge_indices[np.argsort(rank[merge_indices])]
        matches.deactivate_row(merge_indices)
        keep_to_merge_list[current_idx] = merge_indices.tolist()

    return keep_to_merge_list


def estimate_mean_degree(boxes: np.ndarray, sample: int = 128) -> float:
    """Estimate how many other boxes an average box intersects.

    Compares an evenly spaced subset instead of every box, so the cost is a small
    fraction of finding all the pairs.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        sample: Number of boxes to probe with.

    Returns:
        Mean number of intersecting neighbours, self-pair excluded.
    """
    n = len(boxes)
    k = min(n, sample)
    probe = boxes[np.linspace(0, n - 1, k).astype(np.intp)]
    # sorted by the left side, only the boxes in one range can reach a probe
    x1, y1, x2, y2 = boxes[np.argsort(boxes[:, 0])].T
    starts = np.searchsorted(x1, probe[:, 0] - (x2 - x1).max())
    ends = np.searchsorted(x1, probe[:, 2], side="right")
    matches = sum(
        np.count_nonzero((x2[start:end] >= left) & (y1[start:end] <= bottom) & (y2[start:end] >= top))
        for start, end, (left, top, _, bottom) in zip(starts, ends, probe)
    )
    return float(max(0.0, matches / k - 1.0))


def build_sparse_matches(
    boxes: np.ndarray,
    areas: np.ndarray,
    match_metric: str,
    match_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the thresholded match adjacency without materializing an N x N matrix.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        areas: Precomputed areas of shape (N,).
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum metric value counted as a match.

    Returns:
        A tuple of (indptr, indices) describing the CSR adjacency. Columns
        within each row are sorted ascending and never include the row itself.
    """
    n = len(boxes)
    # Only intersecting pairs can clear a positive threshold
    pairs = [np.empty((2, 0), dtype=np.intp)]
    for left, right in _overlapping_pairs(boxes) if n else ():
        matched = _overlap_metric(boxes, areas, left, right, match_metric) >= match_threshold
        pairs.append(np.stack([left[matched], right[matched]]))
    # IOU and IOS are symmetric, so every pair counts in both directions like in the dense matrix
    left, right = np.concatenate(pairs, axis=1)
    rows, cols = np.concatenate([left, right]), np.concatenate([right, left])

    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]

    indptr = np.zeros(n + 1, dtype=np.intp)
    np.cumsum(np.bincount(rows, minlength=n), out=indptr[1:])
    return indptr, cols.astype(np.intp)


def _dominates_all(indptr: np.ndarray, indices: np.ndarray, scores: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Return, for every CSR entry, whether its row may claim its column.

    Evaluated for all stored pairs at once so the merge loop does no per-row
    numpy work.

    Args:
        indptr: CSR row pointers of length N + 1.
        indices: CSR column indices.
        scores: Prediction scores of shape (N,).
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].

    Returns:
        Boolean array aligned with ``indices``, True where the row may claim it.
    """
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(indptr))
    return _dominates(rows, indices, scores, boxes)


def nms_sparse(indptr: np.ndarray, indices: np.ndarray, sorted_idxs: np.ndarray) -> list[int]:
    """NMS over a CSR match adjacency. Mirrors ``nms_from_matrix``.

    Suppressing a whole row is one vectorized store, so while the pair list
    stays bounded this beats searching the boxes per survivor.

    Args:
        indptr: CSR row pointers of length N + 1.
        indices: CSR column indices.
        sorted_idxs: Indices sorted by score descending.

    Returns:
        List of kept indices sorted by score descending.
    """
    keep: list[int] = []
    suppressed = np.zeros(len(indptr) - 1, dtype=bool)

    for idx in sorted_idxs:
        if suppressed[idx]:
            continue
        keep.append(int(idx))
        suppressed[indices[indptr[idx] : indptr[idx + 1]]] = True

    return keep


def greedy_nmm_sparse(
    indptr: np.ndarray,
    indices: np.ndarray,
    sorted_idxs: np.ndarray,
) -> dict[int, list[int]]:
    """Greedy NMM over a CSR match adjacency. Mirrors ``greedy_nmm_from_matrix``.

    Args:
        indptr: CSR row pointers of length N + 1.
        indices: CSR column indices.
        sorted_idxs: Indices sorted by score descending.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    # The rows are short, plain lists are faster here than numpy calls on a few values
    starts, neighbours, order = indptr.tolist(), indices.tolist(), sorted_idxs.tolist()
    rank = np.argsort(sorted_idxs).tolist()

    # The dense loop emits the candidates in score order. Those before this box are
    # settled already, and a kept one took its matches, so skipping settled boxes is enough.
    settled = [False] * len(order)
    keep_to_merge_list: dict[int, list[int]] = {}
    for idx in order:
        if settled[idx]:
            continue
        settled[idx] = True
        merge_list = [i for i in neighbours[starts[idx] : starts[idx + 1]] if not settled[i]]
        merge_list.sort(key=rank.__getitem__)
        for i in merge_list:
            settled[i] = True
        keep_to_merge_list[idx] = merge_list

    return keep_to_merge_list


def nmm_sparse(
    indptr: np.ndarray,
    indices: np.ndarray,
    sorted_idxs: np.ndarray,
    scores: np.ndarray,
    boxes: np.ndarray,
) -> dict[int, list[int]]:
    """NMM (non-greedy, transitive merge) over a CSR match adjacency.

    Mirrors ``nmm_from_matrix``.

    Args:
        indptr: CSR row pointers of length N + 1.
        indices: CSR column indices.
        sorted_idxs: Indices sorted by score descending.
        scores: Prediction scores of shape (N,).
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    n = len(sorted_idxs)
    if n == 0:
        return {}

    # the rows are short, plain lists are faster here than numpy calls on a few values
    dominates = _dominates_all(indptr, indices, scores, boxes)
    claimable = indices[dominates].tolist()
    starts = np.concatenate([[0], np.cumsum(dominates)])[indptr].tolist()

    keep_to_merge_list: dict[int, list[int]] = {}
    merge_to_keep = [-1] * n

    for current_idx in sorted_idxs.tolist():
        if merge_to_keep[current_idx] < 0:
            # current_idx is a keeper. Point it at itself so that a later box
            # cannot claim it: keepers are never merged into anything.
            merge_to_keep[current_idx] = current_idx
            keep_idx = current_idx
            merge_list: list[int] = []
            keep_to_merge_list[keep_idx] = merge_list
        else:
            keep_idx = merge_to_keep[current_idx]
            merge_list = keep_to_merge_list[keep_idx]

        # A claimed box always has a non-negative merge_to_keep entry, so that
        # test alone decides membership; scanning merge_list would repeat it.
        for match in claimable[starts[current_idx] : starts[current_idx + 1]]:
            if merge_to_keep[match] < 0:
                merge_list.append(match)
                merge_to_keep[match] = keep_idx

    return keep_to_merge_list


def nmm_streaming(
    boxes: np.ndarray,
    areas: np.ndarray,
    match_metric: str,
    match_threshold: float,
    sorted_idxs: np.ndarray,
    scores: np.ndarray,
) -> dict[int, list[int]]:
    """NMM reading match rows on demand. Same result as ``nmm_sparse``.

    Unlike NMS and greedy NMM this reads a row for every box, not just for the
    survivors, since a claimed box still propagates its keeper's label. Only
    unclaimed boxes can change groups, so claimed ones leave the query and the
    run stops early once every box has been assigned.

    Args:
        boxes: Array of shape (N, 4) with columns [x1, y1, x2, y2].
        areas: Precomputed areas of shape (N,).
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum metric value counted as a match.
        sorted_idxs: Indices sorted by score descending.
        scores: Prediction scores of shape (N,).

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    n = len(boxes)
    matches = MatchQuery(boxes, areas, match_metric, match_threshold)

    keep_to_merge_list: dict[int, list[int]] = {}
    merge_to_keep = np.full(n, -1, dtype=np.intp)

    for idx_pos in range(n):
        if matches.active_count == 0:
            break

        current_idx = int(sorted_idxs[idx_pos])

        if merge_to_keep[current_idx] < 0:
            # current_idx is a keeper. Point it at itself so that a later box
            # cannot claim it: keepers are never merged into anything.
            merge_to_keep[current_idx] = current_idx
            keep_idx = current_idx
            merge_list: list[int] = []
            keep_to_merge_list[keep_idx] = merge_list
        else:
            keep_idx = int(merge_to_keep[current_idx])
            merge_list = keep_to_merge_list[keep_idx]

        # The current box and every returned candidate are now assigned. They
        # stay valid query geometries for when their turns arrive, but cannot be
        # claimed by a second group, so they leave the candidate rows.
        matches.deactivate(current_idx)
        matched = _dominated_row(matches.row(current_idx), current_idx, scores, boxes)
        merge_list.extend(matched.tolist())
        merge_to_keep[matched] = keep_idx
        matches.deactivate_row(matched)

    return keep_to_merge_list


def _dominated_row(candidates: np.ndarray, i: int, scores: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Restrict one match row to the columns its row may claim.

    Single-row form of ``_dominates_all``.
    """
    if len(candidates) == 0:
        return candidates
    return candidates[_dominates(i, candidates, scores, boxes)]
