#!/usr/bin/env python3
"""The crop of page_crop.py, snapped to the book's trim size.

Every page of a book has one trim size. Of all the lines that could be a page edge - edge lines,
guides, the scan's rectangle, the canvas borders, the ends of the scanner background - the pair
that is the page size apart is the page; a panel border or a tone step is then never an edge.

    snap_to_page_size(gray, guides, page_rect, box, (width, height), spine) -> (Box, unsure axes)
"""
from typing import Dict, List, Optional

import numpy as np

from page_crop import (COHERENCE, SPREAD_ZONE, STEP_REACH, STRIP_ZONE, Box, background_ends, line_groups,
                       step_coherence)

SIZE_TOLERANCE = 0.012  # how far a pair of edges may be from the book's page size and still be the page
BACKGROUND_TOLERANCE = 0.03  # ... and how far the two ends of the scanner background may be (scans of one book differ in scale)
WEAK_COHERENCE = 0.30   # ... or this share, where the art bleeds off the page (tried only for a pair the page size apart)


def edge_candidates(coherence: np.ndarray, extra: List[int], level: float = COHERENCE) -> tuple:
    """(positions a low side may be cut at, positions a high side may be cut at): just inside every
    edge line of the whole image (a step along `level` of the side), plus `extra` (guides, the
    scan's rectangle, the canvas borders)."""
    size = len(coherence)
    groups = line_groups([int(x) for x in np.flatnonzero(coherence >= level)])
    low = sorted({min(size, g[-1] + STEP_REACH + 1) for g in groups} | set(extra))
    high = sorted({max(0, g[0] - STEP_REACH) for g in groups} | set(extra))
    return low, high


def best_pair(low: List[int], high: List[int], want: int, near: tuple, tolerance: float = SIZE_TOLERANCE) -> Optional[tuple]:
    """The (low, high) pair of candidates whose distance is within SIZE_TOLERANCE of `want`; among
    several, the one closest to the cut `near` found without the size. None when no pair fits."""
    pairs = [(a, b) for a in low for b in high if abs((b - a) - want) <= tolerance * want]
    if not pairs:
        return None
    return min(pairs, key=lambda pair: (abs(pair[0] - near[0]) + abs(pair[1] - near[1]), abs(pair[1] - pair[0] - want)))


def anchored(near: tuple, want: int, size: int, keep_high: bool) -> tuple:
    """No pair of edges has the page's size: one side of `near` is kept and the other set `want` away."""
    if keep_high:
        high = min(size, max(near[1], want))
        return high - want, high
    low = max(0, min(near[0], size - want))
    return low, low + want


def on_edge_line(coherence: np.ndarray, near: tuple) -> tuple:
    """(True when near[0] sits just inside an edge line, the same for near[1])."""
    low, high = edge_candidates(coherence, [])
    return (any(abs(near[0] - x) <= STEP_REACH for x in low), any(abs(near[1] - x) <= STEP_REACH for x in high))


def snap_axis(coherence: np.ndarray, extra: List[int], near: tuple, want: int, keep_high: bool,
              background: Optional[List[int]] = None) -> tuple:
    """((low, high) with the page's size on one axis, True when both ends are real edges).
    1. the pair of edge lines, guides, borders or background ends that is `want` apart, or the two
    ends of the scanner `background` alone when they are within BACKGROUND_TOLERANCE of it (the
    last scans of the book are 1.5 % bigger: 178-179 is 2534 px tall between them); 2. when only one side of
    `near` sits on an edge line, the page is measured from it (the paper's outer edge of page 222,
    whose spine side was the canvas border); 3. a pair of weaker lines - on a page whose art
    bleeds off both sides the paper edge is a step on only part of the height (page 145);
    4. measured from the `keep_high` side."""
    size = len(coherence)
    if want >= size:
        return (0, size), False
    ends = background or []
    pair = best_pair(*edge_candidates(coherence, extra + ends + [0, size]), want, near) or \
        (best_pair(ends[:1], ends[1:], want, near, BACKGROUND_TOLERANCE) if ends else None)
    if pair:
        return pair, True
    on_low, on_high = on_edge_line(coherence, near)
    if on_low != on_high:
        return anchored(near, want, size, on_high), False
    pair = best_pair(*edge_candidates(coherence, [], WEAK_COHERENCE), want, near)
    return (pair, True) if pair else (anchored(near, want, size, keep_high), False)


def snap_to_page_size(gray: np.ndarray, guides: List[Dict], page_rect: Box, box: Box, page_size: tuple,
                      spine: Optional[str]) -> tuple:
    """(`box` moved to edges that give the book's page size, the axes where no such edges exist).
    Every page of a book has one trim size, so of all the lines that could be a page edge the pair
    that is `page_size` apart is the page; a panel border or a tone step is not. Where no pair
    fits, the side next to the spine (else the bottom / the left) is kept and the other measured
    from it. Example: Box(272, 180, 1718, 2540) with (1711, 2496) -> (Box(140, 0, 1851, 2496), [])."""
    height, width = gray.shape
    want_w, want_h = page_size
    spots = [int(round(g["location"])) for g in guides if g["direction"] == "vertical"]
    columns = step_coherence(gray)
    (left, right), sure_x = snap_axis(columns, spots + [page_rect.left, page_rect.right], (box.left, box.right), want_w,
                                      spine == "right", background_ends(gray, SPREAD_ZONE))
    gray_rows = np.ascontiguousarray(gray[:, left:right].T)
    flat = [int(round(g["location"])) for g in guides if g["direction"] == "horizontal"]
    (top, bottom), sure_y = snap_axis(step_coherence(gray_rows), flat, (box.top, box.bottom), want_h,
                                      box.bottom < height, background_ends(gray_rows, STRIP_ZONE))
    return Box(left, top, right, bottom), [axis for axis, sure in (("width", sure_x), ("height", sure_y)) if not sure]
