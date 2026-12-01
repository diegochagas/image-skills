#!/usr/bin/env python3
"""Where to cut a pipeline PSD so the canvas is exactly the page.

A manga-translator-ptbr PSD still shows what the scan showed around the page: a strip of the
neighbouring sheet (the "cut margin"), the spine lines, the scanner strip under the paper.
`crop_box` starts from the Photoshop guides add_clean_layer.py left at the page edges and then
moves each side inward past every straight line that runs along it (spine lines, the paper
edge), the way the Crop tool is used by hand.

    crop_box(gray, guides, page_rect, spread=False) -> Box(left, top, right, bottom)
    snap_to_page_size(gray, guides, page_rect, box, (width, height), spine) -> (Box, unsure axes)

A guide is not followed blindly: a panel border that spans the page looks like a page edge to
the guide finder. A top/bottom guide deeper than TRIM_ZONE is ignored, and so is a left/right
guide with nothing but clean paper outside it (the side then starts from `page_rect`, the
rectangle of the scan itself inside the canvas).

A double page (spread=True) has no neighbouring sheet beside it, and the guide finder often
marks its fold or a tone step between its halves. So its left and right sides are treated like
top and bottom: only a guide within SPREAD_ZONE of the border counts, otherwise the side starts
at the border and loses only a strip of spine lines or scanner background.
"""
from typing import Dict, List, NamedTuple, Optional

import cv2
import numpy as np

TRIM_ZONE = 0.03        # top/bottom guides deeper than this share of the height are panel borders
SPREAD_ZONE = 0.08      # a double page's left/right guides and border strips lie within this share of the width
STRIP_ZONE = 0.05       # a scanner strip along the top/bottom border is at most this share of the height
SEARCH_IN = 30          # px: edge lines are looked for this far inward of the starting position
SEARCH_OUT = 6          # px: ... and this far outward (the guide can sit just inside the line)
COHERENCE = 0.50        # share of the side a step must run along to be an edge line
STEP = 40               # grey-level step between the 3 px on each side
STEP_REACH = 3          # px on each side of a step; the cut lands this far inside the last line
PAPER = 200             # grey level above which a pixel is clean paper
DIRTY_SHARE = 0.02      # a band with more than this share of non-paper pixels is not blank paper
SIZE_TOLERANCE = 0.012  # how far a pair of edges may be from the book's page size and still be the page
END_SKIP = 0.06         # share of a band's length left out at each end of the blank-paper test
EDGE_SKIP = 12          # px next to the canvas border left out of the blank-paper test


class Box(NamedTuple):
    """Crop rectangle in canvas px; right/bottom are exclusive. Example: Box(439, 0, 2036, 2490)."""
    left: int
    top: int
    right: int
    bottom: int


def step_coherence(gray: np.ndarray) -> np.ndarray:
    """Per column: share of rows with a strong, same-signed horizontal step across it.
    Example: a spine line over the whole height -> ~1.0 at its two sides, art -> < 0.3."""
    smooth = cv2.blur(gray.astype(np.float32), (STEP_REACH, 1))
    step = np.zeros_like(smooth)
    step[:, STEP_REACH:-STEP_REACH] = smooth[:, 2 * STEP_REACH:] - smooth[:, :-2 * STEP_REACH]
    return np.maximum((step > STEP).mean(axis=0), (step < -STEP).mean(axis=0))


def guide_positions(guides: List[Dict], size: int, direction: str) -> Dict[str, Optional[int]]:
    """The guide nearest each border, by half. Example: ([v433, v2059], 2063, "vertical") -> {"low": 433, "high": 2059}."""
    spots = sorted(int(round(g["location"])) for g in guides if g["direction"] == direction)
    low = [p for p in spots if p < size / 2]
    high = [p for p in spots if p >= size / 2]
    return {"low": max(low) if low else None, "high": min(high) if high else None}


def is_blank_paper(band: np.ndarray) -> bool:
    """True when a band outside a guide or line is clean paper (so that is a panel border, not the page edge).
    The two ends of the band are left out: a scanner strip crossing it there is not the band's own content."""
    skip = int(END_SKIP * band.shape[0])
    middle = band[skip:band.shape[0] - skip]
    if middle.size == 0:
        return True
    return float((middle < PAPER).mean()) < DIRTY_SHARE


def side_start(profile_band: np.ndarray, guide: Optional[int], fallback: int, size: int, low: bool) -> int:
    """Starting position of one left/right side: the guide when what lies outside it is not blank paper."""
    if guide is None:
        return fallback
    outside = profile_band[:, EDGE_SKIP:guide] if low else profile_band[:, guide:size - EDGE_SKIP]
    return fallback if is_blank_paper(outside) else guide


def trim_start(guide: Optional[int], size: int, low: bool, zone: float = TRIM_ZONE) -> int:
    """Starting position of a side that is only trimmed: the guide when it lies within `zone` of the border."""
    edge = 0 if low else size
    if guide is None or abs(guide - edge) > zone * size:
        return edge
    return guide


def lines_near(coherence: np.ndarray, start: int, low: bool, reach: int) -> List[int]:
    """Edge lines within SEARCH_OUT outward and `reach` inward of `start`."""
    size = len(coherence)
    window = range(max(0, start - SEARCH_OUT), min(size, start + reach)) if low else \
        range(max(0, start - reach), min(size, start + SEARCH_OUT))
    return [x for x in window if coherence[x] >= COHERENCE]


def past_edge_lines(coherence: np.ndarray, start: int, low: bool, reach: int = SEARCH_IN) -> int:
    """`start` moved inward past the innermost edge line near it.
    Example: lines at 2041 and 2057, start 2059, high side -> 2038."""
    lines = lines_near(coherence, start, low, reach)
    if not lines:
        return start
    return min(len(coherence), max(lines) + STEP_REACH + 1) if low else max(0, min(lines) - STEP_REACH)


def line_groups(lines: List[int]) -> List[List[int]]:
    """Neighbouring line positions joined. Example: [58, 59, 60, 115, 116] -> [[58, 59, 60], [115, 116]]."""
    groups: List[List[int]] = []
    for x in sorted(lines):
        if groups and x - groups[-1][-1] <= 2 * STEP_REACH:
            groups[-1].append(x)
        else:
            groups.append([x])
    return groups


def past_border_strip(gray_lines: np.ndarray, coherence: np.ndarray, low: bool, zone: float) -> int:
    """A side that starts at the canvas border: moved inward past a strip of scanner background or
    spine lines, looked for within `zone`. Line by line from the border: a line is passed only
    while what lies between it and the previous cut is not clean paper, so the walk stops at the
    page's own margin and a panel border behind it stays. `gray_lines` has the side's lines as
    columns (the page, transposed for top/bottom)."""
    size = len(coherence)
    cut = 0 if low else size
    groups = line_groups(lines_near(coherence, cut, low, int(zone * size)))
    for group in (groups if low else reversed(groups)):
        band = gray_lines[:, cut:group[0]] if low else gray_lines[:, group[-1] + 1:cut]
        if band.size and is_blank_paper(band):
            break
        cut = min(size, group[-1] + STEP_REACH + 1) if low else max(0, group[0] - STEP_REACH)
    return cut


def trim_side(gray_lines: np.ndarray, coherence: np.ndarray, guide: Optional[int], low: bool,
              guide_zone: float = TRIM_ZONE, strip_zone: float = STRIP_ZONE) -> int:
    """One side that is only trimmed: from its guide when that lies near the border, else from the border."""
    size = len(coherence)
    start = trim_start(guide, size, low, guide_zone)
    if start in (0, size):
        return past_border_strip(gray_lines, coherence, low, strip_zone)
    return past_edge_lines(coherence, start, low)


def left_right(gray: np.ndarray, guides: List[Dict], page_rect: Box, spread: bool) -> tuple:
    """(left, right) of the crop. Example: single page -> (439, 2036); spread -> (122, 3560)."""
    width = gray.shape[1]
    vertical = guide_positions(guides, width, "vertical")
    columns = step_coherence(gray)
    if spread:
        return (trim_side(gray, columns, vertical["low"], True, SPREAD_ZONE, SPREAD_ZONE),
                trim_side(gray, columns, vertical["high"], False, SPREAD_ZONE, SPREAD_ZONE))
    left = side_start(gray, vertical["low"], page_rect.left, width, low=True)
    right = side_start(gray, vertical["high"], page_rect.right, width, low=False)
    return past_edge_lines(columns, left, low=True), past_edge_lines(columns, right, low=False)


def row_coherence(gray_rows: np.ndarray, spread: bool) -> np.ndarray:
    """Step coherence of the rows (`gray_rows` is the page transposed). A double page is two scans
    side by side whose scanner strips need not line up, so each half is measured on its own."""
    if not spread:
        return step_coherence(gray_rows)
    middle = gray_rows.shape[0] // 2
    return np.maximum(step_coherence(gray_rows[:middle]), step_coherence(gray_rows[middle:]))


def crop_box(gray: np.ndarray, guides: List[Dict], page_rect: Box, spread: bool = False) -> Box:
    """The page inside a canvas-sized grey image of the straightened art.
    Example: crop_box(clean_gray, meta["guides"], Box(269, 0, 2063, 2542)) -> Box(439, 0, 2036, 2490)."""
    height = gray.shape[0]
    left, right = left_right(gray, guides, page_rect, spread)
    horizontal = guide_positions(guides, height, "horizontal")
    gray_rows = np.ascontiguousarray(gray[:, left:right].T)
    rows = row_coherence(gray_rows, spread)
    top = trim_side(gray_rows, rows, horizontal["low"], low=True)
    bottom = trim_side(gray_rows, rows, horizontal["high"], low=False)
    return Box(left, top, right, bottom)


def edge_candidates(coherence: np.ndarray, extra: List[int]) -> tuple:
    """(positions a low side may be cut at, positions a high side may be cut at): just inside every
    edge line of the whole image, plus `extra` (guides, the scan's rectangle, the canvas borders)."""
    size = len(coherence)
    groups = line_groups([int(x) for x in np.flatnonzero(coherence >= COHERENCE)])
    low = sorted({min(size, g[-1] + STEP_REACH + 1) for g in groups} | set(extra))
    high = sorted({max(0, g[0] - STEP_REACH) for g in groups} | set(extra))
    return low, high


def best_pair(low: List[int], high: List[int], want: int, near: tuple) -> Optional[tuple]:
    """The (low, high) pair of candidates whose distance is within SIZE_TOLERANCE of `want`; among
    several, the one closest to the cut `near` found without the size. None when no pair fits."""
    pairs = [(a, b) for a in low for b in high if abs((b - a) - want) <= SIZE_TOLERANCE * want]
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


def snap_axis(coherence: np.ndarray, extra: List[int], near: tuple, want: int, keep_high: bool) -> tuple:
    """((low, high) with the page's size on one axis, True when both ends are real edges)."""
    size = len(coherence)
    if want >= size:
        return (0, size), False
    low, high = edge_candidates(coherence, extra + [0, size])
    pair = best_pair(low, high, want, near)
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
    (left, right), sure_x = snap_axis(columns, spots + [page_rect.left, page_rect.right],
                                      (box.left, box.right), want_w, keep_high=spine == "right")
    rows = step_coherence(np.ascontiguousarray(gray[:, left:right].T))
    flat = [int(round(g["location"])) for g in guides if g["direction"] == "horizontal"]
    (top, bottom), sure_y = snap_axis(rows, flat, (box.top, box.bottom), want_h, keep_high=box.bottom < height)
    return Box(left, top, right, bottom), [axis for axis, sure in (("width", sure_x), ("height", sure_y)) if not sure]


def unsure_sides(box: Box, page_rect: Box, width: int) -> List[str]:
    """Left/right sides cut at the scan's own rectangle because no guide and no edge line was found
    there: the neighbouring sheet may still show. Example: Box(271, ...) with page_rect.left 271 -> ["left"]."""
    unsure = []
    if box.left == page_rect.left and page_rect.left > 0:
        unsure.append("left")
    if box.right == page_rect.right and page_rect.right < width:
        unsure.append("right")
    return unsure
