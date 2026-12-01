#!/usr/bin/env python3
"""Where to cut a pipeline PSD so the canvas is exactly the page.

A manga-translator-ptbr PSD still shows what the scan showed around the page: a strip of the
neighbouring sheet (the "cut margin"), the spine lines, the scanner strip under the paper.
`crop_box` starts from the Photoshop guides add_clean_layer.py left at the page edges and then
moves each side inward past every straight line that runs along it (spine lines, the paper
edge), the way the Crop tool is used by hand.

    crop_box(gray, guides, page_rect) -> Box(left, top, right, bottom)

A guide is not followed blindly: a panel border that spans the page looks like a page edge to
the guide finder. A top/bottom guide deeper than TRIM_ZONE is ignored, and so is a left/right
guide with nothing but clean paper outside it (the side then starts from `page_rect`, the
rectangle of the scan itself inside the canvas).
"""
from typing import Dict, List, NamedTuple, Optional

import cv2
import numpy as np

TRIM_ZONE = 0.03        # top/bottom guides deeper than this share of the height are panel borders
STRIP_ZONE = 0.05       # a scanner strip along the top/bottom border is at most this share of the height
SEARCH_IN = 30          # px: edge lines are looked for this far inward of the starting position
SEARCH_OUT = 6          # px: ... and this far outward (the guide can sit just inside the line)
COHERENCE = 0.50        # share of the side a step must run along to be an edge line
STEP = 40               # grey-level step between the 3 px on each side
STEP_REACH = 3          # px on each side of a step; the cut lands this far inside the last line
PAPER = 200             # grey level above which a pixel is clean paper
DIRTY_SHARE = 0.02      # a band with more than this share of non-paper pixels is not blank paper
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
    """True when a band outside a guide is clean paper (so the guide is a panel border, not the page edge)."""
    if band.size == 0:
        return True
    return float((band < PAPER).mean()) < DIRTY_SHARE


def side_start(profile_band: np.ndarray, guide: Optional[int], fallback: int, size: int, low: bool) -> int:
    """Starting position of one left/right side: the guide when what lies outside it is not blank paper."""
    if guide is None:
        return fallback
    outside = profile_band[:, EDGE_SKIP:guide] if low else profile_band[:, guide:size - EDGE_SKIP]
    return fallback if is_blank_paper(outside) else guide


def trim_start(guide: Optional[int], size: int, low: bool) -> int:
    """Starting position of a top/bottom side: the guide only when it is a trim near the border."""
    edge = 0 if low else size
    if guide is None or abs(guide - edge) > TRIM_ZONE * size:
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


def past_scanner_strip(gray_rows: np.ndarray, coherence: np.ndarray, low: bool) -> int:
    """Top/bottom side that starts at the canvas border: moved inward past a strip of scanner
    background, looked for within STRIP_ZONE. A line with clean paper outside it is a panel
    border and stays. `gray_rows` has the side's lines as columns (the transposed page)."""
    size = len(coherence)
    cut = past_edge_lines(coherence, 0 if low else size, low, reach=int(STRIP_ZONE * size))
    outside = gray_rows[:, :cut] if low else gray_rows[:, cut:]
    return (0 if low else size) if is_blank_paper(outside) else cut


def trim_side(gray_rows: np.ndarray, coherence: np.ndarray, guide: Optional[int], low: bool) -> int:
    """One top/bottom side: from its guide when that is a trim near the border, else from the border."""
    size = len(coherence)
    start = trim_start(guide, size, low)
    if start in (0, size):
        return past_scanner_strip(gray_rows, coherence, low)
    return past_edge_lines(coherence, start, low)


def crop_box(gray: np.ndarray, guides: List[Dict], page_rect: Box) -> Box:
    """The page inside a canvas-sized grey image of the straightened art.
    Example: crop_box(clean_gray, meta["guides"], Box(269, 0, 2063, 2542)) -> Box(439, 0, 2036, 2490)."""
    height, width = gray.shape
    vertical = guide_positions(guides, width, "vertical")
    left = side_start(gray, vertical["low"], page_rect.left, width, low=True)
    right = side_start(gray, vertical["high"], page_rect.right, width, low=False)
    columns = step_coherence(gray)
    left = past_edge_lines(columns, left, low=True)
    right = past_edge_lines(columns, right, low=False)
    horizontal = guide_positions(guides, height, "horizontal")
    gray_rows = np.ascontiguousarray(gray[:, left:right].T)
    rows = step_coherence(gray_rows)
    top = trim_side(gray_rows, rows, horizontal["low"], low=True)
    bottom = trim_side(gray_rows, rows, horizontal["high"], low=False)
    return Box(left, top, right, bottom)


def unsure_sides(box: Box, page_rect: Box, width: int) -> List[str]:
    """Left/right sides cut at the scan's own rectangle because no guide and no edge line was found
    there: the neighbouring sheet may still show. Example: Box(271, ...) with page_rect.left 271 -> ["left"]."""
    unsure = []
    if box.left == page_rect.left and page_rect.left > 0:
        unsure.append("left")
    if box.right == page_rect.right and page_rect.right < width:
        unsure.append("right")
    return unsure
