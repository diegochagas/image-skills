#!/usr/bin/env python3
"""Where to cut a pipeline PSD so the canvas is exactly the page.

A manga-translator-ptbr PSD still shows what the scan showed around the page: a strip of the
neighbouring sheet (the "cut margin"), the spine lines, the scanner strip under the paper.
`crop_box` starts from the Photoshop guides add_clean_layer.py left at the page edges and then
moves each side inward past every straight line that runs along it (spine lines, the paper
edge), the way the Crop tool is used by hand.

    crop_box(gray, guides, page_rect, spread=False) -> Box(left, top, right, bottom)
    (page_size.py snaps that box to the book's trim size)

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
BACKGROUND = 180        # a line whose 90th percentile of grey is under this is scanner background, not page
STRIP_GAP = 60          # px: a wider light band between two edge lines is the page, not a border strip
BACKGROUND_GAP = 8      # px of lines that are not background which end it
PAPER = 200             # grey level above which a pixel is clean paper
DIRTY_SHARE = 0.02      # a band with more than this share of non-paper pixels is not blank paper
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


def is_page_art(band: np.ndarray) -> bool:
    """True when what lies between two edge lines is too wide and too light to be part of a border
    strip: the lines of a strip are a few px apart and only the scanner background beside them is
    wide. WHY: on 226-227 the walk went from the paper edge over 127 px of art to a panel border."""
    return band.shape[1] > STRIP_GAP and float(np.percentile(band, 90)) >= BACKGROUND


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
        if band.size and (is_blank_paper(band) or is_page_art(band)):
            break
        cut = min(size, group[-1] + STEP_REACH + 1) if low else max(0, group[0] - STEP_REACH)
    return cut


def background_end(gray_lines: np.ndarray, low: bool, zone: float) -> int:
    """How far the scanner background (lid, cover, the dark beside the paper) reaches in from the
    border, within `zone`: the lines whose brightest tenth is still dark. Art always has light
    somewhere along a line; the background has none. 0 / size = no background at the border.
    Example: background up to x=59 on the low side -> 60."""
    size = gray_lines.shape[1]
    skip = int(END_SKIP * gray_lines.shape[0])
    reach = int(zone * size)
    band = gray_lines[skip:gray_lines.shape[0] - skip, :reach] if low else gray_lines[skip:gray_lines.shape[0] - skip, size - reach:][:, ::-1]
    dark = np.percentile(band, 90, axis=0) < BACKGROUND
    paper = cv2.blur((~dark).astype(np.float32)[None, :], (BACKGROUND_GAP, 1), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[0] > 0.999
    width = int(paper.argmax()) if paper.any() else 0
    return width if low else size - width


def background_ends(gray_lines: np.ndarray, zone: float) -> List[int]:
    """Where the scanner background ends on the low and on the high side: candidates for a page
    edge. Safe only where a second edge the page size away confirms them (dark art reads as
    background too), which is how snap_to_page_size uses them."""
    return [background_end(gray_lines, True, zone), background_end(gray_lines, False, zone)]


def spread_side(gray_lines: np.ndarray, coherence: np.ndarray, guide: Optional[int], low: bool) -> int:
    """Left or right side of a double page: trimmed like top and bottom; where that finds nothing
    and the scanner background shows at the border, the cut is the background's end, moved past
    an edge line right there. WHY: the paper edge of a bleeding spread is too wavy to be an edge
    line, so 178-179, 182-183 and 224-225 kept their background. Only a fallback: dark art that
    runs to the edge (124-125) reads as background too."""
    cut = trim_side(gray_lines, coherence, guide, low, SPREAD_ZONE, SPREAD_ZONE)
    if cut not in (0, len(coherence)):
        return cut
    return past_edge_lines(coherence, background_end(gray_lines, low, SPREAD_ZONE), low)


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
        return spread_side(gray, columns, vertical["low"], True), spread_side(gray, columns, vertical["high"], False)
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


def unsure_sides(box: Box, page_rect: Box, width: int) -> List[str]:
    """Left/right sides cut at the scan's own rectangle because no guide and no edge line was found
    there: the neighbouring sheet may still show. Example: Box(271, ...) with page_rect.left 271 -> ["left"]."""
    unsure = []
    if box.left == page_rect.left and page_rect.left > 0:
        unsure.append("left")
    if box.right == page_rect.right and page_rect.right < width:
        unsure.append("right")
    return unsure
