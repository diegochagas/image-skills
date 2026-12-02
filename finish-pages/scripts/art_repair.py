#!/usr/bin/env python3
"""The art layer of a finished page, built from the pipeline's layers and repaired after the crop.

Four repairs, each one a thing done by hand before this existed:

  with_qwen_text_areas  text over art: the "Qwen clean" pixels are used ONLY inside the
                        "Green screen" mask (grown and feathered); every other pixel stays the
                        straightened "Clean" layer, so a model artifact cannot leave the text areas.
  repair_spine_strip    the strip of scan background and shadow lines the fold leaves along the
                        spine edge: white, row by row, up to where the row's clean paper starts;
                        where the art runs into the fold, the art is stretched over it.
  whiten_margins        a page with white margins: everything outside the art's bounding box
                        becomes pure white (spine shadow, edge lines, specks), except the page
                        number / footer text.
  remove_spine_veil     a page whose art runs to the spine edge: the grey veil the fold leaves
                        on the blacks is taken off column by column (the Burn tool on midtones).

All functions take and return BGR uint8 images; none of them changes its input.
"""
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

INK = 128                 # grey level under which a pixel is ink
MERGE_PX = 5              # ink closer than this is one component (a panel and its frame)
ART_SHARE = 0.002         # a component whose bounding box covers this share of the page is art
EDGE_ZONE = 0.025         # ink this close to a border is not looked at: spine lines, paper-edge shadow, scanner strip
GAP_RUN = 10              # px of ink-free lines outside the art that make a margin
GAP_SPECK = 2             # ink pixels a line may hold and still count as ink-free
MARGIN_PAD = 4            # px of the blank gap left untouched next to the art
FOOTER_PAD = 10           # px kept around footer text
FOOTER_HEIGHT = 0.04      # footer text is at most this share of the page height tall
FOOTER_WIDTH = 0.30       # ... and this share of the page width wide (a longer component is a line)
FOOTER_MIN = 8            # px: anything lower is a speck
BORDER_GAP = 4            # px a footer must keep from the canvas border (what touches it is scan junk)
QWEN_GROW = 9             # px the Green screen mask is grown before the Qwen pixels are used
QWEN_FEATHER = 7          # px (odd) of blur on that mask's edge
STRIP_ZONE = 0.09         # share of the width next to the spine where the fold's shadow lines lie (82-150 px seen, pages 131-191)
STRIP_PAPER = 200         # grey level above which a pixel is clean paper
STRIP_RUN = 24            # px of clean paper in a row that end the strip (the gaps between its lines are narrower)
STRIP_ROWS = 100          # px: a margin next to the fold is at least this tall
ART_SPREAD = 40           # grey levels of row-to-row spread from which a column is art, not strip
ART_RUN = 30              # px of such columns in a row that are the art's start
STRETCH_SPAN = 4          # the art is stretched from this many strip widths (so by 25 %)
VEIL_BAND = 0.08          # share of the width next to the spine that is examined
VEIL_ROWS = 12            # the band is measured in this many row groups
VEIL_MIN = 8              # grey levels of lifted black needed before a column is corrected
VEIL_DARK = 90            # the page's own black level must be under this for the test to mean anything
VEIL_PAPER = 200          # a "black level" above this is blank paper next to the art, not a veil


class Rect(NamedTuple):
    """Pixel rectangle, right/bottom exclusive. Example: Rect(180, 60, 1590, 2300)."""
    left: int
    top: int
    right: int
    bottom: int


def with_qwen_text_areas(clean: np.ndarray, qwen: np.ndarray, green_alpha: np.ndarray) -> np.ndarray:
    """`clean` with `qwen` pixels inside the Green screen mask. All three are canvas-sized and aligned.
    Example: with_qwen_text_areas(clean, qwen_rotated, alpha) -> art without the text over art."""
    if not green_alpha.any():
        return clean.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * QWEN_GROW + 1, 2 * QWEN_GROW + 1))
    mask = cv2.dilate((green_alpha > 0).astype(np.uint8) * 255, kernel)
    weight = cv2.GaussianBlur(mask, (QWEN_FEATHER, QWEN_FEATHER), 0).astype(np.float32)[..., None] / 255.0
    return (qwen.astype(np.float32) * weight + clean.astype(np.float32) * (1 - weight)).round().astype(np.uint8)


def ink_components(gray: np.ndarray, skip_frame: bool) -> List[Rect]:
    """Bounding boxes of the connected ink of a page (ink closer than MERGE_PX counts as joined).
    skip_frame leaves out the ink inside the EDGE_ZONE frame, where the scan's own lines would join the art."""
    height, width = gray.shape
    zone_x, zone_y = (int(EDGE_ZONE * width), int(EDGE_ZONE * height)) if skip_frame else (0, 0)
    ink = np.zeros((height, width), np.uint8)
    ink[zone_y:height - zone_y, zone_x:width - zone_x] = gray[zone_y:height - zone_y, zone_x:width - zone_x] < INK
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MERGE_PX, MERGE_PX))
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, kernel), connectivity=8)
    return [Rect(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:count]]


def art_box(boxes: List[Rect], width: int, height: int) -> Optional[Rect]:
    """Bounding box of everything that is art (the big components). None = blank page."""
    big = [b for b in boxes if (b.right - b.left) * (b.bottom - b.top) >= ART_SHARE * width * height]
    if not big:
        return None
    return Rect(min(b.left for b in big), min(b.top for b in big), max(b.right for b in big), max(b.bottom for b in big))


def is_footer_text(box: Rect, art: Rect, width: int, height: int) -> bool:
    """True for a letter-sized component above or below the art that does not touch the border."""
    outside = box.top >= art.bottom or box.bottom <= art.top
    letter = FOOTER_MIN <= box.bottom - box.top <= FOOTER_HEIGHT * height and box.right - box.left <= FOOTER_WIDTH * width
    off_border = box.left > BORDER_GAP and box.top > BORDER_GAP and box.right < width - BORDER_GAP and box.bottom < height - BORDER_GAP
    return outside and letter and off_border


def footer_boxes(boxes: List[Rect], art: Rect, width: int, height: int) -> List[Rect]:
    """Small text above or below the art (page number, running title), which the whitening keeps."""
    return [Rect(max(0, box.left - FOOTER_PAD), max(0, box.top - FOOTER_PAD),
                 min(width, box.right + FOOTER_PAD), min(height, box.bottom + FOOTER_PAD))
            for box in boxes if is_footer_text(box, art, width, height)]


def blank_gap_start(counts: np.ndarray) -> Optional[int]:
    """Walking outward from the art (index 0), the index where a run of GAP_RUN ink-free lines begins.
    None = ink all the way to the border (the art bleeds off the page on this side).
    Example: counts [40, 12, 0, 0, 0, ... , 300] -> 2."""
    blank = counts <= GAP_SPECK
    run = 0
    for index, is_blank in enumerate(blank):
        run = run + 1 if is_blank else 0
        if run == GAP_RUN:
            return index - GAP_RUN + 1
    return None


def margin_bands(gray: np.ndarray, art: Rect) -> Dict[str, Rect]:
    """The rectangle to whiten on each side that has a margin: from the first blank gap outside the
    art (plus MARGIN_PAD) to the border. Example: {"bottom": Rect(0, 2412, 1857, 2487)}."""
    height, width = gray.shape
    ink = gray < INK
    per_row = ink[:, art.left:art.right].sum(axis=1)
    per_column = ink[art.top:art.bottom, :].sum(axis=0)
    starts = {"left": blank_gap_start(per_column[:art.left][::-1]), "right": blank_gap_start(per_column[art.right:]),
              "top": blank_gap_start(per_row[:art.top][::-1]), "bottom": blank_gap_start(per_row[art.bottom:])}
    bands = {"left": lambda g: Rect(0, 0, art.left - g - MARGIN_PAD, height),
             "right": lambda g: Rect(art.right + g + MARGIN_PAD, 0, width, height),
             "top": lambda g: Rect(0, 0, width, art.top - g - MARGIN_PAD),
             "bottom": lambda g: Rect(0, art.bottom + g + MARGIN_PAD, width, height)}
    return {side: bands[side](gap) for side, gap in starts.items() if gap is not None}


def strip_widths(gray: np.ndarray) -> np.ndarray:
    """Per row: how many px from x=0 lie before the first STRIP_RUN px of clean paper; -1 when there
    is no such run within STRIP_ZONE (art that runs into the fold). Example: lines up to x=80 -> 81."""
    zone = int(STRIP_ZONE * gray.shape[1])
    paper = (gray[:, :zone + STRIP_RUN] > STRIP_PAPER).astype(np.float32)
    # a box filter anchored at its first px: 1.0 where the STRIP_RUN px from x on are all paper
    runs = cv2.blur(paper, (STRIP_RUN, 1), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:, :zone] > 0.999
    return np.where(runs.any(axis=1), runs.argmax(axis=1), -1)


def margin_rows(widths: np.ndarray) -> np.ndarray:
    """Rows where the page has a margin next to the fold: paper found, over at least STRIP_ROWS rows
    in a run (a white ray or highlight inside bleeding art is shorter). Example: -> bool per row."""
    has_paper = (widths >= 0).astype(np.uint8)[:, None]
    return cv2.morphologyEx(has_paper, cv2.MORPH_OPEN, np.ones((STRIP_ROWS, 1), np.uint8))[:, 0] > 0


def art_start(gray: np.ndarray, rows: np.ndarray) -> int:
    """Column where bleeding art starts behind the fold's strip, measured on `rows`: the strip
    (scan background, shadow lines) looks the same in every row, art does not. 0 = not found
    (too few rows, or art as uniform as the strip). Example: strip up to x=99 -> 100."""
    zone = int(STRIP_ZONE * gray.shape[1])
    if int(rows.sum()) < STRIP_ROWS:
        return 0
    band = cv2.blur(gray[rows][:, :zone + ART_RUN].astype(np.float32), (10, 1))
    varied = (band.std(axis=0) >= ART_SPREAD).astype(np.float32)[None, :]
    runs = cv2.blur(varied, (ART_RUN, 1), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[0, :zone] > 0.999
    return int(runs.argmax()) if runs.any() else 0


def stretched_over_strip(work: np.ndarray, rows: np.ndarray, start: int) -> np.ndarray:
    """`work` with, on `rows`, the art right of `start` stretched to the border (the Warp done by hand)."""
    span = start + STRETCH_SPAN * start
    out = work.copy()
    out[rows, :span] = cv2.resize(work[rows, start:span], (span, int(rows.sum())), interpolation=cv2.INTER_LINEAR)
    return out


def repair_spine_strip(page: np.ndarray, spine: str) -> Tuple[np.ndarray, Dict[str, int]]:
    """(page without the fold's strip along the `spine` edge, {"whitened": widest px made white,
    "stretched": px the bleeding art was stretched over}). Rows with a margin go white up to their
    clean paper; rows whose art runs into the fold get that art stretched over the strip.
    WHY: with --page-size the crop keeps the book's width, so the part of the paper that curves
    into the fold stays on the canvas as a band of scan background and grey lines (held-back
    pages 131, 139, 147, 157, 159, 161, 191 of the first folder run, 2026-12-01).
    Example: repair_spine_strip(page, "left") -> (repaired, {"whitened": 84, "stretched": 0})."""
    work = page if spine == "left" else page[:, ::-1]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    widths = strip_widths(gray)
    margin = margin_rows(widths)
    start = art_start(gray, ~margin)
    out = stretched_over_strip(work, ~margin, start) if start else work.copy()
    out[margin[:, None] & (np.arange(work.shape[1])[None, :] < widths[:, None])] = 255
    done = {"whitened": int(widths[margin].max()) if margin.any() else 0, "stretched": start}
    return (out if spine == "left" else out[:, ::-1]).copy(), done


def whiten_margins(page: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """(page with its margins pure white, the sides that were whitened).
    Example: a page with white margins -> (repaired, ["left", "right", "top", "bottom"]); full bleed -> (copy, [])."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    art = art_box(ink_components(gray, skip_frame=True), width, height)
    if art is None:
        return page.copy(), []
    bands = margin_bands(gray, art)
    out = page.copy()
    for band in bands.values():
        out[max(0, band.top):band.bottom, max(0, band.left):band.right] = 255
    for keep in footer_boxes(ink_components(gray, skip_frame=False), art, width, height):
        out[keep.top:keep.bottom, keep.left:keep.right] = page[keep.top:keep.bottom, keep.left:keep.right]
    return out, list(bands)


def black_levels(gray: np.ndarray) -> np.ndarray:
    """Per row group and column: the level the darkest ink sits at (5th percentile). Shape (VEIL_ROWS, width)."""
    groups = np.array_split(gray, VEIL_ROWS, axis=0)
    return np.stack([np.percentile(group, 5, axis=0) for group in groups]).astype(np.float32)


def veil_excess(levels: np.ndarray, band: int) -> np.ndarray:
    """How far the blacks are lifted in the `band` columns next to x=0, against the columns after them.
    Zero where the page itself has no black to compare with. Shape (VEIL_ROWS, band)."""
    reference = np.median(levels[:, band:3 * band], axis=1, keepdims=True)
    excess = np.clip(levels[:, :band] - reference, 0, None)
    excess[np.repeat(reference > VEIL_DARK, band, axis=1)] = 0
    excess[levels[:, :band] > VEIL_PAPER] = 0
    return cv2.GaussianBlur(excess, (9, 3), 0)


def remove_spine_veil(page: np.ndarray, spine: str) -> Tuple[np.ndarray, float]:
    """(page with the grey veil next to the spine removed, the strongest lift corrected in grey levels).
    `spine` is "left" or "right". Example: remove_spine_veil(page, "left") -> (repaired, 46.0); no veil -> (copy, 0.0)."""
    work = page if spine == "left" else page[:, ::-1]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    band = int(VEIL_BAND * gray.shape[1])
    excess = veil_excess(black_levels(gray), band)
    if float(excess.max()) < VEIL_MIN:
        return page.copy(), 0.0
    lift = cv2.resize(excess, (band, gray.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
    region = work[:, :band].astype(np.float32)
    # levels: the lifted black goes back to where the page's black is, white stays white
    fixed = np.clip((region - lift) * 255.0 / np.maximum(255.0 - lift, 1.0), 0, 255)
    out = work.copy()
    out[:, :band] = fixed.round().astype(np.uint8)
    return (out if spine == "left" else out[:, ::-1]).copy(), float(excess.max())
