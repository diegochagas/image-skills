#!/usr/bin/env python3
"""The room a text box has: the balloon it sits in, as its usable width at every height.

    balloon_room(gray, box) -> {"cx", "cy", "top", "step", "half": [...]} or None

The balloon is the connected white area under the text box on the finished art (text already
erased), shrunk by a margin along its outline. (cx, cy) is the centre of the largest upright
rectangle inside it; half[i] is how far a centred line may reach to each side of cx at the row
top + i * step. Nothing is returned when the box is not in a balloon: text over art (too little
white under it) or text on the open page (the white area is a big part of the page).
"""
from typing import Dict, List, NamedTuple, Optional

import cv2
import numpy as np

WHITE = 230               # grey level from which a pixel is balloon white
MIN_WHITE_SHARE = 0.45    # share of the text box that must lie on one white area
MAX_PAGE_SHARE = 0.12     # a white area bigger than this share of the page is not a balloon
BALLOON_PAD = 0.06        # share of the balloon's smaller side kept free along its outline (calibrated on page 121, set by hand)
SCALE = 4                 # the rectangle search runs on the mask shrunk by this factor
ROW_STEP = 2              # px between the rows the usable width is sampled at


class Rect(NamedTuple):
    """Pixel rectangle, right/bottom exclusive. Example: Rect(213, 1136, 477, 1484)."""
    left: int
    top: int
    right: int
    bottom: int


def without_holes(mask: np.ndarray) -> np.ndarray:
    """`mask` with everything inside its outline filled: scan specks in a balloon are not obstacles."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def balloon_mask(gray: np.ndarray, box: Rect) -> Optional[np.ndarray]:
    """Boolean mask of the white area most of `box` lies on, or None when that is not a balloon."""
    height, width = gray.shape
    box = Rect(max(0, box.left), max(0, box.top), min(width, box.right), min(height, box.bottom))
    if box.right <= box.left or box.bottom <= box.top:
        return None
    _, labels = cv2.connectedComponents((gray >= WHITE).astype(np.uint8), connectivity=4)
    under = labels[box.top:box.bottom, box.left:box.right]
    counts = np.bincount(under[under > 0].ravel())
    if counts.size == 0 or counts.max() < MIN_WHITE_SHARE * under.size:
        return None
    mask = labels == int(counts.argmax())
    return None if mask.sum() > MAX_PAGE_SHARE * gray.size else without_holes(mask)


def largest_rectangle(mask: np.ndarray) -> Rect:
    """Largest upright rectangle of True cells (histogram stack method). Example: an ellipse -> its inner box."""
    heights = np.zeros(mask.shape[1] + 1, np.int32)
    best = (0, Rect(0, 0, 0, 0))
    for row in range(mask.shape[0]):
        heights[:-1] = np.where(mask[row], heights[:-1] + 1, 0)
        stack: list = []
        for col, bar in enumerate(heights):
            start = col
            while stack and stack[-1][1] >= bar:
                start, tall = stack.pop()
                area = tall * (col - start)
                if area > best[0]:
                    best = (area, Rect(start, row - tall + 1, col, row + 1))
            stack.append((start, int(bar)))
    return best[1]


def inner_area(mask: np.ndarray) -> tuple:
    """(the balloon's own rectangle of `mask` shrunk by the outline margin, its left, its top)."""
    ys, xs = np.nonzero(mask)
    left, top = int(xs.min()), int(ys.min())
    area = mask[top:int(ys.max()) + 1, left:int(xs.max()) + 1]
    pad = max(2, int(BALLOON_PAD * min(area.shape)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    return cv2.erode(area.astype(np.uint8), kernel, borderValue=0).astype(bool), left, top


def half_width(row: np.ndarray, centre: int) -> int:
    """How far the free run through `centre` reaches to BOTH sides of it. Example: free 10..90, centre 40 -> 30."""
    if not row[centre]:
        return 0
    blocked = np.flatnonzero(~row)
    before, after = blocked[blocked < centre], blocked[blocked > centre]
    reach_left = centre - (int(before.max()) + 1 if before.size else 0)
    reach_right = (int(after.min()) if after.size else len(row)) - 1 - centre
    return min(reach_left, reach_right)


def balloon_room(gray: np.ndarray, box: Rect) -> Optional[Dict]:
    """The usable room of the balloon under `box` (page px), or None when there is no balloon.
    Example: balloon_room(art_gray, Rect(213, 1136, 477, 1484)) -> {"cx": 345, "cy": 1310, "top": 1105, "step": 2, "half": [0, 14, ...]}."""
    mask = balloon_mask(gray, box)
    if mask is None:
        return None
    inner, left, top = inner_area(mask)
    core = largest_rectangle(inner[::SCALE, ::SCALE])
    if core.right <= core.left or core.bottom <= core.top:
        return None
    centre = (core.left + core.right) * SCALE // 2
    half = [half_width(inner[row], centre) for row in range(0, inner.shape[0], ROW_STEP)]
    return {"cx": left + centre, "cy": top + (core.top + core.bottom) * SCALE // 2, "top": top, "step": ROW_STEP, "half": half}


def boxes_overlap(a: Dict, b: Dict) -> bool:
    """True when two {left, top, right, bottom} boxes share pixels."""
    return a["left"] < b["right"] and b["left"] < a["right"] and a["top"] < b["bottom"] and b["top"] < a["bottom"]


def apart(edits: List[Dict]) -> List[Dict]:
    """The text edits whose new box overlaps no other edit's box. Two texts lettered in one balloon
    are both centred on it by text_fill.mjs and land on each other (174-175); those stay as they
    were lettered. Example: apart([a, b_over_a, c]) -> [c]."""
    return [edit for edit in edits
            if not any(other is not edit and boxes_overlap(edit["box"], other["box"]) for other in edits)]
