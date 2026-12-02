#!/usr/bin/env python3
"""The printed footer (page number, running title) of a finished page.

manga-translator-ptbr erases every text it detects, and the line under the art - "Saint SEIYA
volume I 122" - is one of them: the "Clean" layer has blank paper there. Nobody translates it,
so no text layer replaces it. `restore_footer` looks for that line on the "Original" layer and,
when the finished art no longer has it, copies it back.

    restore_footer(art, original, occupied) -> (art with the footer, the Rects copied)

Both images are the cropped page (BGR uint8, same size); neither is changed.
"""
from typing import List, Tuple

import cv2
import numpy as np

from art_repair import FOOTER_PAD, INK, Rect, footer_boxes, ink_components

LINE_MIN_WIDTH = 0.015    # share of the page width a footer line is at least wide ("122" alone is ~3 %); a speck is narrower
FOOTER_ZONE = 0.12        # share of the page height, from the bottom, where the footer is looked for
LINE_MAX_HEIGHT = 0.025   # a footer line is at most this share of the page height tall (seen: 45 px of 2490)
LINE_ASPECT = 1.5         # ... and at least this many times wider than tall (a bare "122" is 2 : 1)
BELOW_SPECK = 20          # ink px the finished art may hold under the line and still be blank margin
EDGE_ROWS = 0.008         # share of the page height along the bottom border left out of that test (20 px)
WORD_GAP = 60             # px between two words of one footer line at most (seen: ~25 px before "volume")
LINE_MIN_HEIGHT = 12      # px: lower than this is dust
MISSING_SHARE = 0.30      # the footer is gone when the finished art keeps less than this share of its ink
PAPER = 200               # grey level from which a copied pixel is paper and becomes pure white


def joined(line: Rect, box: Rect) -> Rect:
    """The rectangle around both. Example: joined(Rect(0, 0, 5, 5), Rect(8, 1, 12, 6)) -> Rect(0, 0, 12, 6)."""
    return Rect(min(line.left, box.left), min(line.top, box.top), max(line.right, box.right), max(line.bottom, box.bottom))


def continues(line: Rect, box: Rect, max_height: float) -> bool:
    """True when `box` is the next word of `line`: on the same height, at most WORD_GAP to its right,
    and the two together still as low as one line of print (a piece of a balloon's outline or of
    the art next to the footer is taller: 164-165)."""
    beside = box.top < line.bottom and line.top < box.bottom and box.left - line.right <= WORD_GAP
    return beside and joined(line, box).bottom - joined(line, box).top <= max_height


def text_lines(boxes: List[Rect], max_height: float) -> List[Rect]:
    """Boxes joined into lines no taller than `max_height`, left to right. Example: the boxes of
    "123", "Saint", "SEIYA" -> one Rect; a speck of art further away stays its own line."""
    lines: List[Rect] = []
    for box in sorted(boxes, key=lambda b: b.left):
        at = next((i for i, line in enumerate(lines) if continues(line, box, max_height)), None)
        if at is None:
            lines.append(box)
        else:
            lines[at] = joined(lines[at], box)
    return lines


def is_footer_shape(line: Rect, width: int, height: int) -> bool:
    """True for one horizontal line of small print; a block of balloon text (columns) is taller."""
    # footer_boxes pads every box by FOOTER_PAD; the shape is judged on the ink itself
    wide, tall = line.right - line.left - 2 * FOOTER_PAD, line.bottom - line.top - 2 * FOOTER_PAD
    return wide >= LINE_MIN_WIDTH * width and LINE_MIN_HEIGHT <= tall <= LINE_MAX_HEIGHT * height and wide >= LINE_ASPECT * tall


def footer_lines(original_gray: np.ndarray, art_gray: np.ndarray) -> List[Rect]:
    """The lines of small print in the bottom FOOTER_ZONE of the original scan that stand on the
    page's margin: on the finished art nothing but paper lies between them and the bottom
    border. Text in a balloon or over art has a panel under it. A double page has two."""
    height, width = original_gray.shape
    zone = Rect(0, 0, width, int((1 - FOOTER_ZONE) * height))   # footer_boxes keeps what lies under this "art"
    letters = footer_boxes(ink_components(original_gray, skip_frame=False), zone, width, height)
    # the last rows of the canvas can hold a sliver of scanner strip, which is not art (216-217)
    floor = height - int(EDGE_ROWS * height)
    lines = text_lines(letters, LINE_MAX_HEIGHT * height + 2 * FOOTER_PAD)
    return [line for line in lines if is_footer_shape(line, width, height)
            and ink_inside(art_gray, Rect(line.left, line.bottom, line.right, floor)) <= BELOW_SPECK]


def is_missing(line: Rect, art_gray: np.ndarray, original_gray: np.ndarray, occupied: List[Rect]) -> bool:
    """True when the finished art lost this line and no text layer took its place."""
    kept = ink_inside(art_gray, line) >= MISSING_SHARE * ink_inside(original_gray, line)
    return not kept and not overlaps(line, occupied)


def ink_inside(gray: np.ndarray, box: Rect) -> int:
    """Ink pixels of `gray` inside `box`."""
    return int((gray[box.top:box.bottom, box.left:box.right] < INK).sum())


def overlaps(box: Rect, others: List[Rect]) -> bool:
    """True when `box` shares pixels with one of `others`."""
    return any(box.left < o.right and o.left < box.right and box.top < o.bottom and o.top < box.bottom for o in others)


def restore_footer(art: np.ndarray, original: np.ndarray, occupied: List[Rect]) -> Tuple[np.ndarray, List[Rect]]:
    """(`art` with the footer lines of `original` copied back where they were erased, where they were put).
    Nothing is copied when the original has no such line, the art still shows it, or a text
    layer (`occupied`: the visible text boxes) already sits there.
    Example: restore_footer(finished, original_crop, []) -> (repaired, [Rect(1180, 2390, 1560, 2434)])."""
    art_gray = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    lines = [line for line in footer_lines(original_gray, art_gray) if is_missing(line, art_gray, original_gray, occupied)]
    out = art.copy()
    for line in lines:
        patch = original[line.top:line.bottom, line.left:line.right].copy()
        patch[original_gray[line.top:line.bottom, line.left:line.right] >= PAPER] = 255
        out[line.top:line.bottom, line.left:line.right] = patch
    return out, lines
