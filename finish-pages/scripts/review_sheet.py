#!/usr/bin/env python3
"""QC pictures for a finished page, for the agent to look at before Diego does.

    write_review(path_stem, before, crop, art, texts, green) -> list of files written

  <stem>.jpg        left: the base layer with the crop box in red; right: the finished art with
                    every text box drawn (green = refit, with "old>new" size; orange = left alone).
  <stem>_qwen.jpg   only when the page had text over art: each redrawn area, base | finished,
                    so a model artifact shows next to what was there.
"""
from typing import Dict, List, Tuple

import cv2
import numpy as np

SHEET_HEIGHT = 1400       # px height of each half of the page sheet
PATCH_PAD = 40            # px of surrounding art shown around a redrawn area
PATCH_HEIGHT = 360        # px height every patch pair is scaled to
MAX_PATCHES = 12          # the biggest redrawn areas are shown
MIN_PATCH_AREA = 400      # px: smaller redrawn areas are not worth a patch
REFIT, KEPT, CROP = (0, 170, 0), (0, 140, 255), (0, 0, 255)


def scaled(image: np.ndarray, height: int) -> np.ndarray:
    """`image` resized to `height` px tall, aspect kept."""
    factor = height / image.shape[0]
    return cv2.resize(image, (max(1, round(image.shape[1] * factor)), height), interpolation=cv2.INTER_AREA)


def draw_texts(art: np.ndarray, texts: List[Dict]) -> np.ndarray:
    """The art with one rectangle per text box. `texts`: [{box, size, from (None = left alone)}]."""
    view = art.copy()
    for text in texts:
        box, refit = text["box"], text.get("from") is not None
        colour = REFIT if refit else KEPT
        corner = (int(box["left"]), int(box["top"]))
        cv2.rectangle(view, corner, (int(box["right"]), int(box["bottom"])), colour, 4)
        label = f"{text['from']:g}>{text['size']:g}" if refit else f"{text['size']:g}"
        cv2.putText(view, label, (corner[0], max(30, corner[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
    return view


def page_sheet(before: np.ndarray, crop: Tuple[int, int, int, int], art: np.ndarray, texts: List[Dict]) -> np.ndarray:
    """Before (crop box drawn) next to after (text boxes drawn)."""
    marked = before.copy()
    cv2.rectangle(marked, (crop[0], crop[1]), (crop[2] - 1, crop[3] - 1), CROP, 6)
    gap = np.full((SHEET_HEIGHT, 16, 3), 90, np.uint8)
    return cv2.hconcat([scaled(marked, SHEET_HEIGHT), gap, scaled(draw_texts(art, texts), SHEET_HEIGHT)])


def redrawn_areas(green: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Boxes (left, top, right, bottom) of the biggest Green screen areas, padded."""
    joined = cv2.dilate((green > 0).astype(np.uint8), np.ones((25, 25), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = sorted((tuple(int(v) for v in s) for s in stats[1:count] if s[4] >= MIN_PATCH_AREA), key=lambda s: -s[4])
    height, width = green.shape
    return [(max(0, x - PATCH_PAD), max(0, y - PATCH_PAD), min(width, x + w + PATCH_PAD), min(height, y + h + PATCH_PAD))
            for x, y, w, h, _ in boxes[:MAX_PATCHES]]


def qwen_sheet(before: np.ndarray, art: np.ndarray, green: np.ndarray) -> np.ndarray:
    """Rows of base | finished patches, one per redrawn area. All three images are page-sized."""
    rows = []
    for left, top, right, bottom in redrawn_areas(green):
        pair = cv2.hconcat([scaled(before[top:bottom, left:right], PATCH_HEIGHT),
                            np.full((PATCH_HEIGHT, 8, 3), CROP, np.uint8),
                            scaled(art[top:bottom, left:right], PATCH_HEIGHT)])
        rows.append(pair)
    width = max(row.shape[1] for row in rows)
    padded = [cv2.copyMakeBorder(r, 0, 8, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(90, 90, 90)) for r in rows]
    return cv2.vconcat(padded)


def write_review(stem: str, before: np.ndarray, crop: Tuple[int, int, int, int], art: np.ndarray,
                 texts: List[Dict], green: np.ndarray) -> List[str]:
    """Writes the sheets; returns their paths. `before`/`green` are canvas-sized, `art`/`texts` are cropped."""
    files = [f"{stem}.jpg"]
    cv2.imwrite(files[0], page_sheet(before, crop, art, texts), [cv2.IMWRITE_JPEG_QUALITY, 85])
    left, top, right, bottom = crop
    page_green = green[top:bottom, left:right]
    if redrawn_areas(page_green):
        files.append(f"{stem}_qwen.jpg")
        cv2.imwrite(files[1], qwen_sheet(before[top:bottom, left:right], art, page_green), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return files
