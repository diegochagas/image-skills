#!/usr/bin/env python3
"""Keep the printed footer (page number, running title) out of the text that gets erased.

The detector finds the line under the art - "Saint SEIYA volume I 122" - like any other text,
and the cleaning then erased it on every page, although nobody translates it (Diego, 2026-12-02:
"not removing the page number at the bottom of pages"). detect_text.py and detect_blocks.py
pass their detected blocks through `split_footer`, so a footer is never erased and gets no
text box; it stays as printed on every layer.

    split_footer(blocks, gray) -> (blocks to erase, footer blocks)

A block is a footer when it is one horizontal line of small print in the bottom FOOTER_ZONE of
the image with nothing but paper right under it. Text in a balloon or a caption box has its
outline or the panel under it. FOOTER=erase in the environment turns this off (a western comic
with borderless narration along the bottom of its pages).
"""
import os
from typing import List, Sequence, Tuple

import numpy as np

FOOTER_ZONE = 0.16        # share of the image height, from the bottom, a footer's centre lies in (the scan shows ~2 % of scanner strip under the paper)
LINE_MAX_HEIGHT = 0.03    # a footer line is at most this share of the image height tall (seen: 45 px of 2542)
LINE_MAX_WIDTH = 0.30     # ... this share of the image height wide (seen: 280 px)
LINE_ASPECT = 1.5         # ... and at least this many times wider than tall (a bare "122" is 2 : 1)
PAPER = 200               # grey level from which a pixel is paper
PAPER_SHARE = 0.97        # share of paper pixels that makes the band under the line blank
BELOW_HEIGHTS = 1.5       # the band under the line that is tested, in line heights

Block = Sequence[int]     # [x, y, w, h] in image px


def keeps_footer() -> bool:
    """False when FOOTER=erase asks for the footer to be erased like any other text."""
    return os.environ.get("FOOTER", "keep").strip().lower() != "erase"


def is_footer_shape(block: Block, height: int) -> bool:
    """True for a short horizontal line low on the page. Example: ([1547, 2361, 275, 43], 2542) -> True."""
    x, y, w, h = block
    low = y + h / 2 >= (1 - FOOTER_ZONE) * height
    return low and h <= LINE_MAX_HEIGHT * height and w <= LINE_MAX_WIDTH * height and w >= LINE_ASPECT * h


def paper_below(block: Block, gray: np.ndarray) -> bool:
    """True when the band right under the block is blank paper (a balloon or panel has ink there)."""
    x, y, w, h = block
    band = gray[y + h:y + h + max(1, int(BELOW_HEIGHTS * h)), max(0, x):x + w]
    return band.size > 0 and float((band >= PAPER).mean()) >= PAPER_SHARE


def split_footer(blocks: List[Block], gray: np.ndarray) -> Tuple[List[Block], List[Block]]:
    """(the blocks that are text to erase, the footer blocks that stay as printed).
    Example: split_footer([[300, 400, 60, 200], [1547, 2361, 275, 43]], gray) -> ([[300, 400, 60, 200]], [[1547, 2361, 275, 43]])."""
    if not keeps_footer():
        return list(blocks), []
    footer = [b for b in blocks if is_footer_shape(b, gray.shape[0]) and paper_below(b, gray)]
    return [b for b in blocks if b not in footer], footer
