#!/usr/bin/env python3
"""Tests of footer_blocks.py on a synthetic page (no scan lives in the repo).
Run: <repo>/venv/bin/python -m unittest discover -s manga-translator-ptbr/tests"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import footer_blocks  # noqa: E402

WIDTH, HEIGHT = 1800, 2540
BALLOON = [300, 400, 60, 200]           # a column of balloon text
FOOTER = [1250, 2360, 275, 43]          # "Saint SEIYA volume I 122"
CAPTION = [200, 2300, 300, 40]          # a line inside the last panel


def page() -> np.ndarray:
    """White paper, the last panel's border at y=2345 over the caption's columns only."""
    gray = np.full((HEIGHT, WIDTH), 250, np.uint8)
    gray[2345:2351, 100:900] = 0
    return gray


class SplitFooterTest(unittest.TestCase):
    def test_the_line_under_the_art_is_kept_out_of_the_erased_blocks(self) -> None:
        erase, footer = footer_blocks.split_footer([BALLOON, FOOTER], page())
        self.assertEqual((erase, footer), ([BALLOON], [FOOTER]))

    def test_a_line_with_a_panel_border_under_it_is_text(self) -> None:
        erase, footer = footer_blocks.split_footer([CAPTION], page())
        self.assertEqual((erase, footer), ([CAPTION], []))

    def test_a_line_higher_on_the_page_is_text(self) -> None:
        title = [600, 300, 400, 40]
        self.assertEqual(footer_blocks.split_footer([title], page()), ([title], []))

    def test_footer_erase_turns_it_off(self) -> None:
        with mock.patch.dict(os.environ, {"FOOTER": "erase"}):
            self.assertEqual(footer_blocks.split_footer([FOOTER], page()), ([FOOTER], []))


if __name__ == "__main__":
    unittest.main()
