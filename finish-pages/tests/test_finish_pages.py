"""finish-pages checks on synthetic pages (no scan or PSD in the repo).

Run: venv/bin/python -m unittest discover -s finish-pages/tests
"""
import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import art_repair  # noqa: E402
import balloons  # noqa: E402
import finish_pages  # noqa: E402
import page_footer  # noqa: E402
from page_crop import Box, crop_box  # noqa: E402
from page_size import snap_to_page_size  # noqa: E402

WIDTH, HEIGHT = 1000, 1400


def scan_with_neighbour() -> np.ndarray:
    """Grey canvas: neighbour-sheet strip (0..150), spine line at 150, grey page art, scanner strip under 1350."""
    rng = np.random.default_rng(7)
    gray = rng.integers(120, 200, (HEIGHT, WIDTH), dtype=np.uint8)
    gray[:, :150] = 250
    gray[200:900, 20:120] = 60          # the neighbour's panel
    gray[:, 150:154] = 30               # spine line
    gray[1350:, :] = 70                 # scanner background under the paper
    return gray


def margin_page() -> np.ndarray:
    """White page, one bordered panel, a spine shadow line near the left border and a page number."""
    page = np.full((HEIGHT, WIDTH, 3), 250, np.uint8)
    cv2.rectangle(page, (120, 150), (880, 1200), (0, 0, 0), 6)
    page[400:900, 300:700] = 90
    page[:, 6:10] = 40                  # spine line inside the edge zone
    page[:, 10:60] = 215                # its grey shadow
    cv2.putText(page, "121", (130, 1300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    return page


class CropBoxTest(unittest.TestCase):
    def test_cuts_past_spine_line_and_scanner_strip(self) -> None:
        guides = [{"direction": "vertical", "location": 150}]
        box = crop_box(scan_with_neighbour(), guides, Box(0, 0, WIDTH, HEIGHT))
        self.assertTrue(154 <= box.left <= 162, box)
        self.assertEqual((box.top, box.right), (0, WIDTH))
        self.assertTrue(1340 <= box.bottom <= 1350, box)

    def test_ignores_a_guide_on_a_panel_border(self) -> None:
        gray = np.full((HEIGHT, WIDTH), 250, np.uint8)
        gray[140:146, 100:900] = 0      # a panel's top border, 10 % down the page
        guides = [{"direction": "horizontal", "location": 140}]
        self.assertEqual(crop_box(gray, guides, Box(0, 0, WIDTH, HEIGHT)), Box(0, 0, WIDTH, HEIGHT))


class SpreadCropTest(unittest.TestCase):
    def spread(self) -> np.ndarray:
        """White double page: scanner strip right of 1950, a full-height panel border at 1850, a tone step at 1400."""
        gray = np.full((1400, 2000), 250, np.uint8)
        gray[:, 1400:1850] = 180        # the right half scanned darker: a step the guide finder marks
        gray[:, 1850:1856] = 0          # panel border along the whole height
        gray[:, 1950:] = 60             # scanner background
        gray[:, 40:44] = 30             # spine-like line near the left border
        gray[:, :40] = 120
        return gray

    def test_spread_loses_only_its_border_strips(self) -> None:
        guides = [{"direction": "vertical", "location": 1400}]
        box = crop_box(self.spread(), guides, Box(0, 0, 2000, 1400), spread=True)
        self.assertTrue(44 <= box.left <= 52, box)
        self.assertTrue(1940 <= box.right <= 1950, box)     # margin right of the panel border kept


    def bleeding_spread(self) -> np.ndarray:
        """Art (20 px strokes, light somewhere on every line) between scanner background 0..60 and 1940..2000,
        the paper edges too wavy to be edge lines."""
        rng = np.random.default_rng(11)
        strokes = rng.integers(40, 255, (1400, 100, 1), dtype=np.uint8)
        gray = np.repeat(strokes, 20, axis=1)[:, :2000, 0].copy()
        for row in range(0, 1400, 100):
            wobble = int(rng.integers(0, 12))
            gray[row:row + 100, :54 + wobble] = 80
            gray[row:row + 100, 1946 - wobble:] = 80
        return gray

    def test_a_bleeding_spread_loses_the_scanner_background(self) -> None:
        box = crop_box(self.bleeding_spread(), [], Box(0, 0, 2000, 1400), spread=True)
        self.assertTrue(54 <= box.left <= 80, box)
        self.assertTrue(1920 <= box.right <= 1946, box)

    def test_the_strip_walk_stops_before_a_wide_band_of_art(self) -> None:
        gray = self.spread()
        gray[:, 1700:1850] = 150        # light grey art between the panel border and the paper edge
        gray[:, 1850:1856] = 0
        gray[:, 1940:1944] = 30         # the paper edge, an edge line
        box = crop_box(gray, [], Box(0, 0, 2000, 1400), spread=True)
        self.assertTrue(1900 <= box.right <= 1950, box)     # not the panel border at 1850


class PageSizeTest(unittest.TestCase):
    def page_with_panel_border(self) -> np.ndarray:
        """Page 100..900 wide between two edge lines, with a full-height panel border at 160 inside it."""
        gray = np.full((HEIGHT, WIDTH), 250, np.uint8)
        gray[:, :100] = 90              # neighbouring sheet
        gray[:, 900:] = 90              # scanner background
        gray[:, 160:166] = 0            # panel border that a guide was put on
        gray[1300:, :] = 60             # scanner strip under the paper
        return gray

    def test_the_pair_of_edges_with_the_page_size_wins_over_a_panel_border(self) -> None:
        gray = self.page_with_panel_border()
        wrong = Box(170, 0, 900, 1300)  # what a guide on the panel border gives
        box, unsure = snap_to_page_size(gray, [], Box(0, 0, WIDTH, HEIGHT), wrong, (790, 1294), "left")
        self.assertEqual(unsure, [])
        self.assertTrue(abs(box.left - 100) <= 8 and abs(box.right - 900) <= 8, box)
        self.assertTrue(abs(box.bottom - 1300) <= 8 and box.top == 0, box)

    def test_without_matching_edges_the_size_is_measured_from_the_spine_side(self) -> None:
        gray = np.full((HEIGHT, WIDTH), 250, np.uint8)
        box, unsure = snap_to_page_size(gray, [], Box(0, 0, WIDTH, HEIGHT), Box(50, 0, 990, 1400), (800, 1300), "right")
        self.assertEqual(unsure, ["width", "height"])
        self.assertEqual((box.right - box.left, box.bottom - box.top), (800, 1300))
        self.assertEqual(box.right, 990)


    def test_the_page_is_measured_from_the_one_side_that_is_an_edge_line(self) -> None:
        gray = np.full((HEIGHT, WIDTH), 250, np.uint8)
        gray[:, :100] = 90              # neighbouring sheet: the paper's outer edge is a line at 100
        found = Box(104, 0, WIDTH, HEIGHT)   # the spine side was never found: the canvas border
        box, unsure = snap_to_page_size(gray, [], Box(0, 0, WIDTH, HEIGHT), found, (800, 1300), "right")
        self.assertIn("width", unsure)
        self.assertEqual((box.left, box.right), (104, 904))

    def test_the_two_ends_of_the_scanner_background_are_the_page_on_a_bigger_scan(self) -> None:
        rng = np.random.default_rng(13)
        strokes = rng.integers(40, 255, (70, WIDTH, 1), dtype=np.uint8)
        gray = np.repeat(strokes, 20, axis=0)[:HEIGHT, :, 0].copy()
        gray[:30] = 70                  # scanner background above the paper
        gray[1350:] = 70                # ... and under it: 1320 px apart, 1.5 % more than the book's 1300
        box, unsure = snap_to_page_size(gray, [], Box(0, 0, WIDTH, HEIGHT), Box(0, 0, WIDTH, HEIGHT), (WIDTH, 1300), None)
        self.assertNotIn("height", unsure)
        self.assertTrue(abs(box.top - 30) <= 6 and abs(box.bottom - 1350) <= 6, box)


class WhitenMarginsTest(unittest.TestCase):
    def test_margins_go_white_and_the_page_number_stays(self) -> None:
        page = margin_page()
        out, sides = art_repair.whiten_margins(page)
        self.assertEqual(sorted(sides), ["bottom", "left", "right", "top"])
        self.assertTrue((out[:, :100] == 255).all())                       # spine line and shadow gone
        self.assertTrue((out[1270:1310, 130:200] < 128).any())             # "121" kept
        self.assertTrue(np.array_equal(out[150:1200, 120:880], page[150:1200, 120:880]))

    def test_full_bleed_page_is_left_alone(self) -> None:
        rng = np.random.default_rng(3)
        page = np.repeat(rng.integers(0, 255, (HEIGHT, WIDTH, 1), dtype=np.uint8), 3, axis=2)
        out, sides = art_repair.whiten_margins(page)
        self.assertEqual(sides, [])
        self.assertTrue(np.array_equal(out, page))


class SpineStripTest(unittest.TestCase):
    def strip_page(self) -> np.ndarray:
        """Scan background (0..30) and shadow lines (30..60) along the left border; margin and a
        panel on the upper half, art in 20 px strokes that runs into the fold on the lower half."""
        rng = np.random.default_rng(5)
        page = np.full((HEIGHT, WIDTH, 3), 250, np.uint8)
        page[100:600, 200:800] = 90
        blocks = rng.integers(0, 255, (HEIGHT - 700, WIDTH // 20, 1), dtype=np.uint8)   # 20 px wide strokes
        page[700:, 60:] = np.repeat(blocks, 20, axis=1)[:, :WIDTH - 60]
        page[:, :30] = 70
        page[:, 30:60:6] = 120
        return page

    def test_margin_rows_go_white_up_to_their_paper(self) -> None:
        page = self.strip_page()
        out, done = art_repair.repair_spine_strip(page, "left")
        self.assertTrue((out[:650, :55] == 255).all())                          # last line sits at x=54
        self.assertTrue(np.array_equal(out[100:600, 200:800], page[100:600, 200:800]))
        self.assertGreaterEqual(done["whitened"], 55)

    def test_bleeding_art_is_stretched_over_the_strip(self) -> None:
        page = self.strip_page()
        out, done = art_repair.repair_spine_strip(page, "left")
        self.assertAlmostEqual(done["stretched"], 60, delta=6)
        self.assertGreater(float(out[750:, :30].std()), 30)                # art, not the flat background
        self.assertTrue(np.array_equal(out[750:, 400:], page[750:, 400:]))  # untouched past the stretched span

    def test_page_without_a_strip_is_left_alone(self) -> None:
        page = margin_page()
        page[:, :60] = 250
        out, done = art_repair.repair_spine_strip(page, "left")
        self.assertEqual(done, {"whitened": 0, "stretched": 0})
        self.assertTrue(np.array_equal(out, page))


class FooterTest(unittest.TestCase):
    def erased(self, page: np.ndarray) -> np.ndarray:
        """`page` as the translator leaves it: the footer line under the panel is blank paper."""
        out = page.copy()
        out[1260:1320, 100:400] = 250
        return out

    def test_an_erased_footer_comes_back_from_the_original(self) -> None:
        original = margin_page()
        out, where = page_footer.restore_footer(self.erased(original), original, [])
        self.assertEqual(len(where), 1)
        self.assertTrue((out[1270:1310, 130:200] < 128).any())             # "121" is back
        self.assertTrue(np.array_equal(out[:1250], self.erased(original)[:1250]))

    def test_a_footer_still_on_the_art_is_not_copied_again(self) -> None:
        original = margin_page()
        out, where = page_footer.restore_footer(original, original, [])
        self.assertEqual(where, [])
        self.assertTrue(np.array_equal(out, original))

    def test_a_text_layer_on_the_footer_keeps_it_away(self) -> None:
        original = margin_page()
        out, where = page_footer.restore_footer(self.erased(original), original, [art_repair.Rect(120, 1260, 300, 1320)])
        self.assertEqual(where, [])

    def test_a_wider_line_of_art_does_not_hide_the_footer(self) -> None:
        original = margin_page()
        cv2.putText(original, "ZZZZZZZZ", (500, 1300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)   # still on the art
        out, where = page_footer.restore_footer(self.erased(original), original, [])
        self.assertEqual(len(where), 1)
        self.assertLess(where[0].right, 400)

    def test_a_tall_piece_of_art_beside_the_footer_does_not_join_it(self) -> None:
        original = margin_page()
        original[1220:1310, 215:225] = 0                                   # a balloon's tail right of "121"
        erased = self.erased(original)
        erased[1220:1310, 215:225] = 0
        out, where = page_footer.restore_footer(erased, original, [])
        self.assertEqual(len(where), 1)
        self.assertLess(where[0].right, 215)

    def test_a_sliver_of_scanner_strip_on_the_last_rows_is_not_art(self) -> None:
        original = margin_page()
        original[HEIGHT - 6:, :400] = 60
        out, where = page_footer.restore_footer(self.erased(original), original, [])
        self.assertEqual(len(where), 1)

    def test_erased_text_with_art_under_it_is_not_a_footer(self) -> None:
        original = margin_page()
        original[1340:1360, 100:400] = 0                                   # a panel border under the line
        out, where = page_footer.restore_footer(self.erased(original), original, [])
        self.assertEqual(where, [])


class RunPagesTest(unittest.TestCase):
    def options(self, **changes: object) -> argparse.Namespace:
        return argparse.Namespace(**{"resume": True, "budget": None, "dry_run": False, **changes})

    def test_resume_skips_a_page_already_written(self) -> None:
        with tempfile.TemporaryDirectory() as out_dir:
            Path(out_dir, "122.psd").write_bytes(b"")
            # finish() would fail on this missing PSD: status 0 proves it was not called
            self.assertEqual(finish_pages.run_pages(["/nowhere/122.psd"], out_dir, self.options()), 0)

    def test_a_dry_run_is_resumed_by_its_review_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as out_dir:
            os.makedirs(os.path.join(out_dir, "_review"))
            Path(out_dir, "_review", "122.jpg").write_bytes(b"")
            self.assertTrue(finish_pages.already_done("/nowhere/122.psd", out_dir, dry_run=True))
            self.assertFalse(finish_pages.already_done("/nowhere/122.psd", out_dir, dry_run=False))

    def test_a_spent_budget_starts_no_new_page(self) -> None:
        with tempfile.TemporaryDirectory() as out_dir:
            status = finish_pages.run_pages(["/nowhere/122.psd"], out_dir, self.options(budget=-1))
            self.assertEqual(status, finish_pages.EXIT_BUDGET)


class TextsApartTest(unittest.TestCase):
    def test_two_texts_refit_onto_each_other_are_both_left_alone(self) -> None:
        first = {"index": 1, "box": {"left": 100, "top": 100, "right": 300, "bottom": 200}}
        second = {"index": 2, "box": {"left": 250, "top": 150, "right": 400, "bottom": 260}}
        third = {"index": 3, "box": {"left": 600, "top": 100, "right": 700, "bottom": 200}}
        self.assertEqual(balloons.apart([first, second, third]), [third])


class SpineVeilTest(unittest.TestCase):
    def test_lifted_blacks_next_to_the_spine_come_back_down(self) -> None:
        page = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)
        page[::7, ::5] = 240                                               # stars on a black sky
        veiled = page.astype(np.float32)
        ramp = np.linspace(80, 0, 50)[None, :, None]
        veiled[:, :50] = np.clip(veiled[:, :50] + ramp * (255 - veiled[:, :50]) / 255, 0, 255)
        out, lift = art_repair.remove_spine_veil(veiled.astype(np.uint8), "left")
        self.assertGreater(lift, 40)
        self.assertLess(float(np.median(out[:, 5:45])), 45)

    def test_blank_paper_next_to_a_dark_panel_is_not_a_veil(self) -> None:
        page = np.full((HEIGHT, WIDTH, 3), 250, np.uint8)
        page[:, 100:] = 20
        out, lift = art_repair.remove_spine_veil(page, "left")
        self.assertEqual(lift, 0.0)
        self.assertTrue(np.array_equal(out, page))


class QwenAreasTest(unittest.TestCase):
    def test_qwen_pixels_only_inside_the_green_mask(self) -> None:
        clean = np.full((300, 300, 3), 200, np.uint8)
        qwen = np.full((300, 300, 3), 50, np.uint8)
        green = np.zeros((300, 300), np.uint8)
        green[100:150, 100:150] = 255
        out = art_repair.with_qwen_text_areas(clean, qwen, green)
        self.assertEqual(int(out[125, 125, 0]), 50)
        self.assertEqual(int(out[20, 20, 0]), 200)
        self.assertEqual(int(out[125, 200, 0]), 200)


class BalloonRoomTest(unittest.TestCase):
    def balloon_page(self) -> np.ndarray:
        gray = np.full((1200, 1200), 110, np.uint8)
        cv2.ellipse(gray, (400, 400), (150, 200), 0, 0, 360, 255, cv2.FILLED)
        cv2.ellipse(gray, (400, 400), (150, 200), 0, 0, 360, 0, 4)
        gray[380:384, 430:434] = 0      # a scan speck inside the balloon
        return gray

    def test_room_is_centred_and_widest_in_the_middle(self) -> None:
        room = balloons.balloon_room(self.balloon_page(), balloons.Rect(350, 350, 450, 450))
        self.assertIsNotNone(room)
        self.assertTrue(abs(room["cx"] - 400) <= 8 and abs(room["cy"] - 400) <= 8, room)
        middle = room["half"][len(room["half"]) // 2]
        self.assertGreater(middle, room["half"][3])
        self.assertTrue(100 <= middle <= 150, middle)

    def test_text_over_art_has_no_balloon(self) -> None:
        self.assertIsNone(balloons.balloon_room(self.balloon_page(), balloons.Rect(20, 20, 120, 120)))

    def test_open_white_page_is_not_a_balloon(self) -> None:
        gray = np.full((800, 800), 255, np.uint8)
        self.assertIsNone(balloons.balloon_room(gray, balloons.Rect(350, 350, 450, 450)))


if __name__ == "__main__":
    unittest.main()
