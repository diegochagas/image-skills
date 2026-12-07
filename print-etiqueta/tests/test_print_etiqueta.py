"""print-etiqueta checks on a synthetic labels PDF (no real label in the repo).

Run: venv/bin/python -m unittest discover -s print-etiqueta/tests
"""
import sys
import unittest
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from etiqueta_layout import MM_TO_PT, build_layout, find_stickers  # noqa: E402
from print_etiqueta import lp_command  # noqa: E402

ETIQUETA = pymupdf.Rect(31.2, 28.3, 286.9, 449.9)
DACE = pymupdf.Rect(295.4, 28.3, 551.6, 450.4)


def fake_labels_pdf() -> pymupdf.Document:
    """Landscape A4 with two bordered stickers, an inner box and a marker word in each."""
    doc = pymupdf.open()
    page = doc.new_page(width=841.89, height=595.28)
    for rect, word in ((ETIQUETA, "ETIQUETA"), (DACE, "DACE")):
        page.draw_rect(rect, color=(0, 0, 0), width=0.6)
        # yellow, like the ML logo on a real label
        page.draw_circle((rect.x0 + 30, rect.y0 + 200), 10, color=(1, 0.9, 0), fill=(1, 0.9, 0))
        page.draw_rect(pymupdf.Rect(rect.x0 + 5, rect.y0 + 5, rect.x1 - 5, rect.y0 + 120), width=0.3)
        page.insert_text((rect.x0 + 20, rect.y0 + 60), word, fontsize=14)
    doc.new_page(width=595.28, height=841.89).insert_text((50, 80), "PAGE2")
    return doc


def words(page: pymupdf.Page) -> dict[str, pymupdf.Rect]:
    return {w[4]: pymupdf.Rect(w[:4]) for w in page.get_text("words")}


class FindStickersTest(unittest.TestCase):
    def test_finds_left_and_right_borders(self) -> None:
        stickers = find_stickers(fake_labels_pdf()[0])
        self.assertAlmostEqual(stickers.etiqueta.x0, ETIQUETA.x0, places=0)
        self.assertAlmostEqual(stickers.dace.x0, DACE.x0, places=0)

    def test_rejects_page_without_two_borders(self) -> None:
        doc = pymupdf.open()
        doc.new_page().draw_rect(pymupdf.Rect(10, 10, 300, 300))
        with self.assertRaisesRegex(ValueError, "expected 2 sticker borders"):
            find_stickers(doc[0])


class BuildLayoutTest(unittest.TestCase):
    margin_mm = 3.0

    def layout(self, mode: str) -> pymupdf.Page:
        out = build_layout(fake_labels_pdf(), mode, self.margin_mm)
        self.assertEqual(len(out), 1, "only page 1 is laid out")
        return out[0]

    def test_output_has_no_colour(self) -> None:
        for mode in ("both", "etiqueta", "dace"):
            rgb = self.layout(mode).get_pixmap(colorspace=pymupdf.csRGB).samples
            self.assertEqual(rgb[0::3], rgb[1::3], mode)
            self.assertEqual(rgb[1::3], rgb[2::3], mode)

    def test_etiqueta_only_moves_it_to_the_margin(self) -> None:
        found = words(self.layout("etiqueta"))
        self.assertEqual(set(found), {"ETIQUETA"})
        # clip starts 1 pt left of the border, word sits 20 pt inside it
        self.assertAlmostEqual(found["ETIQUETA"].x0, self.margin_mm * MM_TO_PT + 1 + 20, delta=1)

    def test_dace_only_moves_it_to_the_margin(self) -> None:
        found = words(self.layout("dace"))
        self.assertEqual(set(found), {"DACE"})
        self.assertLess(found["DACE"].x0, 40)

    def test_both_rotated_etiqueta_below_dace_centred(self) -> None:
        page = self.layout("both")
        found = words(page)
        self.assertEqual(set(found), {"ETIQUETA", "DACE"})
        self.assertGreater(found["ETIQUETA"].y0, found["DACE"].y1, "etiqueta sits below the DACE")
        self.assertGreater(found["ETIQUETA"].height, found["ETIQUETA"].width, "text runs vertically")
        drawn = pymupdf.Rect()
        for d in page.get_drawings():
            drawn |= d["rect"]
        self.assertAlmostEqual(drawn.x0, self.margin_mm * MM_TO_PT + 1, delta=1)
        self.assertAlmostEqual(drawn.y0, page.rect.height - drawn.y1, delta=1)


class LpCommandTest(unittest.TestCase):
    def test_prints_black_only_in_draft_quality(self) -> None:
        cmd = lp_command(Path("label.pdf"), "HP")
        self.assertIn("print-color-mode=monochrome", cmd)
        self.assertIn("print-quality=3", cmd)
        self.assertEqual(cmd[-1], "label.pdf")


if __name__ == "__main__":
    unittest.main()
