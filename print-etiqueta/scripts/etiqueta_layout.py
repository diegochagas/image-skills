"""Page layout for Mercado Livre shipping labels (`*_labels.pdf`).

Page 1 of the PDF ML gives for a shipment holds two stickers side by side,
each inside its own border: the shipping label (etiqueta, left) and the DACE
(declaração auxiliar de conteúdo eletrônico, right). These functions find the
two borders and copy one or both, still as vectors, onto a new page of the
same size pushed against the left limit of the printable area.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

MODES = ("both", "etiqueta", "dace")
MIN_STICKER_SIDE_PT = 100.0
CLIP_PAD_PT = 1.0
MM_TO_PT = 72.0 / 25.4


@dataclass(frozen=True)
class Stickers:
    """The two sticker borders found on page 1, in PDF points."""

    etiqueta: pymupdf.Rect
    dace: pymupdf.Rect


def _contains(outer: pymupdf.Rect, inner: pymupdf.Rect) -> bool:
    return outer != inner and outer.contains(inner)


def find_stickers(page: pymupdf.Page) -> Stickers:
    """Return the etiqueta (left) and DACE (right) borders of a labels page.

    Example: find_stickers(doc[0]).etiqueta -> Rect(31.2, 28.3, 286.9, 449.9)
    """
    big = [d["rect"] for d in page.get_drawings()
           if d["rect"].width >= MIN_STICKER_SIDE_PT and d["rect"].height >= MIN_STICKER_SIDE_PT]
    outer = [r for r in big if not any(_contains(o, r) for o in big)]
    unique = sorted({tuple(r) for r in outer})
    if len(unique) != 2:
        raise ValueError(
            f"expected 2 sticker borders (rectangles >= {MIN_STICKER_SIDE_PT} pt) side by side "
            f"on page 1, found {len(unique)}: {unique}")
    left, right = (pymupdf.Rect(r) for r in unique)
    return Stickers(etiqueta=left, dace=right)


def clip_for_mode(stickers: Stickers, mode: str) -> pymupdf.Rect:
    """Area of the source page to copy for a mode, padded so border lines survive."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    clips = {"both": stickers.etiqueta | stickers.dace,
             "etiqueta": stickers.etiqueta, "dace": stickers.dace}
    return pymupdf.Rect(clips[mode]) + (-CLIP_PAD_PT, -CLIP_PAD_PT, CLIP_PAD_PT, CLIP_PAD_PT)


def target_rect(mode: str, clip: pymupdf.Rect, page: pymupdf.Rect, margin_pt: float) -> pymupdf.Rect:
    """Where the clip lands on the new page.

    `both` is turned 90° counter-clockwise (the etiqueta ends up below the
    DACE) and centred vertically; a single sticker keeps its height on the
    page. All modes start at the left margin.
    """
    if mode != "both":
        return pymupdf.Rect(margin_pt, clip.y0, margin_pt + clip.width, clip.y1)
    width, height = clip.height, clip.width
    if height > page.height or width + margin_pt > page.width:
        raise ValueError(f"rotated stickers {width:.0f}x{height:.0f} pt do not fit page "
                         f"{page.width:.0f}x{page.height:.0f} pt with a {margin_pt:.1f} pt margin")
    top = (page.height - height) / 2
    return pymupdf.Rect(margin_pt, top, margin_pt + width, top + height)


def build_layout(source: pymupdf.Document, mode: str, margin_mm: float) -> pymupdf.Document:
    """One-page PDF with the stickers of `mode` laid out from page 1 of `source`."""
    first = source[0]
    clip = clip_for_mode(find_stickers(first), mode)
    out = pymupdf.open()
    page = out.new_page(width=first.rect.width, height=first.rect.height)
    target = target_rect(mode, clip, page.rect, margin_mm * MM_TO_PT)
    # rotate=90 in show_pdf_page turns the clip counter-clockwise.
    page.show_pdf_page(target, source, 0, clip=clip, rotate=90 if mode == "both" else 0)
    # Never colour: the file itself is gray, even if the printer ignores the lp option.
    out.recolor(components=1)
    return out
