---
name: print-etiqueta
description: Print the Mercado Livre shipping label PDF (`*_labels.pdf`, etiqueta + DACE side by side on page 1) laid out for Diego's printer - only page 1, both stickers turned 90° and centred against the left limit of the printable area (default), or only the etiqueta, or only the DACE, moved to the left limit. Use when Diego gives a `_labels.pdf` and says "print etiqueta", "imprime a etiqueta", "print dace", "imprime a DACE", "print the label", "rotate the etiqueta", or just hands over the labels PDF to print.
---

# print-etiqueta - ML labels PDF → laid-out page 1 → printer

```bash
<repo>/venv/bin/python print-etiqueta/scripts/print_etiqueta.py <labels.pdf> [both|etiqueta|dace] [--no-print] [--margin-mm 3] [--printer NAME] [--output FILE]
```

Page 1 of the PDF holds two bordered stickers side by side: the **etiqueta**
(shipping label, left) and the **DACE** (right). Page 2 is never printed.
The stickers are copied as vectors (barcodes and QR codes stay sharp, no
scaling) onto a new A4 landscape page:

| Diego says | Mode | Result |
| --- | --- | --- |
| just the PDF, "print this", "rotate the etiqueta" | `both` (default) | both stickers turned 90° counter-clockwise (etiqueta below, DACE above), centred vertically, against the left limit |
| "print etiqueta", "só a etiqueta" | `etiqueta` | DACE removed, etiqueta moved left to the limit, same height on the page |
| "print dace", "só a DACE" | `dace` | etiqueta removed, DACE moved left to the limit, same height |
| "don't print", "just the PDF" | add `--no-print` | only the PDF is written |

- Left limit = `--margin-mm` (default 3 mm: the HP OfficeJet Pro 9730
  reports a 2.96 mm hardware margin on A4).
- The PDF goes to `~/Downloads/<pdf name> <mode>.pdf` (`$COMIC_OUTPUT_DIR`
  replaces `~/Downloads`); the source PDF is never modified.
- Printing uses `lp` at 100 % (`print-scaling=none`, `fit-to-page=false`).
  Printer: `--printer`, else `$ETIQUETA_PRINTER`, else the CUPS default,
  else the only printer CUPS sees (the network HP shows up as a temporary
  destination even with no printer added).
- The script fails with the rectangles it found if page 1 does not have
  exactly two sticker borders: look at the page before guessing.

## Agent checklist

1. Run the mode Diego asked for. Printing is what he asked for, so no extra
   confirmation is needed; with `--no-print` only when he says so.
2. Render the output page (`pymupdf` → PNG, ~50 dpi) and look at it: right
   sticker(s), nothing cut, against the left edge.
3. Report the mode, the PDF path and the `lp` job id.
