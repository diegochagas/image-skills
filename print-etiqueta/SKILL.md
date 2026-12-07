---
name: print-etiqueta
description: Print the Mercado Livre shipping label PDF (`*_labels.pdf`, etiqueta + DACE side by side on page 1) laid out for Diego's printer - only page 1, both stickers turned 90° and centred against the left limit of the printable area, or only the etiqueta, or only the DACE, moved to the left limit. Always asks Diego which of the three to print before running. Use when Diego gives a `_labels.pdf` and says "print etiqueta", "imprime a etiqueta", "print dace", "imprime a DACE", "print the label", "rotate the etiqueta", or just hands over the labels PDF to print.
---

# print-etiqueta - ML labels PDF → laid-out page 1 → printer

```bash
<repo>/venv/bin/python print-etiqueta/scripts/print_etiqueta.py <labels.pdf> both|etiqueta|dace [--no-print] [--margin-mm 3] [--printer NAME] [--output FILE]
```

Page 1 of the PDF holds two bordered stickers side by side: the **etiqueta**
(shipping label, left) and the **DACE** (right). Page 2 is never printed.
The stickers are copied as vectors (barcodes and QR codes stay sharp, no
scaling) onto a new A4 landscape page:

**Always ask Diego which option he wants before running the script**, on
every request, even when his wording seems to name one ("print etiqueta",
"só a DACE") and even if he picked one for the previous label. Ask with
`AskUserQuestion` where the harness has it, else in plain text, and wait for
the answer.

| Option | Mode | Result |
| --- | --- | --- |
| Both | `both` | both stickers turned 90° counter-clockwise (etiqueta below, DACE above), centred vertically, against the left limit |
| Only the etiqueta | `etiqueta` | DACE removed, etiqueta moved left to the limit, same height on the page |
| Only the DACE | `dace` | etiqueta removed, DACE moved left to the limit, same height |

If he says "don't print" / "just the PDF", add `--no-print` (only the PDF is
written); the option is still asked.

- Left limit = `--margin-mm` (default 3 mm: the HP OfficeJet Pro 9730
  reports a 2.96 mm hardware margin on A4).
- The PDF goes to `~/Downloads/<pdf name> <mode>.pdf` (`$COMIC_OUTPUT_DIR`
  replaces `~/Downloads`); the source PDF is never modified.
- Printing uses `lp` at 100 % (`print-scaling=none`, `fit-to-page=false`).
- Never colour: the output PDF is converted to grayscale and the job is sent
  black only (`print-color-mode=monochrome`). Always printed in the lowest quality the printer offers (`print-quality=3`, draft). Do
  not raise the quality unless Diego asks.
  Printer: `--printer`, else `$ETIQUETA_PRINTER`, else the CUPS default,
  else the only printer CUPS sees (the network HP shows up as a temporary
  destination even with no printer added).
- The script fails with the rectangles it found if page 1 does not have
  exactly two sticker borders: look at the page before guessing.

## Agent checklist

1. Ask which option (both / etiqueta / DACE), then run the one he picked.
   His answer is enough to print: no second confirmation; `--no-print` only
   when he says so.
2. Render the output page (`pymupdf` → PNG, ~50 dpi) and look at it: right
   sticker(s), nothing cut, against the left edge.
3. Report the mode, the PDF path and the `lp` job id.
