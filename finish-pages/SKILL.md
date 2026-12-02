---
name: finish-pages
description: Finish the PSDs manga-translator-ptbr writes, the way Diego was finishing them by hand in PhotoCraft - crop the canvas to the page (neighbouring sheet, spine lines and scanner strip cut off), build one repaired art layer "Finished" (the Clean layer, Qwen pixels only where text sat over art, margins pure white with the page number kept, the fold's grey veil taken off full-bleed art) and resize every balloon's text box and font so the text fills the balloon. Takes a PSD or a folder; results go to a new folder in ~/Downloads with a QC sheet per page that the agent checks. Use when Diego asks to "finish the pages", "finaliza as páginas", "crop the PSDs to the page", "clean the margins", "fit the text to the balloons", "faz o acabamento", or after manga-translator-ptbr when the pages are translated and need the last pass before reading/export. Double pages (NNN-MMM) are finished too: only their outer edges are trimmed.
---

# finish-pages - the last pass on translated PSDs

Recorded from Diego finishing pages 120 and 121 by hand (2026-12-01). What he
did, and what the script does instead:

| By hand | Script |
| --- | --- |
| Crop tool, zoomed in, on the page's inner edge, the scan edge and the bottom of the paper | `page_crop.py`: from the guides `add_clean_layer.py` left, moved inward past every straight line that runs along the side |
| Toggle Clean / Qwen clean / Green screen, pick one, clone-stamp what Qwen garbled | `art_repair.with_qwen_text_areas`: Clean everywhere, Qwen only inside the Green screen mask; the agent checks those areas |
| Select the outer margins (not the page number), fill white | `art_repair.whiten_margins` |
| Warp the layer past the canvas, burn the spine glare (full-bleed pages) | `art_repair.repair_spine_strip` (bleeding art stretched over the fold's strip) + `art_repair.remove_spine_veil` |
| (nothing: the footer was still on his pages) | `page_footer.restore_footer`: the page number / running title the translator erased is copied back from `Original` |
| Resize each text box to its balloon and raise the font size | `balloons.py` + `text_fill.mjs` |

## Run

```bash
<repo>/venv/bin/python finish-pages/scripts/finish_pages.py <psd | folder> [--only STEM ...] [--from STEM] [--output DIR] [--page-size WxH] [--no-text-fill] [--no-veil] [--dry-run] [--force] [--resume] [--budget SECONDS]
```

`<repo>` is the image-skills checkout. Needs the shared `venv` (opencv,
numpy), this skill's `node_modules` (`finish-pages/setup.sh`, run by the root
`setup.sh`) and `manga-translator-ptbr/node_modules` (its `text_metrics.mjs`
measures the text).

- Output: `~/Downloads/<source folder> finished/<page>.psd` and
  `_review/<page>.jpg` (+ `_review/<page>_qwen.jpg`); `$COMIC_OUTPUT_DIR`
  replaces `~/Downloads`, `--output` the whole folder. **The input PSDs are
  never modified.**
- **`--page-size WxH`: always pass it for a book.** It is the book's trim
  size in px, read off pages already finished by hand (list their canvas
  sizes with `manga-translator-ptbr/scripts/list_layers.mjs` or any PSD
  reader and take the median; "Portuguese" is `1711x2496`). Without it
  about a third of the crops of the first folder run (2026-12-01, pages
  124-235) were wrong: widths from 1364 to 1898 px for pages that are all
  about 1710 wide.
- `--dry-run` writes only the QC sheets and prints the report lines.
- `--resume --budget 500`: a page takes about 45 s, a shell call 10 minutes
  at most. `--budget` starts no new page after that many seconds (exit 3,
  `BUDGET reached` on stderr) and `--resume` skips the pages an earlier call
  wrote (the QC sheet, for a dry run); repeat until `ALL DONE`.
- This skill is the last step of every `manga-translator-ptbr` run (its
  SKILL.md, "Last step of every mode").
- One JSON line per page: `crop`, `size`, `crop_unsure`, `margins` (sides
  whitened), `spine`, `spine_strip` (`whitened` / `stretched` px), `veil_lift`, `qwen_px`, `footer_restored` (the rectangles copied; a double page has two), `texts_refit` (`"21>26"`),
  `texts_kept`, `review`, `output`. A page it cannot do prints `FAIL` on
  stderr and the run goes on.
- Skipped, with the reason in the line: a PSD that already has a `Finished`
  layer (`--force` redoes it).
- **Double pages** (`NNN-MMM` or a landscape canvas, `"spread": true` in the
  line) are finished like the others, except for the crop: see the rules.

## Workflow

1. **Dry run** the folder or the pages asked for:
   `finish_pages.py <folder> --from 122 --dry-run`.
2. **Look at every `_review/<page>.jpg`** (left: the base layer with the crop
   in red; right: the finished art with the text boxes - green = refit,
   labelled `old>new`, orange = left alone). Check:
   - the red box is the page: no neighbouring sheet inside it, no art outside
     it. `crop_unsure` names what the crop is not sure of: with
     `--page-size`, the axis (`width`, `height`) where no two edges are the
     page size apart, so one side was measured from the other; without it,
     a left/right side cut at the scan's own rectangle because no guide or
     edge line was found. Look at those pages first;
   - margins: white on the right sides, page number still there (`footer_restored` is empty on a page that has one in the scan = not found), nothing of
     the art (a balloon or figure that leaves its panel) cut off;
   - a full-bleed spine edge is not left grey, and not darkened where there
     was no veil (`veil_lift` > 0 means it was corrected).
3. **Look at every `_review/<page>_qwen.jpg`** (base | finished, one row per
   area where text sat over art). The model redraws those areas and sometimes
   garbles them (the tree trunk on page 121). The script does not repair
   that: list the pages and areas that look wrong for Diego - he fixes them
   with the clone stamp on the `Finished` layer.
4. Tell Diego what the sheets show (pages fine, pages with a wrong crop, a
   cut margin, a Qwen artifact, texts left alone), then run without
   `--dry-run` for the pages that are fine. Pages with a wrong crop are not
   written "anyway": say so and leave them for him.

## What the finished PSD holds

Bottom to top: `Original` (visibility as it was; a Smart Object becomes plain
pixels, since its embedded file cannot be cropped), the pipeline's other
image layers **hidden** (`Copy`, `Qwen clean`, `Solid text erased + cut
margin`, `Green screen`, `Clean`), the new `Finished` layer, the text layers
(Layer Style stroke kept), the adjustment layers. All layers are cropped with
the canvas ("Delete Cropped Pixels"); the guides are dropped, they marked the
page edges that are now the canvas edges.

## Rules the scripts follow (change them here, not by hand per page)

- **Crop** (`page_crop.py`). A guide is not followed blindly, because a panel
  border that spans the page looks like a page edge to the guide finder: a
  top/bottom guide deeper than 3 % of the height is ignored, and so is a
  left/right guide with only clean paper outside it. Top and bottom start at
  the canvas border and lose only a scanner strip (up to 5 %). Each side then
  moves inward past the innermost "edge line" within 30 px - a grey step that
  runs along at least half of the side (spine lines, the paper edge).
- **Page size** (`page_size.snap_to_page_size`, with `--page-size`). Every page of a
  book has one trim size. Candidates for a page edge are all the edge lines
  of the image, the guides, the scan's rectangle and the canvas borders; the
  pair that is the page size apart (within 1.2 %) is the page, the one
  closest to the first crop when several fit. A panel border or a tone step
  is then never an edge. Where no pair fits (`crop_unsure` names `width` /
  `height`), the side next to the spine, or the bottom when a scanner strip
  was found, is kept and the other is measured from it; a canvas smaller
  than the page size is left whole. A double page takes only the height.
  Added for the pages held back on the first folder run (2026-12-02):
  the two ends of the scanner background (lines whose brightest tenth is
  still dark) are candidates too, and on their own they are the page when
  within 3 % of the size - the last scans of "Portuguese" are 1.5 % bigger
  (178-179 is 2533 px tall). When no pair fits and only one side of the
  first crop sits on an edge line, the page is measured from that side (the
  paper's outer edge of 222). Only then are weaker lines tried (a step along
  30 % of the side): on a page whose art bleeds off both sides the paper
  edge is no stronger (145).
- **Crop of a double page**. There is no neighbouring sheet beside it, and
  the guide finder often marks its fold or a tone step between its halves.
  Left and right are therefore treated like top and bottom: a guide counts
  only within 8 % of the border, otherwise the side starts at the border and
  loses a strip of spine lines or scanner background. The strip is walked
  line by line and stops at clean paper, so the page's own margin and a
  panel border behind it stay. Top and bottom are measured on each half
  separately (two scans whose strips need not line up). Calibrated on the
  spreads Diego finished by hand (3434 x 2491, 3442 x 2492): 124-125,
  142-143 and 150-151 come out 3431-3438 x 2486-2489. The fold itself is
  whatever `add_clean_layer.py` made of it; no veil is removed on a spread.
  The strip walk stops at a light band wider than 60 px between two lines:
  that is art, not strip (226-227 was cut at a panel border 130 px inside
  the page). Where the walk finds nothing - the paper edge of a bleeding
  spread is too wavy to be an edge line - the side is cut where the scanner
  background ends (178-179, 182-183, 224-225). Only as a fallback: dark art
  that runs to the edge reads as background too (124-125).
- **Base layer**: `Clean`; without it `Solid text erased + cut margin`, then
  `Qwen clean`, then `Copy` (unstraightened). The Qwen layer is rotated by
  the same angle `add_clean_layer.py` straightened `Clean` with.
- **Margins** (`art_repair.py`). The art is the bounding box of the big ink
  components, ignoring ink within 2.5 % of the border. A side has a margin
  when, walking outward from the art, 10 px without ink come before the
  border; from there to the border everything becomes white. Letter-sized
  components above or below the art that do not touch the border are the
  footer and stay. A side with ink all the way (bleed) is not touched, also
  when only one panel on it bleeds.
- **Spine strip** (`art_repair.repair_spine_strip`, single pages). With the
  page size kept, the paper that curves into the fold stays on the canvas as
  a band of scan background and grey lines (80-150 px on pages 131-191).
  Row by row from the spine border: a row with 24 px of clean paper within
  9 % of the width is whitened up to that paper, when at least 100 such rows
  come together (a margin; a white ray inside art is shorter). On the other
  rows the art runs into the fold: the column where it starts is the first
  one that differs from row to row (the strip looks the same in every row),
  and the art from there on is stretched 25 % to reach the border - the Warp
  done by hand. A text box left alone inside that stretched band (4 strip
  widths) is up to one strip width off: look at it. Art as flat as the strip
  (a black panel) is not found and the strip stays (`stretched: 0`).
- **Footer** (`page_footer.py`). manga-translator-ptbr erases the printed
  line under the art ("Saint SEIYA volume I 122") with every other text, and
  nobody translates it, so `Clean` has blank paper there. The line is looked
  for on `Original` (aligned like the base) in the bottom 12 % of the page:
  letter-sized ink joined into lines word by word (at most 60 px apart, and never into something taller than a line: a balloon's outline beside the footer stays out), each one horizontal (at most 2.5 % of the height
  tall, at least 1.5 times wider than tall) with nothing but paper under it
  down to the border on the finished art (the last 0.8 % of the height is
  not looked at: a sliver of scanner strip can sit there) - balloon text has a panel under
  it. When the finished art keeps less than 30 % of that line's ink, the
  line's pixels are copied from `Original` (paper made pure white). Not
  copied: a line a visible text layer already covers, and a footer that is
  still there. A footer printed over bleeding art is not found.
- **Spine veil**: only on the fold side (opposite the cut margin) and only
  when that side has no margin. The black level of each column next to the
  fold is compared with the columns further in; where it is lifted, levels
  bring it back. Paper next to a dark panel is not a veil.
- **Text** (`balloons.py`, `text_fill.mjs`). A box is in a balloon when at
  least 45 % of it lies on one white area smaller than 12 % of the page.
  The text is centred on the balloon and set at the biggest size between 60 %
  and 125 % of its own at which every line stays inside the balloon at its
  own height, 6 % of the balloon kept free along the outline; no text on a
  page is set above 1.1 x the page's median. Both figures are calibrated on
  page 121 as Diego set it (21 pt texts at 25-27 pt): starting from 21 pt the
  script gives 26 / 25 / 26 where he chose 26 / 25 / 25. Boxes over art,
  rotated boxes and hidden layers are left as they are, and so are texts
  whose new boxes would overlap (two texts lettered in one balloon are both
  centred on it: 174-175).

## Tests

```bash
<repo>/venv/bin/python -m unittest discover -s finish-pages/tests
```

Synthetic pages only (no scan or PSD lives in the repo): crop past a spine
line and a scanner strip, the page-size pair of edges winning over a panel border, a guide on a panel border ignored, margins whitened
with the page number kept, a double page losing only its border strips, a bleeding double page losing its scanner background, the strip walk stopping at art, the page measured from its one real edge, the background's two ends on a bigger scan, texts refit onto each other left alone, a bleed page left alone, the fold's strip whitened next to a margin and covered by stretched art on a bleed, an erased footer copied back (and not when it is still there, under a text layer, or has art under it), the veil removed and not
invented, Qwen pixels only inside the mask, the balloon's room.

## Not done by the script

- Repairing the fold of a double page (the Clean layer's repair is kept as it is).
- Repairing what Qwen garbled (step 3).
- Margins next to a panel on a side where another panel bleeds.
- A page whose edges cannot be found (`crop_unsure`).
- Pages of another size than the book's (colour inserts, fold-outs, covers):
  run them without `--page-size` and judge the sheet. On "Portuguese" the
  armour diagrams 230-231 and 232-233 came out right that way; the colour
  insert 229 (cut at its inner frame) and the back cover 235 did not.
- The spine strip where the art at the fold is flat black (222), and a band
  of the sheets underneath beside a bleeding spread (178-179, 85 px).
