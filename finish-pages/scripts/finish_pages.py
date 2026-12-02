#!/usr/bin/env python3
"""Finish pipeline PSDs the way they were being finished by hand: crop to the page, one repaired
art layer, text filling its balloons.

    finish_pages.py <psd | folder> [--only STEM ...] [--from STEM] [--output DIR] [--page-size WxH]
                    [--no-text-fill] [--no-veil] [--dry-run] [--force] [--resume] [--budget SECONDS]

Per PSD (a manga-translator-ptbr result, ideally with the "Clean" layer of add_clean_layer.py):
  1. the canvas is cropped to the page (page_crop.py): the neighbouring sheet, the spine lines
     and the scanner strip go, every layer and text box moves with the page. --page-size gives
     the book's trim size (from pages already finished by hand): of all the lines that could be
     a page edge, the pair that far apart is used, so a panel border is never taken for one;
  2. a new layer "Finished" is added above the other image layers (art_repair.py): the Clean
     layer, with the Qwen pixels only where text sat over art, margins pure white (page number
     kept), and on a page whose art runs to the spine the fold's grey veil taken off the blacks.
     The other image layers stay in the file, hidden (the Original keeps its visibility);
  3. every text box that sits in a balloon is resized to the balloon and its font grown (or
     shrunk) until the text fills it (balloons.py + text_fill.mjs); boxes over art are left as they are.

Output: <DIR>/<name>.psd plus QC sheets in <DIR>/_review/ (default DIR ~/Downloads/<source
folder> finished, or $COMIC_OUTPUT_DIR/...). The input PSDs are never modified. A PSD that
already has a "Finished" layer is skipped (--force finishes it again from its other layers). A
double page (NNN-MMM or a landscape canvas) is only trimmed on its left and right sides; its
fold is whatever the Clean layer made of it.
--dry-run prints each page's crop and repairs and writes only the QC sheets.
--resume --budget 500 lets a folder be finished over several shell calls (repeat until "ALL DONE").

Example: finish_pages.py ~/Downloads/Portuguese --from 122
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import art_repair  # noqa: E402
import balloons  # noqa: E402
import page_footer  # noqa: E402
import page_layers  # noqa: E402
import review_sheet  # noqa: E402
from page_crop import Box, crop_box, unsure_sides  # noqa: E402
from page_size import snap_to_page_size  # noqa: E402

FINISHED = "Finished"
SPREAD_NAME = re.compile(r"^\d+-\d+$")     # 124-125: two pages in one file
EXIT_BUDGET = 3                              # --budget ran out: call again with --resume
SPREAD_ASPECT = 1.15                         # ... or a canvas this much wider than tall


def out_root() -> str:
    return os.environ.get("COMIC_OUTPUT_DIR") or os.path.expanduser("~/Downloads")


def spine_side(meta: Dict) -> Optional[str]:
    """The side the fold is on: opposite the cut margin (the strip of the next sheet). None = no cut margin."""
    left, _, right, _ = page_layers.page_rect(meta)
    if left > 0 and right >= meta["width"]:
        return "right"
    if right < meta["width"] and left == 0:
        return "left"
    return None


def is_spread(stem: str, meta: Dict) -> bool:
    """True for a double page: its left and right sides are only trimmed (page_crop.py, spread=True)."""
    return bool(SPREAD_NAME.match(stem)) or meta["width"] > SPREAD_ASPECT * meta["height"]


def text_rects(texts: List[Dict], crop: Box) -> List[art_repair.Rect]:
    """The visible text boxes in the cropped page's px. Example: -> [Rect(310, 420, 520, 610)]."""
    return [art_repair.Rect(int(t["box"]["left"]) - crop.left, int(t["box"]["top"]) - crop.top,
                            int(t["box"]["right"]) - crop.left, int(t["box"]["bottom"]) - crop.top)
            for t in texts if not t["hidden"]]


def finished_art(page: page_layers.PageLayers, crop: Box, veil: bool, spread: bool = False) -> Tuple[np.ndarray, Dict]:
    """(the repaired art, cropped to the page; what was done to it)."""
    art = page.base if page.qwen is None else art_repair.with_qwen_text_areas(page.base, page.qwen, page.green)
    art = art[crop.top:crop.bottom, crop.left:crop.right]
    spine, lift, strip = spine_side(page.meta), 0.0, {}
    if spine and not spread:
        art, strip = art_repair.repair_spine_strip(art, spine)
    art, margins = art_repair.whiten_margins(art)
    if veil and spine and spine not in margins:
        art, lift = art_repair.remove_spine_veil(art, spine)
    footer = []
    if page.original is not None:
        art, footer = page_footer.restore_footer(art, page.original[crop.top:crop.bottom, crop.left:crop.right],
                                                 text_rects(page.meta["texts"], crop))
    redrawn = int((page.green[crop.top:crop.bottom, crop.left:crop.right] > 0).sum()) if page.qwen is not None else 0
    return art, {"margins": margins, "spine": spine, "spine_strip": strip, "veil_lift": round(lift, 1), "qwen_px": redrawn,
                 "footer_restored": [list(line) for line in footer]}


def cropped_text(text: Dict, crop: Box) -> Dict:
    """A dumped text record with its box in the cropped page's px."""
    box = text["box"]
    moved = {"left": box["left"] - crop.left, "top": box["top"] - crop.top,
             "right": box["right"] - crop.left, "bottom": box["bottom"] - crop.top}
    return {**text, "box": moved}


def fill_requests(texts: List[Dict], art: np.ndarray) -> List[Dict]:
    """One text_fill.mjs request per visible, unrotated text box that sits in a balloon."""
    gray = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    requests = []
    for text in texts:
        if text["hidden"] or not text["plain"] or not text["text"].strip():
            continue
        box = text["box"]
        room = balloons.balloon_room(gray, balloons.Rect(*(int(round(box[k])) for k in ("left", "top", "right", "bottom"))))
        if room is not None:
            requests.append({"index": text["index"], "text": text["text"], "font": text["font"], "size": text["size"],
                             "room": room})
    return requests


def text_edits(texts: List[Dict], art: np.ndarray, work: str) -> List[Dict]:
    """New size and box for the texts that can fill their balloon: [{index, size, from, box}]."""
    requests = fill_requests(texts, art)
    if not requests:
        return []
    request_file = os.path.join(work, "text_fill.json")
    with open(request_file, "w", encoding="utf-8") as handle:
        json.dump(requests, handle)
    return balloons.apart(json.loads(page_layers.run_node("text_fill.mjs", request_file)))


def reviewed_texts(texts: List[Dict], edits: List[Dict]) -> List[Dict]:
    """Every visible text as the QC sheet draws it: refit ones with their new box and old size."""
    by_index = {edit["index"]: edit for edit in edits}
    shown = []
    for text in texts:
        if text["hidden"]:
            continue
        edit = by_index.get(text["index"])
        shown.append({"box": edit["box"], "size": edit["size"], "from": edit["from"]} if edit
                     else {"box": text["box"], "size": text["size"], "from": None})
    return shown


def write_plan(page: page_layers.PageLayers, crop: Box, art: np.ndarray, edits: List[Dict], work: str) -> str:
    """The plan file psd_finish.mjs apply reads; returns its path."""
    art_png = os.path.join(work, "finished.png")
    cv2.imwrite(art_png, art)
    rasters = page_layers.raster_names(page.meta)
    plan = {"crop": crop._asdict(), "art": {"png": art_png, "name": FINISHED, "above": rasters[-1]},
            "hide": [name for name in rasters if name != page_layers.ORIGINAL],
            "texts": [{"index": e["index"], "size": e["size"], "box": e["box"]} for e in edits]}
    plan_file = os.path.join(work, "plan.json")
    with open(plan_file, "w", encoding="utf-8") as handle:
        json.dump(plan, handle)
    return plan_file


def page_crop_box(page: page_layers.PageLayers, spread: bool, page_size: Optional[Tuple[int, int]]) -> Tuple[Box, List[str]]:
    """(the crop of one page, what is unsure about it). With `page_size` the crop is snapped to the
    book's trim size; a double page keeps its own width and takes only the height."""
    gray = cv2.cvtColor(page.base, cv2.COLOR_BGR2GRAY)
    rect = Box(*page_layers.page_rect(page.meta))
    crop = crop_box(gray, page.meta["guides"], rect, spread)
    if page_size is None:
        return crop, unsure_sides(crop, rect, page.meta["width"])
    want = (crop.right - crop.left, page_size[1]) if spread else page_size
    return snap_to_page_size(gray, page.meta["guides"], rect, crop, want, spine_side(page.meta))


def page_report(page: page_layers.PageLayers, crop: Box, unsure: List[str]) -> Dict:
    """Canvas and crop figures of one page for its report line."""
    return {"canvas": [page.meta["width"], page.meta["height"]], "crop": list(crop),
            "size": [crop.right - crop.left, crop.bottom - crop.top], "crop_unsure": unsure}


def finish(psd: str, out_dir: str, a: argparse.Namespace) -> Dict:
    """Finishes one PSD; returns its report (also when --dry-run wrote only the QC sheets)."""
    stem = Path(psd).stem
    with tempfile.TemporaryDirectory(prefix="finish_pages_") as work:
        page = page_layers.load_page(psd, work)
        if FINISHED in page_layers.raster_names(page.meta) and not a.force:
            return {"page": stem, "skipped": f'already has a "{FINISHED}" layer (--force redoes it)'}
        spread = is_spread(stem, page.meta)
        crop, unsure = page_crop_box(page, spread, a.page_size)
        art, repairs = finished_art(page, crop, veil=not a.no_veil, spread=spread)
        texts = [cropped_text(text, crop) for text in page.meta["texts"]]
        edits = [] if a.no_text_fill else text_edits(texts, art, work)
        review = review_sheet.write_review(os.path.join(out_dir, "_review", stem), page.base, tuple(crop), art,
                                           reviewed_texts(texts, edits), page.green)
        dest = None
        if not a.dry_run:
            dest = os.path.join(out_dir, f"{stem}.psd")
            page_layers.run_node("psd_finish.mjs", "apply", psd, write_plan(page, crop, art, edits, work), dest)
    return {"page": stem, "spread": spread, "base": page.base_name, **page_report(page, crop, unsure), **repairs,
            "texts_refit": [f'{e["from"]:g}>{e["size"]:g}' for e in edits],
            "texts_kept": len([t for t in texts if not t["hidden"]]) - len(edits), "review": review, "output": dest}


def selected(source: str, only: Optional[List[str]], start: Optional[str]) -> List[str]:
    """The PSDs to finish, in page order. Example: selected("~/Downloads/Portuguese", None, "122")."""
    if os.path.isfile(source):
        return [source]
    files = sorted(str(p) for p in Path(source).glob("*.psd"))
    if only:
        files = [f for f in files if Path(f).stem in set(only)]
    if start:
        files = [f for f in files if Path(f).stem >= start]
    return files


def parse_size(text: str) -> Tuple[int, int]:
    """"1711x2496" -> (1711, 2496). Raises argparse's error for anything else."""
    match = re.fullmatch(r"(\d+)x(\d+)", text.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT in px such as 1711x2496, got {text!r}")
    return int(match.group(1)), int(match.group(2))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="a PSD or a folder of PSDs")
    ap.add_argument("--only", nargs="+", metavar="STEM", help="only these pages (file names without .psd)")
    ap.add_argument("--from", dest="start", metavar="STEM", help="only pages that sort at or after this one")
    ap.add_argument("--output", help="folder for the finished PSDs and _review/")
    ap.add_argument("--page-size", type=parse_size, metavar="WxH",
                    help="the book's page size in px (e.g. 1711x2496): every crop is snapped to it")
    ap.add_argument("--no-text-fill", action="store_true", help="leave every text box as it is")
    ap.add_argument("--no-veil", action="store_true", help="do not touch the grey veil next to the spine")
    ap.add_argument("--dry-run", action="store_true", help="write only the QC sheets")
    ap.add_argument("--force", action="store_true", help='finish again a PSD that already has a "Finished" layer')
    ap.add_argument("--resume", action="store_true", help="skip pages an earlier call already wrote")
    ap.add_argument("--budget", type=int, metavar="SECONDS",
                    help=f"start no new page after this long (exit {EXIT_BUDGET}); a page takes about 45 s")
    return ap.parse_args()


def output_dir(source: str, override: Optional[str]) -> str:
    """Where the finished PSDs go. Example: ("/x/Portuguese", None) -> "~/Downloads/Portuguese finished"."""
    folder = os.path.basename(source if os.path.isdir(source) else os.path.dirname(source))
    return override or os.path.join(out_root(), f"{folder} finished")


def already_done(psd: str, out_dir: str, dry_run: bool) -> bool:
    """True when an earlier call wrote this page's result (its QC sheet, for a dry run)."""
    stem = Path(psd).stem
    done = os.path.join(out_dir, "_review", f"{stem}.jpg") if dry_run else os.path.join(out_dir, f"{stem}.psd")
    return os.path.exists(done)


def run_pages(files: List[str], out_dir: str, a: argparse.Namespace) -> int:
    """Finishes `files` one by one. 0 = all done, 1 = a page failed, EXIT_BUDGET = --budget ran out
    before the last page (call again with --resume)."""
    start, status = time.monotonic(), 0
    for psd in files:
        if a.resume and already_done(psd, out_dir, a.dry_run):
            continue
        if a.budget and time.monotonic() - start > a.budget:
            print("BUDGET reached", file=sys.stderr, flush=True)
            return EXIT_BUDGET
        try:
            print(json.dumps(finish(psd, out_dir, a), ensure_ascii=False), flush=True)
        except Exception as error:  # one bad page must not stop the folder
            print(f"FAIL {psd}: {error}", file=sys.stderr, flush=True)
            status = 1
    print("ALL DONE", file=sys.stderr, flush=True)
    return status


def main() -> int:
    a = parse_args()
    source = os.path.abspath(os.path.expanduser(a.source))
    if not os.path.exists(source):
        print(f"finish_pages: no such file or folder: {source}", file=sys.stderr)
        return 2
    out_dir = output_dir(source, a.output)
    os.makedirs(os.path.join(out_dir, "_review"), exist_ok=True)
    return run_pages(selected(source, a.only, a.start), out_dir, a)


if __name__ == "__main__":
    sys.exit(main())
