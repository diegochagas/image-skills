#!/usr/bin/env python3
"""Lay out page 1 of a Mercado Livre `*_labels.pdf` and print it.

Modes (positional, required: the agent asks which one, never assumes):
  both      etiqueta + DACE turned 90° counter-clockwise, centred vertically,
            against the left limit of the printable area
  etiqueta  only the shipping label, moved to the left limit
  dace      only the DACE, moved to the left limit

The laid-out PDF is written to ~/Downloads (or $COMIC_OUTPUT_DIR) as
`<pdf name> <mode>.pdf`, then sent to the printer with `lp` unless
--no-print. Only page 1 is ever used.

Example:
  print_etiqueta.py ~/Downloads/1234_labels.pdf etiqueta --no-print
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pymupdf

from etiqueta_layout import MODES, build_layout

# HP OfficeJet Pro 9730 reports media-left-margin=296 (1/100 mm) for A4.
DEFAULT_MARGIN_MM = 3.0
PRINTER_ENV = "ETIQUETA_PRINTER"
# Labels never need colour ink or quality: black only, IPP print-quality 3 = draft,
# the lowest the OfficeJet reports (draft, normal, high).
INK_SAVING_OPTIONS = ("print-color-mode=monochrome", "print-quality=3")


def output_path(source: Path, mode: str, explicit: Path | None) -> Path:
    """`<root>/<pdf stem> <mode>.pdf`, root = $COMIC_OUTPUT_DIR or ~/Downloads."""
    if explicit:
        return explicit
    root = Path(os.environ.get("COMIC_OUTPUT_DIR") or Path.home() / "Downloads")
    return root / f"{source.stem} {mode}.pdf"


def _lpstat(flag: str) -> str:
    result = subprocess.run(["lpstat", flag], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def pick_printer(requested: str | None) -> str:
    """--printer, else $ETIQUETA_PRINTER, else the CUPS default, else the only printer found."""
    chosen = requested or os.environ.get(PRINTER_ENV)
    if chosen:
        return chosen
    default = _lpstat("-d")
    if ":" in default and "no system default" not in default:
        return default.split(":", 1)[1].strip()
    found = _lpstat("-e").split()
    if len(found) != 1:
        raise SystemExit(f"cannot choose a printer, found {found or 'none'}; "
                         f"pass --printer NAME or set {PRINTER_ENV}")
    return found[0]


def lp_command(pdf: Path, printer: str) -> list[str]:
    """The `lp` call: A4 at 100 % (no fit-to-page), black only, draft quality.

    Example: lp_command(Path("a.pdf"), "HP")[:3] -> ["lp", "-d", "HP"]
    """
    options = ("media=A4", "print-scaling=none", "fit-to-page=false", *INK_SAVING_OPTIONS)
    return ["lp", "-d", printer, *(arg for option in options for arg in ("-o", option)), str(pdf)]


def print_pdf(pdf: Path, printer: str) -> str:
    """Send the PDF with `lp_command` and return lp's job line."""
    cmd = lp_command(pdf, printer)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"lp failed for {printer!r}: {result.stderr.strip()}")
    return result.stdout.strip()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path, help="Mercado Livre *_labels.pdf")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--margin-mm", type=float, default=DEFAULT_MARGIN_MM,
                        help=f"left printable limit in mm (default {DEFAULT_MARGIN_MM})")
    parser.add_argument("--output", type=Path, help="exact output PDF path")
    parser.add_argument("--printer", help=f"CUPS printer (default: ${PRINTER_ENV}, CUPS default, only printer)")
    parser.add_argument("--no-print", action="store_true", help="only write the PDF")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.pdf.is_file():
        raise SystemExit(f"not a file: {args.pdf}")
    with pymupdf.open(args.pdf) as source:
        laid_out = build_layout(source, args.mode, args.margin_mm)
    out = output_path(args.pdf, args.mode, args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    laid_out.save(out, garbage=3, deflate=True)
    print(f"wrote {out}")
    if args.no_print:
        return 0
    printer = pick_printer(args.printer)
    print(f"printed on {printer}: {print_pdf(out, printer)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
