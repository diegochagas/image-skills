#!/usr/bin/env python3
"""The layers of one pipeline PSD as canvas-sized images, read through psd_finish.mjs.

    page = load_page(psd_path, work_dir)     # PageLayers
    page.base        the straightened art the finished page starts from (BGR, canvas size)
    page.qwen        the "Qwen clean" pixels aligned with `base`, or None
    page.green       the "Green screen" alpha aligned with `base` (all zero when there is none)

"Clean" is the base when the PSD has it (add_clean_layer.py: straightened, spread middle
repaired); otherwise the first of BASE_FALLBACKS that exists, unstraightened.
"""
import json
import os
import subprocess
import sys
from typing import Dict, List, NamedTuple, Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "manga-translator-ptbr", "scripts"))
import page_guides  # noqa: E402  (deskew/rotate: the same straightening add_clean_layer.py applied)

CLEAN = "Clean"
SOLID = "Solid text erased + cut margin"
QWEN = "Qwen clean"
GREEN = "Green screen"
ORIGINAL = "Original"
BASE_FALLBACKS = (SOLID, QWEN, "Copy")
DUMPED = (CLEAN, SOLID, QWEN, GREEN, "Copy", ORIGINAL)
NODE_HEAP_MB = 6144       # the PSDs hold several full-page layers


class PageLayers(NamedTuple):
    """What finish_pages.py needs from one PSD. `meta` is psd_finish.mjs's dump."""
    meta: Dict
    base: np.ndarray
    base_name: str
    qwen: Optional[np.ndarray]
    green: np.ndarray
    original: Optional[np.ndarray] = None    # the scan itself, aligned with the base (page_footer.py reads the footer off it)


def run_node(script: str, *args: str) -> str:
    """Runs one of this skill's node scripts; its stdout. Raises with the script's stderr on failure."""
    done = subprocess.run(["node", f"--max-old-space-size={NODE_HEAP_MB}", os.path.join(HERE, script), *args],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{script} {' '.join(args)} failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def layer_named(meta: Dict, name: str) -> Optional[Dict]:
    """The dumped raster layer called `name`, or None."""
    return next((l for l in meta["layers"] if l["name"] == name and l.get("png")), None)


def on_canvas(meta: Dict, layer: Dict, flags: int, fill: int) -> np.ndarray:
    """A layer's pixels placed on a canvas-sized image filled with `fill`."""
    pixels = cv2.imread(layer["png"], flags)
    canvas = np.full((meta["height"], meta["width"], pixels.shape[2]), fill, np.uint8)
    canvas[layer["top"]:layer["top"] + pixels.shape[0], layer["left"]:layer["left"] + pixels.shape[1]] = pixels
    return canvas


def base_layer(meta: Dict) -> Dict:
    """The layer the finished art starts from. Raises when the PSD has none of the pipeline's layers."""
    for name in (CLEAN, *BASE_FALLBACKS):
        layer = layer_named(meta, name)
        if layer:
            return layer
    names = [l["name"] for l in meta["layers"]]
    raise RuntimeError(f"no art layer to finish: expected one of {(CLEAN, *BASE_FALLBACKS)}, PSD has {names}")


def straightening_angle(meta: Dict, base: Dict) -> float:
    """The rotation add_clean_layer.py gave "Clean" (measured again on its source); 0 for any other base."""
    solid = layer_named(meta, SOLID)
    if base["name"] != CLEAN or solid is None:
        return 0.0
    return page_guides.deskew(cv2.imread(solid["png"]))[1]


def aligned(image: np.ndarray, angle: float) -> np.ndarray:
    """`image` rotated like the base (page_guides.rotate about the centre, edges replicated)."""
    if image.shape[2] == 4:      # alpha travels as its own 3-channel image
        return page_guides.rotate(cv2.merge([image[..., 3]] * 3), angle, transparent=False)[..., :1]
    return page_guides.rotate(image, angle, transparent=False)


def load_page(psd: str, work: str) -> PageLayers:
    """Dumps `psd` into `work` and returns its layers on the canvas, aligned with the base."""
    run_node("psd_finish.mjs", "dump", psd, work, "--layers", ",".join(DUMPED))
    with open(os.path.join(work, "meta.json"), encoding="utf-8") as handle:
        meta = json.load(handle)
    base = base_layer(meta)
    angle = straightening_angle(meta, base)
    qwen_layer, green_layer = layer_named(meta, QWEN), layer_named(meta, GREEN)
    base_image = on_canvas(meta, base, cv2.IMREAD_COLOR, 255)
    qwen = None
    if qwen_layer and base["name"] != QWEN:
        # outside its own rectangle (the cut margin) the Qwen layer has nothing: the base shows there
        qwen = aligned(on_canvas(meta, qwen_layer, cv2.IMREAD_COLOR, 255), angle)
    green = np.zeros((meta["height"], meta["width"]), np.uint8)
    if green_layer:
        green = aligned(on_canvas(meta, green_layer, cv2.IMREAD_UNCHANGED, 0), angle)[..., 0]
    scan = layer_named(meta, ORIGINAL)
    original = aligned(on_canvas(meta, scan, cv2.IMREAD_COLOR, 255), angle) if scan else None
    return PageLayers(meta, base_image, base["name"], qwen, green, original)


def raster_names(meta: Dict) -> List[str]:
    """Names of the PSD's raster layers, bottom to top."""
    return [l["name"] for l in meta["layers"] if l["kind"] == "raster"]


def page_rect(meta: Dict) -> tuple:
    """(left, top, right, bottom) of the scan itself inside the canvas: the "Original" layer, else the canvas."""
    original = next((l for l in meta["layers"] if l["name"] == ORIGINAL and l["right"] > l["left"]), None)
    if original is None:
        return 0, 0, meta["width"], meta["height"]
    return original["left"], original["top"], original["right"], original["bottom"]
