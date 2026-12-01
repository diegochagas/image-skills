#!/usr/bin/env node
// Font size and box for texts that should fill their balloon, measured with
// the real fonts (manga-translator-ptbr's text_metrics.mjs: Photoshop's wrap
// and leading rules, fonts found through fontconfig).
//
//   node text_fill.mjs <request.json>      -> JSON on stdout
//   request: [{index, text, font, size, room: {cx, cy, top, step, half: []}}]
//            (room = balloons.py's balloon_room: usable half-width per row)
//   answer:  [{index, size, from, box: {left, top, right, bottom}}]
//
// Per text: the biggest whole size between SHRINK_LIMIT and GROW_LIMIT times
// its own at which the wrapped lines, centred on the balloon's centre, each
// stay inside the balloon at their own height - so a round balloon takes
// short lines at the top and bottom and long ones in the middle, as a
// letterer sets it. Several box widths are tried per size; the widest that
// fits wins (fewer lines). A text that fits at no size is left out (its
// layer stays as it is). Then no text is set bigger than UNIFORM times the
// page's median, so one roomy balloon does not shout.
import * as fs from 'fs';
import { wrapLines, measure, needsBox } from '../../manga-translator-ptbr/scripts/text_metrics.mjs';

const GROW_LIMIT = 1.25;     // by hand 21 pt texts were set at 25-27 pt (page 121)
const SHRINK_LIMIT = 0.6;
const UNIFORM = 1.1;
const LEADING = 1.2;        // Photoshop auto leading, as in text_metrics.mjs
const WIDTH_STEPS = 15;     // box widths tried per size, from the balloon's widest row down to NARROWEST of it
const NARROWEST = 0.4;
const LINE_MARGIN = 0.96;   // usable share of a row (the wrap estimate's safety margin)

/** Usable width of the balloon over the rows y0..y1 (page px); 0 outside it. */
function roomBetween(room, y0, y1) {
  const first = Math.floor((y0 - room.top) / room.step), last = Math.ceil((y1 - room.top) / room.step);
  if (first < 0 || last >= room.half.length) return 0;
  let narrowest = Infinity;
  for (let row = first; row <= last; row++) narrowest = Math.min(narrowest, room.half[row]);
  return 2 * narrowest;
}

/** The box (page px) of `item` set at `size` in a box `width` wide, or null when a line leaves the balloon. */
function layout(item, size, width) {
  const { lines, longest } = wrapLines(item.text, item.font, size, width);
  if (longest > width * LINE_MARGIN) return null;
  const need = needsBox(item.text, item.font, size, width);
  const height = need.height + need.descent;
  const top = item.room.cy - height / 2;
  for (let line = 0; line < lines.length; line++) {
    const lineTop = top + line * size * LEADING;
    const lineWidth = measure(lines[line], item.font, size).width;
    if (lineWidth > roomBetween(item.room, lineTop, lineTop + size) * LINE_MARGIN) return null;
  }
  return { left: Math.round(item.room.cx - width / 2), top: Math.round(top),
    right: Math.round(item.room.cx + width / 2), bottom: Math.round(top + height) };
}

/** Widest box that holds `item` at `size`, or null. */
function boxAt(item, size) {
  const widest = 2 * Math.max(...item.room.half);
  for (let step = 0; step <= WIDTH_STEPS; step++) {
    const box = layout(item, size, widest * (1 - (1 - NARROWEST) * step / WIDTH_STEPS));
    if (box) return box;
  }
  return null;
}

/** Biggest size within the limits that fits the balloon, or null. */
function biggestSize(item, ceiling) {
  const top = Math.min(Math.floor(item.size * GROW_LIMIT), ceiling);
  for (let size = top; size >= Math.ceil(item.size * SHRINK_LIMIT); size--) {
    if (boxAt(item, size)) return size;
  }
  return null;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

const request = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const free = request.map((item) => ({ item, size: biggestSize(item, Infinity) })).filter((entry) => entry.size !== null);
const cap = free.length ? Math.round(median(free.map((entry) => entry.size)) * UNIFORM) : 0;
const answer = free.map(({ item, size }) => {
  const final = size > cap ? biggestSize(item, cap) ?? size : size;
  return { index: item.index, size: final, from: item.size, box: boxAt(item, final) };
});
console.log(JSON.stringify(answer));
