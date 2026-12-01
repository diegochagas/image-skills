#!/usr/bin/env node
// PSD side of finish_pages.py (ag-psd + canvas): reads what the Python side
// needs to decide, then writes the finished file.
//
//   node psd_finish.mjs dump <psd> <dir> --layers "Clean,Qwen clean,..."
//     writes <dir>/meta.json {width, height, guides: [{direction, location}],
//     layers: [{index, name, kind: raster|text|other, left, top, right,
//     bottom, hidden, png (only for the --layers names)}], texts: [{index,
//     name, text, font, size, align, plain, box: {left, top, right, bottom}}]}
//   node psd_finish.mjs apply <psd> <plan.json> <out.psd>
//     plan {crop: {left, top, right, bottom}, art: {png, name, above},
//     hide: [layer names], texts: [{index, size, box}]}
//     -> canvas cropped to `crop` (pixels outside are deleted, like the Crop
//     tool with "Delete Cropped Pixels"), the finished art added as a new
//     layer above `art.above`, the `hide` layers hidden, text boxes moved with
//     the page and given their new size/box. Adjustment layers, layer styles
//     and the text itself are written back as read.
import * as fs from 'fs';
import * as path from 'path';
import { readPsd, writePsdBuffer, initializeCanvas } from 'ag-psd';
import { createCanvas, createImageData, loadImage } from 'canvas';

initializeCanvas(createCanvas, createImageData);

const READ_OPTIONS = { useImageData: true, skipCompositeImageData: true, skipThumbnail: true };

function optionValue(args, name, fallback) {
  const at = args.indexOf(name);
  return at === -1 ? fallback : args[at + 1];
}

/** PNG bytes of an ag-psd imageData. Example: pngOf(layer.imageData) -> Buffer */
function pngOf(imageData) {
  const { data, width, height } = imageData;
  const canvas = createCanvas(width, height);
  const clamped = new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength);
  canvas.getContext('2d').putImageData(createImageData(clamped, width, height), 0, 0);
  return canvas.toBuffer('image/png');
}

/** ag-psd imageData of a PNG file. Example: await imageDataOf('art.png') */
async function imageDataOf(pngPath) {
  const img = await loadImage(pngPath);
  const ctx = createCanvas(img.width, img.height).getContext('2d');
  ctx.drawImage(img, 0, 0);
  const { data } = ctx.getImageData(0, 0, img.width, img.height);
  return { width: img.width, height: img.height, data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
}

function hasPixels(layer) {
  return Boolean(layer.imageData && layer.imageData.width > 0 && layer.imageData.height > 0);
}

/** Page rectangle of a paragraph text box; `plain` = not rotated or scaled. */
function textRecord(layer, index) {
  const t = layer.text;
  const [a, b, c, d, tx, ty] = t.transform || [1, 0, 0, 1, layer.left || 0, layer.top || 0];
  const bb = t.boxBounds || [0, 0, 0, 0];
  const style = t.style || {};
  const run = (t.styleRuns || [])[0]?.style || {};
  return {
    index, name: layer.name, text: t.text, hidden: Boolean(layer.hidden),
    font: style.font?.name || run.font?.name || 'CCWildWords-Regular',
    size: style.fontSize || run.fontSize || 12,
    align: t.paragraphStyle?.justification || 'center',
    plain: a === 1 && d === 1 && b === 0 && c === 0 && t.shapeType === 'box',
    box: { left: tx + bb[0], top: ty + bb[1], right: tx + bb[2], bottom: ty + bb[3] },
  };
}

function layerRecord(layer, index, dir, wanted) {
  const record = { index, name: layer.name, left: layer.left ?? 0, top: layer.top ?? 0,
    right: layer.right ?? 0, bottom: layer.bottom ?? 0, hidden: Boolean(layer.hidden) };
  if (layer.text) return { ...record, kind: 'text' };
  if (!hasPixels(layer)) return { ...record, kind: 'other' };
  if (wanted.has(layer.name)) {
    record.png = path.join(dir, `layer${index}.png`);
    fs.writeFileSync(record.png, pngOf(layer.imageData));
  }
  return { ...record, kind: 'raster' };
}

function dump(psdPath, dir, wanted) {
  const psd = readPsd(fs.readFileSync(psdPath), READ_OPTIONS);
  fs.mkdirSync(dir, { recursive: true });
  const children = psd.children || [];
  const meta = {
    width: psd.width, height: psd.height,
    guides: psd.imageResources?.gridAndGuidesInformation?.guides || [],
    layers: children.map((layer, index) => layerRecord(layer, index, dir, wanted)),
    texts: children.map((layer, index) => (layer.text ? textRecord(layer, index) : null)).filter(Boolean),
  };
  fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta));
  console.log(`dump: ${psd.width}x${psd.height}, ${children.length} layer(s)`);
}

/** Pixels of `imageData` (placed at left/top) that fall inside `crop`, or null. */
function croppedPixels(imageData, left, top, crop) {
  const x0 = Math.max(left, crop.left), y0 = Math.max(top, crop.top);
  const x1 = Math.min(left + imageData.width, crop.right), y1 = Math.min(top + imageData.height, crop.bottom);
  if (x1 <= x0 || y1 <= y0) return null;
  const width = x1 - x0, height = y1 - y0;
  const data = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    const from = ((y0 - top + row) * imageData.width + (x0 - left)) * 4;
    data.set(imageData.data.subarray(from, from + width * 4), row * width * 4);
  }
  return { left: x0 - crop.left, top: y0 - crop.top, imageData: { width, height, data } };
}

function cropRaster(layer, crop) {
  const kept = croppedPixels(layer.imageData, layer.left, layer.top, crop);
  // a Smart Object's embedded file cannot be cropped: it becomes plain pixels
  delete layer.placedLayer;
  if (!kept) {
    delete layer.imageData;
    Object.assign(layer, { left: 0, top: 0, right: 0, bottom: 0 });
    return;
  }
  Object.assign(layer, { left: kept.left, top: kept.top, right: kept.left + kept.imageData.width,
    bottom: kept.top + kept.imageData.height, imageData: kept.imageData });
}

/** Text layers keep no pixels: Photoshop re-renders them on open, and non-zero
 *  bounds with empty channels crash GIMP's PSD loader. */
function placeTextLayer(layer, left, top) {
  Object.assign(layer, { left: Math.round(left), top: Math.round(top), right: Math.round(left), bottom: Math.round(top) });
  delete layer.imageData; delete layer.canvas;
}

function shiftText(layer, crop) {
  const t = layer.text;
  const [a, b, c, d, tx, ty] = t.transform || [1, 0, 0, 1, layer.left || 0, layer.top || 0];
  t.transform = [a, b, c, d, tx - crop.left, ty - crop.top];
  placeTextLayer(layer, (layer.left || 0) - crop.left, (layer.top || 0) - crop.top);
}

function shiftMask(layer, crop) {
  const mask = layer.mask;
  if (!mask || hasPixels(mask)) return;   // a painted mask stays as read
  Object.assign(mask, { left: 0, top: 0, right: 0, bottom: 0 });
}

function cropLayers(psd, crop) {
  for (const layer of psd.children || []) {
    if (layer.text) shiftText(layer, crop);
    else if (hasPixels(layer)) cropRaster(layer, crop);
    else Object.assign(layer, { left: 0, top: 0, right: 0, bottom: 0 });
    shiftMask(layer, crop);
  }
  psd.width = crop.right - crop.left;
  psd.height = crop.bottom - crop.top;
  psd.linkedFiles = [];
  // the guides marked the page edges, which are now the canvas edges
  if (psd.imageResources?.gridAndGuidesInformation) psd.imageResources.gridAndGuidesInformation.guides = [];
}

/** New font size and box (page px, after the crop) for one plain text layer. */
function setTextBox(layer, edit) {
  const t = layer.text;
  const width = edit.box.right - edit.box.left, height = edit.box.bottom - edit.box.top;
  t.transform = [1, 0, 0, 1, edit.box.left, edit.box.top];
  t.boxBounds = [0, 0, width, height];
  Object.assign(t, { left: 0, top: 0, right: width, bottom: height });
  t.style = { ...(t.style || {}), fontSize: edit.size };
  for (const run of t.styleRuns || []) run.style = { ...(run.style || {}), fontSize: edit.size };
  placeTextLayer(layer, edit.box.left, edit.box.top);
}

function insertArt(psd, art, imageData) {
  const at = psd.children.findIndex((layer) => layer.name === art.above);
  if (at === -1) {
    const names = psd.children.map((layer) => layer.name).join(', ');
    throw new Error(`art.above "${art.above}" is not a top-level layer (has: ${names})`);
  }
  psd.children.splice(at + 1, 0, { name: art.name, left: 0, top: 0, right: imageData.width, bottom: imageData.height, imageData });
}

async function apply(psdPath, planPath, outPath) {
  const plan = JSON.parse(fs.readFileSync(planPath, 'utf8'));
  const psd = readPsd(fs.readFileSync(psdPath), READ_OPTIONS);
  // text edits use the dump's indexes, so they are resolved before a layer is inserted
  const edits = (plan.texts || []).map((edit) => ({ edit, layer: psd.children[edit.index] }));
  cropLayers(psd, plan.crop);
  const artPixels = await imageDataOf(plan.art.png);
  if (artPixels.width !== psd.width || artPixels.height !== psd.height) {
    throw new Error(`${plan.art.png} is ${artPixels.width}x${artPixels.height}, cropped canvas is ${psd.width}x${psd.height}`);
  }
  insertArt(psd, plan.art, artPixels);
  for (const layer of psd.children) if ((plan.hide || []).includes(layer.name)) layer.hidden = true;
  for (const { edit, layer } of edits) setTextBox(layer, edit);
  psd.imageData = artPixels;   // merged preview: the finished art
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, writePsdBuffer(psd, { generateThumbnail: false }));
  console.log(`apply: ${path.basename(outPath)} ${psd.width}x${psd.height}, ${edits.length} text box(es) refit`);
}

const [command, ...rest] = process.argv.slice(2);
if (command === 'dump' && rest.length >= 2) {
  dump(rest[0], rest[1], new Set(optionValue(rest, '--layers', '').split(',').filter(Boolean)));
} else if (command === 'apply' && rest.length === 3) {
  await apply(rest[0], rest[1], rest[2]);
} else {
  console.error('usage: psd_finish.mjs dump <psd> <dir> --layers "A,B" | apply <psd> <plan.json> <out.psd>');
  process.exit(1);
}
