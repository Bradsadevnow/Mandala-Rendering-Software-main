#!/usr/bin/env node
/**
 * denoise-png.mjs — AI denoise a rendered PNG via Intel Open Image Denoise.
 *
 * Converts PNG → PFM, runs oidnDenoise (CUDA if available, else CPU), and
 * converts back to PNG. LDR/sRGB mode, suited to the tonemapped output of
 * render-still.mjs / render-animation-mt.mjs.
 *
 * Usage:
 *   node scripts/denoise-png.mjs --input in.png --output out.png \
 *        [--oidn /path/to/oidnDenoise] [--device cuda|cpu|default]
 */

import { readFileSync, writeFileSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";
import { createCanvas, loadImage } from "canvas";

function parseFlags(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith("--")) {
      out[argv[i].slice(2)] = argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[++i] : true;
    }
  }
  return out;
}

const flags = parseFlags(process.argv.slice(2));
if (!flags.input || !flags.output) {
  console.error("Usage: denoise-png.mjs --input in.png --output out.png [--oidn path] [--device cuda]");
  process.exit(1);
}
const oidnBin = flags.oidn ?? process.env.OIDN_BIN ?? "oidnDenoise";
const device = flags.device ?? "default";

const img = await loadImage(readFileSync(flags.input));
const w = img.width;
const h = img.height;
const canvas = createCanvas(w, h);
const ctx = canvas.getContext("2d");
ctx.drawImage(img, 0, 0);
const { data } = ctx.getImageData(0, 0, w, h);

// PFM: "PF\n<w> <h>\n<scale>\n" + float32 RGB rows, BOTTOM-UP, little-endian.
const header = Buffer.from(`PF\n${w} ${h}\n-1.0\n`, "ascii");
const pixels = Buffer.alloc(w * h * 3 * 4);
for (let y = 0; y < h; y++) {
  const srcRow = h - 1 - y; // bottom-up
  for (let x = 0; x < w; x++) {
    const si = (srcRow * w + x) * 4;
    const di = (y * w + x) * 12;
    pixels.writeFloatLE(data[si] / 255, di);
    pixels.writeFloatLE(data[si + 1] / 255, di + 4);
    pixels.writeFloatLE(data[si + 2] / 255, di + 8);
  }
}
const inPfm = join(tmpdir(), `oidn-in-${process.pid}.pfm`);
const outPfm = join(tmpdir(), `oidn-out-${process.pid}.pfm`);
writeFileSync(inPfm, Buffer.concat([header, pixels]));

const t0 = performance.now();
const run = spawnSync(oidnBin, ["-d", device, "--ldr", inPfm, "--srgb", "-o", outPfm], {
  stdio: ["ignore", "pipe", "pipe"],
});
const t1 = performance.now();
if (run.status !== 0) {
  console.error(`oidnDenoise failed (${run.status}): ${run.stderr?.toString().slice(-500)}`);
  process.exit(1);
}

const pfm = readFileSync(outPfm);
// Parse header: PF\n<w> <h>\n<scale>\n
let off = 0;
let lines = 0;
while (lines < 3) { if (pfm[off++] === 0x0a) lines++; }
const outData = ctx.createImageData(w, h);
for (let y = 0; y < h; y++) {
  const srcRow = h - 1 - y;
  for (let x = 0; x < w; x++) {
    const si = off + (srcRow * w + x) * 12;
    const di = (y * w + x) * 4;
    outData.data[di] = Math.max(0, Math.min(255, Math.round(pfm.readFloatLE(si) * 255)));
    outData.data[di + 1] = Math.max(0, Math.min(255, Math.round(pfm.readFloatLE(si + 4) * 255)));
    outData.data[di + 2] = Math.max(0, Math.min(255, Math.round(pfm.readFloatLE(si + 8) * 255)));
    outData.data[di + 3] = 255;
  }
}
ctx.putImageData(outData, 0, 0);
writeFileSync(flags.output, canvas.toBuffer("image/png"));
rmSync(inPfm, { force: true });
rmSync(outPfm, { force: true });

console.log(JSON.stringify({
  input: flags.input,
  output: flags.output,
  width: w,
  height: h,
  device,
  denoise_ms: Number((t1 - t0).toFixed(1)),
}));
