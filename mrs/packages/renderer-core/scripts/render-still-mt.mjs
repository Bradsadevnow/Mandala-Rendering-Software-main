#!/usr/bin/env node
/**
 * render-still-mt.mjs — multithreaded RT4D still renderer.
 *
 * Same CLI as render-still.mjs plus --threads N (default: all cores).
 * Splits the image into row bands rendered in parallel worker_threads via
 * renderRowBand(). Output is deterministic for a given seed regardless of
 * thread count (per-row RNG seeding); noise pattern differs from the
 * sequential render-still.mjs stream but is equally unbiased.
 *
 * Usage:
 *   node scripts/render-still-mt.mjs --prompt "cyan tesseract lattice" \
 *        --width 1280 --height 720 --samples 8 --max-depth 5 \
 *        --threads 16 --output /tmp/out.png --provenance /tmp/out.json
 */

import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import process from "node:process";

if (!isMainThread) {
  const { renderRowBand } = await import("./render-still.mjs");
  const { options, yStart, yEnd, yStep } = workerData;
  const band = renderRowBand(options, yStart, yEnd, yStep);
  parentPort.postMessage(band, [band.rgba.buffer]);
} else {
  const {
    parseArgs,
    encodePNG,
    hashPromptToSeed,
    resolveSceneDescriptor,
    RENDER_STILL_VERSION,
  } = await import("./render-still.mjs");

  const flags = parseArgs(process.argv.slice(2));
  // Clamps MUST mirror render-still.mjs (MAX_DIM/MAX_SAMPLES/MAX_DEPTH_CAP);
  // a driver/renderer width mismatch corrupts the assembled image stride.
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, Math.round(Number(v))));
  const width = clamp(flags.width ?? 448, 16, 4096);
  const height = clamp(flags.height ?? 448, 16, 4096);
  const samples = clamp(flags.samples ?? 24, 1, 512);
  const maxDepth = clamp(flags["max-depth"] ?? flags.maxDepth ?? 5, 1, 12);
  const prompt = flags.prompt ?? "";
  const threads = Math.max(1, Math.min(
    Math.round(Number(flags.threads ?? availableParallelism())),
    height,
  ));
  const seed =
    flags.seed != null && Number.isFinite(Number(flags.seed))
      ? (Number(flags.seed) >>> 0)
      : hashPromptToSeed(prompt);

  const options = {
    prompt,
    seed,
    scene: flags.scene ?? null,
    palette: flags.palette ?? null,
    width,
    height,
    samples,
    maxDepth,
  };

  const t0 = process.hrtime.bigint();

  // Interleaved assignment: worker i renders rows y ≡ i (mod threads).
  // Balances cheap sky rows against expensive geometry rows.
  const results = await Promise.all(Array.from({ length: threads }, (_, i) =>
    new Promise((resolve, reject) => {
      const w = new Worker(new URL(import.meta.url), {
        workerData: { options, yStart: i, yEnd: height, yStep: threads },
      });
      w.once("message", (msg) => resolve(msg));
      w.once("error", reject);
      w.once("exit", (code) => {
        if (code !== 0) reject(new Error(`worker exited ${code}`));
      });
    })
  ));

  const rgba = Buffer.alloc(width * height * 4);
  const rowBytes = width * 4;
  let lumSum = 0, darkPixels = 0, roiLumSum = 0, roiCount = 0;
  for (const band of results) {
    if (band.width !== width || band.height !== height) {
      throw new Error(`band dim mismatch: got ${band.width}x${band.height}, expected ${width}x${height}`);
    }
    const src = Buffer.from(band.rgba.buffer, band.rgba.byteOffset, band.rgba.byteLength);
    let k = 0;
    for (let y = band.yStart; y < band.yEnd; y += band.yStep) {
      src.copy(rgba, y * rowBytes, k * rowBytes, (k + 1) * rowBytes);
      k += 1;
    }
    lumSum += band.lumSum;
    darkPixels += band.darkPixels;
    roiLumSum += band.roiLumSum;
    roiCount += band.roiCount;
  }

  const png = encodePNG(width, height, rgba);
  const sha256 = createHash("sha256").update(png).digest("hex");
  const t1 = process.hrtime.bigint();
  const elapsedMs = Number(t1 - t0) / 1e6;

  const descriptor = resolveSceneDescriptor({
    prompt, scene: options.scene, palette: options.palette, seed,
  });

  const provenance = {
    engine: "mrs-renderer-core/rt4d",
    renderer_version: RENDER_STILL_VERSION,
    kind: "deterministic-procedural-4d-render-mt",
    note: "Multithreaded row-band variant of render-still.mjs. Deterministic per seed independent of thread count; noise stream differs from the sequential renderer.",
    prompt,
    prompt_hash: hashPromptToSeed(prompt),
    seed,
    scene: descriptor.scene,
    palette: descriptor.palette.name,
    width,
    height,
    samples,
    max_depth: maxDepth,
    threads,
    elapsed_ms: Number(elapsedMs.toFixed(1)),
    bytes: png.length,
    sha256,
    mean_luminance: Number((lumSum / (width * height)).toFixed(3)),
    mean_luminance_center: roiCount > 0 ? Number((roiLumSum / roiCount).toFixed(3)) : 0,
    dark_pixel_fraction: Number((darkPixels / (width * height)).toFixed(4)),
  };

  if (flags.output) writeFileSync(flags.output, png);
  if (flags.provenance) writeFileSync(flags.provenance, JSON.stringify(provenance, null, 2));
  process.stdout.write(JSON.stringify(provenance) + "\n");
}
