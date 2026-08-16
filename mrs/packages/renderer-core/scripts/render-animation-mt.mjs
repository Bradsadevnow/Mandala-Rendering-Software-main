#!/usr/bin/env node
/**
 * render-animation-mt.mjs — multithreaded RT4D animation renderer.
 *
 * Frame-parallel: a pool of worker_threads each renders whole frames via
 * renderStill(). Unlike render-animation.mjs this keeps the SCENE seed fixed
 * across frames (so geometry doesn't re-roll every frame), drives the actual
 * camera orbit (options.camera.orbit, wired into buildCamera), and varies only
 * noiseSeed per frame to decorrelate sampling grain.
 *
 * Usage:
 *   node scripts/render-animation-mt.mjs --prompt "cyan tesseract lattice" \
 *        --frames 90 --fps 30 --width 1280 --height 720 --samples 8 \
 *        --seed 42 --threads 16 --output-dir /tmp/anim
 *
 * Outputs frame_NNNN.png + manifest.json; encodes MP4 via ffmpeg if on PATH.
 */

import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { availableParallelism } from "node:os";
import process from "node:process";

if (!isMainThread) {
  const { renderStill } = await import("./render-still.mjs");
  const { baseOptions, frames, outputDir } = workerData;
  const meta = [];
  for (const f of frames) {
    const result = renderStill({
      ...baseOptions,
      noiseSeed: (baseOptions.seed + f.index * 1000) >>> 0,
      camera: { orbit: f.orbit },
    });
    const file = `frame_${String(f.index).padStart(4, "0")}.png`;
    writeFileSync(join(outputDir, file), result.png);
    meta.push({
      frame: f.index,
      file,
      orbit: Number(f.orbit.toFixed(4)),
      sha256: result.provenance.sha256,
      bytes: result.png.length,
      mean_luminance: result.provenance.mean_luminance,
    });
    parentPort.postMessage({ type: "progress", frame: f.index });
  }
  parentPort.postMessage({ type: "done", meta });
} else {
  const { parseArgs, hashPromptToSeed, RENDER_STILL_VERSION } = await import("./render-still.mjs");

  const flags = parseArgs(process.argv.slice(2));
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, Math.round(Number(v))));
  const frames = clamp(flags.frames ?? 24, 1, 100000);
  const fps = clamp(flags.fps ?? 30, 1, 120);
  const width = clamp(flags.width ?? 448, 16, 4096);
  const height = clamp(flags.height ?? 448, 16, 4096);
  const samples = clamp(flags.samples ?? 8, 1, 512);
  const maxDepth = clamp(flags["max-depth"] ?? flags.maxDepth ?? 5, 1, 12);
  const prompt = flags.prompt ?? "";
  const outputDir = flags["output-dir"] ?? "./anim-output";
  const orbitStart = flags["orbit-start"] != null ? Number(flags["orbit-start"]) : 0;
  const orbitEnd = flags["orbit-end"] != null ? Number(flags["orbit-end"]) : 360;
  const threads = Math.max(1, Math.min(clamp(flags.threads ?? availableParallelism(), 1, 256), frames));
  const seed =
    flags.seed != null && Number.isFinite(Number(flags.seed))
      ? (Number(flags.seed) >>> 0)
      : hashPromptToSeed(prompt);

  if (!prompt && flags.scene == null) {
    console.error("Usage: render-animation-mt.mjs --prompt <text> [--frames N] [--threads N]");
    process.exit(1);
  }

  mkdirSync(outputDir, { recursive: true });

  const baseOptions = {
    prompt,
    seed,
    scene: flags.scene ?? null,
    palette: flags.palette ?? null,
    width,
    height,
    samples,
    maxDepth,
  };

  const orbitStep = (orbitEnd - orbitStart) / frames;
  const allFrames = Array.from({ length: frames }, (_, i) => ({
    index: i,
    orbit: orbitStart + orbitStep * i,
  }));

  // Round-robin assignment keeps per-worker load even.
  const buckets = Array.from({ length: threads }, () => []);
  for (const f of allFrames) buckets[f.index % threads].push(f);

  const t0 = process.hrtime.bigint();
  let done = 0;

  const results = await Promise.all(buckets.map((bucket) =>
    new Promise((resolve, reject) => {
      const w = new Worker(new URL(import.meta.url), {
        workerData: { baseOptions, frames: bucket, outputDir },
      });
      w.on("message", (msg) => {
        if (msg.type === "progress") {
          done += 1;
          if (done % 10 === 0 || done === frames) {
            process.stderr.write(`  ${done}/${frames} frames\n`);
          }
        } else if (msg.type === "done") {
          resolve(msg.meta);
        }
      });
      w.once("error", reject);
      w.once("exit", (code) => {
        if (code !== 0) reject(new Error(`worker exited ${code}`));
      });
    })
  ));

  // Optional AI denoise pass (Intel OIDN; CUDA when available). Frames are
  // denoised in place before encoding. Requires OIDN_BIN or --oidn path.
  let denoiseMs = 0;
  if (flags.denoise) {
    const oidnBin = typeof flags.oidn === "string" ? flags.oidn : process.env.OIDN_BIN;
    const dev = typeof flags["denoise-device"] === "string" ? flags["denoise-device"] : "default";
    const td0 = process.hrtime.bigint();
    for (let i = 0; i < frames; i++) {
      const file = join(outputDir, `frame_${String(i).padStart(4, "0")}.png`);
      const args = ["scripts/denoise-png.mjs", "--input", file, "--output", file, "--device", dev];
      if (oidnBin) args.push("--oidn", oidnBin);
      const dn = spawnSync("node", args, { stdio: ["ignore", "ignore", "pipe"] });
      if (dn.status !== 0) {
        process.stderr.write(`denoise failed on frame ${i}: ${dn.stderr?.toString().slice(-300)}\n`);
        break;
      }
    }
    denoiseMs = Number(process.hrtime.bigint() - td0) / 1e6;
  }

  const t1 = process.hrtime.bigint();
  const elapsedS = Number(t1 - t0) / 1e9;
  const frameMeta = results.flat().sort((a, b) => a.frame - b.frame);

  const manifest = {
    engine: "mrs-renderer-core/rt4d",
    renderer_version: RENDER_STILL_VERSION,
    kind: "deterministic-procedural-4d-animation-mt",
    note: "Frame-parallel animation. Fixed scene seed across frames; camera orbit + per-frame noiseSeed vary. Deterministic per seed independent of thread count.",
    prompt,
    seed,
    frames,
    fps,
    width,
    height,
    samples,
    max_depth: maxDepth,
    threads,
    orbit: { start: orbitStart, end: orbitEnd },
    denoise: flags.denoise ? { enabled: true, elapsed_ms: Number(denoiseMs.toFixed(0)) } : { enabled: false },
    elapsed_s: Number(elapsedS.toFixed(2)),
    frames_per_second_rendered: Number((frames / elapsedS).toFixed(3)),
    frame_meta: frameMeta,
  };
  writeFileSync(join(outputDir, "manifest.json"), JSON.stringify(manifest, null, 2));

  // Encode MP4 if ffmpeg is available (non-fatal if missing).
  const probe = spawnSync("ffmpeg", ["-version"], { stdio: "ignore" });
  let video = null;
  if (probe.status === 0) {
    const digits = 4;
    video = join(outputDir, "animation.mp4");
    const enc = spawnSync("ffmpeg", [
      "-y", "-framerate", String(fps),
      "-i", join(outputDir, `frame_%0${digits}d.png`),
      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
      video,
    ], { stdio: ["ignore", "ignore", "pipe"] });
    if (enc.status !== 0) {
      process.stderr.write(`ffmpeg encode failed: ${enc.stderr?.toString().slice(-400)}\n`);
      video = null;
    }
  }

  process.stdout.write(JSON.stringify({
    frames,
    elapsed_s: manifest.elapsed_s,
    render_fps: manifest.frames_per_second_rendered,
    threads,
    output_dir: outputDir,
    video,
  }) + "\n");
}
