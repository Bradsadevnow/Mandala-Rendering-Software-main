#!/usr/bin/env node
/**
 * export-scene.mjs — flatten a procedural RT4D scene to JSON for the GPU
 * renderer (gpu/rt4d_gpu.py).
 *
 * Dumps primitives (hypersphere / hyperplane / oriented-capsule), resolved
 * materials (albedo, emission, isLight), NEE light indices, camera basis, sky
 * palette, and exposure. Same options as render-still.mjs.
 *
 * Usage:
 *   node scripts/export-scene.mjs --prompt "cyan tesseract lattice" \
 *        --width 1280 --height 720 --samples 8 --max-depth 5 --out scene.json
 */

import { writeFileSync } from "node:fs";
import process from "node:process";
import {
  parseArgs,
  hashPromptToSeed,
  resolveSceneDescriptor,
  buildScene,
  buildCamera,
  SCENE_EXPOSURE,
} from "./render-still.mjs";

const flags = parseArgs(process.argv.slice(2));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, Math.round(Number(v))));
const width = clamp(flags.width ?? 448, 16, 4096);
const height = clamp(flags.height ?? 448, 16, 4096);
const samples = clamp(flags.samples ?? 24, 1, 512);
const maxDepth = clamp(flags["max-depth"] ?? flags.maxDepth ?? 5, 1, 12);
const prompt = flags.prompt ?? "";
const seed =
  flags.seed != null && Number.isFinite(Number(flags.seed))
    ? (Number(flags.seed) >>> 0)
    : hashPromptToSeed(prompt);
const orbitDeg = Number(flags.orbit ?? 0) || 0;

const descriptor = resolveSceneDescriptor({
  prompt,
  scene: flags.scene ?? null,
  palette: flags.palette ?? null,
  seed,
});
const { scene } = buildScene(descriptor, seed, { samples });
const { camera, position } = buildCamera(seed, width, height, descriptor, orbitDeg);

const v4 = (v) => [v.x, v.y, v.z, v.w];

// Resolve unique materials in encounter order.
const matIds = [];
const matIndex = new Map();
function matIdx(id) {
  if (!matIndex.has(id)) {
    matIndex.set(id, matIds.length);
    matIds.push(id);
  }
  return matIndex.get(id);
}

const prims = [];
const unsupported = [];
for (const p of scene.primitives) {
  const mi = matIdx(p.materialId);
  if (p.center != null && p.radius != null && p.normal == null) {
    prims.push({ type: 0, mat: mi, center: v4(p.center), radius: p.radius, isNeeLight: scene.lights.includes(p) });
  } else if (p.normal != null && p.offset != null) {
    prims.push({ type: 1, mat: mi, normal: v4(p.normal), offset: p.offset, isNeeLight: false });
  } else if (p.a != null && p.b != null && p.radius != null) {
    prims.push({ type: 2, mat: mi, a: v4(p.a), b: v4(p.b), radius: p.radius, isNeeLight: scene.lights.includes(p) });
  } else {
    unsupported.push(p.constructor?.name ?? "unknown");
  }
}

const materials = matIds.map((id) => {
  const m = scene.getMaterial(id);
  const albedo = m?.bsdf?.albedo ?? { x: 0, y: 0, z: 0, w: 0 };
  const emission = m?.emission ?? { x: 0, y: 0, z: 0, w: 0 };
  return {
    id,
    albedo: [albedo.x, albedo.y, albedo.z],
    emission: [emission.x, emission.y, emission.z],
    isLight: Boolean(m?.isLight),
    bsdfType: m?.bsdf?.constructor?.name ?? (m?.isLight ? "light" : "none"),
  };
});

// NEE light list: sphere lights only (matches PathTracer4D._sampleLight).
const neeLights = [];
for (const L of scene.lights) {
  if (L.center != null && L.radius > 0) {
    neeLights.push({
      center: v4(L.center),
      radius: L.radius,
      mat: matIdx(L.materialId),
    });
  }
}

const b = camera.basis;
const out = {
  generator: "export-scene.mjs/1.0.0",
  prompt,
  seed,
  scene: descriptor.scene,
  palette: { name: descriptor.palette.name, albedo: descriptor.palette.albedo },
  exposure: SCENE_EXPOSURE[descriptor.scene] ?? 2.4,
  width,
  height,
  samples,
  maxDepth,
  camera: {
    position: v4(camera.position ?? position),
    basis: { right: v4(b.right), up: v4(b.up), forward: v4(b.forward), thru: v4(b.thru) },
    fovX: camera.fovX, fovY: camera.fovY, fovZ: camera.fovZ, fovW: camera.fovW,
  },
  materials,
  primitives: prims,
  neeLights,
  unsupportedPrimitives: unsupported,
};

const dest = flags.out ?? flags.output ?? "scene.json";
writeFileSync(dest, JSON.stringify(out));
console.error(`exported ${prims.length} primitives, ${materials.length} materials, ${neeLights.length} NEE lights → ${dest}` + (unsupported.length ? ` (UNSUPPORTED: ${unsupported.join(",")})` : ""));
