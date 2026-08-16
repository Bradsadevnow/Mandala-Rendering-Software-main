# Mandala Rendering Software — RT4D core

Trimmed to the working renderer. Original monorepo by Jon Halstead
(warheart1984-ctrl); multithreading, camera-orbit fix, and AI denoise
pipeline added 2026-08-16. Full original: github.com/warheart1984-ctrl.

## What's here

- `mrs/packages/renderer-core` — the RT4D 4D CPU path tracer (the real engine).
  - `scripts/render-still.mjs` — deterministic single-threaded still renderer.
  - `scripts/render-still-mt.mjs` — multithreaded stills (`--threads`, default all cores).
  - `scripts/render-animation-mt.mjs` — frame-parallel movies with working camera
    orbit, per-frame noise decorrelation, ffmpeg encode, optional `--denoise`.
  - `scripts/denoise-png.mjs` — Intel OIDN bridge (CUDA or CPU).
- `mrs/packages/engine3d-core`, `mrs/packages/scene-schema`,
  `mrs/convergence_verifier`, `mrs/axiom_x` — kept dependencies of the core + tests.
- `4d-renderer/` — compatibility shim re-exporting renderer-core.
- `native/cuda/rt4d/` — CUDA BVH4D kernel skeleton (GPU port entry point).
- `mandala-app/` — Director Agent sketch (LLM plans scene → render → enhance).
- `vendor/oidn-2.3.3.x86_64.linux/` — Intel Open Image Denoise binaries (Linux).

## Quick start

```bash
cd mrs/packages/renderer-core
npm install

# Threaded still (1280x720, 8 samples)
node scripts/render-still-mt.mjs --prompt "cyan tesseract lattice" \
  --width 1280 --height 720 --samples 8 --output out.png

# 3-second orbit movie, AI-denoised (fast path: 2 samples + OIDN)
node scripts/render-animation-mt.mjs --prompt "cyan tesseract lattice" \
  --frames 90 --fps 30 --width 640 --height 360 --samples 2 \
  --denoise --oidn ../../../vendor/oidn-2.3.3.x86_64.linux/bin/oidnDenoise \
  --denoise-device cuda --output-dir out-movie
```

Measured on a Ryzen 7 8700G (16 threads) + RTX 5060 Ti: 720p/8spp still
327.7s single-threaded → 48.1s threaded → ~12s at 2spp+CUDA denoise with
equal-or-better visual quality. Output is deterministic per seed regardless
of thread count. The prompt does procedural scene selection only — this is
not text-to-image (see the honest-scope note in render-still.mjs).
