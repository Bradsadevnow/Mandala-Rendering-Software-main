#!/usr/bin/env python3
"""
rt4d_gpu.py — CUDA port of the RT4D 4D path tracer (Lambertian + emissive path).

Renders a scene exported by scripts/export-scene.mjs on the GPU via CuPy
RawKernel. Faithful to PathTracer4D.js for the material set the procedural
scenes use at lambertian materialType: Lambertian4D BSDF (3rho/4pi, cosine-S3
sampling), emissive surfaces (emission * cos), NEE on hypersphere lights with
the 4D r^3/cos Jacobian and power-heuristic MIS, primary-miss gradient sky,
Reinhard + gamma-2.2 tonemap.

Convergence class vs CPU renderer: D2/D3 (numerical/semantic) — the RNG stream
differs from the CPU implementation, so images agree in expectation, not bytes.

Usage:
  python gpu/rt4d_gpu.py --scene scene.json --output out.png [--samples N]
"""

import argparse
import json
import math
import sys
import time

import numpy as np

KERNEL = r"""
#define S3_AREA 19.739208802178716f  /* 2*pi^2 */
#define PI 3.14159265358979f

struct V4 { float x, y, z, w; };

__device__ __forceinline__ V4 mk(float x, float y, float z, float w) { V4 v; v.x=x; v.y=y; v.z=z; v.w=w; return v; }
__device__ __forceinline__ V4 add4(V4 a, V4 b) { return mk(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }
__device__ __forceinline__ V4 sub4(V4 a, V4 b) { return mk(a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w); }
__device__ __forceinline__ V4 scale4(V4 a, float s) { return mk(a.x*s, a.y*s, a.z*s, a.w*s); }
__device__ __forceinline__ float dot4(V4 a, V4 b) { return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w; }
__device__ __forceinline__ float len4(V4 a) { return sqrtf(dot4(a, a)); }
__device__ __forceinline__ V4 norm4(V4 a) { float l = len4(a); return l > 0 ? scale4(a, 1.0f/l) : a; }

/* PCG32 */
struct Rng { unsigned long long state; };
__device__ __forceinline__ unsigned int pcg32(Rng* r) {
  unsigned long long old = r->state;
  r->state = old * 6364136223846793005ULL + 1442695040888963407ULL;
  unsigned int xorshifted = (unsigned int)(((old >> 18u) ^ old) >> 27u);
  unsigned int rot = (unsigned int)(old >> 59u);
  return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}
__device__ __forceinline__ float rnd(Rng* r) {
  return (pcg32(r) >> 8) * (1.0f / 16777216.0f);
}

/* Primitive layout: 12 floats each:
   [0]=type (0 sphere, 1 plane, 2 capsule), [1]=mat, [2]=neeLightIdx (-1 none)
   sphere:  [3..6]=center, [7]=radius
   plane:   [3..6]=normal, [7]=offset
   capsule: [3..6]=a, [7]=radius, [8..11]=b
   Material layout: 8 floats: albedo rgb, emission rgb, isLight, pad
   NEE light layout: 8 floats: center xyzw, radius, matIdx, weight, pad */

struct Hit { float t; V4 pos; V4 n; int mat; int prim; };

__device__ bool intersectPrim(const float* p, V4 ro, V4 rd, float tMin, float tMax, Hit* h) {
  int type = (int)p[0];
  if (type == 0) { /* hypersphere */
    V4 c = mk(p[3], p[4], p[5], p[6]);
    float R = p[7];
    V4 oc = sub4(ro, c);
    float a = dot4(rd, rd);
    float b = 2.0f * dot4(oc, rd);
    float cc = dot4(oc, oc) - R * R;
    float disc = b * b - 4.0f * a * cc;
    if (disc < 0) return false;
    float sd = sqrtf(disc);
    float t = (-b - sd) / (2.0f * a);
    if (!(t > tMin && t < tMax)) { t = (-b + sd) / (2.0f * a); if (!(t > tMin && t < tMax)) return false; }
    h->t = t;
    h->pos = add4(ro, scale4(rd, t));
    h->n = norm4(sub4(h->pos, c));
    return true;
  } else if (type == 1) { /* hyperplane */
    V4 n = mk(p[3], p[4], p[5], p[6]);
    float denom = dot4(n, rd);
    if (fabsf(denom) < 1e-9f) return false;
    float t = (p[7] - dot4(n, ro)) / denom;
    if (!(t > tMin && t < tMax)) return false;
    h->t = t;
    h->pos = add4(ro, scale4(rd, t));
    h->n = denom < 0 ? n : scale4(n, -1.0f);
    return true;
  } else { /* oriented capsule */
    V4 A = mk(p[3], p[4], p[5], p[6]);
    float R = p[7];
    V4 B = mk(p[8], p[9], p[10], p[11]);
    V4 BA = sub4(B, A);
    float bb = dot4(BA, BA);
    V4 OA = sub4(ro, A);
    float dd = dot4(rd, rd);
    float bd = dot4(BA, rd);
    float od = dot4(OA, rd);
    float ob = dot4(OA, BA);
    float oo = dot4(OA, OA);
    float Aq = dd * bb - bd * bd;
    if (Aq != 0.0f) {
      float Bq = 2.0f * (od * bb - ob * bd);
      float Cq = oo * bb - ob * ob - R * R * bb;
      float disc = Bq * Bq - 4.0f * Aq * Cq;
      if (disc >= 0) {
        float sd = sqrtf(disc);
        for (int k = 0; k < 2; k++) {
          float t = (k == 0 ? (-Bq - sd) : (-Bq + sd)) / (2.0f * Aq);
          if (t < tMin || t > tMax) continue;
          float s = (ob + t * bd) / bb;
          if (s >= 0.0f && s <= 1.0f) {
            h->t = t;
            h->pos = add4(ro, scale4(rd, t));
            V4 cp = add4(A, scale4(BA, s));
            h->n = norm4(sub4(h->pos, cp));
            return true;
          }
        }
      }
    }
    /* end caps */
    bool hitAny = false;
    float bestT = tMax;
    for (int cap = 0; cap < 2; cap++) {
      V4 c = cap == 0 ? A : B;
      V4 oc = sub4(ro, c);
      float a2 = dot4(rd, rd);
      float b2 = 2.0f * dot4(oc, rd);
      float c2 = dot4(oc, oc) - R * R;
      float disc = b2 * b2 - 4.0f * a2 * c2;
      if (disc < 0) continue;
      float sd = sqrtf(disc);
      float t = (-b2 - sd) / (2.0f * a2);
      if (!(t > tMin && t < bestT)) { t = (-b2 + sd) / (2.0f * a2); if (!(t > tMin && t < bestT)) continue; }
      bestT = t;
      h->t = t;
      h->pos = add4(ro, scale4(rd, t));
      h->n = norm4(sub4(h->pos, c));
      hitAny = true;
    }
    return hitAny;
  }
}

__device__ bool intersectScene(const float* prims, int nPrims, V4 ro, V4 rd, float tMin, float tMax, Hit* best) {
  bool found = false;
  float closest = tMax;
  Hit h;
  for (int i = 0; i < nPrims; i++) {
    const float* p = prims + i * 12;
    if (intersectPrim(p, ro, rd, tMin, closest, &h)) {
      found = true;
      closest = h.t;
      *best = h;
      best->mat = (int)p[1];
      best->prim = i;
    }
  }
  return found;
}

/* 4D ONB from normal: axis-aligned ref with min |dot|, Gram-Schmidt. */
__device__ void onb4(V4 n, V4* T1, V4* T2, V4* T3) {
  V4 refs[4] = { mk(1,0,0,0), mk(0,1,0,0), mk(0,0,1,0), mk(0,0,0,1) };
  int best = 0; float bestDot = fabsf(n.x);
  float dots[4] = { fabsf(n.x), fabsf(n.y), fabsf(n.z), fabsf(n.w) };
  for (int i = 1; i < 4; i++) if (dots[i] < bestDot) { bestDot = dots[i]; best = i; }
  V4 r1 = refs[best];
  float d1 = dot4(r1, n);
  V4 t1 = sub4(r1, scale4(n, d1));
  *T1 = norm4(t1);
  V4 t2v = mk(0,1,0,0); bool got = false;
  for (int i = 0; i < 4 && !got; i++) {
    V4 r = refs[i];
    V4 t2 = sub4(sub4(r, scale4(n, dot4(r, n))), scale4(*T1, dot4(r, *T1)));
    float l = len4(t2);
    if (l > 1e-6f) { t2v = scale4(t2, 1.0f / l); got = true; }
  }
  *T2 = t2v;
  /* orthonormal completion for T3: subtract projections from remaining ref */
  V4 t3v = mk(0,0,1,0); got = false;
  for (int i = 0; i < 4 && !got; i++) {
    V4 r = refs[i];
    V4 t3 = sub4(sub4(sub4(r, scale4(n, dot4(r, n))), scale4(*T1, dot4(r, *T1))), scale4(*T2, dot4(r, *T2)));
    float l = len4(t3);
    if (l > 1e-6f) { t3v = scale4(t3, 1.0f / l); got = true; }
  }
  *T3 = t3v;
}

__device__ V4 cosineSampleS3(Rng* rng, V4 n, float* pdf) {
  float u1 = rnd(rng), u2 = rnd(rng), u3 = rnd(rng);
  float sinTheta = cbrtf(fminf(1.0f, fmaxf(0.0f, u1)));
  float theta = asinf(sinTheta);
  float cosTheta = cosf(theta);
  /* uniform S2 */
  float phi = 2.0f * PI * u2;
  float ct2 = 1.0f - 2.0f * u3;
  float st2 = sqrtf(fmaxf(0.0f, 1.0f - ct2 * ct2));
  float sx = st2 * cosf(phi), sy = st2 * sinf(phi), sz = ct2;
  float sT = sinf(theta);
  V4 T1, T2, T3;
  onb4(n, &T1, &T2, &T3);
  V4 d = add4(add4(scale4(T1, sT * sx), scale4(T2, sT * sy)), add4(scale4(T3, sT * sz), scale4(n, cosTheta)));
  *pdf = 3.0f * cosTheta / (4.0f * PI);
  return norm4(d);
}

__device__ V4 uniformS3(Rng* rng) {
  float u1 = fmaxf(rnd(rng), 1e-30f), u2 = rnd(rng), u3 = fmaxf(rnd(rng), 1e-30f), u4 = rnd(rng);
  float r1 = sqrtf(-2.0f * logf(u1)), t1 = 2.0f * PI * u2;
  float r2 = sqrtf(-2.0f * logf(u3)), t2 = 2.0f * PI * u4;
  return norm4(mk(r1 * cosf(t1), r1 * sinf(t1), r2 * cosf(t2), r2 * sinf(t2)));
}

__device__ __forceinline__ float powerHeuristic(float f, float g) {
  return (f * f) / (f * f + g * g + 1e-20f);
}

extern "C" __global__ void render(
    const float* prims, int nPrims,
    const float* mats, int nMats,
    const float* lights, int nLights, float lightWeightSum,
    const float* cam,      /* pos4, right4, up4, fwd4, thru4, tanX, tanY, tanZ, tanW */
    float* out,            /* W*H*3 accumulated radiance */
    int W, int H, int samples, int maxDepth,
    unsigned long long seed,
    float skyR0, float skyG0, float skyB0, float skyR1, float skyG1, float skyB1)
{
  int pix = blockIdx.x * blockDim.x + threadIdx.x;
  if (pix >= W * H) return;
  int px = pix % W, py = pix / W;

  V4 camPos = mk(cam[0], cam[1], cam[2], cam[3]);
  V4 right = mk(cam[4], cam[5], cam[6], cam[7]);
  V4 up    = mk(cam[8], cam[9], cam[10], cam[11]);
  V4 fwd   = mk(cam[12], cam[13], cam[14], cam[15]);
  float tanX = cam[20], tanY = cam[21];

  Rng rng;
  rng.state = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(pix + 1));
  pcg32(&rng); pcg32(&rng);

  float accR = 0, accG = 0, accB = 0;

  for (int s = 0; s < samples; s++) {
    float u1 = rnd(&rng), u2 = rnd(&rng);
    float ndcX = (px + u1) / (float)W;
    float ndcY = 1.0f - (py + u2) / (float)H;
    float rx = (2.0f * ndcX - 1.0f) * tanX;
    float ry = (2.0f * ndcY - 1.0f) * tanY;
    /* u3=u4=0.5 → rz=rw=0: stay in the central 4D slice like the CPU path */
    V4 rd = norm4(add4(add4(scale4(right, rx), scale4(up, ry)), fwd));
    V4 ro = camPos;

    float betaR = 1, betaG = 1, betaB = 1;
    float prevBsdfPdf = 0;
    float LR = 0, LG = 0, LB = 0;

    for (int depth = 0; depth < maxDepth; depth++) {
      Hit h;
      if (!intersectScene(prims, nPrims, ro, rd, 0.001f, 1e9f, &h)) {
        if (depth == 0) { /* primary miss → gradient sky */
          float t = fminf(1.0f, fmaxf(0.0f, 0.5f * (rd.y + 1.0f)));
          LR += skyR0 + (skyR1 - skyR0) * t;
          LG += skyG0 + (skyG1 - skyG0) * t;
          LB += skyB0 + (skyB1 - skyB0) * t;
        }
        break;
      }
      const float* m = mats + h.mat * 8;
      bool isLight = m[6] > 0.5f;

      if (isLight) {
        float cosT = dot4(scale4(rd, -1.0f), h.n);
        if (cosT > 0) {
          float misW = 1.0f;
          if (depth > 0) {
            /* MIS vs NEE only when this prim is an NEE-sampled sphere light */
            int li = (int)prims[h.prim * 12 + 2];
            if (li >= 0) {
              const float* Lt = lights + li * 8;
              float R = Lt[4];
              float area = 2.0f * PI * PI * R * R * R;
              float pdfArea = 1.0f / (area + 1e-12f);
              float dist = h.t;
              float pdfSolid = (pdfArea * dist * dist * dist) / (cosT + 1e-9f);
              float pdfSelect = Lt[6] / lightWeightSum;
              misW = powerHeuristic(prevBsdfPdf, pdfSolid * pdfSelect);
            }
          }
          LR += betaR * m[3] * cosT * misW;
          LG += betaG * m[4] * cosT * misW;
          LB += betaB * m[5] * cosT * misW;
        }
        break;
      }

      /* Lambertian surface. NEE: pick one sphere light, power*area weighted. */
      if (nLights > 0) {
        float r = rnd(&rng) * lightWeightSum;
        int li = 0;
        float acc = 0;
        for (int i = 0; i < nLights; i++) { acc += lights[i * 8 + 6]; if (r <= acc) { li = i; break; } li = i; }
        const float* Lt = lights + li * 8;
        float pdfSelect = Lt[6] / lightWeightSum;
        V4 lc = mk(Lt[0], Lt[1], Lt[2], Lt[3]);
        float R = Lt[4];
        V4 nL = uniformS3(&rng);
        V4 lp = add4(lc, scale4(nL, R));
        V4 toL = sub4(lp, h.pos);
        float dist = len4(toL);
        if (dist > 1e-6f) {
          V4 wo = scale4(toL, 1.0f / dist);
          float cosLight = fmaxf(0.0f, -dot4(wo, nL));
          float cosSurf = fmaxf(0.0f, dot4(wo, h.n));
          if (cosLight > 0 && cosSurf > 0) {
            /* shadow: blocked only by non-light prims */
            V4 so = add4(h.pos, scale4(wo, 0.001f));
            Hit sh;
            bool occluded = false;
            if (intersectScene(prims, nPrims, so, wo, 0.001f, dist + 1e-3f, &sh)) {
              occluded = !(mats[sh.mat * 8 + 6] > 0.5f);
            }
            if (!occluded) {
              float area = 2.0f * PI * PI * R * R * R;
              float pdfArea = 1.0f / (area + 1e-12f);
              float pdfSolid = (pdfArea * dist * dist * dist) / (cosLight + 1e-9f);
              float pdf = pdfSolid * pdfSelect;
              float fr = 3.0f / (4.0f * PI);
              float bsdfPdf = 3.0f * cosSurf / (4.0f * PI);
              float wL = powerHeuristic(pdf, bsdfPdf);
              int lm = (int)Lt[5];
              const float* lmat = mats + lm * 8;
              float k = cosSurf * wL / (pdf + 1e-9f) * fr;
              LR += betaR * m[0] * lmat[3] * k;
              LG += betaG * m[1] * lmat[4] * k;
              LB += betaB * m[2] * lmat[5] * k;
            }
          }
        }
      }

      /* BSDF bounce: cosine-weighted S3 */
      float pdf;
      V4 wo = cosineSampleS3(&rng, h.n, &pdf);
      if (pdf <= 0) break;
      float cosT = fabsf(dot4(wo, h.n));
      float k = (3.0f / (4.0f * PI)) * cosT / (pdf + 1e-9f);
      betaR *= m[0] * k; betaG *= m[1] * k; betaB *= m[2] * k;
      prevBsdfPdf = pdf;
      ro = add4(h.pos, scale4(wo, 0.001f));
      rd = wo;
      if (betaR + betaG + betaB < 1e-6f) break;
    }

    accR += LR; accG += LG; accB += LB;
  }

  out[pix * 3 + 0] = accR / samples;
  out[pix * 3 + 1] = accG / samples;
  out[pix * 3 + 2] = accB / samples;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    import cupy as cp

    with open(args.scene) as f:
        sc = json.load(f)

    W, H = sc["width"], sc["height"]
    samples = args.samples or sc["samples"]
    maxDepth = args.max_depth or sc["maxDepth"]
    seed = args.seed if args.seed is not None else sc["seed"]

    # NEE light index per primitive (-1 when the prim isn't an NEE light).
    nee = sc["neeLights"]
    def nee_index(p):
        if p["type"] != 0 or not p.get("isNeeLight"):
            return -1
        for i, L in enumerate(nee):
            if L["center"] == p["center"] and abs(L["radius"] - p["radius"]) < 1e-9:
                return i
        return -1

    prims = np.zeros((len(sc["primitives"]), 12), dtype=np.float32)
    for i, p in enumerate(sc["primitives"]):
        prims[i, 0] = p["type"]
        prims[i, 1] = p["mat"]
        prims[i, 2] = nee_index(p)
        if p["type"] == 0:
            prims[i, 3:7] = p["center"]
            prims[i, 7] = p["radius"]
        elif p["type"] == 1:
            prims[i, 3:7] = p["normal"]
            prims[i, 7] = p["offset"]
        else:
            prims[i, 3:7] = p["a"]
            prims[i, 7] = p["radius"]
            prims[i, 8:12] = p["b"]

    mats = np.zeros((len(sc["materials"]), 8), dtype=np.float32)
    for i, m in enumerate(sc["materials"]):
        mats[i, 0:3] = m["albedo"]
        mats[i, 3:6] = m["emission"]
        mats[i, 6] = 1.0 if m["isLight"] else 0.0

    # Power x area weights, matching PathTracer4D._sampleLight.
    lights = np.zeros((max(1, len(nee)), 8), dtype=np.float32)
    weight_sum = 0.0
    for i, L in enumerate(nee):
        em = sc["materials"][L["mat"]]["emission"]
        power = max(1e-6, math.sqrt(sum(c * c for c in em)))
        area = 2 * math.pi * math.pi * L["radius"] ** 3
        wgt = power * area
        lights[i, 0:4] = L["center"]
        lights[i, 4] = L["radius"]
        lights[i, 5] = L["mat"]
        lights[i, 6] = wgt
        weight_sum += wgt

    c = sc["camera"]
    cam = np.array(
        c["position"] + c["basis"]["right"] + c["basis"]["up"] + c["basis"]["forward"] + c["basis"]["thru"]
        + [math.tan(math.radians(c["fovX"] / 2)), math.tan(math.radians(c["fovY"] / 2)),
           math.tan(math.radians(c["fovZ"] / 2)), math.tan(math.radians(c["fovW"] / 2))],
        dtype=np.float32,
    )

    ar, ag, ab = sc["palette"]["albedo"]
    horizon = (0.62, 0.66, 0.72)
    zenith = (0.10 + ar * 0.10, 0.13 + ag * 0.10, 0.24 + ab * 0.10)

    kernel = cp.RawKernel(KERNEL, "render")
    d_prims = cp.asarray(prims.ravel())
    d_mats = cp.asarray(mats.ravel())
    d_lights = cp.asarray(lights.ravel())
    d_cam = cp.asarray(cam)
    d_out = cp.zeros(W * H * 3, dtype=cp.float32)

    threads = 128
    blocks = (W * H + threads - 1) // threads

    t0 = time.perf_counter()
    kernel((blocks,), (threads,), (
        d_prims, np.int32(len(sc["primitives"])),
        d_mats, np.int32(len(sc["materials"])),
        d_lights, np.int32(len(nee)), np.float32(weight_sum),
        d_cam, d_out,
        np.int32(W), np.int32(H), np.int32(samples), np.int32(maxDepth),
        np.uint64(seed),
        np.float32(horizon[0]), np.float32(horizon[1]), np.float32(horizon[2]),
        np.float32(zenith[0]), np.float32(zenith[1]), np.float32(zenith[2]),
    ))
    cp.cuda.runtime.deviceSynchronize()
    t1 = time.perf_counter()

    radiance = cp.asnumpy(d_out).reshape(H, W, 3)

    # toByte: Reinhard + gamma 2.2, matching render-still.mjs
    exposure = sc["exposure"]
    v = radiance * exposure
    v = v / (1 + v)
    v = np.power(np.clip(v, 0, None), 1 / 2.2)
    img = np.clip(np.round(v * 255), 0, 255).astype(np.uint8)

    from PIL import Image
    rgba = np.dstack([img, np.full((H, W), 255, dtype=np.uint8)])
    Image.fromarray(rgba, "RGBA").save(args.output)

    lum = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    print(json.dumps({
        "engine": "rt4d-gpu/cuda",
        "scene": sc["scene"],
        "width": W, "height": H, "samples": samples, "max_depth": maxDepth,
        "seed": seed,
        "render_ms": round((t1 - t0) * 1000, 1),
        "mean_luminance": round(float(lum.mean()), 3),
        "dark_pixel_fraction": round(float((lum < 24).mean()), 4),
        "output": args.output,
    }))


if __name__ == "__main__":
    main()
