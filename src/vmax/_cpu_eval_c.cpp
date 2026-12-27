/*
 * Copyright 2026 V-MaxFX Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 *
 * High-throughput multi-threaded C++17/AVX2 CPU simulation, observation,
 * and all-14-metric evaluation engine for V-MaxFX (both stateful Python
 * VmaxCpuSession for custom external models and single-call XLA CPU FFI
 * for expert/constant batched rollouts).
 *
 * Highlights:
 *   - Self-contained 64-byte-aligned recycled AlignedSlab buffer pool for
 *     zero-copy CPU DLPack interop with JAX/PyTorch/NumPy.
 *   - Certified exact 32x32 + overflow + NaN 2D spatial roadgraph grid
 *     (3 buckets: road_edge, lane_center with direction quadrant bitmasks,
 *     other valid) with runtime-dispatched AVX2 32-byte early-exit.
 *   - All 14 V-Max metrics in BOTH algo_exact (0-ULP non-FMA parity) AND
 *     math_exact (IEEE-754 FP64 ODE, continuous point-to-segment offroad/route/
 *     red-light/progress-ratio, swept-OBB analytical TTC, and exact rational
 *     FP64 Savitzky-Golay polynomial-boundary comfort with centripetal accel).
 *   - Exact VecFeaturesExtractor (obs_mode=1), 7-channel sliding StateWindow
 *     (obs_mode=2), and obs_mode=0 ("none"), for both InvertibleBicycleModel
 *     and StateDynamics with exact early-termination freeze semantics.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#define VM_CPU_HAVE_POSIX 1
#else
#define VM_CPU_HAVE_POSIX 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VM_CPU_HAVE_X86_SIMD 1
static int g_has_avx2 = 0;
static int g_has_fma = 0;

static __attribute__((target("fma"))) inline float hw_fmaf(float a, float b, float c) {
  return std::fmaf(a, b, c);
}

static inline float xla_fmaf(float a, float b, float c) {
  if (g_has_fma) return hw_fmaf(a, b, c);
  return a * b + c;
}

static __attribute__((target("avx2"))) inline uint32_t avx2_nonzero_mask32(const uint8_t* ptr) {
  __m256i v32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  __m256i zr = _mm256_cmpeq_epi8(v32, _mm256_setzero_si256());
  return ~static_cast<uint32_t>(_mm256_movemask_epi8(zr));
}

static __attribute__((target("avx2"))) inline uint32_t avx2_classify_rg8(
    const float* px, const float* py, const float* pz, float ox, float oy, uint16_t out_c[8]) {
  const __m256 vox = _mm256_set1_ps(ox);
  const __m256 voy = _mm256_set1_ps(oy);
  const __m256 vinv = _mm256_set1_ps(0.0625f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 v32 = _mm256_set1_ps(32.0f);
  __m256 fx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px), vox), vinv);
  __m256 fy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(py), voy), vinv);
  __m256 vz = _mm256_loadu_ps(pz);
  __m256 ok = _mm256_and_ps(
      _mm256_and_ps(
          _mm256_and_ps(_mm256_cmp_ps(fx, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fx, v32, _CMP_LT_OQ)),
          _mm256_and_ps(_mm256_cmp_ps(fy, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fy, v32, _CMP_LT_OQ))),
      _mm256_cmp_ps(vz, vz, _CMP_EQ_OQ));
  uint32_t ok_mask = static_cast<uint32_t>(_mm256_movemask_ps(ok));
  if (ok_mask != 0u) {
    __m256i ix = _mm256_cvttps_epi32(fx);
    __m256i iy = _mm256_cvttps_epi32(fy);
    __m256i ic = _mm256_or_si256(_mm256_slli_epi32(iy, 5), ix);
    alignas(32) int32_t cbuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(cbuf), ic);
    for (int k = 0; k < 8; ++k) out_c[k] = static_cast<uint16_t>(cbuf[k]);
  }
  return ok_mask;
}

static __attribute__((target("avx2"))) inline uint32_t avx2_classify_tk8(
    const float* px, const float* py, float ox, float oy, uint16_t out_c[8]) {
  const __m256 vox = _mm256_set1_ps(ox);
  const __m256 voy = _mm256_set1_ps(oy);
  const __m256 vinv = _mm256_set1_ps(0.125f);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 v64 = _mm256_set1_ps(64.0f);
  __m256 fx = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(px), vox), vinv);
  __m256 fy = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(py), voy), vinv);
  __m256 ok = _mm256_and_ps(
      _mm256_and_ps(_mm256_cmp_ps(fx, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fx, v64, _CMP_LT_OQ)),
      _mm256_and_ps(_mm256_cmp_ps(fy, vzero, _CMP_GE_OQ), _mm256_cmp_ps(fy, v64, _CMP_LT_OQ)));
  uint32_t ok_mask = static_cast<uint32_t>(_mm256_movemask_ps(ok));
  if (ok_mask != 0u) {
    __m256i ix = _mm256_cvttps_epi32(fx);
    __m256i iy = _mm256_cvttps_epi32(fy);
    __m256i ic = _mm256_or_si256(_mm256_slli_epi32(iy, 6), ix);
    alignas(32) int32_t cbuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(cbuf), ic);
    for (int k = 0; k < 8; ++k) out_c[k] = static_cast<uint16_t>(cbuf[k]);
  }
  return ok_mask;
}

static __attribute__((target("avx2"))) inline void avx2_ed_lc_masks8(
    const uint8_t* rvalid, const int32_t* rtypes, uint32_t& out_ed, uint32_t& out_lc) {
  uint64_t v8;
  std::memcpy(&v8, rvalid, 8);
  if (v8 == 0ULL) { out_ed = 0u; out_lc = 0u; return; }
  __m256i vt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rtypes));
  __m256i mlc = _mm256_or_si256(
      _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(1)),
      _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(2)));
  __m256i med = _mm256_or_si256(
      _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(15)),
      _mm256_cmpeq_epi32(vt, _mm256_set1_epi32(16)));
  uint32_t edm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(med)));
  uint32_t lcm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(mlc)));
  if ((edm | lcm) == 0u) { out_ed = 0u; out_lc = 0u; return; }
  __m128i v_lo = _mm_cvtsi64_si128(static_cast<long long>(v8));
  __m256i vv = _mm256_cvtepu8_epi32(v_lo);
  uint32_t vmask = static_cast<uint32_t>(
      _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vv, _mm256_setzero_si256()))));
  out_ed = edm & vmask;
  out_lc = lcm & vmask;
}

static __attribute__((target("avx2"))) inline void avx2_chunk32_bbox(
    const float* px, const float* py,
    float& out_x0, float& out_x1, float& out_y0, float& out_y1, bool& out_nonfin) {
  const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  __m256 vmin_x = _mm256_set1_ps(INFINITY);
  __m256 vmax_x = _mm256_set1_ps(-INFINITY);
  __m256 vmin_y = _mm256_set1_ps(INFINITY);
  __m256 vmax_y = _mm256_set1_ps(-INFINITY);
  __m256 vbad = _mm256_setzero_ps();
  for (int i = 0; i < 32; i += 8) {
    __m256 vx = _mm256_loadu_ps(px + i);
    __m256 vy = _mm256_loadu_ps(py + i);
    __m256 bx = _mm256_cmp_ps(_mm256_and_ps(vx, vabs_mask), vinf, _CMP_NLT_UQ);
    __m256 by = _mm256_cmp_ps(_mm256_and_ps(vy, vabs_mask), vinf, _CMP_NLT_UQ);
    vbad = _mm256_or_ps(vbad, _mm256_or_ps(bx, by));
    vmin_x = _mm256_min_ps(vmin_x, vx);
    vmax_x = _mm256_max_ps(vmax_x, vx);
    vmin_y = _mm256_min_ps(vmin_y, vy);
    vmax_y = _mm256_max_ps(vmax_y, vy);
  }
  if (_mm256_movemask_ps(vbad) != 0) {
    out_nonfin = true;
    return;
  }
  out_nonfin = false;
  alignas(32) float b0[8], b1[8], b2[8], b3[8];
  _mm256_store_ps(b0, vmin_x);
  _mm256_store_ps(b1, vmax_x);
  _mm256_store_ps(b2, vmin_y);
  _mm256_store_ps(b3, vmax_y);
  float x0 = b0[0], x1 = b1[0], y0 = b2[0], y1 = b3[0];
  for (int k = 1; k < 8; ++k) {
    if (b0[k] < x0) x0 = b0[k];
    if (b1[k] > x1) x1 = b1[k];
    if (b2[k] < y0) y0 = b2[k];
    if (b3[k] > y1) y1 = b3[k];
  }
  out_x0 = x0; out_x1 = x1; out_y0 = y0; out_y1 = y1;
}

static __attribute__((target("avx2"))) void avx2_copy_rows_h11_f32(
    float* __restrict__ dst_b, const float* __restrict__ src_b, int32_t N, int32_t T) {
  for (int32_t n = 0; n < N; ++n) {
    const float* s = src_b + static_cast<int64_t>(n) * T;
    float* d = dst_b + static_cast<int64_t>(n) * 11;
    __m256 v0 = _mm256_loadu_ps(s);
    __m128 v1 = _mm_loadu_ps(s + 7);
    _mm256_storeu_ps(d, v0);
    _mm_storeu_ps(d + 7, v1);
  }
}

static __attribute__((target("avx2"))) void avx2_fill_rows_h11_f32(
    float* __restrict__ dst_b, const float* __restrict__ src_b, int32_t N, int32_t T, int32_t t0_dim) {
  for (int32_t n = 0; n < N; ++n) {
    const float v = src_b[static_cast<int64_t>(n) * T + t0_dim];
    float* d = dst_b + static_cast<int64_t>(n) * 11;
    __m256 v8 = _mm256_set1_ps(v);
    __m128 v4 = _mm_set1_ps(v);
    _mm256_storeu_ps(d, v8);
    _mm_storeu_ps(d + 7, v4);
  }
}

static __attribute__((target("avx2,fma"))) bool avx2_fma_rescore_prev_k(
    const float* px, const float* py, const int32_t* pidx, int32_t K,
    float rx, float ry, uint64_t* cand, uint32_t& out_max_u32) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  const __m256 vzero = _mm256_setzero_ps();
  __m256 vmax = _mm256_setzero_ps();
  __m256 vbad = _mm256_setzero_ps();
  int32_t i = 0;
  for (; i + 8 <= K; i += 8) {
    __m256 dx = _mm256_sub_ps(vrx, _mm256_loadu_ps(px + i));
    __m256 dy = _mm256_sub_ps(vry, _mm256_loadu_ps(py + i));
    __m256 d2 = _mm256_add_ps(_mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy)), vzero);
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(d2, vinf, _CMP_NLT_UQ));
    vmax = _mm256_max_ps(vmax, d2);
    alignas(32) uint32_t ubuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ubuf), _mm256_castps_si256(d2));
    for (int bit = 0; bit < 8; ++bit) {
      cand[i + bit] = (static_cast<uint64_t>(ubuf[bit]) << 32) | static_cast<uint32_t>(pidx[i + bit]);
    }
  }
  if (_mm256_movemask_ps(vbad) != 0) return false;
  alignas(32) float mbuf[8];
  _mm256_store_ps(mbuf, vmax);
  float mf = 0.0f;
  for (int b = 0; b < 8; ++b) if (mbuf[b] > mf) mf = mbuf[b];
  for (; i < K; ++i) {
    const float dx = rx - px[i], dy = ry - py[i];
    const float d2 = std::fmaf(dx, dx, dy * dy) + 0.0f;
    if (!std::isfinite(d2)) return false;
    if (d2 > mf) mf = d2;
    uint32_t k;
    std::memcpy(&k, &d2, 4);
    cand[i] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]);
  }
  if (!std::isfinite(mf)) return false;
  float mfp = mf + 0.0f;
  std::memcpy(&out_max_u32, &mfp, 4);
  return true;
}

static __attribute__((target("avx2"))) bool avx2_rescore_prev_k(
    const float* px, const float* py, const int32_t* pidx, int32_t K,
    float rx, float ry, uint64_t* cand, uint32_t& out_max_u32) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  const __m256 vzero = _mm256_setzero_ps();
  __m256 vmax = _mm256_setzero_ps();
  __m256 vbad = _mm256_setzero_ps();
  int32_t i = 0;
  for (; i + 8 <= K; i += 8) {
    __m256 dx = _mm256_sub_ps(vrx, _mm256_loadu_ps(px + i));
    __m256 dy = _mm256_sub_ps(vry, _mm256_loadu_ps(py + i));
    __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), vzero);
    vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(d2, vinf, _CMP_NLT_UQ));
    vmax = _mm256_max_ps(vmax, d2);
    alignas(32) uint32_t ubuf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(ubuf), _mm256_castps_si256(d2));
    for (int bit = 0; bit < 8; ++bit) {
      cand[i + bit] = (static_cast<uint64_t>(ubuf[bit]) << 32) | static_cast<uint32_t>(pidx[i + bit]);
    }
  }
  if (_mm256_movemask_ps(vbad) != 0) return false;
  alignas(32) float mbuf[8];
  _mm256_store_ps(mbuf, vmax);
  float mf = 0.0f;
  for (int b = 0; b < 8; ++b) if (mbuf[b] > mf) mf = mbuf[b];
  for (; i < K; ++i) {
    const float dx = rx - px[i], dy = ry - py[i];
    const float d2 = (dx * dx + dy * dy) + 0.0f;
    if (!std::isfinite(d2)) return false;
    if (d2 > mf) mf = d2;
    uint32_t k;
    std::memcpy(&k, &d2, 4);
    cand[i] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]);
  }
  if (!std::isfinite(mf)) return false;
  float mfp = mf + 0.0f;
  std::memcpy(&out_max_u32, &mfp, 4);
  return true;
}

static __attribute__((target("avx2,fma"))) void avx2_fma_scan_topk_cell_annulus(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    float pqx, float pqy, float prev_tau_f,
    const uint64_t* prev_bits, std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const __m256 vpqx = _mm256_set1_ps(pqx);
  const __m256 vpqy = _mm256_set1_ps(pqy);
  const __m256 vptau = _mm256_set1_ps(prev_tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    const __m256 vx = _mm256_loadu_ps(px + i);
    const __m256 vy = _mm256_loadu_ps(py + i);
    const __m256 dx = _mm256_sub_ps(vrx, vx);
    const __m256 dy = _mm256_sub_ps(vry, vy);
    const __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
    const __m256 m_new = _mm256_cmp_ps(d2, vtau, _CMP_LE_OQ);
    const __m256 dxp = _mm256_sub_ps(vpqx, vx);
    const __m256 dyp = _mm256_sub_ps(vpqy, vy);
    const __m256 d2p = _mm256_fmadd_ps(dxp, dxp, _mm256_mul_ps(dyp, dyp));
    const __m256 m_out = _mm256_cmp_ps(d2p, vptau, _CMP_GE_OQ);
    int mask = _mm256_movemask_ps(_mm256_and_ps(m_new, m_out));
    if (mask == 0) continue;
    alignas(32) float buf[8];
    _mm256_store_ps(buf, d2);
    while (mask != 0) {
      const int bit = __builtin_ctz(static_cast<uint32_t>(mask));
      mask &= mask - 1;
      const int32_t idx = pidx[i + bit];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      const float v = buf[bit];
      if (std::isfinite(v)) {
        uint32_t k;
        float vp = v + 0.0f;
        std::memcpy(&k, &vp, 4);
        if (k <= tau_u32) {
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    const float vx = px[i], vy = py[i];
    const float dx = rx - vx, dy = ry - vy;
    const float d2 = std::fmaf(dx, dx, dy * dy);
    if (d2 <= tau_f && std::isfinite(d2)) {
      const float dxp = pqx - vx, dyp = pqy - vy;
      if (std::fmaf(dxp, dxp, dyp * dyp) < prev_tau_f) continue;
      const int32_t idx = pidx[i];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx));
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_topk_cell_annulus(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    float pqx, float pqy, float prev_tau_f,
    const uint64_t* prev_bits, std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const __m256 vpqx = _mm256_set1_ps(pqx);
  const __m256 vpqy = _mm256_set1_ps(pqy);
  const __m256 vptau = _mm256_set1_ps(prev_tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    const __m256 vx = _mm256_loadu_ps(px + i);
    const __m256 vy = _mm256_loadu_ps(py + i);
    const __m256 dx = _mm256_sub_ps(vrx, vx);
    const __m256 dy = _mm256_sub_ps(vry, vy);
    const __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    const __m256 m_new = _mm256_cmp_ps(d2, vtau, _CMP_LE_OQ);
    const __m256 dxp = _mm256_sub_ps(vpqx, vx);
    const __m256 dyp = _mm256_sub_ps(vpqy, vy);
    const __m256 d2p = _mm256_add_ps(_mm256_mul_ps(dxp, dxp), _mm256_mul_ps(dyp, dyp));
    const __m256 m_out = _mm256_cmp_ps(d2p, vptau, _CMP_GE_OQ);
    int mask = _mm256_movemask_ps(_mm256_and_ps(m_new, m_out));
    if (mask == 0) continue;
    alignas(32) float buf[8];
    _mm256_store_ps(buf, d2);
    while (mask != 0) {
      const int bit = __builtin_ctz(static_cast<uint32_t>(mask));
      mask &= mask - 1;
      const int32_t idx = pidx[i + bit];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      const float v = buf[bit];
      if (std::isfinite(v)) {
        uint32_t k;
        float vp = v + 0.0f;
        std::memcpy(&k, &vp, 4);
        if (k <= tau_u32) {
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    const float vx = px[i], vy = py[i];
    const float dx = rx - vx, dy = ry - vy;
    const float d2 = dx * dx + dy * dy;
    if (d2 <= tau_f && std::isfinite(d2)) {
      const float dxp = pqx - vx, dyp = pqy - vy;
      if (dxp * dxp + dyp * dyp < prev_tau_f) continue;
      const int32_t idx = pidx[i];
      if ((prev_bits[idx >> 6] >> (idx & 63)) & 1ULL) continue;
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx));
      }
    }
  }
}

static __attribute__((target("avx2,fma"))) void avx2_fma_scan_topk_cell(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const bool finite_tau = std::isfinite(tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px + i);
    __m256 vy = _mm256_loadu_ps(py + i);
    __m256 dx = _mm256_sub_ps(vrx, vx);
    __m256 dy = _mm256_sub_ps(vry, vy);
    __m256 d2 = _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy));
    if (finite_tau) {
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vtau, _CMP_LE_OQ));
      if (mask == 0) continue;
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      while (mask != 0) {
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));
        mask &= mask - 1;
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          if (k <= tau_u32) {
            cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
          }
        }
      }
    } else {
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      for (int bit = 0; bit < 8; ++bit) {
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    float dx = rx - px[i], dy = ry - py[i];
    float d2 = std::fmaf(dx, dx, dy * dy);
    if (std::isfinite(d2) && (!finite_tau || d2 <= tau_f)) {
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]));
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_ed_cell_4corners(
    const float* px_p, const float* py_p, const float* pz_p, const int32_t* pi_p,
    int32_t s0, int32_t s1, float qz, const float qx[4], const float qy[4],
    float bd[4], int32_t bi[4]) {
  const __m256 vqz = _mm256_set1_ps(qz);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 vqx0 = _mm256_set1_ps(qx[0]), vqy0 = _mm256_set1_ps(qy[0]);
  const __m256 vqx1 = _mm256_set1_ps(qx[1]), vqy1 = _mm256_set1_ps(qy[1]);
  const __m256 vqx2 = _mm256_set1_ps(qx[2]), vqy2 = _mm256_set1_ps(qy[2]);
  const __m256 vqx3 = _mm256_set1_ps(qx[3]), vqy3 = _mm256_set1_ps(qy[3]);
  __m256 vbd0 = _mm256_set1_ps(bd[0]), vbd1 = _mm256_set1_ps(bd[1]);
  __m256 vbd2 = _mm256_set1_ps(bd[2]), vbd3 = _mm256_set1_ps(bd[3]);

  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px_p + i);
    __m256 vy = _mm256_loadu_ps(py_p + i);
    __m256 dz = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pz_p + i), vqz), v2);
    __m256 dz2 = _mm256_mul_ps(dz, dz);
#define VM_AVX2_ED_CORNER(C, VQX, VQY, VBD)                                        \
  do {                                                                              \
    __m256 dx = _mm256_sub_ps(vx, (VQX));                                           \
    __m256 dy = _mm256_sub_ps(vy, (VQY));                                           \
    __m256 sq = _mm256_add_ps(                                                      \
        _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), dz2);          \
    int mask = _mm256_movemask_ps(_mm256_cmp_ps(sq, (VBD), _CMP_NGT_UQ));           \
    if (mask != 0) {                                                                \
      alignas(32) float buf[8];                                                     \
      _mm256_store_ps(buf, sq);                                                     \
      while (mask != 0) {                                                           \
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));                       \
        mask &= mask - 1;                                                           \
        float v = std::isnan(buf[bit]) ? -INFINITY : buf[bit];                      \
        int32_t pi = pi_p[i + bit];                                                 \
        if ((v < bd[(C)]) | ((v == bd[(C)]) & (pi < bi[(C)]))) {                    \
          bd[(C)] = v;                                                              \
          bi[(C)] = pi;                                                             \
        }                                                                           \
      }                                                                             \
      (VBD) = _mm256_set1_ps(bd[(C)]);                                              \
    }                                                                               \
  } while (0)
    VM_AVX2_ED_CORNER(0, vqx0, vqy0, vbd0);
    VM_AVX2_ED_CORNER(1, vqx1, vqy1, vbd1);
    VM_AVX2_ED_CORNER(2, vqx2, vqy2, vbd2);
    VM_AVX2_ED_CORNER(3, vqx3, vqy3, vbd3);
#undef VM_AVX2_ED_CORNER
  }
  for (; i < s1; ++i) {
    const float px = px_p[i], py = py_p[i];
    const float dz = (pz_p[i] - qz) * 2.0f;
    const float dz2 = dz * dz;
    const int32_t pi = pi_p[i];
    for (int c = 0; c < 4; ++c) {
      const float dx = px - qx[c], dy = py - qy[c];
      const float raw = dx * dx + dy * dy + dz2;
      const float sq = std::isnan(raw) ? -INFINITY : raw;
      if ((sq < bd[c]) | ((sq == bd[c]) & (pi < bi[c]))) {
        bd[c] = sq;
        bi[c] = pi;
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_lc_cell(
    const float* px_p, const float* py_p, const float* pz_p,
    const float* pdx_p, const float* pdy_p, const int32_t* pi_p,
    int32_t len,
    float ex, float ey, float ez, float edx, float edy,
    const float cx[4], const float cy[4],
    bool do_lane, bool do_al, bool do_mi,
    float bd[9], int32_t bi[9]) {
  const __m256 vqz = _mm256_set1_ps(ez);
  const __m256 v2 = _mm256_set1_ps(2.0f);
  const __m256 vex = _mm256_set1_ps(ex), vey = _mm256_set1_ps(ey);
  const __m256 vedx = _mm256_set1_ps(edx), vedy = _mm256_set1_ps(edy);
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vcx0 = _mm256_set1_ps(cx[0]), vcy0 = _mm256_set1_ps(cy[0]);
  const __m256 vcx1 = _mm256_set1_ps(cx[1]), vcy1 = _mm256_set1_ps(cy[1]);
  const __m256 vcx2 = _mm256_set1_ps(cx[2]), vcy2 = _mm256_set1_ps(cy[2]);
  const __m256 vcx3 = _mm256_set1_ps(cx[3]), vcy3 = _mm256_set1_ps(cy[3]);
  __m256 vbd0 = _mm256_set1_ps(bd[0]);
  __m256 vbda0 = _mm256_set1_ps(bd[1]), vbda1 = _mm256_set1_ps(bd[2]);
  __m256 vbda2 = _mm256_set1_ps(bd[3]), vbda3 = _mm256_set1_ps(bd[4]);
  __m256 vbdm0 = _mm256_set1_ps(bd[5]), vbdm1 = _mm256_set1_ps(bd[6]);
  __m256 vbdm2 = _mm256_set1_ps(bd[7]), vbdm3 = _mm256_set1_ps(bd[8]);

  int32_t i = 0;
  for (; i + 8 <= len; i += 8) {
    __m256 vx = _mm256_loadu_ps(px_p + i);
    __m256 vy = _mm256_loadu_ps(py_p + i);
    __m256 dz = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pz_p + i), vqz), v2);
    __m256 dz2 = _mm256_mul_ps(dz, dz);

    if (do_lane) {
      __m256 dx = _mm256_sub_ps(vx, vex);
      __m256 dy = _mm256_sub_ps(vy, vey);
      __m256 sq = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), dz2);
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(sq, vbd0, _CMP_NGT_UQ));
      if (mask != 0) {
        alignas(32) float buf[8];
        _mm256_store_ps(buf, sq);
        while (mask != 0) {
          int bit = __builtin_ctz(static_cast<uint32_t>(mask));
          mask &= mask - 1;
          float v = std::isnan(buf[bit]) ? -INFINITY : buf[bit];
          int32_t pi = pi_p[i + bit];
          if ((v < bd[0]) | ((v == bd[0]) & (pi < bi[0]))) { bd[0] = v; bi[0] = pi; }
        }
        vbd0 = _mm256_set1_ps(bd[0]);
      }
    }
    if (do_al || do_mi) {
      __m256 dp = _mm256_add_ps(
          _mm256_mul_ps(_mm256_loadu_ps(pdx_p + i), vedx),
          _mm256_mul_ps(_mm256_loadu_ps(pdy_p + i), vedy));
      int al_m = _mm256_movemask_ps(_mm256_cmp_ps(dp, vzero, _CMP_GE_OQ));
      int mi_m = (~al_m) & 0xFF;
      int need_al_m = do_al ? al_m : 0;
      int need_mi_m = do_mi ? mi_m : 0;
      if (need_al_m || need_mi_m) {
#define VM_AVX2_LC_CORNER(C, VCX, VCY, VBDA, VBDM)                                \
  do {                                                                            \
    __m256 dx = _mm256_sub_ps(vx, (VCX));                                         \
    __m256 dy = _mm256_sub_ps(vy, (VCY));                                         \
    __m256 sq = _mm256_add_ps(                                                    \
        _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), dz2);        \
    int ma = need_al_m & _mm256_movemask_ps(_mm256_cmp_ps(sq, (VBDA), _CMP_NGT_UQ)); \
    int mm = need_mi_m & _mm256_movemask_ps(_mm256_cmp_ps(sq, (VBDM), _CMP_NGT_UQ)); \
    if (ma | mm) {                                                                \
      alignas(32) float buf[8];                                                   \
      _mm256_store_ps(buf, sq);                                                   \
      if (ma) {                                                                   \
        while (ma != 0) {                                                         \
          int bit = __builtin_ctz(static_cast<uint32_t>(ma));                     \
          ma &= ma - 1;                                                           \
          float v = std::isnan(buf[bit]) ? -INFINITY : buf[bit];                  \
          int32_t pi = pi_p[i + bit];                                             \
          if ((v < bd[1 + (C)]) | ((v == bd[1 + (C)]) & (pi < bi[1 + (C)]))) {    \
            bd[1 + (C)] = v; bi[1 + (C)] = pi;                                    \
          }                                                                       \
        }                                                                         \
        (VBDA) = _mm256_set1_ps(bd[1 + (C)]);                                     \
      }                                                                           \
      if (mm) {                                                                   \
        while (mm != 0) {                                                         \
          int bit = __builtin_ctz(static_cast<uint32_t>(mm));                     \
          mm &= mm - 1;                                                           \
          float v = std::isnan(buf[bit]) ? -INFINITY : buf[bit];                  \
          int32_t pi = pi_p[i + bit];                                             \
          if ((v < bd[5 + (C)]) | ((v == bd[5 + (C)]) & (pi < bi[5 + (C)]))) {    \
            bd[5 + (C)] = v; bi[5 + (C)] = pi;                                    \
          }                                                                       \
        }                                                                         \
        (VBDM) = _mm256_set1_ps(bd[5 + (C)]);                                     \
      }                                                                           \
    }                                                                             \
  } while (0)
        VM_AVX2_LC_CORNER(0, vcx0, vcy0, vbda0, vbdm0);
        VM_AVX2_LC_CORNER(1, vcx1, vcy1, vbda1, vbdm1);
        VM_AVX2_LC_CORNER(2, vcx2, vcy2, vbda2, vbdm2);
        VM_AVX2_LC_CORNER(3, vcx3, vcy3, vbda3, vbdm3);
#undef VM_AVX2_LC_CORNER
      }
    }
  }
  for (; i < len; ++i) {
    const float px = px_p[i], py = py_p[i];
    const float dz = (pz_p[i] - ez) * 2.0f;
    const float dz2 = dz * dz;
    const int32_t pi = pi_p[i];
    if (do_lane) {
      const float dx = px - ex, dy = py - ey;
      const float raw = dx * dx + dy * dy + dz2;
      const float d = std::isnan(raw) ? -INFINITY : raw;
      if ((d < bd[0]) | ((d == bd[0]) & (pi < bi[0]))) { bd[0] = d; bi[0] = pi; }
    }
    if (do_al || do_mi) {
      const bool dot_ge = (pdx_p[i] * edx + pdy_p[i] * edy) >= 0.0f;
      if (dot_ge && do_al) {
        for (int c = 0; c < 4; ++c) {
          const float dx = px - cx[c], dy = py - cy[c];
          const float raw = dx * dx + dy * dy + dz2;
          const float d = std::isnan(raw) ? -INFINITY : raw;
          if ((d < bd[1 + c]) | ((d == bd[1 + c]) & (pi < bi[1 + c]))) { bd[1 + c] = d; bi[1 + c] = pi; }
        }
      } else if (!dot_ge && do_mi) {
        for (int c = 0; c < 4; ++c) {
          const float dx = px - cx[c], dy = py - cy[c];
          const float raw = dx * dx + dy * dy + dz2;
          const float d = std::isnan(raw) ? -INFINITY : raw;
          if ((d < bd[5 + c]) | ((d == bd[5 + c]) & (pi < bi[5 + c]))) { bd[5 + c] = d; bi[5 + c] = pi; }
        }
      }
    }
  }
}

static __attribute__((target("avx2"))) void avx2_scan_topk_cell(
    const float* px, const float* py, const int32_t* pidx,
    int32_t s0, int32_t s1,
    float rx, float ry, float tau_f, uint32_t tau_u32,
    std::vector<uint64_t>& cand) {
  const __m256 vrx = _mm256_set1_ps(rx);
  const __m256 vry = _mm256_set1_ps(ry);
  const __m256 vtau = _mm256_set1_ps(tau_f);
  const bool finite_tau = std::isfinite(tau_f);
  int32_t i = s0;
  for (; i + 8 <= s1; i += 8) {
    __m256 vx = _mm256_loadu_ps(px + i);
    __m256 vy = _mm256_loadu_ps(py + i);
    __m256 dx = _mm256_sub_ps(vrx, vx);
    __m256 dy = _mm256_sub_ps(vry, vy);
    __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
    if (finite_tau) {
      int mask = _mm256_movemask_ps(_mm256_cmp_ps(d2, vtau, _CMP_LE_OQ));
      if (mask == 0) continue;
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      while (mask != 0) {
        int bit = __builtin_ctz(static_cast<uint32_t>(mask));
        mask &= mask - 1;
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          if (k <= tau_u32) {
            cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
          }
        }
      }
    } else {
      alignas(32) float buf[8];
      _mm256_store_ps(buf, d2);
      for (int bit = 0; bit < 8; ++bit) {
        float v = buf[bit];
        if (std::isfinite(v)) {
          uint32_t k;
          float vp = v + 0.0f;
          std::memcpy(&k, &vp, 4);
          cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i + bit]));
        }
      }
    }
  }
  for (; i < s1; ++i) {
    float dx = rx - px[i], dy = ry - py[i];
    float d2 = dx * dx + dy * dy;
    if (std::isfinite(d2) && (!finite_tau || d2 <= tau_f)) {
      uint32_t k;
      float vp = d2 + 0.0f;
      std::memcpy(&k, &vp, 4);
      if (k <= tau_u32) {
        cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pidx[i]));
      }
    }
  }
}
#else
#define VM_CPU_HAVE_X86_SIMD 0
static inline float xla_fmaf(float a, float b, float c) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return std::fmaf(a, b, c);
#else
  return a * b + c;
#endif
}
#endif

#ifdef VMAX_HAVE_XLA_FFI
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
#endif

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr double kPiD = 3.14159265358979323846;
constexpr double kTwoPiD = 6.28318530717958647692;
constexpr float kDeg30Rad = 0.5235987901687622f;
constexpr float kDeg150Rad = 2.6179938316345215f;
constexpr double kDeg30RadD = 30.0 * kPiD / 180.0;
constexpr double kDeg150RadD = 150.0 * kPiD / 180.0;
constexpr float kLaneThresh = 2.05f;
constexpr float kTimeDelta = 0.1f;
constexpr double kTimeDeltaD = 0.1;
constexpr float kSpeedLimit = 0.6f;

constexpr int32_t kGridG = 32;
constexpr int32_t kGridCellsReg = kGridG * kGridG;  // 1024
constexpr int32_t kCellOverflow = 1024;
constexpr int32_t kCellNan = 1025;
constexpr int32_t kNumGridCells = 1026;
constexpr int32_t kCellOffStride = 1027;
constexpr float kGridCellSize = 16.0f;
constexpr float kGridInvCellSize = 0.0625f;
constexpr float kGridHalfSpan = 256.0f;
constexpr float kGridFullSpan = 512.0f;
constexpr uint32_t kInfKey = 0x7F800000u;

constexpr int8_t kRgTypeMap[20] = {
    0, 1, 2, 3, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0, 5, 5, 6, 7, 8, 0};

constexpr int8_t kRgTypeMapMath[21] = {
    0, 1, 2, 3, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0, 5, 5, 6, 7, 8, 0};

/* ---------------- Exact Math & Helper Primitives ---------------- */

static inline float xla_hypot_f32(float x, float y) {
  const float ax = std::fabs(x), ay = std::fabs(y);
  if (ax == INFINITY || ay == INFINITY) return INFINITY;
  const float mx = (ax >= ay) ? ax : ay;
  float sc = 1.0f, inv_sc = 1.0f;
  if (mx >= 9.2233720368547758e18f) {
    sc = 2.6469779601696886e-23f;
    inv_sc = 3.7778931862957161e22f;
  } else if (mx <= 2.44140625e-4f) {
    sc = 3.7778931862957161e22f;
    inv_sc = 2.6469779601696886e-23f;
  }
  const float sx = x * sc, sy = y * sc;
  return std::sqrt(xla_fmaf(sx, sx, sy * sy)) * inv_sc;
}

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline bool is_road_edge_type(int32_t t) { return (t == 15) | (t == 16); }
static inline bool is_lane_center_type(int32_t t) { return (t == 1) | (t == 2); }

static inline float cos_exact_f32(float x) { return static_cast<float>(std::cos(static_cast<double>(x))); }
static inline float sin_exact_f32(float x) { return static_cast<float>(std::sin(static_cast<double>(x))); }
static inline float atan2_exact_f32(float y, float x) {
  return std::atan2(y, x);
}
static inline float acos_exact_f32(float x) { return static_cast<float>(std::acos(static_cast<double>(x))); }

static inline float clamp_nan_f32(float x, float lo, float hi) {
  if (std::isnan(x)) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline float fmaxf_nan(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a > b ? a : b;
}

static inline float fminf_nan(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a < b ? a : b;
}

static inline double fmaxd_nan(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a > b ? a : b;
}

static inline double fmind_nan(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a < b ? a : b;
}

static inline float wrap_yaw_f32(float a) {
  if (std::isnan(a) || std::isinf(a)) return std::numeric_limits<float>::quiet_NaN();
  float x = a + kPi;
  float r = std::fmod(x, kTwoPi);
  if (r < 0.0f) r += kTwoPi;
  if (r == kTwoPi) r = 0.0f;
  r += 0.0f;
  return r - kPi;
}

static inline double wrap_yaw_f64(double a) {
  if (std::isnan(a) || std::isinf(a)) return std::numeric_limits<double>::quiet_NaN();
  double x = a + kPiD;
  double r = std::fmod(x, kTwoPiD);
  if (r < 0.0) r += kTwoPiD;
  if (r == kTwoPiD) r = 0.0;
  return r - kPiD;
}

static inline float canonicalize_sq_f32(float sq) {
  return std::isnan(sq) ? -INFINITY : sq;
}

static inline bool argmin_better_f32(float d_new, int32_t i_new, float d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

static inline bool argmin_better_f64(double d_new, int32_t i_new, double d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

static inline float sign_f32(float x) {
  if (std::isnan(x)) return x;
  return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

static inline uint32_t float_to_u32(float v) {
  uint32_t u;
  float vp = v + 0.0f;
  std::memcpy(&u, &vp, 4);
  return u;
}

static inline float u32_to_float(uint32_t u) {
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

static inline uint32_t range_mask_u32(int32_t lo, int32_t hi) {
  const uint32_t w = static_cast<uint32_t>(hi - lo + 1);
  const uint32_t ones = (w >= 32u) ? 0xFFFFFFFFu : ((1u << w) - 1u);
  return ones << static_cast<uint32_t>(lo);
}

static inline uint32_t lc_dir_qmask(float dx, float dy) {
  if (std::isnan(dx) || std::isnan(dy)) return 0xFu;
  const uint32_t xm = (dx > 1e-18f) ? 0x9u : ((dx < -1e-18f) ? 0x6u : 0xFu);
  const uint32_t ym = (dy > 1e-18f) ? 0x3u : ((dy < -1e-18f) ? 0xCu : 0xFu);
  return xm & ym;
}

static inline void lc_query_qmasks(float edx, float edy, uint32_t& can_al, uint32_t& can_mi) {
  can_al = 0xFu;
  can_mi = 0xFu;
  if (!std::isnan(edx) && !std::isnan(edy) && std::fabs(edx) > 1e-18f && std::fabs(edy) > 1e-18f) {
    if (edx > 0.0f && edy > 0.0f) { can_al = 0xBu; can_mi = 0xEu; }
    else if (edx < 0.0f && edy > 0.0f) { can_al = 0x7u; can_mi = 0xDu; }
    else if (edx < 0.0f && edy < 0.0f) { can_al = 0xEu; can_mi = 0xBu; }
    else if (edx > 0.0f && edy < 0.0f) { can_al = 0xDu; can_mi = 0x7u; }
  }
}

static inline int32_t safe_floor_clamp_rg(float q, float o) {
  const double f = std::floor((static_cast<double>(q) - static_cast<double>(o)) *
                              static_cast<double>(kGridInvCellSize));
  if (!(f >= 0.0)) return 0;
  if (f >= static_cast<double>(kGridG - 1)) return kGridG - 1;
  return static_cast<int32_t>(f);
}

static inline bool non_sdc_valid_cpu(
    const uint8_t* lv, int64_t obj_base, int32_t t0, int32_t t, int32_t allow_inj) {
  if (allow_inj || t <= t0) return lv[obj_base + t] != 0;
  for (int32_t tau = t0; tau <= t; ++tau) {
    if (!lv[obj_base + tau]) return false;
  }
  return true;
}

static inline int32_t classify_rg_cell(float px, float py, float pz, float ox, float oy) {
  const double fx = (static_cast<double>(px) - static_cast<double>(ox)) * static_cast<double>(kGridInvCellSize);
  const double fy = (static_cast<double>(py) - static_cast<double>(oy)) * static_cast<double>(kGridInvCellSize);
  if (__builtin_expect((fx >= 0.0) & (fx < 32.0) & (fy >= 0.0) & (fy < 32.0) & (pz == pz), 1)) {
    return (static_cast<int32_t>(fy) << 5) | static_cast<int32_t>(fx);
  }
  if (std::isnan(px) || std::isnan(py) || std::isnan(pz)) return kCellNan;
  return kCellOverflow;
}

static inline float box_cell_min_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max,
    float ox, float oy, int32_t gx, int32_t gy) {
  const double rx_min = static_cast<double>(qx_min) - static_cast<double>(ox);
  const double rx_max = static_cast<double>(qx_max) - static_cast<double>(ox);
  const double ry_min = static_cast<double>(qy_min) - static_cast<double>(oy);
  const double ry_max = static_cast<double>(qy_max) - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0f;
  const double x_lo = static_cast<double>(gx) * static_cast<double>(kGridCellSize);
  const double x_hi = x_lo + static_cast<double>(kGridCellSize);
  const double y_lo = static_cast<double>(gy) * static_cast<double>(kGridCellSize);
  const double y_hi = y_lo + static_cast<double>(kGridCellSize);
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx_raw = (rx_max < x_lo) ? (x_lo - rx_max) : ((rx_min > x_hi) ? (rx_min - x_hi) : 0.0);
  const double dy_raw = (ry_max < y_lo) ? (y_lo - ry_max) : ((ry_min > y_hi) ? (ry_min - y_hi) : 0.0);
  const double dx = std::max(0.0, dx_raw - mx);
  const double dy = std::max(0.0, dy_raw - my);
  return static_cast<float>((dx * dx + dy * dy) * 0.9995);
}

static inline float box_ring_lb_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max,
    float ox, float oy, int32_t gcx, int32_t gcy, int32_t r_next) {
  const double rx_min = static_cast<double>(qx_min) - static_cast<double>(ox);
  const double rx_max = static_cast<double>(qx_max) - static_cast<double>(ox);
  const double ry_min = static_cast<double>(qy_min) - static_cast<double>(oy);
  const double ry_max = static_cast<double>(qy_max) - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0f;
  const int32_t lo_x = std::max(0, gcx - (r_next - 1));
  const int32_t hi_x = std::min(kGridG, gcx + r_next);
  const int32_t lo_y = std::max(0, gcy - (r_next - 1));
  const int32_t hi_y = std::min(kGridG, gcy + r_next);
  const double bx_lo = static_cast<double>(lo_x) * static_cast<double>(kGridCellSize);
  const double bx_hi = static_cast<double>(hi_x) * static_cast<double>(kGridCellSize);
  const double by_lo = static_cast<double>(lo_y) * static_cast<double>(kGridCellSize);
  const double by_hi = static_cast<double>(hi_y) * static_cast<double>(kGridCellSize);
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx = std::min(rx_min - bx_lo, bx_hi - rx_max) - mx;
  const double dy = std::min(ry_min - by_lo, by_hi - ry_max) - my;
  const double d = std::min(dx, dy);
  if (!(d > 0.0)) return 0.0f;
  return static_cast<float>(d * d * 0.9995);
}

static inline float box_overflow_lb_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max, float ox, float oy) {
  const double rx_min = static_cast<double>(qx_min) - static_cast<double>(ox);
  const double rx_max = static_cast<double>(qx_max) - static_cast<double>(ox);
  const double ry_min = static_cast<double>(qy_min) - static_cast<double>(oy);
  const double ry_max = static_cast<double>(qy_max) - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0f;
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx = std::min(rx_min, static_cast<double>(kGridFullSpan) - rx_max) - mx;
  const double dy = std::min(ry_min, static_cast<double>(kGridFullSpan) - ry_max) - my;
  const double d = std::min(dx, dy);
  if (!(d > 0.0)) return 0.0f;
  return static_cast<float>(d * d * 0.9995);
}

static inline double box_cell_min_sq_2d_f64(
    double qx_min, double qx_max, double qy_min, double qy_max,
    float ox, float oy, int32_t gx, int32_t gy) {
  const double rx_min = qx_min - static_cast<double>(ox);
  const double rx_max = qx_max - static_cast<double>(ox);
  const double ry_min = qy_min - static_cast<double>(oy);
  const double ry_max = qy_max - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0;
  const double x_lo = static_cast<double>(gx) * static_cast<double>(kGridCellSize);
  const double x_hi = x_lo + static_cast<double>(kGridCellSize);
  const double y_lo = static_cast<double>(gy) * static_cast<double>(kGridCellSize);
  const double y_hi = y_lo + static_cast<double>(kGridCellSize);
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx_raw = (rx_max < x_lo) ? (x_lo - rx_max) : ((rx_min > x_hi) ? (rx_min - x_hi) : 0.0);
  const double dy_raw = (ry_max < y_lo) ? (y_lo - ry_max) : ((ry_min > y_hi) ? (ry_min - y_hi) : 0.0);
  const double dx = std::max(0.0, dx_raw - mx);
  const double dy = std::max(0.0, dy_raw - my);
  return (dx * dx + dy * dy) * 0.9995;
}

static inline double box_ring_lb_sq_2d_f64(
    double qx_min, double qx_max, double qy_min, double qy_max,
    float ox, float oy, int32_t gcx, int32_t gcy, int32_t r_next) {
  const double rx_min = qx_min - static_cast<double>(ox);
  const double rx_max = qx_max - static_cast<double>(ox);
  const double ry_min = qy_min - static_cast<double>(oy);
  const double ry_max = qy_max - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0;
  const int32_t lo_x = std::max(0, gcx - (r_next - 1));
  const int32_t hi_x = std::min(kGridG, gcx + r_next);
  const int32_t lo_y = std::max(0, gcy - (r_next - 1));
  const int32_t hi_y = std::min(kGridG, gcy + r_next);
  const double bx_lo = static_cast<double>(lo_x) * static_cast<double>(kGridCellSize);
  const double bx_hi = static_cast<double>(hi_x) * static_cast<double>(kGridCellSize);
  const double by_lo = static_cast<double>(lo_y) * static_cast<double>(kGridCellSize);
  const double by_hi = static_cast<double>(hi_y) * static_cast<double>(kGridCellSize);
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx = std::min(rx_min - bx_lo, bx_hi - rx_max) - mx;
  const double dy = std::min(ry_min - by_lo, by_hi - ry_max) - my;
  const double d = std::min(dx, dy);
  if (!(d > 0.0)) return 0.0;
  return d * d * 0.9995;
}

static inline double box_overflow_lb_sq_2d_f64(
    double qx_min, double qx_max, double qy_min, double qy_max, float ox, float oy) {
  const double rx_min = qx_min - static_cast<double>(ox);
  const double rx_max = qx_max - static_cast<double>(ox);
  const double ry_min = qy_min - static_cast<double>(oy);
  const double ry_max = qy_max - static_cast<double>(oy);
  if (!std::isfinite(rx_min) || !std::isfinite(rx_max) ||
      !std::isfinite(ry_min) || !std::isfinite(ry_max)) return 0.0;
  const double mx = 1e-4 + 1e-6 * std::max(std::fabs(rx_min), std::fabs(rx_max));
  const double my = 1e-4 + 1e-6 * std::max(std::fabs(ry_min), std::fabs(ry_max));
  const double dx = std::min(rx_min, static_cast<double>(kGridFullSpan) - rx_max) - mx;
  const double dy = std::min(ry_min, static_cast<double>(kGridFullSpan) - ry_max) - my;
  const double d = std::min(dx, dy);
  if (!(d > 0.0)) return 0.0;
  return d * d * 0.9995;
}

/* ---------------- 64-Byte Aligned Recycled Buffer Pool (Zero-Copy DLPack) ---------------- */

struct SlabEntry {
  void* ptr;
  size_t cap;
  uint64_t stamp;
};

constexpr int kSlabPoolMax = 16;

static SlabEntry g_slab_pool[kSlabPoolMax];
static int g_slab_count = 0;
static size_t g_slab_bytes = 0;
static size_t g_slab_bytes_max = 512ULL << 20;
static uint64_t g_slab_clock = 0;
#if VM_CPU_HAVE_POSIX
static pthread_mutex_t g_slab_mu = PTHREAD_MUTEX_INITIALIZER;
#endif

static void* slab_pool_acquire(size_t nbytes, size_t* out_cap) {
  if (nbytes < 64) nbytes = 64;
  size_t need = (nbytes + 63u) & ~static_cast<size_t>(63u);
#if VM_CPU_HAVE_POSIX
  pthread_mutex_lock(&g_slab_mu);
#endif
  int best = -1;
  size_t best_cap = static_cast<size_t>(-1);
  for (int i = 0; i < g_slab_count; ++i) {
    if (g_slab_pool[i].cap >= need && g_slab_pool[i].cap <= need * 2 + 4096 &&
        g_slab_pool[i].cap < best_cap) {
      best = i;
      best_cap = g_slab_pool[i].cap;
    }
  }
  if (best >= 0) {
    void* ptr = g_slab_pool[best].ptr;
    *out_cap = g_slab_pool[best].cap;
    g_slab_bytes -= *out_cap;
    g_slab_pool[best] = g_slab_pool[--g_slab_count];
#if VM_CPU_HAVE_POSIX
    pthread_mutex_unlock(&g_slab_mu);
#endif
    return ptr;
  }
#if VM_CPU_HAVE_POSIX
  pthread_mutex_unlock(&g_slab_mu);
#endif
  void* ptr = nullptr;
#if VM_CPU_HAVE_POSIX
  if (posix_memalign(&ptr, 64, need) != 0) return nullptr;
#else
  ptr = std::malloc(need);
  if (!ptr) return nullptr;
#endif
  *out_cap = need;
  return ptr;
}

static void slab_pool_release(void* ptr, size_t cap) {
  if (!ptr) return;
#if VM_CPU_HAVE_POSIX
  pthread_mutex_lock(&g_slab_mu);
#endif
  if (cap <= g_slab_bytes_max) {
    while (g_slab_count > 0 &&
           (g_slab_count >= kSlabPoolMax || (g_slab_bytes + cap) > g_slab_bytes_max)) {
      int victim = 0;
      uint64_t oldest = g_slab_pool[0].stamp;
      for (int i = 1; i < g_slab_count; ++i) {
        if (g_slab_pool[i].stamp < oldest) {
          oldest = g_slab_pool[i].stamp;
          victim = i;
        }
      }
      std::free(g_slab_pool[victim].ptr);
      g_slab_bytes -= g_slab_pool[victim].cap;
      g_slab_pool[victim] = g_slab_pool[--g_slab_count];
    }
    if (g_slab_count < kSlabPoolMax && (g_slab_bytes + cap) <= g_slab_bytes_max) {
      g_slab_pool[g_slab_count++] = {ptr, cap, ++g_slab_clock};
      g_slab_bytes += cap;
#if VM_CPU_HAVE_POSIX
      pthread_mutex_unlock(&g_slab_mu);
#endif
      return;
    }
  }
#if VM_CPU_HAVE_POSIX
  pthread_mutex_unlock(&g_slab_mu);
#endif
  std::free(ptr);
}

static void slab_pool_set_limit(size_t max_bytes) {
#if VM_CPU_HAVE_POSIX
  pthread_mutex_lock(&g_slab_mu);
#endif
  g_slab_bytes_max = max_bytes;
  while (g_slab_count > 0 && g_slab_bytes > g_slab_bytes_max) {
    int victim = 0;
    uint64_t oldest = g_slab_pool[0].stamp;
    for (int i = 1; i < g_slab_count; ++i) {
      if (g_slab_pool[i].stamp < oldest) {
        oldest = g_slab_pool[i].stamp;
        victim = i;
      }
    }
    std::free(g_slab_pool[victim].ptr);
    g_slab_bytes -= g_slab_pool[victim].cap;
    g_slab_pool[victim] = g_slab_pool[--g_slab_count];
  }
#if VM_CPU_HAVE_POSIX
  pthread_mutex_unlock(&g_slab_mu);
#endif
}

static void slab_pool_clear() {
#if VM_CPU_HAVE_POSIX
  pthread_mutex_lock(&g_slab_mu);
#endif
  for (int i = 0; i < g_slab_count; ++i) std::free(g_slab_pool[i].ptr);
  g_slab_count = 0;
  g_slab_bytes = 0;
#if VM_CPU_HAVE_POSIX
  pthread_mutex_unlock(&g_slab_mu);
#endif
}

struct AlignedSlabObject {
  PyObject_HEAD
  void* ptr;
  size_t size;
  size_t cap;
};

static int AlignedSlab_getbuffer(AlignedSlabObject* self, Py_buffer* view, int flags) {
  return PyBuffer_FillInfo(view, reinterpret_cast<PyObject*>(self), self->ptr,
                           static_cast<Py_ssize_t>(self->size), 0, flags);
}

static PyBufferProcs AlignedSlab_as_buffer = {
    reinterpret_cast<getbufferproc>(AlignedSlab_getbuffer),
    nullptr,
};

static void AlignedSlab_dealloc(AlignedSlabObject* self) {
  if (self->ptr) {
    slab_pool_release(self->ptr, self->cap);
    self->ptr = nullptr;
  }
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyTypeObject AlignedSlabType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyObject* mod_alloc_aligned_slab(PyObject* Py_UNUSED(self), PyObject* args) {
  Py_ssize_t nbytes = 0;
  if (!PyArg_ParseTuple(args, "n", &nbytes)) return nullptr;
  if (nbytes <= 0) {
    PyErr_SetString(PyExc_ValueError, "nbytes must be positive");
    return nullptr;
  }
  size_t cap = 0;
  void* ptr = slab_pool_acquire(static_cast<size_t>(nbytes), &cap);
  if (!ptr) return PyErr_NoMemory();
  auto* obj = PyObject_New(AlignedSlabObject, &AlignedSlabType);
  if (!obj) {
    slab_pool_release(ptr, cap);
    return nullptr;
  }
  obj->ptr = ptr;
  obj->size = static_cast<size_t>(nbytes);
  obj->cap = cap;
  return reinterpret_cast<PyObject*>(obj);
}

static PyObject* mod_clear_aligned_slab_pool(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  slab_pool_clear();
  Py_RETURN_NONE;
}

static PyObject* mod_set_aligned_slab_pool_limit(PyObject* Py_UNUSED(self), PyObject* args) {
  Py_ssize_t max_bytes = 0;
  if (!PyArg_ParseTuple(args, "n", &max_bytes)) return nullptr;
  if (max_bytes < 0) max_bytes = 0;
  slab_pool_set_limit(static_cast<size_t>(max_bytes));
  Py_RETURN_NONE;
}

/* ---------------- Hybrid Spin-Wait Adaptive POSIX Thread Pool ---------------- */

struct ParallelTask {
  void (*fn)(void* ctx, int start, int end);
  void* ctx;
  int total;
  int chunk;
  std::atomic<int> next_idx{0};
};

class CpuThreadPool {
 public:
  std::atomic<int> desired_threads{1};
#if VM_CPU_HAVE_POSIX
  pthread_mutex_t call_mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t cv_start = PTHREAD_COND_INITIALIZER;
  pthread_cond_t cv_done = PTHREAD_COND_INITIALIZER;
  std::vector<pthread_t> workers;
  std::atomic<ParallelTask*> cur_task{nullptr};
  std::atomic<int> gen{0};
  std::atomic<int> active{0};
  std::atomic<int> sleeping{0};
  std::atomic<bool> stopping{false};

  static inline void cpu_relax() {
#if VM_CPU_HAVE_X86_SIMD
    _mm_pause();
#endif
  }

  static void* worker_main(void* arg) {
    auto* self = static_cast<CpuThreadPool*>(arg);
    int my_gen = 0;
    for (;;) {
      int cur_g = self->gen.load(std::memory_order_acquire);
      if (cur_g == my_gen && !self->stopping.load(std::memory_order_relaxed)) {
        for (int sp = 0; sp < 2500; ++sp) {
          cpu_relax();
          cur_g = self->gen.load(std::memory_order_acquire);
          if (cur_g != my_gen || self->stopping.load(std::memory_order_relaxed)) break;
        }
      }
      if (cur_g == my_gen && !self->stopping.load(std::memory_order_relaxed)) {
        pthread_mutex_lock(&self->mu);
        self->sleeping.fetch_add(1, std::memory_order_seq_cst);
        while (self->gen.load(std::memory_order_seq_cst) == my_gen &&
               !self->stopping.load(std::memory_order_acquire)) {
          pthread_cond_wait(&self->cv_start, &self->mu);
        }
        self->sleeping.fetch_sub(1, std::memory_order_relaxed);
        pthread_mutex_unlock(&self->mu);
      }
      if (self->stopping.load(std::memory_order_acquire)) break;
      my_gen = self->gen.load(std::memory_order_acquire);
      ParallelTask* task = self->cur_task.load(std::memory_order_acquire);
      if (task != nullptr) run_task_slice(task);
      if (self->active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        pthread_mutex_lock(&self->mu);
        pthread_cond_signal(&self->cv_done);
        pthread_mutex_unlock(&self->mu);
      }
    }
    return nullptr;
  }

  void ensure_started(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    int need_workers = n_threads - 1;
    if (static_cast<int>(workers.size()) == need_workers) return;
    stop_workers_locked();
    stopping.store(false, std::memory_order_release);
    workers.reserve(need_workers);
    for (int i = 0; i < need_workers; ++i) {
      pthread_t th;
      if (pthread_create(&th, nullptr, worker_main, this) == 0) workers.push_back(th);
    }
  }

  void stop_workers_locked() {
    if (workers.empty()) return;
    pthread_mutex_lock(&mu);
    stopping.store(true, std::memory_order_release);
    gen.fetch_add(1, std::memory_order_seq_cst);
    pthread_cond_broadcast(&cv_start);
    pthread_mutex_unlock(&mu);
    for (pthread_t th : workers) pthread_join(th, nullptr);
    workers.clear();
    gen.store(0, std::memory_order_release);
    active.store(0, std::memory_order_release);
    sleeping.store(0, std::memory_order_release);
    stopping.store(false, std::memory_order_release);
  }
#endif

  static void run_task_slice(ParallelTask* task) {
    const int tot = task->total;
    const int ch = task->chunk;
    for (;;) {
      int i0 = task->next_idx.fetch_add(ch, std::memory_order_relaxed);
      if (i0 >= tot) break;
      int i1 = (i0 + ch < tot) ? (i0 + ch) : tot;
      task->fn(task->ctx, i0, i1);
    }
  }

  void parallel_for(int total, int chunk, void (*fn)(void*, int, int), void* ctx) {
    if (total <= 0) return;
    int n_th = desired_threads.load(std::memory_order_relaxed);
    if (n_th <= 1 || total <= chunk) {
      fn(ctx, 0, total);
      return;
    }
#if VM_CPU_HAVE_POSIX
    pthread_mutex_lock(&call_mu);
    ensure_started(n_th);
    if (workers.empty()) {
      pthread_mutex_unlock(&call_mu);
      fn(ctx, 0, total);
      return;
    }
    ParallelTask task;
    task.fn = fn;
    task.ctx = ctx;
    task.total = total;
    task.chunk = std::max(1, chunk);
    task.next_idx.store(0, std::memory_order_relaxed);

    cur_task.store(&task, std::memory_order_release);
    active.store(static_cast<int>(workers.size()), std::memory_order_release);
    gen.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0) {
      pthread_mutex_lock(&mu);
      pthread_cond_broadcast(&cv_start);
      pthread_mutex_unlock(&mu);
    }
    run_task_slice(&task);
    for (int sp = 0; sp < 1000 && active.load(std::memory_order_acquire) > 0; ++sp) {
      cpu_relax();
    }
    if (active.load(std::memory_order_acquire) > 0) {
      pthread_mutex_lock(&mu);
      while (active.load(std::memory_order_acquire) > 0) {
        pthread_cond_wait(&cv_done, &mu);
      }
      pthread_mutex_unlock(&mu);
    }
    cur_task.store(nullptr, std::memory_order_release);
    pthread_mutex_unlock(&call_mu);
#else
    fn(ctx, 0, total);
#endif
  }

  void shutdown() {
#if VM_CPU_HAVE_POSIX
    pthread_mutex_lock(&call_mu);
    stop_workers_locked();
    pthread_mutex_unlock(&call_mu);
#endif
  }

#if VM_CPU_HAVE_POSIX
  void atfork_prepare() {
    pthread_mutex_lock(&call_mu);
    pthread_mutex_lock(&mu);
  }
  void atfork_parent() {
    pthread_mutex_unlock(&mu);
    pthread_mutex_unlock(&call_mu);
  }
  void atfork_child() {
    pthread_mutex_init(&call_mu, nullptr);
    pthread_mutex_init(&mu, nullptr);
    pthread_cond_init(&cv_start, nullptr);
    pthread_cond_init(&cv_done, nullptr);
    workers.clear();
    cur_task.store(nullptr, std::memory_order_relaxed);
    gen.store(0, std::memory_order_relaxed);
    active.store(0, std::memory_order_relaxed);
    sleeping.store(0, std::memory_order_relaxed);
    stopping.store(false, std::memory_order_relaxed);
  }
#endif
};

static CpuThreadPool g_pool;

/* ---------------- Overlap & Bicycle Dynamics (algo_exact & FP64 math_exact) ---------------- */

/* Exact relative-coordinate 4-axis 2D OBB SAT matching waymax.utils.geometry._sat_overlap_from_precomputed */
static inline bool sat_overlap_algo_f32(
    float xa, float ya, float hla, float hwa, float ca, float sa,
    float xb, float yb, float hlb, float hwb, float cb, float sb) {
  if (!(hla > 0.0f && hwa > 0.0f && hlb > 0.0f && hwb > 0.0f)) return false;
  const float dx = xb - xa;
  const float dy = yb - ya;
  const float r_cc = std::fabs(xla_fmaf(ca, cb, sa * sb));
  const float r_cs = std::fabs(xla_fmaf(ca, sb, -(sa * cb)));
  const float p_a1 = std::fabs(xla_fmaf(dx, ca, dy * sa));
  const float r_a1 = xla_fmaf(hwb, r_cs, xla_fmaf(hlb, r_cc, hla));
  if (!(p_a1 < r_a1)) return false;
  const float p_a2 = std::fabs(xla_fmaf(-dx, sa, dy * ca));
  const float r_a2 = xla_fmaf(hwb, r_cc, xla_fmaf(hlb, r_cs, hwa));
  if (!(p_a2 < r_a2)) return false;
  const float p_b1 = std::fabs(xla_fmaf(dx, cb, dy * sb));
  const float r_b1 = xla_fmaf(hwa, r_cs, xla_fmaf(hla, r_cc, hlb));
  if (!(p_b1 < r_b1)) return false;
  const float p_b2 = std::fabs(xla_fmaf(-dx, sb, dy * cb));
  const float r_b2 = xla_fmaf(hwa, r_cc, xla_fmaf(hla, r_cs, hwb));
  return p_b2 < r_b2;
}

static inline bool upstream_corner_overlap_1v1(
    float ax, float ay, float al, float aw, float ca, float sa,
    float bx, float by, float bl, float bw, float cb, float sb) {
  const float hla = al * 0.5f, hwa = aw * 0.5f;
  const float hlb = bl * 0.5f, hwb = bw * 0.5f;
  const float al_c = hla * ca, al_s = hla * sa, aw_c = hwa * ca, aw_s = hwa * sa;
  const float bl_c = hlb * cb, bl_s = hlb * sb, bw_c = hwb * cb, bw_s = hwb * sb;

  const float cax[4] = {(al_c + aw_s) + ax, (al_c - aw_s) + ax, (-al_c - aw_s) + ax, (-al_c + aw_s) + ax};
  const float cay[4] = {(al_s - aw_c) + ay, (al_s + aw_c) + ay, (-al_s + aw_c) + ay, (-al_s - aw_c) + ay};
  const float cbx[4] = {(bl_c + bw_s) + bx, (bl_c - bw_s) + bx, (-bl_c - bw_s) + bx, (-bl_c + bw_s) + bx};
  const float cby[4] = {(bl_s - bw_c) + by, (bl_s + bw_c) + by, (-bl_s + bw_c) + by, (-bl_s - bw_c) + by};

  auto check_axes = [&](float c, float s) -> bool {
    float a0_min = INFINITY, a0_max = -INFINITY, a1_min = INFINITY, a1_max = -INFINITY;
    float b0_min = INFINITY, b0_max = -INFINITY, b1_min = INFINITY, b1_max = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      float pa0 = cax[i] * c + cay[i] * s;
      float pa1 = cax[i] * (-s) + cay[i] * c;
      a0_min = fminf_nan(a0_min, pa0); a0_max = fmaxf_nan(a0_max, pa0);
      a1_min = fminf_nan(a1_min, pa1); a1_max = fmaxf_nan(a1_max, pa1);

      float pb0 = cbx[i] * c + cby[i] * s;
      float pb1 = cbx[i] * (-s) + cby[i] * c;
      b0_min = fminf_nan(b0_min, pb0); b0_max = fmaxf_nan(b0_max, pb0);
      b1_min = fminf_nan(b1_min, pb1); b1_max = fmaxf_nan(b1_max, pb1);
    }
    return ((fminf_nan(a0_max, b0_max) - fmaxf_nan(a0_min, b0_min)) > 0.0f) &&
           ((fminf_nan(a1_max, b1_max) - fmaxf_nan(a1_min, b1_min)) > 0.0f);
  };
  return check_axes(ca, sa) && check_axes(cb, sb);
}

static inline bool overlap_boxes_math_f64(
    float xa, float ya, float la, float wa, float yawa,
    float xb, float yb, float lb, float wb, float yawb,
    bool allow_degenerate) {
  if (!(xa == xa && ya == ya && la == la && wa == wa && yawa == yawa &&
        xb == xb && yb == yb && lb == lb && wb == wb && yawb == yawb)) {
    return false;
  }
  const double hla = 0.5 * std::fabs(static_cast<double>(la));
  const double hwa = 0.5 * std::fabs(static_cast<double>(wa));
  const double hlb = 0.5 * std::fabs(static_cast<double>(lb));
  const double hwb = 0.5 * std::fabs(static_cast<double>(wb));
  if (!allow_degenerate && (hla == 0.0 || hwa == 0.0 || hlb == 0.0 || hwb == 0.0)) return false;
  const double ca = std::cos(static_cast<double>(yawa));
  const double sa = std::sin(static_cast<double>(yawa));
  const double cb = std::cos(static_cast<double>(yawb));
  const double sb = std::sin(static_cast<double>(yawb));
  const double dx = static_cast<double>(xb) - static_cast<double>(xa);
  const double dy = static_cast<double>(yb) - static_cast<double>(ya);
  const double c_ab = std::fabs(ca * cb + sa * sb);
  const double s_ab = std::fabs(ca * sb - sa * cb);
  const double r1 = hla + hlb * c_ab + hwb * s_ab;
  const double r2 = hwa + hlb * s_ab + hwb * c_ab;
  const double r3 = hlb + hla * c_ab + hwa * s_ab;
  const double r4 = hwb + hla * s_ab + hwa * c_ab;
  const double p1 = std::fabs(dx * ca + dy * sa);
  const double p2 = std::fabs(-dx * sa + dy * ca);
  const double p3 = std::fabs(dx * cb + dy * sb);
  const double p4 = std::fabs(-dx * sb + dy * cb);
  if (allow_degenerate) {
    return (p1 <= r1) && (p2 <= r2) && (p3 <= r3) && (p4 <= r4);
  }
  return (p1 < r1) && (p2 < r2) && (p3 < r3) && (p4 < r4);
}

static inline void bicycle_forward_math_f64(
    double x, double y, double vx, double vy, double yaw,
    double raw_acc, double raw_steer,
    double dt, double max_accel, double max_steering,
    int32_t normalize_actions,
    double& nx, double& ny, double& nvx, double& nvy, double& nyaw) {
  const double min_a = normalize_actions ? -1.0 : -max_accel;
  const double max_a = normalize_actions ? 1.0 : max_accel;
  const double min_s = normalize_actions ? -1.0 : -max_steering;
  const double max_s = normalize_actions ? 1.0 : max_steering;
  double accel = std::isnan(raw_acc) ? raw_acc : (raw_acc < min_a ? min_a : (raw_acc > max_a ? max_a : raw_acc));
  double steer = std::isnan(raw_steer) ? raw_steer : (raw_steer < min_s ? min_s : (raw_steer > max_s ? max_s : raw_steer));
  if (normalize_actions) { accel *= max_accel; steer *= max_steering; }
  const double speed = std::sqrt(vx * vx + vy * vy);
  const double arc_len = speed * dt + 0.5 * accel * dt * dt;
  const double delta_yaw = steer * arc_len;
  nyaw = wrap_yaw_f64(yaw + delta_yaw);
  const double new_vel = speed + accel * dt;
  const double u = 0.5 * delta_yaw;
  double sinc_u;
  if (std::fabs(u) < 1e-2) {
    const double u2 = u * u;
    sinc_u = 1.0 - u2 * (1.0 / 6.0 - u2 * (1.0 / 120.0));
  } else {
    sinc_u = std::sin(u) / u;
  }
  const double chord = arc_len * sinc_u;
  const double mid_yaw = yaw + u;
  nx = x + chord * std::cos(mid_yaw);
  ny = y + chord * std::sin(mid_yaw);
  nvx = new_vel * std::cos(nyaw);
  nvy = new_vel * std::sin(nyaw);
}

static inline void bicycle_forward_algo_f32(
    float x, float y, float vx, float vy, float yaw,
    float a0, float a1, float dt, float dt2, float max_accel, float max_steering,
    int32_t normalize_actions,
    float& nx, float& ny, float& nvx, float& nvy, float& nyaw) {
  float acc, steer;
  if (normalize_actions) {
    acc = clamp_nan_f32(a0, -1.0f, 1.0f) * max_accel;
    steer = clamp_nan_f32(a1, -1.0f, 1.0f) * max_steering;
  } else {
    acc = clamp_nan_f32(a0, -max_accel, max_accel);
    steer = clamp_nan_f32(a1, -max_steering, max_steering);
  }
  const float speed = std::sqrt(xla_fmaf(vx, vx, vy * vy));
  const float half_acc = acc * 0.5f;
  const float arc_len = xla_fmaf(speed, dt, half_acc * dt2);
  nyaw = wrap_yaw_f32(xla_fmaf(steer, arc_len, yaw));
  const float new_vel = speed + acc * dt;
  nvx = new_vel * cos_exact_f32(nyaw);
  nvy = new_vel * sin_exact_f32(nyaw);
  nx = xla_fmaf(half_acc * cos_exact_f32(yaw), dt2, xla_fmaf(vx, dt, x));
  ny = xla_fmaf(half_acc * sin_exact_f32(yaw), dt2, xla_fmaf(vy, dt, y));
}

/* ---------------- Certified Exact 3-Bucket 2D Spatial Roadgraph Grid ---------------- */

struct PathChunkBBox {
  float min_x, max_x, min_y, max_y;
};

struct VmaxScenarioGrid {
  static constexpr int32_t kTkG = 64;
  static constexpr int32_t kTkCellsReg = kTkG * kTkG;  // 4096
  static constexpr int32_t kTkOverflow = 4096;
  static constexpr int32_t kTkNan = 4097;
  static constexpr int32_t kTkNumCells = 4098;
  static constexpr int32_t kTkOffStride = 4099;
  static constexpr float kTkCellSize = 8.0f;
  static constexpr float kTkInvCellSize = 0.125f;

  static inline uint64_t range_mask_u64(int32_t lo, int32_t hi) {
    const uint32_t w = static_cast<uint32_t>(hi - lo + 1);
    const uint64_t ones = (w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL);
    return ones << static_cast<uint32_t>(lo);
  }

  static inline int32_t safe_floor_clamp_tk(float q, float o) {
    const double f = std::floor((static_cast<double>(q) - static_cast<double>(o)) *
                                static_cast<double>(kTkInvCellSize));
    if (!(f >= 0.0)) return 0;
    if (f >= static_cast<double>(kTkG - 1)) return kTkG - 1;
    return static_cast<int32_t>(f);
  }

  static inline int32_t classify_tk_cell(float px, float py, float ox, float oy) {
    const double fx = (static_cast<double>(px) - static_cast<double>(ox)) * static_cast<double>(kTkInvCellSize);
    const double fy = (static_cast<double>(py) - static_cast<double>(oy)) * static_cast<double>(kTkInvCellSize);
    if (__builtin_expect((fx >= 0.0) & (fx < 64.0) & (fy >= 0.0) & (fy < 64.0), 1)) {
      return (static_cast<int32_t>(fy) << 6) | static_cast<int32_t>(fx);
    }
    if (std::isnan(px) || std::isnan(py)) return kTkNan;
    return kTkOverflow;
  }

  static inline float tk_cell_min_sq_2d(
      float qx, float qy, float ox, float oy, int32_t gx, int32_t gy) {
    const double rx = static_cast<double>(qx) - static_cast<double>(ox);
    const double ry = static_cast<double>(qy) - static_cast<double>(oy);
    if (!std::isfinite(rx) || !std::isfinite(ry)) return 0.0f;
    const double x_lo = static_cast<double>(gx) * static_cast<double>(kTkCellSize);
    const double x_hi = x_lo + static_cast<double>(kTkCellSize);
    const double y_lo = static_cast<double>(gy) * static_cast<double>(kTkCellSize);
    const double y_hi = y_lo + static_cast<double>(kTkCellSize);
    const double mx = 1e-4 + 1e-6 * std::fabs(rx);
    const double my = 1e-4 + 1e-6 * std::fabs(ry);
    const double dx_raw = (rx < x_lo) ? (x_lo - rx) : ((rx > x_hi) ? (rx - x_hi) : 0.0);
    const double dy_raw = (ry < y_lo) ? (y_lo - ry) : ((ry > y_hi) ? (ry - y_hi) : 0.0);
    const double dx = std::max(0.0, dx_raw - mx);
    const double dy = std::max(0.0, dy_raw - my);
    return static_cast<float>((dx * dx + dy * dy) * 0.9995);
  }

  static inline float tk_ring_lb_sq_2d(
      float qx, float qy, float ox, float oy, int32_t gcx, int32_t gcy, int32_t r_next) {
    const double rx = static_cast<double>(qx) - static_cast<double>(ox);
    const double ry = static_cast<double>(qy) - static_cast<double>(oy);
    if (!std::isfinite(rx) || !std::isfinite(ry)) return 0.0f;
    const int32_t lo_x = std::max(0, gcx - (r_next - 1));
    const int32_t hi_x = std::min(kTkG, gcx + r_next);
    const int32_t lo_y = std::max(0, gcy - (r_next - 1));
    const int32_t hi_y = std::min(kTkG, gcy + r_next);
    const double bx_lo = static_cast<double>(lo_x) * static_cast<double>(kTkCellSize);
    const double bx_hi = static_cast<double>(hi_x) * static_cast<double>(kTkCellSize);
    const double by_lo = static_cast<double>(lo_y) * static_cast<double>(kTkCellSize);
    const double by_hi = static_cast<double>(hi_y) * static_cast<double>(kTkCellSize);
    const double mx = 1e-4 + 1e-6 * std::fabs(rx);
    const double my = 1e-4 + 1e-6 * std::fabs(ry);
    const double dx = std::min(rx - bx_lo, bx_hi - rx) - mx;
    const double dy = std::min(ry - by_lo, by_hi - ry) - my;
    const double d = std::min(dx, dy);
    if (!(d > 0.0)) return 0.0f;
    return static_cast<float>(d * d * 0.9995);
  }

  float ox = 0.0f, oy = 0.0f;
  bool has_other = false;
  bool has_ed = false;
  bool has_lc = false;
  bool has_nonfinite_ed_seg = false;
  float max_ed_seg_len = 0.0f;
  std::vector<int32_t> long_ed_segs;
  uint32_t lc_global_qm = 0u;
  int32_t total_valid_pts = 0;

  // Compact SoA arrays for 0=road_edge, 1=lane_center (gdx_v/gdy_v sized to lane_center only!)
  std::vector<float> gx_v, gy_v, gz_v, gdx_v, gdy_v;
  std::vector<int32_t> gidx_v;
  int32_t cell_offs[2][kCellOffStride];
  uint8_t lc_qm[kNumGridCells];
  uint32_t occ_bits[2][32];

  // Fine 64x64 (8m) single-category grid built ONLY when build_other == true (obs_mode == 'vec')
  std::vector<float> tk_x, tk_y;
  std::vector<int32_t> tk_idx;
  std::vector<int32_t> tk_offs;
  uint64_t tk_occ[kTkG];

  // Certified exact temporal-coherence top-K cache (K <= 256)
  mutable int32_t prev_k = -1;
  mutable float prev_qx = NAN, prev_qy = NAN, prev_r = NAN, prev_tau_f = NAN;
  mutable uint32_t prev_qx_u32 = 0u, prev_qy_u32 = 0u;
  mutable bool prev_cache_valid = false;
  mutable bool prev_all_finite = false;
  mutable std::vector<float> prev_x, prev_y;
  mutable std::vector<int32_t> prev_idx;
  mutable std::vector<uint64_t> prev_bitset;
  mutable std::vector<uint64_t> topk_scratch;
  struct BuildItem {
    int32_t p;
    uint16_t tk_cell;
    uint16_t cell;
    uint8_t cat;  // 0=ed, 1=lc, 2=other
  };
  std::vector<BuildItem> build_tmp;

  void build(
      const float* rx, const float* ry, const float* rz,
      const float* rdx, const float* rdy,
      const int32_t* rtypes, const int32_t* rids, const uint8_t* rvalid,
      int32_t P, float center_x, float center_y, bool build_other, bool track_seg_len) {
    ox = std::isfinite(center_x) ? (center_x - kGridHalfSpan) : -kGridHalfSpan;
    oy = std::isfinite(center_y) ? (center_y - kGridHalfSpan) : -kGridHalfSpan;
    has_other = build_other;
    has_nonfinite_ed_seg = false;
    max_ed_seg_len = 0.0f;
    long_ed_segs.clear();
    lc_global_qm = 0u;
    total_valid_pts = 0;
    prev_k = -1;
    prev_qx = NAN; prev_qy = NAN; prev_r = NAN; prev_tau_f = NAN;
    prev_cache_valid = false;
    prev_all_finite = false;

    int32_t cnt[2][kNumGridCells];
    std::memset(cnt, 0, sizeof(cnt));
    std::memset(lc_qm, 0, sizeof(lc_qm));
    std::memset(occ_bits, 0, sizeof(occ_bits));
    int32_t tk_cnt[kTkNumCells];
    if (build_other) {
      std::memset(tk_cnt, 0, sizeof(tk_cnt));
      std::memset(tk_occ, 0, sizeof(tk_occ));
    }
    if (static_cast<int32_t>(build_tmp.size()) < P) build_tmp.resize(static_cast<size_t>(P));
    BuildItem* bt = build_tmp.data();
    int32_t bt_n = 0;

    auto record_ed_seg = [&](int32_t p) {
      if (track_seg_len && p + 1 < P && rvalid[p + 1] &&
          is_road_edge_type(rtypes[p + 1]) && rids[p] == rids[p + 1]) {
        const double dx = static_cast<double>(rx[p + 1]) - static_cast<double>(rx[p]);
        const double dy = static_cast<double>(ry[p + 1]) - static_cast<double>(ry[p]);
        const double dz = static_cast<double>(rz[p + 1]) - static_cast<double>(rz[p]);
        const double sl = std::sqrt(dx * dx + dy * dy);
        if (!std::isfinite(sl) || !std::isfinite(dz)) has_nonfinite_ed_seg = true;
        else if (sl > 4.0) long_ed_segs.push_back(p);
        else if (static_cast<float>(sl) > max_ed_seg_len) max_ed_seg_len = static_cast<float>(sl);
      }
    };

    auto count_one = [&](int32_t p) {
      const int32_t t = rtypes[p];
      uint8_t cat = 2u;
      if (is_road_edge_type(t)) cat = 0u;
      else if (is_lane_center_type(t)) cat = 1u;
      else if (!build_other) return;
      uint16_t tk_c = 0u;
      uint16_t cell = 0u;
      if (build_other) {
        const int32_t tc = classify_tk_cell(rx[p], ry[p], ox, oy);
        tk_cnt[tc]++;
        tk_c = static_cast<uint16_t>(tc);
        if (cat < 2u) {
          const int32_t c = (tc < kTkCellsReg && rz[p] == rz[p])
                                ? (((tc >> 7) << 5) | ((tc & 63) >> 1))
                                : classify_rg_cell(rx[p], ry[p], rz[p], ox, oy);
          cnt[cat][c]++;
          cell = static_cast<uint16_t>(c);
          if (cat == 1u) {
            const uint32_t qm = lc_dir_qmask(rdx[p], rdy[p]);
            lc_qm[c] |= static_cast<uint8_t>(qm);
            lc_global_qm |= qm;
          } else {
            record_ed_seg(p);
          }
        }
      } else {
        const int32_t c = classify_rg_cell(rx[p], ry[p], rz[p], ox, oy);
        cnt[cat][c]++;
        cell = static_cast<uint16_t>(c);
        if (cat == 1u) {
          const uint32_t qm = lc_dir_qmask(rdx[p], rdy[p]);
          lc_qm[c] |= static_cast<uint8_t>(qm);
          lc_global_qm |= qm;
        } else {
          record_ed_seg(p);
        }
      }
      total_valid_pts++;
      bt[bt_n++] = {p, tk_c, cell, cat};
    };

    int32_t p = 0;
#if VM_CPU_HAVE_X86_SIMD
    if (g_has_avx2) {
      if (!build_other) {
        for (; p + 8 <= P; p += 8) {
          uint32_t edm = 0u, lcm = 0u;
          avx2_ed_lc_masks8(rvalid + p, rtypes + p, edm, lcm);
          uint32_t m = edm | lcm;
          if (m == 0u) continue;
          uint16_t c8[8];
          uint32_t ok8 = avx2_classify_rg8(rx + p, ry + p, rz + p, ox, oy, c8);
          while (m != 0u) {
            const int bit = __builtin_ctz(m);
            m &= m - 1u;
            const int32_t idx = p + bit;
            const uint8_t cat = ((edm >> bit) & 1u) ? 0u : 1u;
            const int32_t c = ((ok8 >> bit) & 1u)
                                  ? static_cast<int32_t>(c8[bit])
                                  : ((std::isnan(rx[idx]) || std::isnan(ry[idx]) || std::isnan(rz[idx]))
                                         ? kCellNan
                                         : kCellOverflow);
            cnt[cat][c]++;
            if (cat == 1u) {
              const uint32_t qm = lc_dir_qmask(rdx[idx], rdy[idx]);
              lc_qm[c] |= static_cast<uint8_t>(qm);
              lc_global_qm |= qm;
            } else {
              record_ed_seg(idx);
            }
            total_valid_pts++;
            bt[bt_n++] = {idx, 0u, static_cast<uint16_t>(c), cat};
          }
        }
      } else {
        for (; p + 32 <= P; p += 32) {
          uint32_t mask32 = avx2_nonzero_mask32(rvalid + p);
          if (mask32 == 0u) continue;
          for (int g = 0; g < 4; ++g) {
            uint32_t m8 = (mask32 >> (g * 8)) & 0xFFu;
            if (m8 == 0u) continue;
            const int32_t base = p + g * 8;
            uint16_t c8[8];
            uint32_t ok8 = avx2_classify_tk8(rx + base, ry + base, ox, oy, c8);
            while (m8 != 0u) {
              const int bit = __builtin_ctz(m8);
              m8 &= m8 - 1u;
              const int32_t idx = base + bit;
              const int32_t tc = ((ok8 >> bit) & 1u)
                                     ? static_cast<int32_t>(c8[bit])
                                     : ((std::isnan(rx[idx]) || std::isnan(ry[idx])) ? kTkNan : kTkOverflow);
              tk_cnt[tc]++;
              const int32_t t = rtypes[idx];
              uint8_t cat = 2u;
              if (is_road_edge_type(t)) cat = 0u;
              else if (is_lane_center_type(t)) cat = 1u;
              uint16_t cell = 0u;
              if (cat < 2u) {
                const int32_t c = (tc < kTkCellsReg && rz[idx] == rz[idx])
                                      ? (((tc >> 7) << 5) | ((tc & 63) >> 1))
                                      : classify_rg_cell(rx[idx], ry[idx], rz[idx], ox, oy);
                cnt[cat][c]++;
                cell = static_cast<uint16_t>(c);
                if (cat == 1u) {
                  const uint32_t qm = lc_dir_qmask(rdx[idx], rdy[idx]);
                  lc_qm[c] |= static_cast<uint8_t>(qm);
                  lc_global_qm |= qm;
                } else {
                  record_ed_seg(idx);
                }
              }
              total_valid_pts++;
              bt[bt_n++] = {idx, static_cast<uint16_t>(tc), cell, cat};
            }
          }
        }
      }
    }
#endif
    for (; p < P; ++p) {
      if (rvalid[p]) count_one(p);
    }

    int32_t running = 0;
    for (int cat = 0; cat < 2; ++cat) {
      for (int32_t c = 0; c < kNumGridCells; ++c) {
        cell_offs[cat][c] = running;
        const int32_t n = cnt[cat][c];
        if (n > 0 && c < kGridCellsReg) {
          occ_bits[cat][c >> 5] |= (1u << (c & 31));
        }
        running += n;
      }
      cell_offs[cat][kNumGridCells] = running;
    }
    has_ed = (cell_offs[0][kNumGridCells] > cell_offs[0][0]);
    has_lc = (cell_offs[1][kNumGridCells] > cell_offs[1][0]);
    const int32_t lc_base = cell_offs[1][0];
    const int32_t lc_cnt = cell_offs[1][kNumGridCells] - lc_base;

    gx_v.resize(static_cast<size_t>(running));
    gy_v.resize(static_cast<size_t>(running));
    gz_v.resize(static_cast<size_t>(running));
    gidx_v.resize(static_cast<size_t>(running));
    gdx_v.resize(static_cast<size_t>(lc_cnt));
    gdy_v.resize(static_cast<size_t>(lc_cnt));
    float* gxv = gx_v.data();
    float* gyv = gy_v.data();
    float* gzv = gz_v.data();
    int32_t* gix = gidx_v.data();
    float* gdxv = gdx_v.data();
    float* gdyv = gdy_v.data();

    int32_t cur[2][kNumGridCells];
    std::memcpy(cur[0], cell_offs[0], sizeof(int32_t) * kNumGridCells);
    std::memcpy(cur[1], cell_offs[1], sizeof(int32_t) * kNumGridCells);

    if (build_other) {
      tk_offs.resize(static_cast<size_t>(kTkOffStride));
      int32_t tk_running = 0;
      for (int32_t c = 0; c < kTkNumCells; ++c) {
        tk_offs[static_cast<size_t>(c)] = tk_running;
        const int32_t n = tk_cnt[c];
        if (n > 0 && c < kTkCellsReg) {
          tk_occ[c >> 6] |= (1ULL << (c & 63));
        }
        tk_running += n;
      }
      tk_offs[kTkNumCells] = tk_running;
      tk_x.resize(static_cast<size_t>(tk_running));
      tk_y.resize(static_cast<size_t>(tk_running));
      tk_idx.resize(static_cast<size_t>(tk_running));
      float* tkx = tk_x.data();
      float* tky = tk_y.data();
      int32_t* tki = tk_idx.data();
      if (tk_running <= 65535) {
        uint16_t tk_cur16[kTkNumCells];
        for (int32_t c = 0; c < kTkNumCells; ++c) tk_cur16[c] = static_cast<uint16_t>(tk_offs[static_cast<size_t>(c)]);
        for (int32_t bi = 0; bi < bt_n; ++bi) {
          const BuildItem& it = bt[bi];
          const int32_t idx = it.p;
          const float px = rx[idx], py = ry[idx];
          const int32_t tdst = static_cast<int32_t>(tk_cur16[it.tk_cell]++);
          tkx[tdst] = px; tky[tdst] = py; tki[tdst] = idx;
          if (it.cat < 2u) {
            const int32_t dst = cur[it.cat][it.cell]++;
            gxv[dst] = px; gyv[dst] = py; gzv[dst] = rz[idx]; gix[dst] = idx;
            if (it.cat == 1u) {
              const int32_t ldi = dst - lc_base;
              gdxv[ldi] = rdx[idx]; gdyv[ldi] = rdy[idx];
            }
          }
        }
      } else {
        int32_t tk_cur[kTkNumCells];
        std::memcpy(tk_cur, tk_offs.data(), sizeof(int32_t) * kTkNumCells);
        for (int32_t bi = 0; bi < bt_n; ++bi) {
          const BuildItem& it = bt[bi];
          const int32_t idx = it.p;
          const float px = rx[idx], py = ry[idx];
          const int32_t tdst = tk_cur[it.tk_cell]++;
          tkx[tdst] = px; tky[tdst] = py; tki[tdst] = idx;
          if (it.cat < 2u) {
            const int32_t dst = cur[it.cat][it.cell]++;
            gxv[dst] = px; gyv[dst] = py; gzv[dst] = rz[idx]; gix[dst] = idx;
            if (it.cat == 1u) {
              const int32_t ldi = dst - lc_base;
              gdxv[ldi] = rdx[idx]; gdyv[ldi] = rdy[idx];
            }
          }
        }
      }
    } else if (running > 0) {
      for (int32_t bi = 0; bi < bt_n; ++bi) {
        const BuildItem& it = bt[bi];
        const int32_t idx = it.p;
        const int32_t dst = cur[it.cat][it.cell]++;
        gxv[dst] = rx[idx]; gyv[dst] = ry[idx]; gzv[dst] = rz[idx]; gix[dst] = idx;
        if (it.cat == 1u) {
          const int32_t ldi = dst - lc_base;
          gdxv[ldi] = rdx[idx]; gdyv[ldi] = rdy[idx];
        }
      }
    }
  }

  void query_lc_9(
      float ex, float ey, float ez, float edx, float edy,
      const float cx[4], const float cy[4], int32_t out_idx9[9]) const {
    if (!has_lc) {
      for (int s = 0; s < 9; ++s) out_idx9[s] = 0;
      return;
    }
    float bd[9];
    int32_t bi[9];
    for (int s = 0; s < 9; ++s) { bd[s] = INFINITY; bi[s] = INT32_MAX; }

    const bool q_fin = std::isfinite(ex) && std::isfinite(ey) && std::isfinite(ez) &&
        std::isfinite(cx[0]) && std::isfinite(cy[0]) && std::isfinite(cx[1]) && std::isfinite(cy[1]) &&
        std::isfinite(cx[2]) && std::isfinite(cy[2]) && std::isfinite(cx[3]) && std::isfinite(cy[3]);
    const float qx_min = std::min(ex, std::min(std::min(cx[0], cx[1]), std::min(cx[2], cx[3])));
    const float qx_max = std::max(ex, std::max(std::max(cx[0], cx[1]), std::max(cx[2], cx[3])));
    const float qy_min = std::min(ey, std::min(std::min(cy[0], cy[1]), std::min(cy[2], cy[3])));
    const float qy_max = std::max(ey, std::max(std::max(cy[0], cy[1]), std::max(cy[2], cy[3])));

    uint32_t can_al = 0xFu, can_mi = 0xFu;
    lc_query_qmasks(edx, edy, can_al, can_mi);

    const int32_t lc_base = cell_offs[1][0];
    const float* px_p = gx_v.data();
    const float* py_p = gy_v.data();
    const float* pz_p = gz_v.data();
    const float* pdx_p = gdx_v.data();
    const float* pdy_p = gdy_v.data();
    const int32_t* pi_p = gidx_v.data();

    auto scan_cell = [&](int32_t cell, bool do_lane, bool do_al, bool do_mi) {
      const int32_t s0 = cell_offs[1][cell];
      const int32_t s1 = cell_offs[1][cell + 1];
      if (s0 >= s1) return;
#if VM_CPU_HAVE_X86_SIMD
      const int32_t len = s1 - s0;
      const int32_t d_off = s0 - lc_base;
      if (g_has_avx2 && len >= 8) {
        avx2_scan_lc_cell(px_p + s0, py_p + s0, pz_p + s0, pdx_p + d_off, pdy_p + d_off, pi_p + s0,
                          len, ex, ey, ez, edx, edy, cx, cy, do_lane, do_al, do_mi, bd, bi);
        return;
      }
#endif
      for (int32_t i = s0; i < s1; ++i) {
        const float px = px_p[i], py = py_p[i];
        const float dz = (pz_p[i] - ez) * 2.0f;
        const float dz2 = dz * dz;
        const int32_t pi = pi_p[i];
        if (do_lane) {
          const float dx = px - ex, dy = py - ey;
          const float d = canonicalize_sq_f32(dx * dx + dy * dy + dz2);
          if (argmin_better_f32(d, pi, bd[0], bi[0])) { bd[0] = d; bi[0] = pi; }
        }
        if (do_al || do_mi) {
          const int32_t di = i - lc_base;
          const bool dot_ge = (pdx_p[di] * edx + pdy_p[di] * edy) >= 0.0f;
          if (dot_ge && do_al) {
            for (int c = 0; c < 4; ++c) {
              const float dx = px - cx[c], dy = py - cy[c];
              const float d = canonicalize_sq_f32(dx * dx + dy * dy + dz2);
              if (argmin_better_f32(d, pi, bd[1 + c], bi[1 + c])) { bd[1 + c] = d; bi[1 + c] = pi; }
            }
          } else if (!dot_ge && do_mi) {
            for (int c = 0; c < 4; ++c) {
              const float dx = px - cx[c], dy = py - cy[c];
              const float d = canonicalize_sq_f32(dx * dx + dy * dy + dz2);
              if (argmin_better_f32(d, pi, bd[5 + c], bi[5 + c])) { bd[5 + c] = d; bi[5 + c] = pi; }
            }
          }
        }
      }
    };

    if (cell_offs[1][kCellNan + 1] > cell_offs[1][kCellNan]) {
      scan_cell(kCellNan, true, true, true);
    }

    if (!q_fin) {
      for (int32_t gy = 0; gy < kGridG; ++gy) {
        uint32_t rm = occ_bits[1][gy];
        while (rm != 0u) {
          int32_t gx = __builtin_ctz(rm);
          rm &= rm - 1u;
          scan_cell(gy * kGridG + gx, true, true, true);
        }
      }
      if (cell_offs[1][kCellOverflow + 1] > cell_offs[1][kCellOverflow]) {
        scan_cell(kCellOverflow, true, true, true);
      }
    } else {
      const int32_t gcx = safe_floor_clamp_rg(ex, ox);
      const int32_t gcy = safe_floor_clamp_rg(ey, oy);
      const int32_t max_r = std::max(std::max(gcx, kGridG - 1 - gcx), std::max(gcy, kGridG - 1 - gcy));
      float d_lane = bd[0];
      float d_al = std::max(std::max(bd[1], bd[2]), std::max(bd[3], bd[4]));
      float d_mi = std::max(std::max(bd[5], bd[6]), std::max(bd[7], bd[8]));
      bool need_lane = (d_lane != -INFINITY);
      bool need_al = (d_al != -INFINITY) && ((lc_global_qm & can_al) != 0u);
      bool need_mi = (d_mi != -INFINITY) && ((lc_global_qm & can_mi) != 0u);

      for (int32_t r = 0; r <= max_r && (need_lane || need_al || need_mi); ++r) {
        const float max_need = std::max(need_lane ? d_lane : -INFINITY,
                                        std::max(need_al ? d_al : -INFINITY, need_mi ? d_mi : -INFINITY));
        const uint32_t req_qm = (need_al ? can_al : 0u) | (need_mi ? can_mi : 0u);
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kGridG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = occ_bits[1][gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __builtin_ctz(rm);
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (!need_lane && ((static_cast<uint32_t>(lc_qm[cell]) & req_qm) == 0u)) continue;
            if (std::isfinite(max_need)) {
              const float clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy);
              if (clb > max_need) continue;
            }
            scan_cell(cell, need_lane, need_al, need_mi);
          }
        }
        const float next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
        if (need_lane) { d_lane = bd[0]; if (d_lane < next_lb) need_lane = false; }
        if (need_al) {
          d_al = std::max(std::max(bd[1], bd[2]), std::max(bd[3], bd[4]));
          if (d_al < next_lb) need_al = false;
        }
        if (need_mi) {
          d_mi = std::max(std::max(bd[5], bd[6]), std::max(bd[7], bd[8]));
          if (d_mi < next_lb) need_mi = false;
        }
      }
      if ((need_lane || need_al || need_mi) && cell_offs[1][kCellOverflow + 1] > cell_offs[1][kCellOverflow]) {
        const float ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
        const bool ov_lane = need_lane && !(d_lane < ov_lb);
        const bool ov_al = need_al && !(d_al < ov_lb);
        const bool ov_mi = need_mi && !(d_mi < ov_lb);
        if (ov_lane || ov_al || ov_mi) scan_cell(kCellOverflow, ov_lane, ov_al, ov_mi);
      }
    }
    for (int s = 0; s < 9; ++s) out_idx9[s] = (bi[s] == INT32_MAX) ? 0 : bi[s];
  }

  void query_ed_4_algo(float qz, const float qx[4], const float qy[4], int32_t out_idx[4]) const {
    if (!has_ed) {
      out_idx[0] = out_idx[1] = out_idx[2] = out_idx[3] = 0;
      return;
    }
    float bd[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int32_t bi[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};

    const bool q_fin = std::isfinite(qz) &&
        std::isfinite(qx[0]) && std::isfinite(qy[0]) && std::isfinite(qx[1]) && std::isfinite(qy[1]) &&
        std::isfinite(qx[2]) && std::isfinite(qy[2]) && std::isfinite(qx[3]) && std::isfinite(qy[3]);
    const float qx_min = std::min(std::min(qx[0], qx[1]), std::min(qx[2], qx[3]));
    const float qx_max = std::max(std::max(qx[0], qx[1]), std::max(qx[2], qx[3]));
    const float qy_min = std::min(std::min(qy[0], qy[1]), std::min(qy[2], qy[3]));
    const float qy_max = std::max(std::max(qy[0], qy[1]), std::max(qy[2], qy[3]));
    const float ex = 0.5f * (qx_min + qx_max);
    const float ey = 0.5f * (qy_min + qy_max);

    const float* px_p = gx_v.data();
    const float* py_p = gy_v.data();
    const float* pz_p = gz_v.data();
    const int32_t* pi_p = gidx_v.data();
    auto scan_cell = [&](int32_t cell) {
      const int32_t s0 = cell_offs[0][cell];
      const int32_t s1 = cell_offs[0][cell + 1];
      if (s0 >= s1) return;
#if VM_CPU_HAVE_X86_SIMD
      if (g_has_avx2 && (s1 - s0) >= 8) {
        avx2_scan_ed_cell_4corners(px_p, py_p, pz_p, pi_p, s0, s1, qz, qx, qy, bd, bi);
        return;
      }
#endif
      for (int32_t i = s0; i < s1; ++i) {
        const float px = px_p[i], py = py_p[i];
        const float dz = (pz_p[i] - qz) * 2.0f;
        const float dz2 = dz * dz;
        const int32_t pi = pi_p[i];
        for (int c = 0; c < 4; ++c) {
          const float dx = px - qx[c], dy = py - qy[c];
          const float sq = canonicalize_sq_f32(dx * dx + dy * dy + dz2);
          if (argmin_better_f32(sq, pi, bd[c], bi[c])) { bd[c] = sq; bi[c] = pi; }
        }
      }
    };

    if (cell_offs[0][kCellNan + 1] > cell_offs[0][kCellNan]) scan_cell(kCellNan);
    if (!q_fin) {
      for (int32_t gy = 0; gy < kGridG; ++gy) {
        uint32_t rm = occ_bits[0][gy];
        while (rm != 0u) {
          int32_t gx = __builtin_ctz(rm);
          rm &= rm - 1u;
          scan_cell(gy * kGridG + gx);
        }
      }
      if (cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) scan_cell(kCellOverflow);
    } else {
      float d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
      bool need = (d_max != -INFINITY);
      const int32_t gcx = safe_floor_clamp_rg(ex, ox);
      const int32_t gcy = safe_floor_clamp_rg(ey, oy);
      const int32_t max_r = std::max(std::max(gcx, kGridG - 1 - gcx), std::max(gcy, kGridG - 1 - gcy));
      for (int32_t r = 0; r <= max_r && need; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kGridG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = occ_bits[0][gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __builtin_ctz(rm);
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (std::isfinite(d_max)) {
              const float clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy);
              if (clb > d_max) continue;
            }
            scan_cell(cell);
          }
        }
        d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
        const float next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
        if (d_max < next_lb) need = false;
      }
      if (need && cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) {
        const float ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
        if (!(d_max < ov_lb)) scan_cell(kCellOverflow);
      }
    }
    for (int c = 0; c < 4; ++c) out_idx[c] = (bi[c] == INT32_MAX) ? 0 : bi[c];
  }

  bool eval_offroad_4_math(
      float qz_raw, const float qx[4], const float qy[4],
      const float* rx, const float* ry, const float* rz,
      const float* rdx, const float* rdy,
      const int32_t* rids, const int32_t* rtypes, const uint8_t* rvalid,
      int32_t P) const {
    if (!has_ed || P <= 0) return false;
    if (P == 1) {
      int32_t idx4[4];
      query_ed_4_algo(qz_raw, qx, qy, idx4);
      for (int c = 0; c < 4; ++c) {
        int32_t bi = idx4[c];
        double tex = static_cast<double>(qx[c]) - static_cast<double>(rx[bi]);
        double tey = static_cast<double>(qy[c]) - static_cast<double>(ry[bi]);
        double cp = tex * rdy[bi] - tey * rdx[bi];
        double d = std::sqrt(tex * tex + tey * tey) * (cp > 0.0 ? 1.0 : (cp < 0.0 ? -1.0 : 0.0));
        if (d > 0.0) return true;
      }
      return false;
    }

    auto is_ed_v = [&](int32_t i) -> bool {
      return (i >= 0 && i < P) && (rvalid[i] != 0) && is_road_edge_type(rtypes[i]);
    };
    auto is_seg_valid = [&](int32_t i) -> bool {
      if (i < 0 || i >= P - 1) return false;
      if (!is_ed_v(i) || !is_ed_v(i + 1) || rids[i] != rids[i + 1]) return false;
      double sx = static_cast<double>(rx[i + 1]) - static_cast<double>(rx[i]);
      double sy = static_cast<double>(ry[i + 1]) - static_cast<double>(ry[i]);
      return (sx * sx + sy * sy) > 1e-10;
    };

    double bd[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    int32_t bi[4] = {INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX};
    const double qzd = static_cast<double>(qz_raw) * 2.0;
    const bool q_fin = std::isfinite(qz_raw) &&
        std::isfinite(qx[0]) && std::isfinite(qy[0]) && std::isfinite(qx[1]) && std::isfinite(qy[1]) &&
        std::isfinite(qx[2]) && std::isfinite(qy[2]) && std::isfinite(qx[3]) && std::isfinite(qy[3]);

    const double pad = static_cast<double>(max_ed_seg_len) + 1e-3;
    const double qx_min = static_cast<double>(std::min(std::min(qx[0], qx[1]), std::min(qx[2], qx[3]))) - pad;
    const double qx_max = static_cast<double>(std::max(std::max(qx[0], qx[1]), std::max(qx[2], qx[3]))) + pad;
    const double qy_min = static_cast<double>(std::min(std::min(qy[0], qy[1]), std::min(qy[2], qy[3]))) - pad;
    const double qy_max = static_cast<double>(std::max(std::max(qy[0], qy[1]), std::max(qy[2], qy[3]))) + pad;
    const float ex = static_cast<float>(0.5 * (qx_min + qx_max));
    const float ey = static_cast<float>(0.5 * (qy_min + qy_max));
    const int32_t* pi_p = gidx_v.data();

    auto eval_cand_seg = [&](int32_t k) {
      if (k < 0 || k >= P - 1) return;
      const double p0x = static_cast<double>(rx[k]);
      const double p0y = static_cast<double>(ry[k]);
      const double p0z = static_cast<double>(rz[k]) * 2.0;
      const bool sv = is_seg_valid(k);
      const bool prev_sv = (k > 0) && is_seg_valid(k - 1);
      if (!sv && !(!prev_sv && is_ed_v(k))) return;
      if (sv) {
        const double sx = static_cast<double>(rx[k + 1]) - p0x;
        const double sy = static_cast<double>(ry[k + 1]) - p0y;
        const double sz = static_cast<double>(rz[k + 1]) * 2.0 - p0z;
        const double inv_s = 1.0 / (sx * sx + sy * sy + sz * sz);
        for (int c = 0; c < 4; ++c) {
          const double rxc = static_cast<double>(qx[c]) - p0x;
          const double ryc = static_cast<double>(qy[c]) - p0y;
          const double rzc = qzd - p0z;
          double t = (rxc * sx + ryc * sy + rzc * sz) * inv_s;
          if (t < 0.0) t = 0.0;
          else if (t > 1.0) t = 1.0;
          const double dx = rxc - t * sx, dy = ryc - t * sy, dz = rzc - t * sz;
          double sq = dx * dx + dy * dy + dz * dz;
          if (std::isnan(sq)) sq = -INFINITY;
          if (argmin_better_f64(sq, k, bd[c], bi[c])) { bd[c] = sq; bi[c] = k; }
        }
      } else {
        for (int c = 0; c < 4; ++c) {
          const double dx = static_cast<double>(qx[c]) - p0x;
          const double dy = static_cast<double>(qy[c]) - p0y;
          const double dz = qzd - p0z;
          double sq = dx * dx + dy * dy + dz * dz;
          if (std::isnan(sq)) sq = -INFINITY;
          if (argmin_better_f64(sq, k, bd[c], bi[c])) { bd[c] = sq; bi[c] = k; }
        }
      }
    };
    auto scan_cell = [&](int32_t cell) {
      const int32_t s0 = cell_offs[0][cell];
      const int32_t s1 = cell_offs[0][cell + 1];
      for (int32_t i = s0; i < s1; ++i) eval_cand_seg(pi_p[i]);
    };

    if (cell_offs[0][kCellNan + 1] > cell_offs[0][kCellNan]) scan_cell(kCellNan);
    for (int32_t lk : long_ed_segs) eval_cand_seg(lk);
    if (!q_fin || has_nonfinite_ed_seg) {
      for (int32_t gy = 0; gy < kGridG; ++gy) {
        uint32_t rm = occ_bits[0][gy];
        while (rm != 0u) {
          int32_t gx = __builtin_ctz(rm);
          rm &= rm - 1u;
          scan_cell(gy * kGridG + gx);
        }
      }
      if (cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) scan_cell(kCellOverflow);
    } else {
      double d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
      bool need = (d_max != -INFINITY);
      const int32_t gcx = safe_floor_clamp_rg(ex, ox);
      const int32_t gcy = safe_floor_clamp_rg(ey, oy);
      const int32_t max_r = std::max(std::max(gcx, kGridG - 1 - gcx), std::max(gcy, kGridG - 1 - gcy));
      for (int32_t r = 0; r <= max_r && need; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kGridG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = occ_bits[0][gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __builtin_ctz(rm);
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (std::isfinite(d_max)) {
              const double clb = box_cell_min_sq_2d_f64(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy);
              if (clb > d_max) continue;
            }
            scan_cell(cell);
          }
        }
        d_max = std::max(std::max(bd[0], bd[1]), std::max(bd[2], bd[3]));
        const double next_lb = box_ring_lb_sq_2d_f64(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
        if (d_max < next_lb) need = false;
      }
      if (need && cell_offs[0][kCellOverflow + 1] > cell_offs[0][kCellOverflow]) {
        const double ov_lb = box_overflow_lb_sq_2d_f64(qx_min, qx_max, qy_min, qy_max, ox, oy);
        if (!(d_max < ov_lb)) scan_cell(kCellOverflow);
      }
    }

    auto unit_normal = [&](int32_t idx, double& nx, double& ny) -> bool {
      if (!is_seg_valid(idx)) { nx = 0.0; ny = 0.0; return false; }
      double tx = static_cast<double>(rx[idx + 1]) - static_cast<double>(rx[idx]);
      double ty = static_cast<double>(ry[idx + 1]) - static_cast<double>(ry[idx]);
      double inv_l = 1.0 / std::sqrt(std::max(tx * tx + ty * ty, 1e-10));
      nx = ty * inv_l; ny = -tx * inv_l;
      return true;
    };

    const bool last_iso = is_ed_v(P - 1) && !is_seg_valid(P - 2);
    for (int c = 0; c < 4; ++c) {
      int32_t bidx = (bi[c] == INT32_MAX || bd[c] == INFINITY) ? 0 : bi[c];
      bool is_seg_win = is_seg_valid(bidx);
      const double qxc = static_cast<double>(qx[c]), qyc = static_cast<double>(qy[c]);
      double vx = 0.0, vy = 0.0, best_t = 0.0, cur_sq = INFINITY;
      if (is_seg_win) {
        double p0x = rx[bidx], p0y = ry[bidx], p0z = static_cast<double>(rz[bidx]) * 2.0;
        double sx = static_cast<double>(rx[bidx + 1]) - p0x;
        double sy = static_cast<double>(ry[bidx + 1]) - p0y;
        double sz = static_cast<double>(rz[bidx + 1]) * 2.0 - p0z;
        double rxc = qxc - p0x, ryc = qyc - p0y, rzc = qzd - p0z;
        best_t = (rxc * sx + ryc * sy + rzc * sz) / (sx * sx + sy * sy + sz * sz);
        if (best_t < 0.0) best_t = 0.0; else if (best_t > 1.0) best_t = 1.0;
        vx = rxc - best_t * sx; vy = ryc - best_t * sy;
        double vz = rzc - best_t * sz;
        cur_sq = vx * vx + vy * vy + vz * vz;
      } else if (is_ed_v(bidx)) {
        vx = qxc - static_cast<double>(rx[bidx]);
        vy = qyc - static_cast<double>(ry[bidx]);
        double vz = qzd - static_cast<double>(rz[bidx]) * 2.0;
        cur_sq = vx * vx + vy * vy + vz * vz;
      }
      if (last_iso) {
        double vlx = qxc - static_cast<double>(rx[P - 1]);
        double vly = qyc - static_cast<double>(ry[P - 1]);
        double vlz = qzd - static_cast<double>(rz[P - 1]) * 2.0;
        double lsq = vlx * vlx + vly * vly + vlz * vlz;
        double lsq_c = std::isnan(lsq) ? -INFINITY : lsq;
        double cur_c = std::isnan(cur_sq) ? -INFINITY : cur_sq;
        if (lsq_c < cur_c) { bidx = P - 1; is_seg_win = false; vx = vlx; vy = vly; }
      }
      double nx_eff = 0.0, ny_eff = 0.0;
      if (is_seg_win) {
        double nx_cur, ny_cur;
        unit_normal(bidx, nx_cur, ny_cur);
        nx_eff = nx_cur; ny_eff = ny_cur;
        if (best_t <= 1e-6) {
          int32_t prev_seg = bidx - 1;
          bool prev_ok = (bidx > 0) && is_seg_valid(prev_seg);
          if (!prev_ok && (bidx == 0 || !is_ed_v(bidx - 1) || rids[bidx - 1] != rids[bidx])) {
            int32_t pe = bidx;
            while (pe + 1 < P && is_ed_v(pe + 1) && rids[pe + 1] == rids[bidx]) pe++;
            if (pe > bidx + 1 && is_seg_valid(pe - 1)) {
              double ddx = static_cast<double>(rx[pe]) - static_cast<double>(rx[bidx]);
              double ddy = static_cast<double>(ry[pe]) - static_cast<double>(ry[bidx]);
              if (ddx * ddx + ddy * ddy < 1e-8) { prev_seg = pe - 1; prev_ok = true; }
            }
          }
          if (prev_ok) {
            double nx_p, ny_p; unit_normal(prev_seg, nx_p, ny_p);
            double sxn = nx_cur + nx_p, syn = ny_cur + ny_p;
            if (sxn * sxn + syn * syn > 1e-10) { nx_eff = sxn; ny_eff = syn; }
          }
        } else if (best_t >= 1.0 - 1e-6) {
          int32_t end_v = bidx + 1;
          int32_t next_seg = end_v;
          bool next_ok = is_seg_valid(next_seg);
          if (!next_ok && (end_v + 1 >= P || !is_ed_v(end_v + 1) || rids[end_v + 1] != rids[end_v])) {
            int32_t ps = end_v;
            while (ps > 0 && is_ed_v(ps - 1) && rids[ps - 1] == rids[end_v]) ps--;
            if (end_v > ps + 1 && is_seg_valid(ps)) {
              double ddx = static_cast<double>(rx[end_v]) - static_cast<double>(rx[ps]);
              double ddy = static_cast<double>(ry[end_v]) - static_cast<double>(ry[ps]);
              if (ddx * ddx + ddy * ddy < 1e-8) { next_seg = ps; next_ok = true; }
            }
          }
          if (next_ok) {
            double nx_n, ny_n; unit_normal(next_seg, nx_n, ny_n);
            double sxn = nx_cur + nx_n, syn = ny_cur + ny_n;
            if (sxn * sxn + syn * syn > 1e-10) { nx_eff = sxn; ny_eff = syn; }
          }
        }
      } else {
        nx_eff = static_cast<double>(rdy[bidx]);
        ny_eff = -static_cast<double>(rdx[bidx]);
      }
      double dot = vx * nx_eff + vy * ny_eff;
      double dist = std::sqrt(vx * vx + vy * vy) * (dot > 0.0 ? 1.0 : (dot < 0.0 ? -1.0 : 0.0));
      if (dist > 0.0) return true;
    }
    return false;
  }

  // Exact 0-ULP roadgraph top-K query for VecFeaturesExtractor (returns ascending orig_idx!)
  // Uses Case 0 stationary O(1) reuse, Case 1 certified exact 8m temporal-coherence
  // annulus scan with AVX2 open-ball exclusion, and Case 2 exact 8m grid scan!
  void query_rg_topk_sorted_orig(
      float sdc_x, float sdc_y, int32_t K, int32_t P,
      const float* rx, const float* ry, const uint8_t* rvalid,
      int32_t* out_orig_sorted) const {
    if (K <= 0 || P <= 0) return;
    const int32_t eff_k = std::min(K, P);
    const bool q_fin = std::isfinite(sdc_x) && std::isfinite(sdc_y);

    // Case 0: Exact stationary query (sdc_x, sdc_y unchanged -> bit-identical top-K!)
    if (q_fin && prev_cache_valid && prev_k == eff_k) {
      const uint32_t qx_u = float_to_u32(sdc_x);
      const uint32_t qy_u = float_to_u32(sdc_y);
      if (qx_u == prev_qx_u32 && qy_u == prev_qy_u32) {
        std::memcpy(out_orig_sorted, prev_idx.data(), static_cast<size_t>(eff_k) * sizeof(int32_t));
        for (int32_t i = eff_k; i < K; ++i) out_orig_sorted[i] = -1;
        return;
      }
    }

    std::vector<uint64_t>& cand = topk_scratch;
    const float* px_p = tk_x.data();
    const float* py_p = tk_y.data();
    const int32_t* pi_p = tk_idx.data();
    const int32_t* tko = tk_offs.data();

    // Case 1: Certified exact temporal-coherence 8m annulus scan (K <= 256 -> L1-hot!)
    if (q_fin && has_other && prev_cache_valid && prev_all_finite &&
        prev_k == eff_k && std::isfinite(prev_tau_f) && prev_tau_f > 0.0f) {
      const double ddx = static_cast<double>(sdc_x) - static_cast<double>(prev_qx);
      const double ddy = static_cast<double>(sdc_y) - static_cast<double>(prev_qy);
      const double step_d2 = ddx * ddx + ddy * ddy;
      if (step_d2 < 0.16 * static_cast<double>(prev_tau_f)) {
        cand.resize(static_cast<size_t>(eff_k));
        uint32_t max_u32 = 0u;
        bool rescore_ok = false;
#if VM_CPU_HAVE_X86_SIMD
        if (g_has_avx2) {
          if (g_has_fma) {
            rescore_ok = avx2_fma_rescore_prev_k(
                prev_x.data(), prev_y.data(), prev_idx.data(), eff_k,
                sdc_x, sdc_y, cand.data(), max_u32);
          } else {
            rescore_ok = avx2_rescore_prev_k(
                prev_x.data(), prev_y.data(), prev_idx.data(), eff_k,
                sdc_x, sdc_y, cand.data(), max_u32);
          }
        } else
#endif
        {
          rescore_ok = true;
          float mf = 0.0f;
          for (int32_t i = 0; i < eff_k; ++i) {
            const float dx = sdc_x - prev_x[static_cast<size_t>(i)];
            const float dy = sdc_y - prev_y[static_cast<size_t>(i)];
            const float d2 = xla_fmaf(dx, dx, dy * dy) + 0.0f;
            if (!std::isfinite(d2)) { rescore_ok = false; break; }
            if (d2 > mf) mf = d2;
            cand[static_cast<size_t>(i)] =
                (static_cast<uint64_t>(float_to_u32(d2)) << 32) |
                static_cast<uint32_t>(prev_idx[static_cast<size_t>(i)]);
          }
          if (rescore_ok) {
            if (!std::isfinite(mf)) rescore_ok = false;
            else max_u32 = float_to_u32(mf);
          }
        }
        if (rescore_ok && max_u32 < kInfKey) {
          const float tau_f = u32_to_float(max_u32);
          const uint32_t tau_u32 = max_u32;
          const uint64_t* bits_p = prev_bitset.data();
          const float pqx_f = prev_qx, pqy_f = prev_qy, ptau_f = prev_tau_f;

          auto scan_ann_cell = [&](int32_t cell) {
            const int32_t s0 = tko[cell];
            const int32_t s1 = tko[cell + 1];
            if (s0 >= s1) return;
#if VM_CPU_HAVE_X86_SIMD
            if (g_has_avx2) {
              if (g_has_fma) {
                avx2_fma_scan_topk_cell_annulus(
                    px_p, py_p, pi_p, s0, s1, sdc_x, sdc_y, tau_f, tau_u32,
                    pqx_f, pqy_f, ptau_f, bits_p, cand);
              } else {
                avx2_scan_topk_cell_annulus(
                    px_p, py_p, pi_p, s0, s1, sdc_x, sdc_y, tau_f, tau_u32,
                    pqx_f, pqy_f, ptau_f, bits_p, cand);
              }
            } else
#endif
            {
              for (int32_t i = s0; i < s1; ++i) {
                const float vx = px_p[i], vy = py_p[i];
                const float dx = sdc_x - vx, dy = sdc_y - vy;
                const float d2 = xla_fmaf(dx, dx, dy * dy);
                if (d2 <= tau_f && std::isfinite(d2)) {
                  const float dxp = pqx_f - vx, dyp = pqy_f - vy;
                  if (xla_fmaf(dxp, dxp, dyp * dyp) < ptau_f) continue;
                  const int32_t idx = pi_p[i];
                  if ((bits_p[idx >> 6] >> (idx & 63)) & 1ULL) continue;
                  const uint32_t k = float_to_u32(d2);
                  if (k <= tau_u32) {
                    cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(idx));
                  }
                }
              }
            }
          };

          const double r_ub_d = std::sqrt(static_cast<double>(tau_f)) * 1.001 + 1e-3;
          const int32_t gx_lo = clamp_i32(static_cast<int32_t>(std::floor((static_cast<double>(sdc_x) - r_ub_d - static_cast<double>(ox)) * kTkInvCellSize)), 0, kTkG - 1);
          const int32_t gx_hi = clamp_i32(static_cast<int32_t>(std::floor((static_cast<double>(sdc_x) + r_ub_d - static_cast<double>(ox)) * kTkInvCellSize)), 0, kTkG - 1);
          const int32_t gy_lo = clamp_i32(static_cast<int32_t>(std::floor((static_cast<double>(sdc_y) - r_ub_d - static_cast<double>(oy)) * kTkInvCellSize)), 0, kTkG - 1);
          const int32_t gy_hi = clamp_i32(static_cast<int32_t>(std::floor((static_cast<double>(sdc_y) + r_ub_d - static_cast<double>(oy)) * kTkInvCellSize)), 0, kTkG - 1);
          const uint64_t xmask = range_mask_u64(gx_lo, gx_hi);
          const double pqx_d = static_cast<double>(pqx_f);
          const double pqy_d = static_cast<double>(pqy_f);
          const double ox_d = static_cast<double>(ox);
          const double oy_d = static_cast<double>(oy);
          const double ptau_d = static_cast<double>(ptau_f);

          for (int32_t gy = gy_lo; gy <= gy_hi; ++gy) {
            uint64_t rm = tk_occ[gy] & xmask;
            if (rm == 0ULL) continue;
            const double cy_lo = oy_d + static_cast<double>(gy) * kTkCellSize;
            const double cy_hi = cy_lo + kTkCellSize;
            const double dyf = std::max(std::fabs(pqy_d - cy_lo), std::fabs(pqy_d - cy_hi));
            const double dyf2 = dyf * dyf;
            while (rm != 0ULL) {
              const int32_t gx = __builtin_ctzll(rm);
              rm &= rm - 1ULL;
              const float clb = tk_cell_min_sq_2d(sdc_x, sdc_y, ox, oy, gx, gy);
              if (clb > tau_f) continue;
              const double cx_lo = ox_d + static_cast<double>(gx) * kTkCellSize;
              const double cx_hi = cx_lo + kTkCellSize;
              const double dxf = std::max(std::fabs(pqx_d - cx_lo), std::fabs(pqx_d - cx_hi));
              if ((dxf * dxf + dyf2) * 1.0002 + 1e-4 < ptau_d) continue;
              scan_ann_cell(gy * kTkG + gx);
            }
          }
          if (tko[kTkOverflow + 1] > tko[kTkOverflow]) {
            const float ov_lb = box_overflow_lb_sq_2d(sdc_x, sdc_x, sdc_y, sdc_y, ox, oy);
            if (!(tau_f < ov_lb)) scan_ann_cell(kTkOverflow);
          }

          uint32_t new_tk = tau_u32;
          if (static_cast<int32_t>(cand.size()) > eff_k) {
            std::nth_element(cand.begin(), cand.begin() + (eff_k - 1), cand.end());
            new_tk = static_cast<uint32_t>(cand[static_cast<size_t>(eff_k - 1)] >> 32);
            // Clear evicted old bits from prev_bitset, then set newly admitted bits!
            uint64_t* bits_mut = prev_bitset.data();
            for (int32_t i = 0; i < eff_k; ++i) {
              const int32_t oidx = prev_idx[static_cast<size_t>(i)];
              bits_mut[oidx >> 6] &= ~(1ULL << (oidx & 63));
            }
            for (int32_t i = 0; i < eff_k; ++i) {
              const int32_t oidx = static_cast<int32_t>(cand[static_cast<size_t>(i)] & 0xFFFFFFFFULL);
              out_orig_sorted[i] = oidx;
              bits_mut[oidx >> 6] |= (1ULL << (oidx & 63));
            }
            std::sort(out_orig_sorted, out_orig_sorted + eff_k);
            for (int32_t i = 0; i < eff_k; ++i) {
              const int32_t oidx = out_orig_sorted[i];
              prev_idx[static_cast<size_t>(i)] = oidx;
              prev_x[static_cast<size_t>(i)] = rx[oidx];
              prev_y[static_cast<size_t>(i)] = ry[oidx];
            }
          } else {
            // Zero new points entered -> exact same set (already sorted in prev_idx)!
            std::memcpy(out_orig_sorted, prev_idx.data(), static_cast<size_t>(eff_k) * sizeof(int32_t));
          }
          for (int32_t i = eff_k; i < K; ++i) out_orig_sorted[i] = -1;
          const float new_tf = (new_tk < kInfKey) ? u32_to_float(new_tk) : INFINITY;
          prev_qx = sdc_x;
          prev_qy = sdc_y;
          prev_qx_u32 = float_to_u32(sdc_x);
          prev_qy_u32 = float_to_u32(sdc_y);
          prev_tau_f = new_tf;
          prev_r = std::isfinite(new_tf) ? std::sqrt(new_tf) : NAN;
          prev_all_finite = std::isfinite(new_tf);
          prev_cache_valid = true;
          return;
        }
      }
    }

    // Case 2: General exact 8m grid scan
    cand.clear();
    if (static_cast<int32_t>(cand.capacity()) < eff_k * 3) cand.reserve(static_cast<size_t>(eff_k) * 3);

    auto run_scan = [&](float init_tau_f) -> bool {
      cand.clear();
      float tau_f = init_tau_f;
      uint32_t tau_u32 = std::isfinite(tau_f) ? float_to_u32(tau_f) : 0x7F7FFFFFu;
      const size_t compact_thresh = static_cast<size_t>(eff_k) * 2 + 128;

      auto compact = [&]() {
        if (static_cast<int32_t>(cand.size()) >= eff_k) {
          std::nth_element(cand.begin(), cand.begin() + (eff_k - 1), cand.end());
          cand.resize(static_cast<size_t>(eff_k));
          uint32_t tk = static_cast<uint32_t>(cand[static_cast<size_t>(eff_k - 1)] >> 32);
          if (tk < tau_u32) { tau_u32 = tk; tau_f = u32_to_float(tk); }
        }
      };

      auto scan_cell = [&](int32_t cell) {
        const int32_t s0 = tko[cell];
        const int32_t s1 = tko[cell + 1];
        if (s0 >= s1) return;
#if VM_CPU_HAVE_X86_SIMD
        if (g_has_avx2 && g_has_fma) {
          avx2_fma_scan_topk_cell(px_p, py_p, pi_p, s0, s1, sdc_x, sdc_y, tau_f, tau_u32, cand);
        } else if (g_has_avx2) {
          avx2_scan_topk_cell(px_p, py_p, pi_p, s0, s1, sdc_x, sdc_y, tau_f, tau_u32, cand);
        } else
#endif
        {
          const bool fin_t = std::isfinite(tau_f);
          for (int32_t i = s0; i < s1; ++i) {
            const float dx = sdc_x - px_p[i], dy = sdc_y - py_p[i];
            const float d2 = xla_fmaf(dx, dx, dy * dy);
            if (std::isfinite(d2) && (!fin_t || d2 <= tau_f)) {
              const uint32_t k = float_to_u32(d2);
              if (k <= tau_u32) {
                cand.push_back((static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(pi_p[i]));
              }
            }
          }
        }
        if (cand.size() >= compact_thresh) compact();
      };

      const int32_t gcx = safe_floor_clamp_tk(sdc_x, ox);
      const int32_t gcy = safe_floor_clamp_tk(sdc_y, oy);
      const int32_t max_r = std::max(std::max(gcx, kTkG - 1 - gcx), std::max(gcy, kTkG - 1 - gcy));
      bool need_more = true;

      for (int32_t r = 0; r <= max_r && need_more; ++r) {
        const int32_t y_lo = std::max(0, gcy - r);
        const int32_t y_hi = std::min(kTkG - 1, gcy + r);
        const int32_t x_lo = std::max(0, gcx - r);
        const int32_t x_hi = std::min(kTkG - 1, gcx + r);
        const uint64_t edge_xmask = range_mask_u64(x_lo, x_hi);
        const uint64_t side_xmask =
            ((gcx - r >= 0) ? (1ULL << (gcx - r)) : 0ULL) | ((gcx + r < kTkG) ? (1ULL << (gcx + r)) : 0ULL);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint64_t rm = tk_occ[gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0ULL) {
            const int32_t gx = __builtin_ctzll(rm);
            rm &= rm - 1ULL;
            if (std::isfinite(tau_f)) {
              const float clb = tk_cell_min_sq_2d(sdc_x, sdc_y, ox, oy, gx, gy);
              if (clb > tau_f) continue;
            }
            scan_cell(gy * kTkG + gx);
          }
        }
        if (static_cast<int32_t>(cand.size()) >= eff_k) {
          compact();
          const float next_lb = tk_ring_lb_sq_2d(sdc_x, sdc_y, ox, oy, gcx, gcy, r + 1);
          if (tau_f < next_lb) need_more = false;
        }
      }
      if (need_more && tko[kTkOverflow + 1] > tko[kTkOverflow]) {
        const float ov_lb = box_overflow_lb_sq_2d(sdc_x, sdc_x, sdc_y, sdc_y, ox, oy);
        if (!(tau_f < ov_lb)) scan_cell(kTkOverflow);
      }
      if (static_cast<int32_t>(cand.size()) >= eff_k) {
        compact();
        return true;
      }
      return !std::isfinite(init_tau_f);
    };

    if (q_fin && has_other && total_valid_pts > 0) {
      float init_tau = INFINITY;
      if (prev_k == eff_k && std::isfinite(prev_r) && std::isfinite(prev_qx) && std::isfinite(prev_qy)) {
        const double ddx = static_cast<double>(sdc_x) - static_cast<double>(prev_qx);
        const double ddy = static_cast<double>(sdc_y) - static_cast<double>(prev_qy);
        const double r_ub = (static_cast<double>(prev_r) + std::sqrt(ddx * ddx + ddy * ddy)) * 1.0005 + 1e-4;
        const double r2_ub = r_ub * r_ub;
        if (std::isfinite(r2_ub) && r2_ub < 1e30) init_tau = static_cast<float>(r2_ub);
      }
      if (!run_scan(init_tau)) run_scan(INFINITY);
    }

    if (static_cast<int32_t>(cand.size()) < eff_k) {
      if (!q_fin || !has_other) {
        cand.clear();
        cand.reserve(static_cast<size_t>(P));
        for (int32_t p = 0; p < P; ++p) {
          uint32_t key = kInfKey;
          if (rvalid[p]) {
            const float dx = sdc_x - rx[p], dy = sdc_y - ry[p];
            const float d2 = xla_fmaf(dx, dx, dy * dy);
            key = std::isnan(d2) ? 0xFFFFFFFFu : (std::isinf(d2) ? kInfKey : float_to_u32(d2));
          }
          cand.push_back((static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(p));
        }
        if (static_cast<int32_t>(cand.size()) > eff_k) {
          std::nth_element(cand.begin(), cand.begin() + eff_k, cand.end());
          cand.resize(static_cast<size_t>(eff_k));
        }
      } else {
        for (int32_t p = 0; p < P && static_cast<int32_t>(cand.size()) < eff_k; ++p) {
          if (!rvalid[p]) {
            cand.push_back((static_cast<uint64_t>(kInfKey) << 32) | static_cast<uint32_t>(p));
          } else {
            const float dx = sdc_x - rx[p], dy = sdc_y - ry[p];
            if (std::isinf(xla_fmaf(dx, dx, dy * dy))) {
              cand.push_back((static_cast<uint64_t>(kInfKey) << 32) | static_cast<uint32_t>(p));
            }
          }
        }
        for (int32_t p = 0; p < P && static_cast<int32_t>(cand.size()) < eff_k; ++p) {
          if (rvalid[p]) {
            const float dx = sdc_x - rx[p], dy = sdc_y - ry[p];
            if (std::isnan(xla_fmaf(dx, dx, dy * dy))) {
              cand.push_back((static_cast<uint64_t>(0xFFFFFFFFu) << 32) | static_cast<uint32_t>(p));
            }
          }
        }
      }
    }

    uint32_t max_tk = 0u;
    for (int32_t i = 0; i < eff_k; ++i) {
      const uint32_t k = static_cast<uint32_t>(cand[static_cast<size_t>(i)] >> 32);
      if (k > max_tk) max_tk = k;
      out_orig_sorted[i] = static_cast<int32_t>(cand[static_cast<size_t>(i)] & 0xFFFFFFFFULL);
    }
    std::sort(out_orig_sorted, out_orig_sorted + eff_k);
    for (int32_t i = eff_k; i < K; ++i) {
      out_orig_sorted[i] = -1;
    }

    if (q_fin && has_other) {
      const float max_tf = (max_tk < kInfKey) ? u32_to_float(max_tk) : INFINITY;
      const bool all_fin = std::isfinite(max_tf);
      prev_idx.assign(out_orig_sorted, out_orig_sorted + eff_k);
      if (all_fin) {
        prev_x.resize(static_cast<size_t>(eff_k));
        prev_y.resize(static_cast<size_t>(eff_k));
        prev_bitset.assign(static_cast<size_t>((P + 63) >> 6), 0ULL);
        uint64_t* bm = prev_bitset.data();
        for (int32_t i = 0; i < eff_k; ++i) {
          const int32_t oidx = out_orig_sorted[i];
          prev_x[static_cast<size_t>(i)] = rx[oidx];
          prev_y[static_cast<size_t>(i)] = ry[oidx];
          bm[oidx >> 6] |= (1ULL << (oidx & 63));
        }
      }
      prev_k = eff_k;
      prev_qx = sdc_x;
      prev_qy = sdc_y;
      prev_qx_u32 = float_to_u32(sdc_x);
      prev_qy_u32 = float_to_u32(sdc_y);
      prev_tau_f = max_tf;
      prev_r = all_fin ? std::sqrt(max_tf) : NAN;
      prev_all_finite = all_fin;
      prev_cache_valid = true;
    } else {
      prev_cache_valid = false;
      prev_all_finite = false;
    }
  }
};

/* ---------------- Per-Scenario Static Caches (Paths, Expert CumDist, Active Agents) ---------------- */

struct VmaxScenarioStatic {
  int32_t sdc_idx = 0;
  int32_t has_sdc = 0;
  int32_t sp_long_p = 0;
  float max_exp_spd = 0.0f;
  int32_t M_paths = 0;
  int32_t L_pts = 0;
  int32_t C_ch = 0;
  bool math_mode = false;

  std::vector<int32_t> active_others;  // Non-SDC agents with >=1 valid step
  std::vector<float> exp_cum;          // [T]
  std::vector<double> exp_cum_f64;     // [T]
  std::vector<int32_t> sp_last_valid;  // [M_paths]
  std::vector<float> sp_start_d;       // [M_paths]
  std::vector<float> sp_end_d;         // [M_paths]
  std::vector<double> sp_start_d_f64;  // [M_paths]
  std::vector<double> sp_end_d_f64;    // [M_paths]
  std::vector<float> sp_max_seg_len;   // [M_paths]
  std::vector<uint8_t> sp_nonfin_seg;  // [M_paths]
  std::vector<PathChunkBBox> bb_valid; // [M_paths * C_ch] (plane 0)
  std::vector<PathChunkBBox> bb_all;   // [M_paths * C_ch] (plane 1, for VecObs)
  std::vector<PathChunkBBox> path_bb;  // [M_paths] whole-path valid AABB
  std::vector<int32_t> on_route_paths;
  std::vector<int32_t> off_route_paths;
  bool has_nan_path = false;
  float sp_long_max_seg_any = 0.0f;
  bool sp_long_nonfin_any = false;

  static void project_polyline_math_f64(
      double qx, double qy, int32_t lv, int32_t L,
      const float* px, const float* py, const uint8_t* pv, const int32_t* pids,
      const PathChunkBBox* bb_row, int32_t c_lim, float pad, bool nonfin_seg,
      double& out_msq, int32_t& out_idx, double& out_t, bool& out_is_seg) {
    if (lv <= 0 || L <= 0) {
      out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false;
      return;
    }
    if (L == 1) {
      if (!pv[0]) { out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false; return; }
      double dx = qx - static_cast<double>(px[0]), dy = qy - static_cast<double>(py[0]);
      out_msq = dx * dx + dy * dy; out_idx = 0; out_t = 0.0; out_is_seg = false;
      return;
    }
    auto is_sv = [&](int32_t k) -> bool {
      if (k < 0 || k >= L - 1) return false;
      if (!pv[k] || !pv[k + 1]) return false;
      if (pids != nullptr && pids[k] != pids[k + 1]) return false;
      return true;
    };
    double msq = INFINITY;
    int32_t best_k = INT32_MAX;
    double best_t = 0.0;
    bool best_seg = false;
    auto eval_k = [&](int32_t k) {
      if (k >= L - 1) return;
      const bool sv = is_sv(k);
      const bool psv = (k > 0) && is_sv(k - 1);
      if (!sv && !(pv[k] && !psv)) return;
      const double p0x = static_cast<double>(px[k]), p0y = static_cast<double>(py[k]);
      const double rx = qx - p0x, ry = qy - p0y;
      double t = 0.0;
      double dx = rx, dy = ry;
      if (sv) {
        const double sx = static_cast<double>(px[k + 1]) - p0x;
        const double sy = static_cast<double>(py[k + 1]) - p0y;
        const double sl2 = sx * sx + sy * sy;
        if (sl2 > 1e-10) {
          t = (rx * sx + ry * sy) / sl2;
          if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
          dx = rx - t * sx;
          dy = ry - t * sy;
        }
      }
      double sq = dx * dx + dy * dy;
      if (std::isnan(sq)) sq = -INFINITY;
      if (argmin_better_f64(sq, k, msq, best_k)) {
        msq = sq; best_k = k; best_t = sv ? t : 0.0; best_seg = sv;
      }
    };
    const bool q_fin = std::isfinite(qx) && std::isfinite(qy);
    const int32_t k_lim = std::min(lv, L - 1);
    if (q_fin && !nonfin_seg && bb_row != nullptr && c_lim <= 64) {
      double clb[64];
      int32_t best_c = -1;
      double best_lb = INFINITY;
      const double padd = static_cast<double>(pad) + 1e-3;
      for (int32_t c = 0; c < c_lim; ++c) {
        const PathChunkBBox& bb = bb_row[c];
        double lb;
        if (bb.min_x == INFINITY) lb = INFINITY;
        else if (!std::isfinite(bb.min_x)) lb = -INFINITY;
        else {
          double mnx = static_cast<double>(bb.min_x) - padd, mxx = static_cast<double>(bb.max_x) + padd;
          double mny = static_cast<double>(bb.min_y) - padd, mxy = static_cast<double>(bb.max_y) + padd;
          double dx = (qx < mnx) ? (mnx - qx) : ((qx > mxx) ? (qx - mxx) : 0.0);
          double dy = (qy < mny) ? (mny - qy) : ((qy > mxy) ? (qy - mxy) : 0.0);
          lb = (dx * dx + dy * dy) * 0.9995;
        }
        clb[c] = lb;
        if (lb < best_lb) { best_lb = lb; best_c = c; }
      }
      if (best_c >= 0 && best_lb != INFINITY) {
        auto scan_c = [&](int32_t c) {
          int32_t l0 = c << 5, l1 = std::min(k_lim, l0 + 32);
          for (int32_t l = l0; l < l1; ++l) eval_k(l);
        };
        scan_c(best_c);
        for (int32_t c = 0; c < c_lim; ++c) {
          if (c == best_c || clb[c] == INFINITY || clb[c] > msq) continue;
          scan_c(c);
        }
      }
    } else {
      for (int32_t l = 0; l < k_lim; ++l) eval_k(l);
    }
    const bool last_iso = pv[L - 1] && !is_sv(L - 2);
    if (last_iso) {
      double dlx = qx - static_cast<double>(px[L - 1]), dly = qy - static_cast<double>(py[L - 1]);
      double lsq = dlx * dlx + dly * dly;
      double lsq_c = std::isnan(lsq) ? -INFINITY : lsq;
      double cur_c = std::isnan(msq) ? -INFINITY : msq;
      if (lsq_c < cur_c) { msq = lsq_c; best_k = L - 1; best_t = 0.0; best_seg = false; }
    }
    if (best_k == INT32_MAX) {
      out_msq = INFINITY; out_idx = 0; out_t = 0.0; out_is_seg = false;
    } else {
      out_msq = msq; out_idx = best_k; out_t = best_t; out_is_seg = best_seg;
    }
  }

  template <bool CHECK_VALID>
  void search_path_discrete(
      int32_t p, float qx, float qy,
      const float* sp_x, const float* sp_y, const uint8_t* sp_valid,
      float& out_msq, int32_t& out_midx) const {
    const int32_t l_lim = CHECK_VALID ? sp_last_valid[static_cast<size_t>(p)] : L_pts;
    if (l_lim <= 0) { out_msq = INFINITY; out_midx = INT32_MAX; return; }
    const int64_t prow = static_cast<int64_t>(p) * L_pts;
    const float* px = sp_x + prow;
    const float* py = sp_y + prow;
    const uint8_t* pv = sp_valid + prow;
    const int32_t c_lim = (l_lim + 31) >> 5;
    const PathChunkBBox* bb_row =
        (CHECK_VALID ? bb_valid.data() : bb_all.data()) + static_cast<size_t>(p) * C_ch;

    float msq = INFINITY;
    int32_t midx = INT32_MAX;
    if (std::isfinite(qx) && std::isfinite(qy) && c_lim <= 64 &&
        (!CHECK_VALID ? !bb_all.empty() : !bb_valid.empty())) {
      float clb[64];
      int32_t best_c = -1;
      float best_lb = INFINITY;
      for (int32_t c = 0; c < c_lim; ++c) {
        const PathChunkBBox& bb = bb_row[c];
        float lb;
        if (bb.min_x == INFINITY) lb = INFINITY;
        else if (!std::isfinite(bb.min_x)) lb = -INFINITY;
        else {
          float dx = (qx < bb.min_x) ? (bb.min_x - qx) : ((qx > bb.max_x) ? (qx - bb.max_x) : 0.0f);
          float dy = (qy < bb.min_y) ? (bb.min_y - qy) : ((qy > bb.max_y) ? (qy - bb.max_y) : 0.0f);
          lb = (dx * dx + dy * dy) * 0.9995f;
        }
        clb[c] = lb;
        if (lb < best_lb) { best_lb = lb; best_c = c; }
      }
      if (best_c < 0 || best_lb == INFINITY) { out_msq = INFINITY; out_midx = INT32_MAX; return; }
      auto scan_c = [&](int32_t c) {
        int32_t l0 = c << 5, l1 = std::min(l_lim, l0 + 32);
        for (int32_t l = l0; l < l1; ++l) {
          if (CHECK_VALID && !pv[l]) continue;
          const float dx = px[l] - qx, dy = py[l] - qy;
          const float sq = canonicalize_sq_f32(xla_fmaf(dx, dx, dy * dy));
          if (argmin_better_f32(sq, l, msq, midx)) { msq = sq; midx = l; }
        }
      };
      scan_c(best_c);
      for (int32_t c = 0; c < c_lim; ++c) {
        if (c == best_c || clb[c] == INFINITY || clb[c] > msq) continue;
        scan_c(c);
      }
    } else {
      for (int32_t l = 0; l < l_lim; ++l) {
        if (CHECK_VALID && !pv[l]) continue;
        const float dx = px[l] - qx, dy = py[l] - qy;
        const float sq = canonicalize_sq_f32(xla_fmaf(dx, dx, dy * dy));
        if (argmin_better_f32(sq, l, msq, midx)) { msq = sq; midx = l; }
      }
    }
    out_msq = msq;
    out_midx = midx;
  }

  void search_path_math(
      int32_t p, float qx, float qy,
      const float* sp_x, const float* sp_y, const uint8_t* sp_valid, const int32_t* sp_ids,
      double& out_msq, int32_t& out_idx, double& out_t, bool& out_is_seg) const {
    const int32_t lv = sp_last_valid[static_cast<size_t>(p)];
    const int64_t prow = static_cast<int64_t>(p) * L_pts;
    const PathChunkBBox* bbr = bb_valid.data() + static_cast<size_t>(p) * C_ch;
    const int32_t c_lim = (lv + 31) >> 5;
    project_polyline_math_f64(
        static_cast<double>(qx), static_cast<double>(qy), lv, L_pts,
        sp_x + prow, sp_y + prow, sp_valid + prow, sp_ids + prow,
        bbr, c_lim, sp_max_seg_len[static_cast<size_t>(p)], sp_nonfin_seg[static_cast<size_t>(p)] != 0,
        out_msq, out_idx, out_t, out_is_seg);
  }

  int32_t closest_rl_id_on_long_path(
      float fx, float fy,
      const float* sp_x_b, const float* sp_y_b,
      const uint8_t* sp_valid_b, const int32_t* sp_ids_b,
      bool is_math) const {
    const int64_t prow = static_cast<int64_t>(sp_long_p) * L_pts;
    const float* px = sp_x_b + prow;
    const float* py = sp_y_b + prow;
    const uint8_t* pv = sp_valid_b + prow;
    const int32_t* pids = sp_ids_b + prow;
    if (!is_math) {
      float msq = INFINITY;
      int32_t midx = INT32_MAX;
      search_path_discrete<true>(sp_long_p, fx, fy, sp_x_b, sp_y_b, sp_valid_b, msq, midx);
      return pids[(midx == INT32_MAX) ? 0 : midx];
    }
    // math_exact: continuous segment projection on sp_long_p (without id break, matching red_light.py!)
    // Uses certified exact bb_valid chunk-AABB pruning with deterministic tie-breaking!
    const int32_t lv = sp_last_valid[static_cast<size_t>(sp_long_p)];
    double best_d2 = INFINITY;
    int32_t best_seg = INT32_MAX;
    double best_t = 0.0;
    const double qx = static_cast<double>(fx), qy = static_cast<double>(fy);
    const int32_t k_lim = std::min(lv, L_pts - 1);
    auto eval_seg = [&](int32_t k) {
      if (!pv[k] || !pv[k + 1]) return;
      double p0x = px[k], p0y = py[k];
      double vx = static_cast<double>(px[k + 1]) - p0x;
      double vy = static_cast<double>(py[k + 1]) - p0y;
      double sl2 = vx * vx + vy * vy;
      double t = (sl2 > 1e-12) ? (((qx - p0x) * vx + (qy - p0y) * vy) / sl2) : 0.0;
      if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
      double dx = qx - (p0x + t * vx), dy = qy - (p0y + t * vy);
      double d2 = dx * dx + dy * dy;
      double d2_c = std::isnan(d2) ? -INFINITY : d2;
      if (argmin_better_f64(d2_c, k, best_d2, best_seg)) {
        best_d2 = d2_c; best_seg = k; best_t = t;
      }
    };
    const int32_t c_lim = (k_lim + 31) >> 5;
    if (std::isfinite(qx) && std::isfinite(qy) && !sp_long_nonfin_any &&
        !bb_valid.empty() && c_lim > 0 && c_lim <= 64) {
      const PathChunkBBox* bb_row = bb_valid.data() + static_cast<size_t>(sp_long_p) * C_ch;
      const double padd = static_cast<double>(sp_long_max_seg_any) + 1e-3;
      double clb[64];
      int32_t best_c = -1;
      double best_lb = INFINITY;
      for (int32_t c = 0; c < c_lim; ++c) {
        const PathChunkBBox& bb = bb_row[c];
        double lb;
        if (bb.min_x == INFINITY) lb = INFINITY;
        else if (!std::isfinite(bb.min_x)) lb = -INFINITY;
        else {
          double mnx = static_cast<double>(bb.min_x) - padd, mxx = static_cast<double>(bb.max_x) + padd;
          double mny = static_cast<double>(bb.min_y) - padd, mxy = static_cast<double>(bb.max_y) + padd;
          double dx = (qx < mnx) ? (mnx - qx) : ((qx > mxx) ? (qx - mxx) : 0.0);
          double dy = (qy < mny) ? (mny - qy) : ((qy > mxy) ? (qy - mxy) : 0.0);
          lb = (dx * dx + dy * dy) * 0.9995;
        }
        clb[c] = lb;
        if (lb < best_lb) { best_lb = lb; best_c = c; }
      }
      if (best_c >= 0 && best_lb != INFINITY) {
        auto scan_c = [&](int32_t c) {
          int32_t l0 = c << 5, l1 = std::min(k_lim, l0 + 32);
          for (int32_t l = l0; l < l1; ++l) eval_seg(l);
        };
        scan_c(best_c);
        for (int32_t c = 0; c < c_lim; ++c) {
          if (c == best_c || clb[c] == INFINITY || clb[c] > best_d2) continue;
          scan_c(c);
        }
      }
    } else {
      for (int32_t k = 0; k < k_lim; ++k) eval_seg(k);
    }
    if (best_seg != INT32_MAX) {
      return (best_t > 0.5) ? pids[best_seg + 1] : pids[best_seg];
    }
    float msq = INFINITY;
    int32_t midx = INT32_MAX;
    search_path_discrete<true>(sp_long_p, fx, fy, sp_x_b, sp_y_b, sp_valid_b, msq, midx);
    return pids[(midx == INT32_MAX) ? 0 : midx];
  }

  double eval_progress_proj(
      float qx, float qy, uint8_t qv,
      const float* log_x_sdc, const float* log_y_sdc, const uint8_t* log_v_sdc,
      int32_t T, bool is_math) const {
    if (!qv) return 0.0;
    const int32_t t_prog0 = std::min(10, T - 1);
    const int32_t M_exp = T - t_prog0;
    const float* ex = log_x_sdc + t_prog0;
    const float* ey = log_y_sdc + t_prog0;
    if (!is_math) {
      float bd = INFINITY;
      int32_t bi = INT32_MAX;
      for (int32_t j = 0; j < M_exp; ++j) {
        const float dx = qx - ex[j], dy = qy - ey[j];
        const float sq = canonicalize_sq_f32(xla_fmaf(dx, dx, dy * dy));
        if (argmin_better_f32(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      return static_cast<double>(exp_cum[static_cast<size_t>((bi == INT32_MAX) ? 0 : bi)]);
    }
    const uint8_t* ev = log_v_sdc + t_prog0;
    double msq = INFINITY, pt = 0.0;
    int32_t seg_idx = 0;
    bool is_seg = false;
    project_polyline_math_f64(
        static_cast<double>(qx), static_cast<double>(qy), M_exp, M_exp,
        ex, ey, ev, nullptr, nullptr, 0, 0.0f, true,
        msq, seg_idx, pt, is_seg);
    int32_t next_i = std::min(seg_idx + 1, M_exp - 1);
    double s0 = exp_cum_f64[static_cast<size_t>(seg_idx)];
    double s1 = exp_cum_f64[static_cast<size_t>(next_i)];
    double res = is_seg ? (s0 + pt * (s1 - s0)) : s0;
    return std::isfinite(res) ? res : 0.0;
  }

  bool build(
      int32_t b, int32_t N, int32_t T, int32_t M, int32_t L, int32_t init_steps,
      const float* lx, const float* ly, const float* lvx, const float* lvy, const uint8_t* lv,
      const uint8_t* is_sdc,
      const float* sp_x, const float* sp_y, const float* sp_arc,
      const int32_t* sp_ids, const uint8_t* sp_valid, const uint8_t* sp_on_route,
      bool build_all_bb, bool is_math, bool allow_multi_sdc = false) {
    (void)init_steps;
    M_paths = M; L_pts = L; C_ch = (L + 31) >> 5; math_mode = is_math;
    const int64_t b_obj = static_cast<int64_t>(b) * N;
    int32_t si = 0, hs = 0, cnt_sdc = 0;
    active_others.clear();
    active_others.reserve(32);
    for (int32_t j = 0; j < N; ++j) {
      if (is_sdc[b_obj + j]) {
        if (!hs) { si = j; hs = 1; }
        cnt_sdc++;
        if (j == si) continue;
      }
      const uint8_t* jv = lv + (b_obj + j) * T;
      bool any_v = false;
      int32_t t = 0;
#if VM_CPU_HAVE_X86_SIMD
      if (g_has_avx2) {
        for (; t + 32 <= T; t += 32) {
          if (avx2_nonzero_mask32(jv + t) != 0u) { any_v = true; break; }
        }
      }
#endif
      if (!any_v) {
        for (; t < T; ++t) { if (jv[t]) { any_v = true; break; } }
      }
      if (any_v) active_others.push_back(j);
    }
    sdc_idx = si;
    has_sdc = hs;
    if (cnt_sdc > 1 && !allow_multi_sdc) return false;

    const int64_t off_sdc = (b_obj + si) * T;
    float max_s2 = -INFINITY;
    for (int32_t t = 0; t < T; ++t) {
      const float vx = lvx[off_sdc + t], vy = lvy[off_sdc + t];
      const float s2 = vx * vx + vy * vy;
      if (std::isnan(s2) || s2 > max_s2) max_s2 = s2;
    }
    max_exp_spd = std::sqrt(max_s2);

    exp_cum.assign(static_cast<size_t>(T), 0.0f);
    exp_cum_f64.assign(static_cast<size_t>(T), 0.0);
    const int32_t t_prog0 = std::min(10, T - 1);
    const int32_t M_exp = T - t_prog0;
    const int64_t off10 = off_sdc + t_prog0;
    const int32_t n_diff = std::max(0, M_exp - 1);
    std::vector<float> d32_buf(static_cast<size_t>(n_diff));
    double acc64 = 0.0;
    for (int32_t k = 1; k < M_exp; ++k) {
      const float dx = lx[off10 + k] - lx[off10 + k - 1];
      const float dy = ly[off10 + k] - ly[off10 + k - 1];
      d32_buf[static_cast<size_t>(k - 1)] = xla_hypot_f32(dx, dy);
      acc64 += std::hypot(static_cast<double>(lx[off10 + k]) - static_cast<double>(lx[off10 + k - 1]),
                          static_cast<double>(ly[off10 + k]) - static_cast<double>(ly[off10 + k - 1]));
      exp_cum_f64[static_cast<size_t>(k)] = acc64;
    }
    // Match XLA CPU ReduceWindowRewriter (base_length=16 blocked prefix sum) 0-ULP bit-for-bit!
    const int32_t n_blk_cap = (n_diff + 15) / 16;
    std::vector<float> blk_tot(static_cast<size_t>(n_blk_cap), 0.0f);
    int32_t n_blk = 0;
    for (int32_t b0 = 0; b0 < n_diff; b0 += 16) {
      const int32_t blen = std::min(16, n_diff - b0);
      float s = 0.0f;
      for (int32_t j = 0; j < blen; ++j) {
        s += d32_buf[static_cast<size_t>(b0 + j)];
        exp_cum[static_cast<size_t>(b0 + j + 1)] = s;
      }
      blk_tot[static_cast<size_t>(n_blk++)] = s;
    }
    float pref = 0.0f;
    for (int32_t bi = 0; bi < n_blk; ++bi) {
      const int32_t b0 = bi * 16;
      const int32_t blen = std::min(16, n_diff - b0);
      if (bi > 0) {
        for (int32_t j = 0; j < blen; ++j) {
          exp_cum[static_cast<size_t>(b0 + j + 1)] += pref;
        }
      }
      pref += blk_tot[static_cast<size_t>(bi)];
    }
    const float last32 = (n_diff > 0) ? exp_cum[static_cast<size_t>(n_diff)] : 0.0f;
    for (int32_t k = M_exp; k < T; ++k) {
      exp_cum[static_cast<size_t>(k)] = last32;
      exp_cum_f64[static_cast<size_t>(k)] = acc64;
    }

    const float sx0 = hs ? lx[off_sdc + 0] : 0.0f;
    const float sy0 = hs ? ly[off_sdc + 0] : 0.0f;
    const float sx1 = hs ? lx[off_sdc + (T - 1)] : 0.0f;
    const float sy1 = hs ? ly[off_sdc + (T - 1)] : 0.0f;

    sp_last_valid.assign(static_cast<size_t>(M), 0);
    sp_start_d.assign(static_cast<size_t>(M), 0.0f);
    sp_end_d.assign(static_cast<size_t>(M), 0.0f);
    sp_start_d_f64.assign(static_cast<size_t>(M), 0.0);
    sp_end_d_f64.assign(static_cast<size_t>(M), 0.0);
    sp_max_seg_len.assign(static_cast<size_t>(M), 0.0f);
    sp_nonfin_seg.assign(static_cast<size_t>(M), 0);
    bb_valid.resize(static_cast<size_t>(M) * static_cast<size_t>(C_ch));
    if (build_all_bb) bb_all.resize(static_cast<size_t>(M) * static_cast<size_t>(C_ch));
    else bb_all.clear();
    path_bb.resize(static_cast<size_t>(M));
    on_route_paths.clear();
    off_route_paths.clear();
    has_nan_path = false;

    const int64_t sp_base = static_cast<int64_t>(b) * M * L;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M;
    int32_t best_lp = 0, best_lcnt = -1;

    for (int32_t p = 0; p < M; ++p) {
      const bool is_onr = (onr_b[p] != 0);
      if (is_onr) on_route_paths.push_back(p);
      else off_route_paths.push_back(p);

      const int64_t prow = sp_base + static_cast<int64_t>(p) * L;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      const float* pa = sp_arc + prow;
      const int32_t* pids = sp_ids + prow;
      const uint8_t* pv = sp_valid + prow;
      int32_t lv_p = 0, vcnt = 0;
      float bsq_s = INFINITY, bsq_e = INFINITY;
      int32_t bi_s = INT32_MAX, bi_e = INT32_MAX;
      float msl = 0.0f;
      uint8_t nfin = 0;
      float px0 = INFINITY, px1 = -INFINITY, py0 = INFINITY, py1 = -INFINITY;
      bool pnan = false;

      const bool need_all_p = build_all_bb && is_onr;
      for (int32_t c = 0; c < C_ch; ++c) {
        const int32_t l0 = c << 5, l1 = std::min(L, l0 + 32);
#if VM_CPU_HAVE_X86_SIMD
        if (g_has_avx2 && (l1 - l0) == 32 && avx2_nonzero_mask32(pv + l0) == 0u) {
          bb_valid[static_cast<size_t>(p) * C_ch + c] = PathChunkBBox{INFINITY, -INFINITY, INFINITY, -INFINITY};
          if (need_all_p) {
            float ax0, ax1, ay0, ay1;
            bool anan = false;
            avx2_chunk32_bbox(px + l0, py + l0, ax0, ax1, ay0, ay1, anan);
            bb_all[static_cast<size_t>(p) * C_ch + c] = anan ? PathChunkBBox{NAN, NAN, NAN, NAN}
                                                             : PathChunkBBox{ax0, ax1, ay0, ay1};
          }
          continue;
        }
#endif
        float vx0 = INFINITY, vx1 = -INFINITY, vy0 = INFINITY, vy1 = -INFINITY;
        bool vnan = false;
        float ax0 = INFINITY, ax1 = -INFINITY, ay0 = INFINITY, ay1 = -INFINITY;
        bool anan = false;
        for (int32_t l = l0; l < l1; ++l) {
          const float x = px[l], y = py[l];
          const bool fin = std::isfinite(x) && std::isfinite(y);
          if (pv[l]) {
            vcnt++;
            lv_p = l + 1;
            if (!fin) { vnan = true; anan = true; pnan = true; }
            else {
              vx0 = std::min(vx0, x);
              vx1 = std::max(vx1, x);
              vy0 = std::min(vy0, y);
              vy1 = std::max(vy1, y);
              if (need_all_p) {
                ax0 = std::min(ax0, x);
                ax1 = std::max(ax1, x);
                ay0 = std::min(ay0, y);
                ay1 = std::max(ay1, y);
              }
            }
            if (is_math && l + 1 < L && pv[l + 1] && pids[l] == pids[l + 1]) {
              double sl = std::hypot(static_cast<double>(px[l + 1]) - x, static_cast<double>(py[l + 1]) - y);
              if (!std::isfinite(sl)) nfin = 1;
              else if (static_cast<float>(sl) > msl) msl = static_cast<float>(sl);
            }
            if (!is_math && is_onr) {
              const float dxs = sx0 - x, dys = sy0 - y;
              const float sqs = canonicalize_sq_f32(xla_fmaf(dxs, dxs, dys * dys));
              if (argmin_better_f32(sqs, l, bsq_s, bi_s)) { bsq_s = sqs; bi_s = l; }
              const float dxe = sx1 - x, dye = sy1 - y;
              const float sqe = canonicalize_sq_f32(xla_fmaf(dxe, dxe, dye * dye));
              if (argmin_better_f32(sqe, l, bsq_e, bi_e)) { bsq_e = sqe; bi_e = l; }
            }
          } else if (need_all_p) {
            if (!fin) anan = true;
            else {
              ax0 = std::min(ax0, x);
              ax1 = std::max(ax1, x);
              ay0 = std::min(ay0, y);
              ay1 = std::max(ay1, y);
            }
          }
        }
        bb_valid[static_cast<size_t>(p) * C_ch + c] = vnan ? PathChunkBBox{NAN, NAN, NAN, NAN}
                                                           : PathChunkBBox{vx0, vx1, vy0, vy1};
        if (vx0 < px0) px0 = vx0;
        if (vx1 > px1) px1 = vx1;
        if (vy0 < py0) py0 = vy0;
        if (vy1 > py1) py1 = vy1;
        if (need_all_p) {
          bb_all[static_cast<size_t>(p) * C_ch + c] = anan ? PathChunkBBox{NAN, NAN, NAN, NAN}
                                                           : PathChunkBBox{ax0, ax1, ay0, ay1};
        }
      }
      if (pnan) {
        has_nan_path = true;
        path_bb[static_cast<size_t>(p)] = PathChunkBBox{NAN, NAN, NAN, NAN};
      } else {
        path_bb[static_cast<size_t>(p)] = PathChunkBBox{px0, px1, py0, py1};
      }
      sp_last_valid[static_cast<size_t>(p)] = lv_p;
      sp_max_seg_len[static_cast<size_t>(p)] = msl;
      sp_nonfin_seg[static_cast<size_t>(p)] = nfin;
      const int32_t eff_vcnt = is_onr ? vcnt : 0;
      if (eff_vcnt > best_lcnt) { best_lcnt = eff_vcnt; best_lp = p; }
      if (is_onr) {
        if (is_math) {
          const PathChunkBBox* bbr = bb_valid.data() + static_cast<size_t>(p) * C_ch;
          const int32_t c_lim = (lv_p + 31) >> 5;
          double msq0, t0, msq1, t1; int32_t i0, i1; bool s0, s1;
          project_polyline_math_f64(sx0, sy0, lv_p, L, px, py, pv, pids, bbr, c_lim, msl, nfin != 0,
                                    msq0, i0, t0, s0);
          int32_t i0n = std::min(i0 + 1, L - 1);
          sp_start_d_f64[static_cast<size_t>(p)] = s0 ? (pa[i0] + t0 * (static_cast<double>(pa[i0n]) - pa[i0])) : pa[i0];
          project_polyline_math_f64(sx1, sy1, lv_p, L, px, py, pv, pids, bbr, c_lim, msl, nfin != 0,
                                    msq1, i1, t1, s1);
          int32_t i1n = std::min(i1 + 1, L - 1);
          sp_end_d_f64[static_cast<size_t>(p)] = s1 ? (pa[i1] + t1 * (static_cast<double>(pa[i1n]) - pa[i1])) : pa[i1];
        } else {
          sp_start_d[static_cast<size_t>(p)] = pa[(bi_s == INT32_MAX) ? 0 : bi_s];
          sp_end_d[static_cast<size_t>(p)] = pa[(bi_e == INT32_MAX) ? 0 : bi_e];
        }
      }
    }
    sp_long_p = best_lp;
    sp_long_max_seg_any = 0.0f;
    sp_long_nonfin_any = false;
    if (is_math && best_lp >= 0 && best_lp < M) {
      const int64_t prow = sp_base + static_cast<int64_t>(best_lp) * L;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      const uint8_t* pv = sp_valid + prow;
      const int32_t k_lim = std::min(sp_last_valid[static_cast<size_t>(best_lp)], L - 1);
      float msl_a = 0.0f;
      bool nfin_a = false;
      for (int32_t l = 0; l < k_lim; ++l) {
        if (pv[l] && pv[l + 1]) {
          double sl = std::hypot(static_cast<double>(px[l + 1]) - static_cast<double>(px[l]),
                                 static_cast<double>(py[l + 1]) - static_cast<double>(py[l]));
          if (!std::isfinite(sl)) { nfin_a = true; break; }
          if (static_cast<float>(sl) > msl_a) msl_a = static_cast<float>(sl);
        }
      }
      sp_long_max_seg_any = msl_a;
      sp_long_nonfin_any = nfin_a;
    }
    return true;
  }
};

/* ---------------- All-14 V-Max Metrics Step Evaluator (algo_exact & FP64 math_exact) ---------------- */

struct VmaxStepMetricsOut {
  float m[14];
  double step_proj;
  int32_t cur_rl_id;
};

// Exact FP64 Savitzky-Golay mode='interp' (W=5, P=3, dt=0.1) rational operator rows!
static inline void eval_comfort_10step(
    const float* sdc_buf_b, const float* sdc_cs32_b, const double* sdc_cs64_b,
    int32_t t_cur, int32_t T, bool is_math, float& out_comfort) {
  const int32_t c_start = clamp_i32(t_cur - 9, 0, T - 10);
  if (is_math) {
    double vx[10], vy[10], uy[10], cy[10], sy[10], lv[10];
    for (int k = 0; k < 10; ++k) {
      int32_t kt = c_start + k;
      double yk = static_cast<double>(sdc_buf_b[4 * T + kt]);
      vx[k] = static_cast<double>(sdc_buf_b[2 * T + kt]);
      vy[k] = static_cast<double>(sdc_buf_b[3 * T + kt]);
      uy[k] = yk;
      cy[k] = sdc_cs64_b ? sdc_cs64_b[0 * T + kt] : std::cos(yk);
      sy[k] = sdc_cs64_b ? sdc_cs64_b[1 * T + kt] : std::sin(yk);
      lv[k] = cy[k] * vx[k] + sy[k] * vy[k];
    }
    double adj = 0.0, prev_y = uy[0];
    for (int k = 1; k < 10; ++k) {
      double cur_y = uy[k];
      adj += std::nearbyint((cur_y - prev_y) / kTwoPiD);
      prev_y = cur_y;
      uy[k] = cur_y - kTwoPiD * adj;
    }
    static constexpr double kD1[5][5] = {
        {-125.0, 136.0, 48.0, -88.0, 29.0},
        {-38.0, -2.0, 24.0, 26.0, -10.0},
        {7.0, -56.0, 0.0, 56.0, -7.0},
        {10.0, -26.0, -24.0, 2.0, 38.0},
        {-29.0, 88.0, -48.0, -136.0, 125.0},
    };
    static constexpr double kD2[5][5] = {
        {18.0, -30.0, -4.0, 26.0, -10.0},
        {11.0, -16.0, -4.0, 12.0, -3.0},
        {4.0, -2.0, -4.0, -2.0, 4.0},
        {-3.0, 12.0, -4.0, -16.0, 11.0},
        {-10.0, 26.0, -4.0, -30.0, 18.0},
    };
    constexpr double kInvD1 = 1.0 / (84.0 * kTimeDeltaD);
    constexpr double kInvD2 = 1.0 / (14.0 * kTimeDeltaD * kTimeDeltaD);

    double max_abs_lat_a = 0.0, min_lon_a = INFINITY, max_lon_a = -INFINITY;
    double max_abs_jerk = 0.0, max_abs_yr = 0.0, max_abs_ya = 0.0;
    for (int i = 0; i < 10; ++i) {
      int r, w0;
      if (i == 0) { r = 0; w0 = 0; }
      else if (i == 1) { r = 1; w0 = 0; }
      else if (i <= 7) { r = 2; w0 = i - 2; }
      else if (i == 8) { r = 3; w0 = 5; }
      else { r = 4; w0 = 5; }
      double dvx = 0.0, dvy = 0.0, yr = 0.0, jk = 0.0, ya = 0.0;
      for (int m = 0; m < 5; ++m) {
        double c1 = kD1[r][m];
        double c2 = kD2[r][m];
        dvx += c1 * vx[w0 + m];
        dvy += c1 * vy[w0 + m];
        yr += c1 * uy[w0 + m];
        jk += c2 * lv[w0 + m];
        ya += c2 * uy[w0 + m];
      }
      dvx *= kInvD1; dvy *= kInvD1; yr *= kInvD1;
      jk *= kInvD2; ya *= kInvD2;
      double lat_a = -sy[i] * dvx + cy[i] * dvy;
      double lon_a = cy[i] * dvx + sy[i] * dvy;
      max_abs_lat_a = fmaxd_nan(max_abs_lat_a, std::fabs(lat_a));
      min_lon_a = fmind_nan(min_lon_a, lon_a);
      max_lon_a = fmaxd_nan(max_lon_a, lon_a);
      max_abs_jerk = fmaxd_nan(max_abs_jerk, std::fabs(jk));
      max_abs_yr = fmaxd_nan(max_abs_yr, std::fabs(yr));
      max_abs_ya = fmaxd_nan(max_abs_ya, std::fabs(ya));
    }
    const bool ok = (max_abs_lat_a <= 2.0) && (min_lon_a >= -4.05) && (max_lon_a <= 2.40) &&
                    (max_abs_jerk <= 8.3) && (max_abs_ya <= 2.2) && (max_abs_yr <= 0.95);
    out_comfort = ok ? 1.0f : 0.0f;
    return;
  }

  float tv[10], lv[10], uy[10];
  for (int k = 0; k < 10; ++k) {
    int32_t kt = c_start + k;
    float yk = sdc_buf_b[4 * T + kt];
    float vxk = sdc_buf_b[2 * T + kt], vyk = sdc_buf_b[3 * T + kt];
    float ck = sdc_cs32_b ? sdc_cs32_b[0 * T + kt] : cos_exact_f32(yk);
    float sk = sdc_cs32_b ? sdc_cs32_b[1 * T + kt] : sin_exact_f32(yk);
    uy[k] = yk;
    tv[k] = -sk * vxk + ck * vyk;
    lv[k] = ck * vxk + sk * vyk;
  }
  float adj = 0.0f, prev_y = uy[0];
  for (int k = 1; k < 10; ++k) {
    float cur_y = uy[k];
    adj += std::nearbyint((cur_y - prev_y) / kTwoPi);
    prev_y = cur_y;
    uy[k] = cur_y - kTwoPi * adj;
  }
  const float d1_c2 = u32_to_float(0x27278ddeu);
  const float d2_p = u32_to_float(0x41e49249u);
  const float d2_m = u32_to_float(0xc1649249u);
  const float d2_c = u32_to_float(0xc1e49249u);
  float max_abs_lat_a = 0.0f, min_lon_a = INFINITY, max_lon_a = -INFINITY;
  float max_abs_jerk = 0.0f, max_abs_yr = 0.0f, max_abs_ya = 0.0f;
  for (int k = 0; k < 6; ++k) {
    float la = -2.0f * tv[k] - tv[k + 1] + d1_c2 * tv[k + 2] + tv[k + 3] + 2.0f * tv[k + 4];
    float lo = -2.0f * lv[k] - lv[k + 1] + d1_c2 * lv[k + 2] + lv[k + 3] + 2.0f * lv[k + 4];
    float jk = d2_p * lv[k] + d2_m * lv[k + 1] + d2_c * lv[k + 2] + d2_m * lv[k + 3] + d2_p * lv[k + 4];
    float yr = -2.0f * uy[k] - uy[k + 1] + d1_c2 * uy[k + 2] + uy[k + 3] + 2.0f * uy[k + 4];
    float ya = d2_p * uy[k] + d2_m * uy[k + 1] + d2_c * uy[k + 2] + d2_m * uy[k + 3] + d2_p * uy[k + 4];
    max_abs_lat_a = fmaxf_nan(max_abs_lat_a, std::fabs(la));
    min_lon_a = fminf_nan(min_lon_a, lo);
    max_lon_a = fmaxf_nan(max_lon_a, lo);
    max_abs_jerk = fmaxf_nan(max_abs_jerk, std::fabs(jk));
    max_abs_yr = fmaxf_nan(max_abs_yr, std::fabs(yr));
    max_abs_ya = fmaxf_nan(max_abs_ya, std::fabs(ya));
  }
  const bool comf_ok = (max_abs_lat_a <= 2.0f) && (min_lon_a >= -4.05f) && (max_lon_a <= 2.40f) &&
                       (max_abs_jerk <= 8.3f) && (max_abs_ya <= 2.2f) && (max_abs_yr <= 0.95f);
  out_comfort = comf_ok ? 1.0f : 0.0f;
}

static inline void eval_vmax_step_metrics(
    int32_t b, int32_t t_cur, int32_t t0,
    int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t N_tl,
    const float* sdc_buf_b, const float* sdc_cs32_b, const double* sdc_cs64_b,
    const float* log_x, const float* log_y, const float* log_z,
    const float* log_vx, const float* log_vy, const float* log_yaw,
    const float* log_l, const float* log_w, const uint8_t* log_v,
    const uint8_t* is_sdc, const int32_t* obj_types,
    const float* rg_x, const float* rg_y, const float* rg_z,
    const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const int32_t* rg_types, const uint8_t* rg_valid,
    const float* sp_x, const float* sp_y, const float* sp_arc,
    const int32_t* sp_ids, const uint8_t* sp_valid, const uint8_t* sp_on_route,
    const int32_t* tl_state, const int32_t* tl_lane_ids,
    const VmaxScenarioGrid& grid, const VmaxScenarioStatic& st,
    bool use_cached_rl_prev, int32_t cached_prev_rl_id,
    bool is_math,
    VmaxStepMetricsOut& out,
    const uint8_t* tl_valid = nullptr,
    int32_t allow_inj = 1) {
  const int32_t t_prev = clamp_i32(t_cur - 1, 0, T - 1);
  const int32_t t_dim = (t_cur <= t0) ? t_cur : t0;
  const int32_t t_dim_prev = (t_prev <= t0) ? t_prev : t0;
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t off_sdc_log = (b_obj + st.sdc_idx) * T;

  const float ex = sdc_buf_b[0 * T + t_cur];
  const float ey = sdc_buf_b[1 * T + t_cur];
  const float ez = log_z[off_sdc_log + t_dim];
  const float evx = sdc_buf_b[2 * T + t_cur];
  const float evy = sdc_buf_b[3 * T + t_cur];
  const float eyaw = sdc_buf_b[4 * T + t_cur];
  const float el = log_l[off_sdc_log + t_dim];
  const float ew = log_w[off_sdc_log + t_dim];
  const uint8_t esv_raw = (sdc_buf_b[5 * T + t_cur] != 0.0f) ? 1u : 0u;
  const bool sv = (st.has_sdc != 0) && (esv_raw != 0u);
  const float ca = sdc_cs32_b ? sdc_cs32_b[0 * T + t_cur] : cos_exact_f32(eyaw);
  const float sa = sdc_cs32_b ? sdc_cs32_b[1 * T + t_cur] : sin_exact_f32(eyaw);
  const float espd = is_math
      ? static_cast<float>(std::hypot(static_cast<double>(evx), static_cast<double>(evy)))
      : xla_hypot_f32(evx, evy);

  const float hl = el * 0.5f, hw = ew * 0.5f;
  const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
  float cx[4] = {(lc + ws) + ex, (lc - ws) + ex, (-lc - ws) + ex, (-lc + ws) + ex};
  float cy[4] = {(ls - wc) + ey, (ls + wc) + ey, (-ls + wc) + ey, (-ls - wc) + ey};

  // [0] log_divergence
  {
    const float oh_x = st.has_sdc ? ex : 0.0f;
    const float oh_y = st.has_sdc ? ey : 0.0f;
    const float lx_c = st.has_sdc ? log_x[off_sdc_log + t_cur] : 0.0f;
    const float ly_c = st.has_sdc ? log_y[off_sdc_log + t_cur] : 0.0f;
    if (is_math) {
      out.m[0] = static_cast<float>(std::hypot(static_cast<double>(oh_x) - lx_c,
                                               static_cast<double>(oh_y) - ly_c));
    } else {
      const float ldx = oh_x - lx_c, ldy = oh_y - ly_c;
      out.m[0] = std::sqrt(xla_fmaf(ldx, ldx, ldy * ldy));
    }
  }

  // [2] offroad (exact 2D spatial grid!)
  const int64_t base_p = static_cast<int64_t>(b) * P;
  if (is_math) {
    bool any_off = grid.eval_offroad_4_math(
        ez, cx, cy, rg_x + base_p, rg_y + base_p, rg_z + base_p,
        rg_dx + base_p, rg_dy + base_p, rg_ids + base_p, rg_types + base_p, rg_valid + base_p, P);
    out.m[2] = any_off ? 1.0f : 0.0f;
  } else {
    int32_t ed_idx[4];
    grid.query_ed_4_algo(ez, cx, cy, ed_idx);
    bool any_off = false;
    for (int c = 0; c < 4; ++c) {
      const int32_t ie = ed_idx[c];
      const int32_t ip = (ie > 0) ? (ie - 1) : 0;
      const float nx = rg_x[base_p + ie], ny = rg_y[base_p + ie];
      const float nvx = rg_dx[base_p + ie], nvy = rg_dy[base_p + ie];
      const float pvx = rg_dx[base_p + ip], pvy = rg_dy[base_p + ip];
      const bool psame = (rg_ids[base_p + ie] == rg_ids[base_p + ip]);
      const float tex = cx[c] - nx, tey = cy[c] - ny;
      const float cp = tex * nvy - tey * nvx;
      const float cp_prior = tex * pvy - tey * pvx;
      const float chosen = (psame && (cp_prior < cp)) ? cp_prior : cp;
      const float sgn = sign_f32(chosen);
      const float dx = nx - cx[c], dy = ny - cy[c];
      if (std::sqrt(dx * dx + dy * dy) * sgn > 0.0f) { any_off = true; break; }
    }
    out.m[2] = any_off ? 1.0f : 0.0f;
  }

  // Lane-center exact 2D grid query -> [10] speed_limit, [11] on_multiple_lanes, [12] ddc
  int32_t lc_idx[9];
  grid.query_lc_9(ex, ey, ez, ca, sa, cx, cy, lc_idx);
  const int32_t lane_idx = lc_idx[0];

  {
    const int32_t ltype = rg_types[base_p + lane_idx];
    const float sl_rg = (ltype == 1) ? static_cast<float>(70.0 / 2.237) : static_cast<float>(45.0 / 2.237);
    const float lims[4] = {
        static_cast<float>(25.0 / 2.237), static_cast<float>(35.0 / 2.237),
        static_cast<float>(45.0 / 2.237), static_cast<float>(70.0 / 2.237),
    };
    int32_t sl_i = 0;
    for (int k = 0; k < 4; ++k) if (!(lims[k] >= st.max_exp_spd)) sl_i++;
    if (sl_i > 3) sl_i = 3;
    const float sl_eff = (ltype == 1) ? std::max(sl_rg, lims[sl_i]) : std::min(sl_rg, lims[sl_i]);
    const float over = espd - sl_eff;
    out.m[10] = (over > 0.0f) ? over : 0.0f;
  }

  bool ego_on_ml = false;
  {
    const float lcx = rg_x[base_p + lane_idx], lcy = rg_y[base_p + lane_idx];
    const float ltx = rg_dx[base_p + lane_idx], lty = rg_dy[base_p + lane_idx];
    float max_lat_ml = 0.0f;
    for (int c = 0; c < 4; ++c) {
      max_lat_ml = fmaxf_nan(max_lat_ml, std::fabs((cx[c] - lcx) * (-lty) + (cy[c] - lcy) * ltx));
    }
    ego_on_ml = (max_lat_ml > kLaneThresh);
    out.m[11] = ego_on_ml ? (espd * kTimeDelta) : 0.0f;
  }
  {
    float max_lat_al = 0.0f, max_lat_mi = 0.0f;
    for (int c = 0; c < 4; ++c) {
      const int32_t ia = lc_idx[1 + c];
      const int32_t im = lc_idx[5 + c];
      max_lat_al = fmaxf_nan(max_lat_al, std::fabs((cx[c] - rg_x[base_p + ia]) * (-rg_dy[base_p + ia]) +
                                                   (cy[c] - rg_y[base_p + ia]) * rg_dx[base_p + ia]));
      max_lat_mi = fmaxf_nan(max_lat_mi, std::fabs((cx[c] - rg_x[base_p + im]) * (-rg_dy[base_p + im]) +
                                                   (cy[c] - rg_y[base_p + im]) * rg_dx[base_p + im]));
    }
    const bool ego_ww = (max_lat_al > kLaneThresh) && (max_lat_mi <= kLaneThresh);
    out.m[12] = ego_ww ? (kTimeDelta * espd) : 0.0f;
  }

  // [1] overlap, [7] ttc, [8] at_fault_collision (active-agent pruned!)
  {
    const float hla = 0.5f * std::fabs(el), hwa = 0.5f * std::fabs(ew);
    const float ra_bound = hla + hwa;
    const float rear_x = ex - (el * 0.4f) * ca;
    const float rear_y = ey - (el * 0.4f) * sa;
    const float bump_x = ex + (el * 0.5f) * ca;
    const float bump_y = ey + (el * 0.5f) * sa;
    const bool ego_stopped = (evx * evx + evy * evy) < 2.5e-3f;
    const bool ego_nonzero = (hla > 0.0f) && (hwa > 0.0f);

    bool any_ov = false;
    int32_t af_cert = 0, af_lat = 0;
    float min_ttc = 5.0f;

    auto rel_angle = [&](float bx, float by) -> double {
      double rdx = static_cast<double>(bx) - static_cast<double>(rear_x);
      double rdy = static_cast<double>(by) - static_cast<double>(rear_y);
      double nrm = std::hypot(rdx, rdy);
      if (is_math) {
        if (nrm <= 1e-12) return 0.0;
        double dp = (rdx * std::cos(static_cast<double>(eyaw)) +
                     rdy * std::sin(static_cast<double>(eyaw))) / nrm;
        if (dp < -1.0) dp = -1.0; else if (dp > 1.0) dp = 1.0;
        return std::acos(dp);
      }
      if (rdx == 0.0 && rdy == 0.0) return 0.0;
      float rdx_f = bx - rear_x, rdy_f = by - rear_y;
      float nrm_f = std::sqrt(rdx_f * rdx_f + rdy_f * rdy_f);
      float dot_f = (rdx_f * ca + rdy_f * sa) / nrm_f;
      if (dot_f < -1.0f) dot_f = -1.0f; else if (dot_f > 1.0f) dot_f = 1.0f;
      return static_cast<double>(acos_exact_f32(dot_f));
    };

    for (int32_t j : st.active_others) {
      if (j == st.sdc_idx) continue;
      const int64_t jbase = (b_obj + j) * T;
      const int64_t joff = jbase + t_cur;
      if (!non_sdc_valid_cpu(log_v, jbase, t0, t_cur, allow_inj)) continue;
      const int64_t jdim = (b_obj + j) * T + t_dim;
      const float lb = log_l[jdim], wb = log_w[jdim];
      const float hlb = 0.5f * std::fabs(lb), hwb = 0.5f * std::fabs(wb);
      if (!(ego_nonzero && hlb > 0.0f && hwb > 0.0f)) continue;

      const float xb = log_x[joff], yb = log_y[joff];
      const float r_sum = ra_bound + hlb + hwb + 1e-3f;
      const bool maybe_ov = st.has_sdc && (std::fabs(xb - ex) <= r_sum && std::fabs(yb - ey) <= r_sum);

      // Certified 0-ULP fast-reject of TTC cone (< 30 deg -> cos^2 > 0.75) BEFORE cos/sin/sqrt/acos!
      const float rdx_q = xb - rear_x, rdy_q = yb - rear_y;
      const float dot_q = rdx_q * ca + rdy_q * sa;
      const float r2_q = rdx_q * rdx_q + rdy_q * rdy_q;
      const bool reject_ttc = std::isfinite(dot_q) && std::isfinite(r2_q) && (r2_q > 1e-12f) &&
                              ((dot_q <= 0.0f) || (dot_q * dot_q < 0.74f * r2_q));
      if (!maybe_ov && reject_ttc) continue;

      const float vxb = log_vx[joff], vyb = log_vy[joff];
      const float yawb = log_yaw[joff];
      float cb = 0.0f, sb_ang = 0.0f;
      bool have_cs = false;

      bool hit_ov = false;
      if (maybe_ov) {
        if (is_math) {
          hit_ov = overlap_boxes_math_f64(ex, ey, el, ew, eyaw, xb, yb, lb, wb, yawb, false);
        } else {
          cb = cos_exact_f32(yawb); sb_ang = sin_exact_f32(yawb); have_cs = true;
          hit_ov = sat_overlap_algo_f32(ex, ey, hla, hwa, ca, sa, xb, yb, hlb, hwb, cb, sb_ang);
        }
        if (hit_ov && !is_sdc[b_obj + j]) any_ov = true;
      }

      if (hit_ov && (is_math || j >= 1)) {
        const int32_t ot = obj_types[b_obj + j];
        const bool is_vru = (ot == 2) || (ot == 3);
        const bool j_stopped = (vxb * vxb + vyb * vyb) < 2.5e-3f;
        if (is_vru || j_stopped) {
          af_cert += 1;
        } else if (!ego_stopped) {
          const double ra = rel_angle(xb, yb);
          const bool is_rear = is_math ? (ra > kDeg150RadD) : (static_cast<float>(ra) > kDeg150Rad);
          if (!is_math && !have_cs) { cb = cos_exact_f32(yawb); sb_ang = sin_exact_f32(yawb); have_cs = true; }
          const bool is_front = is_math
              ? overlap_boxes_math_f64(bump_x, bump_y, 0.0f, ew, eyaw, xb, yb, lb, wb, yawb, true)
              : upstream_corner_overlap_1v1(bump_x, bump_y, 0.0f, ew, ca, sa, xb, yb, lb, wb, cb, sb_ang);
          if (is_front) af_cert += 1;
          else if (!is_rear) af_lat += 1;
        }
      }

      if (reject_ttc) continue;

      // TTC (ahead agents only!)
      const double ra_ttc = rel_angle(xb, yb);
      if (is_math ? (ra_ttc < kDeg30RadD) : (static_cast<float>(ra_ttc) < kDeg30Rad)) {
        if (is_math) {
          const double ca64 = sdc_cs64_b ? sdc_cs64_b[0 * T + t_cur] : std::cos(static_cast<double>(eyaw));
          const double sa64 = sdc_cs64_b ? sdc_cs64_b[1 * T + t_cur] : std::sin(static_cast<double>(eyaw));
          const double cb64 = std::cos(static_cast<double>(yawb)), sb64 = std::sin(static_cast<double>(yawb));
          const double r_cc = std::fabs(ca64 * cb64 + sa64 * sb64);
          const double r_cs = std::fabs(ca64 * sb64 - sa64 * cb64);
          const double r1 = hla + hlb * r_cc + hwb * r_cs;
          const double r2 = hwa + hlb * r_cs + hwb * r_cc;
          const double r3 = hlb + hla * r_cc + hwa * r_cs;
          const double r4 = hwb + hla * r_cs + hwa * r_cc;
          const double dx0 = static_cast<double>(xb) - ex, dy0 = static_cast<double>(yb) - ey;
          const double dvx = static_cast<double>(vxb) - evx, dvy = static_cast<double>(vyb) - evy;
          auto axis_iv = [](double a, double bv, double rad, double& lo, double& hi) {
            if (std::fabs(bv) > 1e-9) {
              double t1 = (-rad - a) / bv, t2 = (rad - a) / bv;
              lo = std::min(t1, t2); hi = std::max(t1, t2);
            } else if (std::fabs(a) <= rad) {
              lo = 0.0; hi = 5.0;
            } else {
              lo = INFINITY; hi = -INFINITY;
            }
          };
          double l1, h1, l2, h2, l3, h3, l4, h4;
          axis_iv(dx0 * ca64 + dy0 * sa64, dvx * ca64 + dvy * sa64, r1, l1, h1);
          axis_iv(-dx0 * sa64 + dy0 * ca64, -dvx * sa64 + dvy * ca64, r2, l2, h2);
          axis_iv(dx0 * cb64 + dy0 * sb64, dvx * cb64 + dvy * sb64, r3, l3, h3);
          axis_iv(-dx0 * sb64 + dy0 * cb64, -dvx * sb64 + dvy * cb64, r4, l4, h4);
          double t_enter = std::max(0.0, std::max(std::max(l1, l2), std::max(l3, l4)));
          double t_exit = std::min(5.0, std::min(std::min(h1, h2), std::min(h3, h4)));
          if (t_enter <= t_exit && static_cast<float>(t_enter) < min_ttc) {
            min_ttc = static_cast<float>(t_enter);
          }
        } else {
          if (!have_cs) { cb = cos_exact_f32(yawb); sb_ang = sin_exact_f32(yawb); have_cs = true; }
          const float r_cc = std::fabs(xla_fmaf(ca, cb, sa * sb_ang));
          const float r_cs = std::fabs(xla_fmaf(ca, sb_ang, -(sa * cb)));
          const float r1 = xla_fmaf(hwb, r_cs, xla_fmaf(hlb, r_cc, hla));
          const float r2 = xla_fmaf(hwb, r_cc, xla_fmaf(hlb, r_cs, hwa));
          const float r3 = xla_fmaf(hwa, r_cs, xla_fmaf(hla, r_cc, hlb));
          const float r4 = xla_fmaf(hwa, r_cc, xla_fmaf(hla, r_cs, hwb));
          const float dx0 = xb - ex, dy0 = yb - ey;
          const float dvx = vxb - evx, dvy = vyb - evy;
          const float a1 = xla_fmaf(dx0, ca, dy0 * sa), b1 = xla_fmaf(dvx, ca, dvy * sa);
          const float a2 = xla_fmaf(-dx0, sa, dy0 * ca), b2 = xla_fmaf(-dvx, sa, dvy * ca);
          const float a3 = xla_fmaf(dx0, cb, dy0 * sb_ang), b3 = xla_fmaf(dvx, cb, dvy * sb_ang);
          const float a4 = xla_fmaf(-dx0, sb_ang, dy0 * cb), b4 = xla_fmaf(-dvx, sb_ang, dvy * cb);
          // Certified O(1) continuous separating-axis pruning before discrete 50-step scan!
          auto axis_prune_f32 = [](float a, float bv, float rad, float& lo, float& hi) {
            const float rm = rad + 2e-2f;
            if (std::fabs(bv) > 1e-7f) {
              const float inv = 1.0f / bv;
              const float t1 = (-rm - a) * inv, t2 = (rm - a) * inv;
              lo = std::min(t1, t2); hi = std::max(t1, t2);
            } else if (std::fabs(a) <= rm) {
              lo = 0.0f; hi = 5.0f;
            } else {
              lo = INFINITY; hi = -INFINITY;
            }
          };
          float l1, h1, l2, h2, l3, h3, l4, h4;
          axis_prune_f32(a1, b1, r1, l1, h1);
          axis_prune_f32(a2, b2, r2, l2, h2);
          axis_prune_f32(a3, b3, r3, l3, h3);
          axis_prune_f32(a4, b4, r4, l4, h4);
          const float te = std::max(0.0f, std::max(std::max(l1, l2), std::max(l3, l4)));
          const float tx = std::min(std::min(min_ttc, 5.0f), std::min(std::min(h1, h2), std::min(h3, h4)));
          if (te <= tx) {
            const int k_start = std::max(0, static_cast<int>(std::floor(te * 10.0f)) - 1);
            const int k_end = std::min(50, static_cast<int>(std::ceil(tx * 10.0f)) + 2);
            for (int k = k_start; k < k_end; ++k) {
              const float tk = static_cast<float>(k) * kTimeDelta;
              if (tk >= min_ttc) break;
              if (std::fabs(xla_fmaf(b1, tk, a1)) < r1 &&
                  std::fabs(xla_fmaf(b2, tk, a2)) < r2 &&
                  std::fabs(xla_fmaf(b3, tk, a3)) < r3 &&
                  std::fabs(xla_fmaf(b4, tk, a4)) < r4) {
                min_ttc = tk;
                break;
              }
            }
          }
        }
      }
    }
    out.m[1] = any_ov ? 1.0f : 0.0f;
    out.m[7] = min_ttc;
    out.m[8] = static_cast<float>(af_cert + (ego_on_ml ? af_lat : 0));
  }

  // [9] comfort
  eval_comfort_10step(sdc_buf_b, sdc_cs32_b, sdc_cs64_b, t_cur, T, is_math, out.m[9]);

  // [6] run_red_light
  const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
  {
    const float fcur_x = ex + hl * ca, fcur_y = ey + hl * sa;
    const int32_t cur_id = st.closest_rl_id_on_long_path(
        fcur_x, fcur_y, sp_x + sp_base, sp_y + sp_base, sp_valid + sp_base, sp_ids + sp_base, is_math);
    int32_t last_id = cached_prev_rl_id;
    if (!use_cached_rl_prev) {
      const float pyaw = sdc_buf_b[4 * T + t_prev];
      const float phl = 0.5f * log_l[off_sdc_log + t_dim_prev];
      const float pc_p = sdc_cs32_b ? sdc_cs32_b[0 * T + t_prev] : cos_exact_f32(pyaw);
      const float ps_p = sdc_cs32_b ? sdc_cs32_b[1 * T + t_prev] : sin_exact_f32(pyaw);
      const float fprev_x = sdc_buf_b[0 * T + t_prev] + phl * pc_p;
      const float fprev_y = sdc_buf_b[1 * T + t_prev] + phl * ps_p;
      last_id = st.closest_rl_id_on_long_path(
          fprev_x, fprev_y, sp_x + sp_base, sp_y + sp_base, sp_valid + sp_base, sp_ids + sp_base, is_math);
    }
    out.cur_rl_id = cur_id;
    bool closed_hit = false;
    if (last_id != cur_id) {
      const int64_t tl_base = static_cast<int64_t>(b) * N_tl;
      for (int32_t k = 0; k < N_tl; ++k) {
        const int64_t toff = (tl_base + k) * T + t_cur;
        if (is_math && tl_valid != nullptr && !tl_valid[toff]) continue;
        const int32_t tst = tl_state[toff];
        if ((tst == 1 || tst == 4 || tst == 7) && tl_lane_ids[toff] == cur_id) {
          closed_hit = true; break;
        }
      }
    }
    out.m[6] = ((last_id != cur_id) && closed_hit) ? 1.0f : 0.0f;
  }

  // [3] sdc_wrongway, [4] sdc_progression, [5] sdc_off_route
  {
    const float sx = st.has_sdc ? ex : 0.0f;
    const float sy = st.has_sdc ? ey : 0.0f;
    const float* sp_xb = sp_x + sp_base;
    const float* sp_yb = sp_y + sp_base;
    const float* sp_ab = sp_arc + sp_base;
    const uint8_t* sp_vb = sp_valid + sp_base;
    const int32_t* sp_ib = sp_ids + sp_base;
    const bool q_fin = std::isfinite(sx) && std::isfinite(sy);

    auto path_lb_sq = [&](int32_t p, float pad) -> double {
      const PathChunkBBox& bb = st.path_bb[static_cast<size_t>(p)];
      if (bb.min_x == INFINITY) return INFINITY;
      if (!q_fin || !std::isfinite(bb.min_x)) return -INFINITY;
      const double sxd = static_cast<double>(sx), syd = static_cast<double>(sy);
      const double padd = static_cast<double>(pad);
      const double mnx = static_cast<double>(bb.min_x) - padd, mxx = static_cast<double>(bb.max_x) + padd;
      const double mny = static_cast<double>(bb.min_y) - padd, mxy = static_cast<double>(bb.max_y) + padd;
      const double dx = (sxd < mnx) ? (mnx - sxd) : ((sxd > mxx) ? (sxd - mxx) : 0.0);
      const double dy = (syd < mny) ? (mny - syd) : ((syd > mxy) ? (syd - mxy) : 0.0);
      return (dx * dx + dy * dy) * 0.9995;
    };

    if (is_math) {
      double min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
      int32_t bp_c = 0, bseg_c = 0; double bt_c = 0.0; bool bseg_ok = false;
      for (int32_t p : st.on_route_paths) {
        if (std::isfinite(min_on) && !st.sp_nonfin_seg[static_cast<size_t>(p)] &&
            static_cast<double>(path_lb_sq(p, st.sp_max_seg_len[static_cast<size_t>(p)] + 1e-3f)) > min_on) {
          continue;
        }
        double msq = INFINITY, pt = 0.0; int32_t pidx = 0; bool pseg = false;
        st.search_path_math(p, sx, sy, sp_xb, sp_yb, sp_vb, sp_ib, msq, pidx, pt, pseg);
        if (msq < min_all) min_all = msq;
        const double sq_v = sv ? msq : INFINITY;
        if (sq_v < min_on) { min_on = sq_v; bp_c = p; bseg_c = pidx; bt_c = pt; bseg_ok = pseg; }
      }
      // Certified exact skip of ALL off-route paths when on-route distance < 2.0 m (sq < 4.0)
      if (!(sv && min_on < 4.0 && !st.has_nan_path)) {
        for (int32_t p : st.off_route_paths) {
          double cur_bound = std::max(min_all, min_off);
          if (std::isfinite(cur_bound) && !st.sp_nonfin_seg[static_cast<size_t>(p)] &&
              static_cast<double>(path_lb_sq(p, st.sp_max_seg_len[static_cast<size_t>(p)] + 1e-3f)) > cur_bound) {
            continue;
          }
          double msq = INFINITY, pt = 0.0; int32_t pidx = 0; bool pseg = false;
          st.search_path_math(p, sx, sy, sp_xb, sp_yb, sp_vb, sp_ib, msq, pidx, pt, pseg);
          if (msq < min_all) min_all = msq;
          const double sq_v = sv ? msq : INFINITY;
          if (sq_v < min_off) min_off = sq_v;
        }
      }
      const double ww_d = std::sqrt(min_all);
      out.m[3] = (!std::isfinite(ww_d) || ww_d < 3.5) ? 0.0f : static_cast<float>(ww_d);
      const double d_on = std::sqrt(min_on), d_off = std::sqrt(min_off);
      const double off_val = ((d_on > 5.0) || ((d_on - d_off) > 2.0)) ? d_on : 0.0;
      out.m[5] = std::isfinite(off_val) ? static_cast<float>(off_val) : 0.0f;
      const double start_d = st.sp_start_d_f64[static_cast<size_t>(bp_c)];
      const double end_d = st.sp_end_d_f64[static_cast<size_t>(bp_c)];
      const int64_t prow = static_cast<int64_t>(bp_c) * L_pts;
      const int32_t i1 = std::min(bseg_c + 1, L_pts - 1);
      const double a0 = sp_ab[prow + bseg_c], a1 = sp_ab[prow + i1];
      const double curr_d = bseg_ok ? (a0 + bt_c * (a1 - a0)) : a0;
      const bool pv = std::isfinite(min_on);
      const double denom = end_d - start_d;
      const double prog = ((end_d == start_d) || (curr_d == end_d))
                              ? 1.0 : ((curr_d - start_d) / ((denom != 0.0) ? denom : 1.0));
      out.m[4] = pv ? static_cast<float>(prog) : 0.0f;
    } else {
      float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
      int32_t bp_c = 0, barg_c = 0;
      for (int32_t p : st.on_route_paths) {
        if (std::isfinite(min_on) && path_lb_sq(p, 0.0f) > min_on) continue;
        float msq = INFINITY; int32_t midx = INT32_MAX;
        st.search_path_discrete<true>(p, sx, sy, sp_xb, sp_yb, sp_vb, msq, midx);
        if (msq < min_all) min_all = msq;
        const float sq_v = sv ? msq : INFINITY;
        if (sq_v < min_on) { min_on = sq_v; bp_c = p; barg_c = (midx == INT32_MAX) ? 0 : midx; }
      }
      if (!(sv && min_on < 4.0f && !st.has_nan_path)) {
        for (int32_t p : st.off_route_paths) {
          float cur_bound = std::max(min_all, min_off);
          if (std::isfinite(cur_bound) && path_lb_sq(p, 0.0f) > cur_bound) continue;
          float msq = INFINITY; int32_t midx = INT32_MAX;
          st.search_path_discrete<true>(p, sx, sy, sp_xb, sp_yb, sp_vb, msq, midx);
          if (msq < min_all) min_all = msq;
          const float sq_v = sv ? msq : INFINITY;
          if (sq_v < min_off) min_off = sq_v;
        }
      }
      const float ww_d = std::sqrt(min_all);
      out.m[3] = (!std::isfinite(ww_d) || ww_d < 3.5f) ? 0.0f : ww_d;
      const float d_on = std::sqrt(min_on), d_off = std::sqrt(min_off);
      const float off_val = ((d_on > 5.0f) || ((d_on - d_off) > 2.0f)) ? d_on : 0.0f;
      out.m[5] = std::isfinite(off_val) ? off_val : 0.0f;
      const float start_d = st.sp_start_d[static_cast<size_t>(bp_c)];
      const float end_d = st.sp_end_d[static_cast<size_t>(bp_c)];
      const float curr_d = sp_ab[static_cast<int64_t>(bp_c) * L_pts + barg_c];
      const bool pv = std::isfinite(min_on);
      const float denom = end_d - start_d;
      const float prog = ((end_d == start_d) || (curr_d == end_d))
                             ? 1.0f : ((curr_d - start_d) / ((denom != 0.0f) ? denom : 1.0f));
      out.m[4] = pv ? prog : 0.0f;
    }
  }

  // Step projection for [13] progress_ratio_nuplan
  out.step_proj = st.eval_progress_proj(
      ex, ey, esv_raw, log_x + off_sdc_log, log_y + off_sdc_log, log_v + off_sdc_log, T, is_math);

  if (is_math && !st.has_sdc) {
    out.m[0] = 0.0f;
    out.m[1] = 0.0f;
    out.m[2] = 0.0f;
    out.m[3] = 0.0f;
    out.m[4] = 0.0f;
    out.m[5] = 0.0f;
    out.m[6] = 0.0f;
    out.m[7] = 5.0f;
    out.m[8] = 0.0f;
    out.m[9] = 0.0f;
    out.m[10] = 0.0f;
    out.m[11] = 0.0f;
    out.m[12] = 0.0f;
    out.step_proj = 0.0;
  }
}

/* ---------------- Exact VecFeaturesExtractor & StateWindow Extractors ---------------- */

struct ObsConfig {
  int32_t past_steps;
  int32_t num_closest_obj;
  int32_t rg_top_k;
  int32_t num_closest_tl;
  int32_t num_target_pts;
  int32_t points_gap;
  float max_meters;
  int64_t obj_feat_packed;
  int32_t rg_feat_packed;
  int32_t tl_feat_packed;
  int32_t has_path_target;
  int32_t obj_feat_dim;
  int32_t rg_feat_dim;
  int32_t tl_feat_dim;
  int32_t obs_dim;
};

static inline void extract_vec_obs_one(
    int32_t b, int32_t t_cur, int32_t t0,
    int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t N_tl,
    const float* sdc_buf_b,
    const float* log_x, const float* log_y,
    const float* log_vx, const float* log_vy, const float* log_yaw,
    const float* log_l, const float* log_w, const uint8_t* log_v,
    const int32_t* obj_types,
    const float* rg_x, const float* rg_y, const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const int32_t* rg_types, const uint8_t* rg_valid,
    const float* sp_x, const float* sp_y, const uint8_t* sp_valid, const uint8_t* sp_on_route,
    const float* tl_x, const float* tl_y, const int32_t* tl_state, const int32_t* tl_ids,
    const uint8_t* tl_valid,
    const VmaxScenarioGrid& grid, const VmaxScenarioStatic& st,
    const ObsConfig& cfg, bool is_math,
    float* out_obs_b,
    int32_t allow_inj = 1) {
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const float sdc_x = sdc_buf_b[0 * T + t_cur];
  const float sdc_y = sdc_buf_b[1 * T + t_cur];
  const float sdc_yaw = sdc_buf_b[4 * T + t_cur];
  const bool pose_valid = (sdc_buf_b[5 * T + t_cur] != 0.0f) && (!is_math || st.has_sdc != 0);
  const float pose_yaw = -sdc_yaw;
  const float pc = cos_exact_f32(pose_yaw);
  const float ps = sin_exact_f32(pose_yaw);
  const float ptx = -xla_fmaf(pc, sdc_x, -(ps * sdc_y));
  const float pty = -xla_fmaf(pc, sdc_y, ps * sdc_x);
  const double pc64 = std::cos(-static_cast<double>(sdc_yaw));
  const double ps64 = std::sin(-static_cast<double>(sdc_yaw));
  const double sx64 = static_cast<double>(sdc_x), sy64 = static_cast<double>(sdc_y);
  auto to_ego_xy = [&](float gx, float gy, float& lx, float& ly) {
    if (is_math) {
      const double dx = static_cast<double>(gx) - sx64;
      const double dy = static_cast<double>(gy) - sy64;
      lx = static_cast<float>(dx * pc64 - dy * ps64);
      ly = static_cast<float>(dx * ps64 + dy * pc64);
    } else {
      lx = xla_fmaf(gx, pc, gy * (-ps)) + ptx;
      ly = xla_fmaf(gx, ps, gy * pc) + pty;
    }
  };

  const int32_t H = cfg.past_steps;
  const int32_t raw_start = t_cur - H + 1;
  const int32_t start_t = clamp_i32((raw_start < 0) ? (raw_start + T) : raw_start, 0, T - H);
  const float inv_max_m = static_cast<float>(1.0 / static_cast<double>(cfg.max_meters));
  constexpr float kInvMaxSpd = static_cast<float>(1.0 / 30.0);

  const int32_t K_obj = cfg.num_closest_obj + 1;
  const int32_t off_obj = 0;
  const int32_t off_rg = K_obj * H * cfg.obj_feat_dim;
  const int32_t off_tl = off_rg + cfg.rg_top_k * cfg.rg_feat_dim;
  const int32_t off_pt = off_tl + cfg.num_closest_tl * H * cfg.tl_feat_dim;

  // 1) Objects (active-agent pruned fast path with exact fallback when < eff_ko finite!)
  if (cfg.obj_feat_dim > 0) {
    uint64_t okv[256];
    const int32_t n_lim = std::min(N, 256);
    const int32_t eff_ko = std::min(K_obj, n_lim);
    const int32_t t_last = start_t + H - 1;
    int32_t n_fin = 0;
    if (pose_valid) {
      if (st.has_sdc && st.sdc_idx < n_lim && (sdc_buf_b[5 * T + t_last] != 0.0f)) {
        float lx, ly;
        to_ego_xy(sdc_buf_b[0 * T + t_last], sdc_buf_b[1 * T + t_last], lx, ly);
        const float sq = xla_fmaf(lx, lx, ly * ly);
        if (std::isfinite(sq)) {
          okv[n_fin++] = (static_cast<uint64_t>(float_to_u32(sq)) << 32) | static_cast<uint32_t>(st.sdc_idx);
        }
      }
      for (int32_t j : st.active_others) {
        if (j >= n_lim) continue;
        const int64_t jbase = (b_obj + j) * T;
        const int64_t joff = jbase + t_last;
        if (!non_sdc_valid_cpu(log_v, jbase, t0, t_last, allow_inj)) continue;
        float lx, ly;
        to_ego_xy(log_x[joff], log_y[joff], lx, ly);
        const float sq = xla_fmaf(lx, lx, ly * ly);
        if (std::isfinite(sq)) {
          okv[n_fin++] = (static_cast<uint64_t>(float_to_u32(sq)) << 32) | static_cast<uint32_t>(j);
        }
      }
    }
    if (n_fin >= eff_ko) {
      if (eff_ko < n_fin) std::partial_sort(okv, okv + eff_ko, okv + n_fin);
      else std::sort(okv, okv + n_fin);
    } else {
      for (int32_t j = 0; j < n_lim; ++j) {
        const bool is_ctrl = (st.has_sdc != 0) && (j == st.sdc_idx);
        const int64_t jbase = (b_obj + j) * T;
        const int64_t joff = jbase + t_last;
        const bool v = (is_ctrl
            ? (sdc_buf_b[5 * T + t_last] != 0.0f)
            : non_sdc_valid_cpu(log_v, jbase, t0, t_last, allow_inj)) && pose_valid;
        uint32_t k = kInfKey;
        if (v) {
          const float gx = is_ctrl ? sdc_buf_b[0 * T + t_last] : log_x[joff];
          const float gy = is_ctrl ? sdc_buf_b[1 * T + t_last] : log_y[joff];
          float lx, ly;
          to_ego_xy(gx, gy, lx, ly);
          const float sq = xla_fmaf(lx, lx, ly * ly);
          k = std::isnan(sq) ? 0xFFFFFFFFu : float_to_u32(sq);
        }
        okv[j] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(j);
      }
      if (eff_ko < n_lim) std::partial_sort(okv, okv + eff_ko, okv + n_lim);
      else std::sort(okv, okv + n_lim);
    }

    for (int32_t m = 0; m < eff_ko; ++m) {
      const int32_t j = static_cast<int32_t>(okv[m] & 0xFFFFFFFFULL);
      const bool is_ctrl = (st.has_sdc != 0) && (j == st.sdc_idx);
      for (int32_t h = 0; h < H; ++h) {
        const int32_t ts = start_t + h;
        const int32_t tdim = (ts <= t0) ? ts : t0;
        const int64_t jbase = (b_obj + j) * T;
        const int64_t joff = jbase + ts;
        const int64_t jdim = jbase + tdim;
        const float gx = is_ctrl ? sdc_buf_b[0 * T + ts] : log_x[joff];
        const float gy = is_ctrl ? sdc_buf_b[1 * T + ts] : log_y[joff];
        const float gvx = is_ctrl ? sdc_buf_b[2 * T + ts] : log_vx[joff];
        const float gvy = is_ctrl ? sdc_buf_b[3 * T + ts] : log_vy[joff];
        const float gyaw = is_ctrl ? sdc_buf_b[4 * T + ts] : log_yaw[joff];
        const bool gv = (is_ctrl
            ? (sdc_buf_b[5 * T + ts] != 0.0f)
            : non_sdc_valid_cpu(log_v, jbase, t0, ts, allow_inj)) && pose_valid;
        float lx, ly;
        to_ego_xy(gx, gy, lx, ly);
        const float lvx = xla_fmaf(gvx, pc, gvy * (-ps));
        const float lvy = xla_fmaf(gvx, ps, gvy * pc);

        float* dst = out_obs_b + off_obj + (m * H + h) * cfg.obj_feat_dim;
        int64_t fpack = cfg.obj_feat_packed;
        int32_t c = 0;
        while (fpack != 0) {
          const int32_t fc = static_cast<int32_t>(fpack & 0xF);
          fpack >>= 4;
          if (fc == 1) {
            dst[c++] = clamp_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
            dst[c++] = clamp_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          } else if (fc == 2) {
            const float vmin = is_math ? -30.0f : 0.0f;
            dst[c++] = clamp_nan_f32(lvx, vmin, 30.0f) * kInvMaxSpd;
            dst[c++] = clamp_nan_f32(lvy, vmin, 30.0f) * kInvMaxSpd;
          } else if (fc == 3) {
            dst[c++] = gyaw + pose_yaw;
          } else if (fc == 4) {
            dst[c++] = log_l[jdim] * inv_max_m;
          } else if (fc == 5) {
            dst[c++] = log_w[jdim] * inv_max_m;
          } else if (fc == 6) {
            int32_t ot = obj_types[b_obj + j];
            if (ot < 0) ot += 5;
            ot = clamp_i32(ot, 0, 4);
            dst[c++] = (ot == 1) ? 1.0f : 0.0f;
            dst[c++] = (ot == 2) ? 1.0f : 0.0f;
            dst[c++] = (ot == 3) ? 1.0f : 0.0f;
            dst[c++] = (ot == 4) ? 1.0f : 0.0f;
          } else if (fc == 7) {
            dst[c++] = gv ? 1.0f : 0.0f;
          }
        }
      }
    }
  }

  // 2) Roadgraph top-K <= 256
  if (cfg.rg_feat_dim > 0 && cfg.rg_top_k > 0) {
    const int32_t K = std::min(cfg.rg_top_k, 256);
    int32_t orig_sorted[256];
    grid.query_rg_topk_sorted_orig(
        sdc_x, sdc_y, K, P, rg_x + base_p, rg_y + base_p, rg_valid + base_p, orig_sorted);

    float s_lx[256], s_ly[256];
    uint8_t s_gv[256];
    uint64_t lkv[256];
    for (int32_t i = 0; i < K; ++i) {
      const int32_t pi = orig_sorted[i];
      const bool pi_ok = (pi >= 0 && pi < P);
      const bool gv = pi_ok && (rg_valid[base_p + pi] != 0) && pose_valid;
      const float gx = pi_ok ? rg_x[base_p + pi] : 0.0f;
      const float gy = pi_ok ? rg_y[base_p + pi] : 0.0f;
      float lx, ly;
      to_ego_xy(gx, gy, lx, ly);
      s_lx[i] = lx; s_ly[i] = ly; s_gv[i] = gv ? 1u : 0u;
      uint32_t lk = kInfKey;
      if (gv) {
        const float lsq = xla_fmaf(lx, lx, ly * ly);
        lk = std::isnan(lsq) ? 0xFFFFFFFFu : float_to_u32(lsq);
      }
      lkv[i] = (static_cast<uint64_t>(lk) << 32) | static_cast<uint32_t>(i);
    }
    std::sort(lkv, lkv + K);

    for (int32_t i = 0; i < K; ++i) {
      const int32_t ord = static_cast<int32_t>(lkv[i] & 0xFFFFFFFFULL);
      const int32_t pi = orig_sorted[ord];
      const bool pi_ok = (pi >= 0 && pi < P);
      const float lx = s_lx[ord], ly = s_ly[ord];
      const bool gv = (s_gv[ord] != 0u);
      float* dst = out_obs_b + off_rg + i * cfg.rg_feat_dim;
      int32_t fpack = cfg.rg_feat_packed;
      int32_t c = 0;
      while (fpack != 0) {
        const int32_t fc = fpack & 0xF;
        fpack >>= 4;
        if (fc == 1) {
          dst[c++] = clamp_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          dst[c++] = clamp_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
        } else if (fc == 2) {
          const float rdx = pi_ok ? rg_dx[base_p + pi] : 0.0f;
          const float rdy = pi_ok ? rg_dy[base_p + pi] : 0.0f;
          dst[c++] = xla_fmaf(rdx, pc, rdy * (-ps));
          dst[c++] = xla_fmaf(rdx, ps, rdy * pc);
        } else if (fc == 3) {
          int32_t rt = pi_ok ? rg_types[base_p + pi] : 0;
          int32_t mapped;
          if (is_math) {
            if (rt < 0) rt += 21;
            rt = clamp_i32(rt, 0, 20);
            mapped = static_cast<int32_t>(kRgTypeMapMath[rt]);
          } else {
            if (rt < 0) rt += 20;
            rt = clamp_i32(rt, 0, 19);
            mapped = static_cast<int32_t>(kRgTypeMap[rt]);
          }
          for (int col = 1; col <= 8; ++col) dst[c++] = (mapped == col) ? 1.0f : 0.0f;
        } else if (fc == 4) {
          dst[c++] = pi_ok ? static_cast<float>(rg_ids[base_p + pi]) : 0.0f;
        } else if (fc == 5) {
          dst[c++] = gv ? 1.0f : 0.0f;
        }
      }
    }
  }

  // 3) Traffic lights
  if (cfg.tl_feat_dim > 0 && cfg.num_closest_tl > 0) {
    const int64_t b_tl = static_cast<int64_t>(b) * N_tl;
    const int32_t t_last = start_t + H - 1;
    const int32_t tl_lim = std::min(N_tl, 256);
    uint64_t tkv[256];
    for (int32_t j = 0; j < tl_lim; ++j) {
      const int64_t toff = (b_tl + j) * T + t_last;
      const bool v = (tl_valid[toff] != 0) && pose_valid;
      uint32_t k = kInfKey;
      if (v) {
        float lx, ly;
        to_ego_xy(tl_x[toff], tl_y[toff], lx, ly);
        const float sq = xla_fmaf(lx, lx, ly * ly);
        k = std::isnan(sq) ? 0xFFFFFFFFu : float_to_u32(sq);
      }
      tkv[j] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(j);
    }
    const int32_t eff_ktl = std::min(cfg.num_closest_tl, tl_lim);
    if (eff_ktl < tl_lim) std::partial_sort(tkv, tkv + eff_ktl, tkv + tl_lim);
    else std::sort(tkv, tkv + tl_lim);

    for (int32_t m = 0; m < eff_ktl; ++m) {
      const int32_t j = static_cast<int32_t>(tkv[m] & 0xFFFFFFFFULL);
      for (int32_t h = 0; h < H; ++h) {
        const int64_t toff = (b_tl + j) * T + (start_t + h);
        float lx, ly;
        to_ego_xy(tl_x[toff], tl_y[toff], lx, ly);
        const bool gv = (tl_valid[toff] != 0) && pose_valid;
        float* dst = out_obs_b + off_tl + (m * H + h) * cfg.tl_feat_dim;
        int32_t fpack = cfg.tl_feat_packed;
        int32_t c = 0;
        while (fpack != 0) {
          const int32_t fc = fpack & 0xF;
          fpack >>= 4;
          if (fc == 1) {
            dst[c++] = clamp_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
            dst[c++] = clamp_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          } else if (fc == 2) {
            int32_t tst = tl_state[toff];
            if (tst < 0) tst += 9;
            tst = clamp_i32(tst, 0, 8);
            for (int col = 1; col <= 8; ++col) dst[c++] = (tst == col) ? 1.0f : 0.0f;
          } else if (fc == 3) {
            dst[c++] = static_cast<float>(tl_ids[toff]);
          } else if (fc == 4) {
            dst[c++] = gv ? 1.0f : 0.0f;
          }
        }
      }
    }
  }

  // 4) Path target features (iterates ONLY st.on_route_paths!)
  if (cfg.has_path_target && cfg.num_target_pts > 0) {
    constexpr int32_t kNumPtsFilter = 299;
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M_paths;
    const float* sp_xb = sp_x + sp_base;
    const float* sp_yb = sp_y + sp_base;
    const uint8_t* sp_vb = sp_valid + sp_base;

    int32_t best_p = 0, best_near = 0;
    int32_t best_c = (pose_valid && M_paths > 0 && onr_b[0]) ? -1 : 0;
    if (pose_valid) {
      for (int32_t p : st.on_route_paths) {
        int32_t near_i = 0, vcnt = 0;
        const int64_t prow = static_cast<int64_t>(p) * L_pts;
        if (kNumPtsFilter < L_pts) {
          float bd = INFINITY; int32_t bi = INT32_MAX;
          st.search_path_discrete<false>(p, sdc_x, sdc_y, sp_xb, sp_yb, sp_vb, bd, bi);
          near_i = (bi == INT32_MAX) ? 0 : bi;
          int32_t k = 0;
          const int32_t rem_in = std::max(0, std::min(kNumPtsFilter, L_pts - (near_i + 1)));
#if VM_CPU_HAVE_X86_SIMD
          if (g_has_avx2) {
            const uint8_t* pstart = sp_vb + prow + near_i + 1;
            for (; k + 32 <= rem_in; k += 32) {
              vcnt += __builtin_popcount(avx2_nonzero_mask32(pstart + k));
            }
          }
#endif
          for (; k < rem_in; ++k) {
            if (sp_vb[prow + near_i + 1 + k]) vcnt++;
          }
          if (!is_math && rem_in < kNumPtsFilter) {
            vcnt += (kNumPtsFilter - rem_in);
          }
        } else {
          for (int32_t k = 0; k < L_pts; ++k) if (sp_vb[prow + k]) vcnt++;
        }
        if (vcnt > best_c) { best_c = vcnt; best_p = p; best_near = near_i; }
      }
    }
    const int64_t prow = static_cast<int64_t>(best_p) * L_pts;
    const bool best_onr = (onr_b[best_p] != 0) && pose_valid;
    for (int32_t k = 0; k < cfg.num_target_pts; ++k) {
      const int32_t sample_off = cfg.points_gap * (k + 1);
      float gx = 0.0f, gy = 0.0f;
      bool gv = false;
      if (kNumPtsFilter < L_pts) {
        const int32_t gi = best_near + 1 + sample_off;
        if (gi >= 0 && gi < L_pts) {
          gx = sp_xb[prow + gi]; gy = sp_yb[prow + gi]; gv = (sp_vb[prow + gi] != 0);
        } else {
          gx = -1.0f; gy = -1.0f; gv = !is_math;
        }
      } else if (sample_off >= 0 && sample_off < L_pts) {
        gx = sp_xb[prow + sample_off]; gy = sp_yb[prow + sample_off]; gv = (sp_vb[prow + sample_off] != 0);
      }
      const bool keep = best_onr && gv;
      float lx = 0.0f, ly = 0.0f;
      if (keep) to_ego_xy(gx, gy, lx, ly);
      out_obs_b[off_pt + k * 2 + 0] = clamp_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
      out_obs_b[off_pt + k * 2 + 1] = clamp_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
    }
  }
}

static inline void extract_state_window_one(
    int32_t b, int32_t t_cur, int32_t t0, int32_t N, int32_t T, int32_t H,
    int32_t sdc_idx, int32_t has_sdc,
    const float* sdc_buf_b,
    const float* log_x, const float* log_y, const float* log_vx, const float* log_vy,
    const float* log_yaw, const float* log_l, const float* log_w, const uint8_t* log_v,
    float* out_vals_b, uint8_t* out_valid_b, int32_t* out_start_b,
    int32_t allow_inj = 1) {
  const int32_t start_t = clamp_i32(t_cur - H + 1, 0, T - H);
  *out_start_b = start_t;
  const int64_t b_nt = static_cast<int64_t>(b) * N * T;
  const int64_t nh = static_cast<int64_t>(N) * H;

  if (start_t + H - 1 <= t_cur) {
    const size_t h_fb = static_cast<size_t>(H) * sizeof(float);
    const size_t h_bb = static_cast<size_t>(H);
    const float* log_chs[5] = {log_x, log_y, log_yaw, log_vx, log_vy};
    const int sdc_ch[5] = {0, 1, 4, 2, 3};
    for (int ch = 0; ch < 5; ++ch) {
      const float* sb = log_chs[ch] + b_nt + start_t;
      float* db = out_vals_b + static_cast<int64_t>(ch) * nh;
#if VM_CPU_HAVE_X86_SIMD
      if (H == 11 && g_has_avx2) {
        avx2_copy_rows_h11_f32(db, sb, N, T);
      } else
#endif
      {
        for (int32_t n = 0; n < N; ++n) {
          std::memcpy(db + static_cast<int64_t>(n) * H, sb + static_cast<int64_t>(n) * T, h_fb);
        }
      }
      if (has_sdc) {
        std::memcpy(db + static_cast<int64_t>(sdc_idx) * H, sdc_buf_b + sdc_ch[ch] * T + start_t, h_fb);
      }
    }
    const float* dim_chs[2] = {log_l, log_w};
    for (int dc = 0; dc < 2; ++dc) {
      const float* sb = dim_chs[dc] + b_nt;
      float* db = out_vals_b + static_cast<int64_t>(5 + dc) * nh;
      if (start_t >= t0) {
#if VM_CPU_HAVE_X86_SIMD
        if (H == 11 && g_has_avx2) {
          avx2_fill_rows_h11_f32(db, sb, N, T, t0);
        } else
#endif
        {
          for (int32_t n = 0; n < N; ++n) {
            float v = sb[static_cast<int64_t>(n) * T + t0];
            float* dr = db + static_cast<int64_t>(n) * H;
            for (int32_t h = 0; h < H; ++h) dr[h] = v;
          }
        }
      } else {
        int32_t n_pre = std::min(H, t0 - start_t + 1);
        for (int32_t n = 0; n < N; ++n) {
          const float* sr = sb + static_cast<int64_t>(n) * T;
          float* dr = db + static_cast<int64_t>(n) * H;
          std::memcpy(dr, sr + start_t, static_cast<size_t>(n_pre) * sizeof(float));
          if (n_pre < H) {
            float v = sr[t0];
            for (int32_t h = n_pre; h < H; ++h) dr[h] = v;
          }
        }
      }
    }
    const uint8_t* lvb = log_v + b_nt + start_t;
    if (!allow_inj && start_t + H - 1 > t0) {
      for (int32_t n = 0; n < N; ++n) {
        const int64_t row = b_nt + static_cast<int64_t>(n) * T;
        uint8_t* dr = out_valid_b + static_cast<int64_t>(n) * H;
        for (int32_t h = 0; h < H; ++h) {
          dr[h] = non_sdc_valid_cpu(log_v, row, t0, start_t + h, allow_inj) ? 1u : 0u;
        }
      }
    } else if (H == 11) {
      for (int32_t n = 0; n < N; ++n) {
        const uint8_t* s = lvb + static_cast<int64_t>(n) * T;
        uint8_t* dr = out_valid_b + static_cast<int64_t>(n) * 11;
        uint64_t v8; uint32_t v4;
        std::memcpy(&v8, s, 8);
        std::memcpy(&v4, s + 7, 4);
        std::memcpy(dr, &v8, 8);
        std::memcpy(dr + 7, &v4, 4);
      }
    } else {
      for (int32_t n = 0; n < N; ++n) {
        std::memcpy(out_valid_b + static_cast<int64_t>(n) * H, lvb + static_cast<int64_t>(n) * T, h_bb);
      }
    }
    if (has_sdc) {
      uint8_t* dr = out_valid_b + static_cast<int64_t>(sdc_idx) * H;
      for (int32_t h = 0; h < H; ++h) dr[h] = (sdc_buf_b[5 * T + start_t + h] != 0.0f) ? 1u : 0u;
    }
    return;
  }

  for (int32_t n = 0; n < N; ++n) {
    const bool is_ctrl = (has_sdc != 0) && (n == sdc_idx);
    const int64_t row = b_nt + static_cast<int64_t>(n) * T;
    for (int32_t h = 0; h < H; ++h) {
      const int32_t ts = start_t + h;
      const int64_t di = static_cast<int64_t>(n) * H + h;
      if (ts > t_cur) {
        for (int ch = 0; ch < 7; ++ch) out_vals_b[ch * nh + di] = -1.0f;
        out_valid_b[di] = 0u;
      } else {
        const int32_t td = (ts <= t0) ? ts : t0;
        out_vals_b[0 * nh + di] = is_ctrl ? sdc_buf_b[0 * T + ts] : log_x[row + ts];
        out_vals_b[1 * nh + di] = is_ctrl ? sdc_buf_b[1 * T + ts] : log_y[row + ts];
        out_vals_b[2 * nh + di] = is_ctrl ? sdc_buf_b[4 * T + ts] : log_yaw[row + ts];
        out_vals_b[3 * nh + di] = is_ctrl ? sdc_buf_b[2 * T + ts] : log_vx[row + ts];
        out_vals_b[4 * nh + di] = is_ctrl ? sdc_buf_b[3 * T + ts] : log_vy[row + ts];
        out_vals_b[5 * nh + di] = log_l[row + td];
        out_vals_b[6 * nh + di] = log_w[row + td];
        out_valid_b[di] = is_ctrl
            ? ((sdc_buf_b[5 * T + ts] != 0.0f) ? 1u : 0u)
            : (non_sdc_valid_cpu(log_v, row, t0, ts, allow_inj) ? 1u : 0u);
      }
    }
  }
}

/* ---------------- Stateful VmaxCpuSession (Custom / External Models) ---------------- */

struct VmaxCpuSessionData {
  Py_buffer log_b[9];  // x,y,z,vx,vy,yaw,l,w,v
  Py_buffer is_sdc_b;
  Py_buffer obj_types_b;
  Py_buffer rg_b[8];   // x,y,z,dx,dy,ids,types,valid
  Py_buffer sp_b[6];   // x,y,arc,ids,valid,on_route
  Py_buffer tl_b[5];   // x,y,state,lane_ids,valid
  bool pinned = false;

  int32_t B = 0, N = 0, T = 0, P = 0, M_paths = 0, L_pts = 0, N_tl = 0;
  int32_t init_steps = 11, num_steps = 80, step_idx = 0;
  int32_t dyn_mode = 0, obs_mode = 0, win_steps = 11;
  int32_t term_mask = 0, norm_act = 0, allow_inj = 1, math_exact = 0;
  float dt = 0.1f, dt2 = 0.01f, max_acc = 6.0f, max_steer = 0.3f;
  double dt_d = 0.1, max_acc_d = 6.0, max_steer_d = 0.3;
  ObsConfig obs_cfg{};

  std::vector<VmaxScenarioGrid> grids;
  std::vector<VmaxScenarioStatic> statics;
  std::vector<float> sdc_buf;       // [B, 6, T]
  std::vector<float> sdc_cs32;      // [B, 2, T] cached cos/sin(yaw) in float32
  std::vector<double> sdc_cs64;     // [B, 2, T] cached cos/sin(yaw) in float64 (math_exact)
  std::vector<double> sdc_cur_f64;  // [B, 5] persistent FP64 state for math_exact
  std::vector<double> prog_max;     // [B]
  std::vector<int32_t> prev_rl;     // [B]
  std::vector<uint8_t> done_buf;    // [B]
  std::vector<int32_t> steps_buf;   // [B]
  std::vector<uint8_t> prev_done_snap;   // [B] persistent scratch (zero per-step alloc)
  std::vector<int32_t> prev_steps_snap;  // [B]
  std::vector<float> ep_metrics;    // [14, B, num_steps]
  // Cached previous outputs for exact freeze on early-terminated scenarios
  std::vector<float> last_obs;
  std::vector<float> last_win_vals;
  std::vector<uint8_t> last_win_valid;
  std::vector<int32_t> last_win_start;

  void release_buffers() {
    if (!pinned) return;
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&log_b[i]);
    PyBuffer_Release(&is_sdc_b);
    PyBuffer_Release(&obj_types_b);
    for (int i = 0; i < 8; ++i) PyBuffer_Release(&rg_b[i]);
    for (int i = 0; i < 6; ++i) PyBuffer_Release(&sp_b[i]);
    for (int i = 0; i < 5; ++i) PyBuffer_Release(&tl_b[i]);
    pinned = false;
  }
};

struct VmaxCpuSessionObject {
  PyObject_HEAD
  VmaxCpuSessionData* data;
};

static bool get_buf_seq(PyObject* seq_obj, int expected, Py_buffer* out, bool writable) {
  PyObject* seq = PySequence_Fast(seq_obj, "expected buffer sequence");
  if (!seq) return false;
  if (PySequence_Fast_GET_SIZE(seq) != expected) {
    Py_DECREF(seq);
    PyErr_Format(PyExc_ValueError, "Expected %d buffers", expected);
    return false;
  }
  int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
  for (int i = 0; i < expected; ++i) {
    if (PyObject_GetBuffer(PySequence_Fast_GET_ITEM(seq, i), &out[i], flags) != 0) {
      for (int j = 0; j < i; ++j) PyBuffer_Release(&out[j]);
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

static bool get_opt_buf_seq(PyObject* seq_obj, int expected, Py_buffer* out, bool* has_out) {
  PyObject* seq = PySequence_Fast(seq_obj, "expected optional buffer sequence");
  if (!seq) return false;
  if (PySequence_Fast_GET_SIZE(seq) != expected) {
    Py_DECREF(seq);
    PyErr_Format(PyExc_ValueError, "Expected %d buffers", expected);
    return false;
  }
  for (int i = 0; i < expected; ++i) {
    PyObject* it = PySequence_Fast_GET_ITEM(seq, i);
    if (it == Py_None) { has_out[i] = false; continue; }
    if (PyObject_GetBuffer(it, &out[i], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
      for (int j = 0; j < i; ++j) if (has_out[j]) PyBuffer_Release(&out[j]);
      Py_DECREF(seq);
      return false;
    }
    has_out[i] = true;
  }
  Py_DECREF(seq);
  return true;
}

static void VmaxCpuSession_dealloc(VmaxCpuSessionObject* self) {
  if (self->data) {
    self->data->release_buffers();
    delete self->data;
    self->data = nullptr;
  }
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int VmaxCpuSession_init(VmaxCpuSessionObject* self, PyObject* Py_UNUSED(a), PyObject* Py_UNUSED(k)) {
  self->data = new VmaxCpuSessionData();
  return 0;
}

static PyObject* VmaxCpuSession_reset(VmaxCpuSessionObject* self, PyObject* args) {
  PyObject *log_seq, *is_sdc_o, *obj_types_o, *rg_seq, *sp_seq, *tl_seq;
  PyObject *obs_cfg_o, *out_seq;
  int B, N, T, P, M_paths, L_pts, N_tl;
  int init_steps, num_steps, dyn_mode, obs_mode, win_steps, term_mask, norm_act, allow_inj, math_exact;
  double dt_d, max_acc_d, max_steer_d;
  if (!PyArg_ParseTuple(
          args, "OOOOOOiiiiiiiiiiiiiiiidddOO",
          &log_seq, &is_sdc_o, &obj_types_o, &rg_seq, &sp_seq, &tl_seq,
          &B, &N, &T, &P, &M_paths, &L_pts, &N_tl,
          &init_steps, &num_steps, &dyn_mode, &obs_mode, &win_steps,
          &term_mask, &norm_act, &allow_inj, &math_exact,
          &dt_d, &max_acc_d, &max_steer_d,
          &obs_cfg_o, &out_seq)) {
    return nullptr;
  }

  VmaxCpuSessionData* d = self->data;
  d->release_buffers();

  ObsConfig cfg{};
  if (obs_mode == 1) {
    long long obj_p = 0;
    if (!PyArg_ParseTuple(
            obs_cfg_o, "iiiiiifLiiiiiii",
            &cfg.past_steps, &cfg.num_closest_obj, &cfg.rg_top_k, &cfg.num_closest_tl,
            &cfg.num_target_pts, &cfg.points_gap, &cfg.max_meters,
            &obj_p, &cfg.rg_feat_packed, &cfg.tl_feat_packed, &cfg.has_path_target,
            &cfg.obj_feat_dim, &cfg.rg_feat_dim, &cfg.tl_feat_dim, &cfg.obs_dim)) {
      return nullptr;
    }
    cfg.obj_feat_packed = static_cast<int64_t>(obj_p);
  }

  if (!get_buf_seq(log_seq, 9, d->log_b, false)) return nullptr;
  if (PyObject_GetBuffer(is_sdc_o, &d->is_sdc_b, PyBUF_C_CONTIGUOUS) != 0) {
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&d->log_b[i]);
    return nullptr;
  }
  if (PyObject_GetBuffer(obj_types_o, &d->obj_types_b, PyBUF_C_CONTIGUOUS) != 0) {
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&d->log_b[i]);
    PyBuffer_Release(&d->is_sdc_b);
    return nullptr;
  }
  if (!get_buf_seq(rg_seq, 8, d->rg_b, false)) {
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&d->log_b[i]);
    PyBuffer_Release(&d->is_sdc_b); PyBuffer_Release(&d->obj_types_b);
    return nullptr;
  }
  if (!get_buf_seq(sp_seq, 6, d->sp_b, false)) {
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&d->log_b[i]);
    PyBuffer_Release(&d->is_sdc_b); PyBuffer_Release(&d->obj_types_b);
    for (int i = 0; i < 8; ++i) PyBuffer_Release(&d->rg_b[i]);
    return nullptr;
  }
  if (!get_buf_seq(tl_seq, 5, d->tl_b, false)) {
    for (int i = 0; i < 9; ++i) PyBuffer_Release(&d->log_b[i]);
    PyBuffer_Release(&d->is_sdc_b); PyBuffer_Release(&d->obj_types_b);
    for (int i = 0; i < 8; ++i) PyBuffer_Release(&d->rg_b[i]);
    for (int i = 0; i < 6; ++i) PyBuffer_Release(&d->sp_b[i]);
    return nullptr;
  }
  d->pinned = true;

  Py_buffer out_b[7];
  bool has_out[7] = {false};
  if (!get_opt_buf_seq(out_seq, 7, out_b, has_out)) {
    d->release_buffers();
    return nullptr;
  }

  d->B = B; d->N = N; d->T = T; d->P = P; d->M_paths = M_paths; d->L_pts = L_pts; d->N_tl = N_tl;
  d->init_steps = init_steps; d->num_steps = num_steps; d->step_idx = 0;
  d->dyn_mode = dyn_mode; d->obs_mode = obs_mode; d->win_steps = win_steps;
  d->term_mask = term_mask; d->norm_act = norm_act; d->allow_inj = allow_inj; d->math_exact = math_exact;
  d->dt_d = dt_d; d->max_acc_d = max_acc_d; d->max_steer_d = max_steer_d;
  d->dt = static_cast<float>(dt_d);
  d->dt2 = static_cast<float>(dt_d * dt_d);
  d->max_acc = static_cast<float>(max_acc_d);
  d->max_steer = static_cast<float>(max_steer_d);
  d->obs_cfg = cfg;

  d->grids.resize(static_cast<size_t>(B));
  d->statics.resize(static_cast<size_t>(B));
  d->sdc_buf.resize(static_cast<size_t>(B) * 6 * T);
  d->sdc_cs32.resize(static_cast<size_t>(B) * 2 * T);
  if (math_exact) d->sdc_cs64.resize(static_cast<size_t>(B) * 2 * T);
  else d->sdc_cs64.clear();
  d->sdc_cur_f64.assign(static_cast<size_t>(B) * 5, 0.0);
  d->prog_max.assign(static_cast<size_t>(B), 0.0);
  d->prev_rl.assign(static_cast<size_t>(B), 0);
  d->done_buf.assign(static_cast<size_t>(B), 0u);
  d->steps_buf.assign(static_cast<size_t>(B), 0);
  d->prev_done_snap.resize(static_cast<size_t>(B));
  d->prev_steps_snap.resize(static_cast<size_t>(B));
  d->ep_metrics.resize(static_cast<size_t>(14) * B * num_steps);
  if (obs_mode == 1) d->last_obs.resize(static_cast<size_t>(B) * cfg.obs_dim);
  else d->last_obs.clear();
  d->last_win_vals.clear(); d->last_win_valid.clear(); d->last_win_start.clear();

  std::atomic<int> any_multi{0};
  Py_BEGIN_ALLOW_THREADS
  struct RstCtx {
    VmaxCpuSessionData* d;
    Py_buffer* out_b;
    const bool* has_out;
    std::atomic<int>* any_multi;
  } ctx{d, out_b, has_out, &any_multi};

  g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
    auto* c = static_cast<RstCtx*>(raw);
    auto* d = c->d;
    const int32_t N = d->N, T = d->T, P = d->P, M = d->M_paths, L = d->L_pts, N_tl = d->N_tl;
    const int32_t t0 = clamp_i32(d->init_steps - 1, 0, T - 1);
    const bool is_math = (d->math_exact != 0);
    const bool need_other = (d->obs_mode == 1);

    const float* lx = static_cast<const float*>(d->log_b[0].buf);
    const float* ly = static_cast<const float*>(d->log_b[1].buf);
    const float* lvx = static_cast<const float*>(d->log_b[3].buf);
    const float* lvy = static_cast<const float*>(d->log_b[4].buf);
    const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
    const float* ll = static_cast<const float*>(d->log_b[6].buf);
    const float* lw = static_cast<const float*>(d->log_b[7].buf);
    const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[8].buf);
    const uint8_t* is_sdc = static_cast<const uint8_t*>(d->is_sdc_b.buf);
    const int32_t* obj_types = static_cast<const int32_t*>(d->obj_types_b.buf);
    const float* rg_x = static_cast<const float*>(d->rg_b[0].buf);
    const float* rg_y = static_cast<const float*>(d->rg_b[1].buf);
    const float* rg_z = static_cast<const float*>(d->rg_b[2].buf);
    const float* rg_dx = static_cast<const float*>(d->rg_b[3].buf);
    const float* rg_dy = static_cast<const float*>(d->rg_b[4].buf);
    const int32_t* rg_ids = static_cast<const int32_t*>(d->rg_b[5].buf);
    const int32_t* rg_types = static_cast<const int32_t*>(d->rg_b[6].buf);
    const uint8_t* rg_valid = static_cast<const uint8_t*>(d->rg_b[7].buf);
    const float* sp_x = static_cast<const float*>(d->sp_b[0].buf);
    const float* sp_y = static_cast<const float*>(d->sp_b[1].buf);
    const float* sp_arc = static_cast<const float*>(d->sp_b[2].buf);
    const int32_t* sp_ids = static_cast<const int32_t*>(d->sp_b[3].buf);
    const uint8_t* sp_valid = static_cast<const uint8_t*>(d->sp_b[4].buf);
    const uint8_t* sp_onr = static_cast<const uint8_t*>(d->sp_b[5].buf);
    const float* tl_x = static_cast<const float*>(d->tl_b[0].buf);
    const float* tl_y = static_cast<const float*>(d->tl_b[1].buf);
    const int32_t* tl_st = static_cast<const int32_t*>(d->tl_b[2].buf);
    const int32_t* tl_ids = static_cast<const int32_t*>(d->tl_b[3].buf);
    const uint8_t* tl_v = static_cast<const uint8_t*>(d->tl_b[4].buf);

    for (int b = b0; b < b1; ++b) {
      const int32_t ns_ep = d->num_steps;
      for (int m = 0; m < 14; ++m) {
        float* ep_row = d->ep_metrics.data() + (static_cast<int64_t>(m) * d->B + b) * ns_ep;
        std::fill_n(ep_row, ns_ep, -2.0f);
      }
      auto& st = d->statics[static_cast<size_t>(b)];
      if (!st.build(b, N, T, M, L, d->init_steps, lx, ly, lvx, lvy, lv, is_sdc,
                    sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr, need_other, is_math)) {
        c->any_multi->store(1, std::memory_order_relaxed);
        continue;
      }
      const int64_t off_sdc = (static_cast<int64_t>(b) * N + st.sdc_idx) * T;
      float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
      float* cs32 = d->sdc_cs32.data() + static_cast<int64_t>(b) * 2 * T;
      double* cs64 = is_math ? (d->sdc_cs64.data() + static_cast<int64_t>(b) * 2 * T) : nullptr;
      for (int32_t t = 0; t < T; ++t) {
        if (t <= t0) {
          sb[0 * T + t] = lx[off_sdc + t]; sb[1 * T + t] = ly[off_sdc + t];
          sb[2 * T + t] = lvx[off_sdc + t]; sb[3 * T + t] = lvy[off_sdc + t];
          const float yt = lyaw[off_sdc + t];
          sb[4 * T + t] = yt; sb[5 * T + t] = lv[off_sdc + t] ? 1.0f : 0.0f;
          const double ct = std::cos(static_cast<double>(yt));
          const double st_v = std::sin(static_cast<double>(yt));
          cs32[0 * T + t] = static_cast<float>(ct);
          cs32[1 * T + t] = static_cast<float>(st_v);
          if (cs64) { cs64[0 * T + t] = ct; cs64[1 * T + t] = st_v; }
        } else {
          sb[0 * T + t] = -1.0f; sb[1 * T + t] = -1.0f; sb[2 * T + t] = -1.0f;
          sb[3 * T + t] = -1.0f; sb[4 * T + t] = -1.0f; sb[5 * T + t] = 0.0f;
          cs32[0 * T + t] = 0.5403023f; cs32[1 * T + t] = -0.8414710f;
          if (cs64) { cs64[0 * T + t] = std::cos(-1.0); cs64[1 * T + t] = std::sin(-1.0); }
        }
      }
      double* s64 = d->sdc_cur_f64.data() + static_cast<size_t>(b) * 5;
      s64[0] = sb[0 * T + t0]; s64[1] = sb[1 * T + t0];
      s64[2] = sb[2 * T + t0]; s64[3] = sb[3 * T + t0]; s64[4] = sb[4 * T + t0];

      const float ex0 = st.has_sdc ? lx[off_sdc + t0] : 0.0f;
      const float ey0 = st.has_sdc ? ly[off_sdc + t0] : 0.0f;
      const int64_t bp = static_cast<int64_t>(b) * P;
      d->grids[static_cast<size_t>(b)].build(
          rg_x + bp, rg_y + bp, rg_z + bp, rg_dx + bp, rg_dy + bp,
          rg_types + bp, rg_ids + bp, rg_valid + bp, P, ex0, ey0, need_other, is_math);

      // Initial prog_max at t_prog0
      const int32_t t_prog0 = std::min(10, T - 1);
      double p0 = (is_math && !st.has_sdc) ? 0.0 : st.eval_progress_proj(
          lx[off_sdc + t_prog0], ly[off_sdc + t_prog0], lv[off_sdc + t_prog0],
          lx + off_sdc, ly + off_sdc, lv + off_sdc, T, is_math);
      d->prog_max[static_cast<size_t>(b)] = fmaxd_nan(0.0, p0);

      // Initial prev_rl at t=t0
      const float yaw0 = sb[4 * T + t0];
      const float hl0 = 0.5f * ll[off_sdc + t0];
      const float fx0 = sb[0 * T + t0] + hl0 * cos_exact_f32(yaw0);
      const float fy0 = sb[1 * T + t0] + hl0 * sin_exact_f32(yaw0);
      const int64_t sp_base = static_cast<int64_t>(b) * M * L;
      d->prev_rl[static_cast<size_t>(b)] = st.closest_rl_id_on_long_path(
          fx0, fy0, sp_x + sp_base, sp_y + sp_base, sp_valid + sp_base, sp_ids + sp_base, is_math);

      // Initial outputs
      if (c->has_out[4]) static_cast<uint8_t*>(c->out_b[4].buf)[b] = 0u;
      if (c->has_out[5]) static_cast<int32_t*>(c->out_b[5].buf)[b] = 0;
      if (c->has_out[6]) static_cast<int32_t*>(c->out_b[6].buf)[b] = t0;

      if (d->obs_mode == 1) {
        float* ob_cache = d->last_obs.data() + static_cast<int64_t>(b) * d->obs_cfg.obs_dim;
        extract_vec_obs_one(
            b, t0, t0, N, T, P, M, L, N_tl, sb,
            lx, ly, lvx, lvy, lyaw, ll, lw, lv, obj_types,
            rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_valid, sp_onr, tl_x, tl_y, tl_st, tl_ids, tl_v,
            d->grids[static_cast<size_t>(b)], st, d->obs_cfg, is_math, ob_cache);
        if (c->has_out[0]) {
          std::memcpy(static_cast<float*>(c->out_b[0].buf) + static_cast<int64_t>(b) * d->obs_cfg.obs_dim,
                      ob_cache, static_cast<size_t>(d->obs_cfg.obs_dim) * sizeof(float));
        }
      } else if (d->obs_mode == 2) {
        const int64_t v_str = static_cast<int64_t>(7) * N * d->win_steps;
        const int64_t m_str = static_cast<int64_t>(N) * d->win_steps;
        if (c->has_out[1] && c->has_out[2] && c->has_out[3]) {
          extract_state_window_one(
              b, t0, t0, N, T, d->win_steps, st.sdc_idx, st.has_sdc, sb,
              lx, ly, lvx, lvy, lyaw, ll, lw, lv,
              static_cast<float*>(c->out_b[1].buf) + static_cast<int64_t>(b) * v_str,
              static_cast<uint8_t*>(c->out_b[2].buf) + static_cast<int64_t>(b) * m_str,
              static_cast<int32_t*>(c->out_b[3].buf) + b);
        }
      }
    }
  }, &ctx);
  Py_END_ALLOW_THREADS

  for (int i = 0; i < 7; ++i) if (has_out[i]) PyBuffer_Release(&out_b[i]);
  if (any_multi.load(std::memory_order_relaxed) != 0) {
    d->release_buffers();
    Py_RETURN_FALSE;
  }
  Py_RETURN_TRUE;
}

static PyObject* VmaxCpuSession_step(VmaxCpuSessionObject* self, PyObject* args) {
  Py_buffer act_b;
  PyObject* out_seq = nullptr;
  if (!PyArg_ParseTuple(args, "y*O", &act_b, &out_seq)) return nullptr;
  VmaxCpuSessionData* d = self->data;
  if (!d->pinned) {
    PyBuffer_Release(&act_b);
    PyErr_SetString(PyExc_RuntimeError, "VmaxCpuSession not reset");
    return nullptr;
  }
  Py_buffer out_b[7];
  bool has_out[7] = {false};
  if (!get_opt_buf_seq(out_seq, 7, out_b, has_out)) {
    PyBuffer_Release(&act_b);
    return nullptr;
  }

  const float* actions = static_cast<const float*>(act_b.buf);
  const int32_t s = d->step_idx;
  const int32_t B = d->B;

  int status_flags = 0;
  Py_BEGIN_ALLOW_THREADS
  // Phase 1: Advance dynamics for active scenarios (tiny O(B) loop -> inline!)
  std::memcpy(d->prev_done_snap.data(), d->done_buf.data(), static_cast<size_t>(B));
  std::memcpy(d->prev_steps_snap.data(), d->steps_buf.data(), static_cast<size_t>(B) * sizeof(int32_t));
  struct StepCtx2 {
    VmaxCpuSessionData* d;
    const float* actions;
    int32_t s;
    Py_buffer* out_b;
    const bool* has_out;
    const uint8_t* prev_done;
    const int32_t* prev_steps;
  } ctx2{d, actions, s, out_b, has_out, d->prev_done_snap.data(), d->prev_steps_snap.data()};
  const int32_t N = d->N, T = d->T;
  const int32_t t0 = clamp_i32(d->init_steps - 1, 0, T - 1);
  const int32_t t_prev = t0 + s;
  const int32_t t_next = t_prev + 1;
  const float* lx = static_cast<const float*>(d->log_b[0].buf);
  const float* ly = static_cast<const float*>(d->log_b[1].buf);
  const float* lvx = static_cast<const float*>(d->log_b[3].buf);
  const float* lvy = static_cast<const float*>(d->log_b[4].buf);
  const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
  const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[8].buf);

  if (s >= 0 && s < d->num_steps) {
    for (int32_t b = 0; b < B; ++b) {
      if (d->done_buf[static_cast<size_t>(b)]) continue;
      const auto& st = d->statics[static_cast<size_t>(b)];
      float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
      const int64_t off_log = (static_cast<int64_t>(b) * N + st.sdc_idx) * T;
      float nx, ny, nvx, nvy, nyaw;
      uint8_t nv;
      if (!st.has_sdc) {
        nx = lx[off_log + t_next]; ny = ly[off_log + t_next];
        nvx = lvx[off_log + t_next]; nvy = lvy[off_log + t_next];
        nyaw = lyaw[off_log + t_next]; nv = lv[off_log + t_next] ? 1u : 0u;
      } else if (d->dyn_mode == 0) {
        const uint8_t cv = (sb[5 * T + t_prev] != 0.0f) ? 1u : 0u;
        const uint8_t lv1 = lv[off_log + t_next] ? 1u : 0u;
        if (d->math_exact) {
          double* s64 = d->sdc_cur_f64.data() + static_cast<size_t>(b) * 5;
          double nxd, nyd, nvxd, nvyd, nyawd;
          bicycle_forward_math_f64(
              s64[0], s64[1], s64[2], s64[3], s64[4],
              static_cast<double>(actions[static_cast<int64_t>(b) * 2 + 0]),
              static_cast<double>(actions[static_cast<int64_t>(b) * 2 + 1]),
              d->dt_d, d->max_acc_d, d->max_steer_d, d->norm_act,
              nxd, nyd, nvxd, nvyd, nyawd);
          s64[0] = nxd; s64[1] = nyd; s64[2] = nvxd; s64[3] = nvyd; s64[4] = nyawd;
          nx = static_cast<float>(nxd); ny = static_cast<float>(nyd);
          nvx = static_cast<float>(nvxd); nvy = static_cast<float>(nvyd); nyaw = static_cast<float>(nyawd);
        } else {
          bicycle_forward_algo_f32(
              sb[0 * T + t_prev], sb[1 * T + t_prev], sb[2 * T + t_prev],
              sb[3 * T + t_prev], sb[4 * T + t_prev],
              actions[static_cast<int64_t>(b) * 2 + 0], actions[static_cast<int64_t>(b) * 2 + 1],
              d->dt, d->dt2, d->max_acc, d->max_steer, d->norm_act,
              nx, ny, nvx, nvy, nyaw);
        }
        nv = cv ? 1u : (d->allow_inj ? lv1 : 0u);
      } else {
        const uint8_t cv = (sb[5 * T + t_prev] != 0.0f) ? 1u : 0u;
        const uint8_t lv1 = lv[off_log + t_next] ? 1u : 0u;
        const int64_t aoff = static_cast<int64_t>(b) * 5;
        nx = actions[aoff + 0]; ny = actions[aoff + 1]; nyaw = actions[aoff + 2];
        nvx = actions[aoff + 3]; nvy = actions[aoff + 4];
        nv = cv ? 1u : (d->allow_inj ? lv1 : 0u);
      }
      sb[0 * T + t_next] = nx; sb[1 * T + t_next] = ny;
      sb[2 * T + t_next] = nvx; sb[3 * T + t_next] = nvy;
      sb[4 * T + t_next] = nyaw; sb[5 * T + t_next] = nv ? 1.0f : 0.0f;
      const double c_ny = std::cos(static_cast<double>(nyaw));
      const double s_ny = std::sin(static_cast<double>(nyaw));
      float* cs32 = d->sdc_cs32.data() + static_cast<int64_t>(b) * 2 * T;
      cs32[0 * T + t_next] = static_cast<float>(c_ny);
      cs32[1 * T + t_next] = static_cast<float>(s_ny);
      if (d->math_exact) {
        double* cs64 = d->sdc_cs64.data() + static_cast<int64_t>(b) * 2 * T;
        cs64[0 * T + t_next] = c_ny;
        cs64[1 * T + t_next] = s_ny;
      }
    }
  }

  // Phase 2: Parallelize BOTH metrics AND next-obs extraction across (2 * B) tasks
  // so even small B=4 (default CPU config) scales cleanly across 8 cores!
  const int n_tasks = (d->obs_mode != 0) ? (2 * B) : B;
  g_pool.parallel_for(n_tasks, 1, [](void* raw, int k0, int k1) {
    auto* c = static_cast<StepCtx2*>(raw);
    auto* d = c->d;
    const int32_t B = d->B, N = d->N, T = d->T, P = d->P, M = d->M_paths, L = d->L_pts, N_tl = d->N_tl;
    const int32_t s = c->s;
    const int32_t t0 = clamp_i32(d->init_steps - 1, 0, T - 1);
    const int32_t t_next = t0 + s + 1;
    const bool is_math = (d->math_exact != 0);

    const float* lx = static_cast<const float*>(d->log_b[0].buf);
    const float* ly = static_cast<const float*>(d->log_b[1].buf);
    const float* lz = static_cast<const float*>(d->log_b[2].buf);
    const float* lvx = static_cast<const float*>(d->log_b[3].buf);
    const float* lvy = static_cast<const float*>(d->log_b[4].buf);
    const float* lyaw = static_cast<const float*>(d->log_b[5].buf);
    const float* ll = static_cast<const float*>(d->log_b[6].buf);
    const float* lw = static_cast<const float*>(d->log_b[7].buf);
    const uint8_t* lv = static_cast<const uint8_t*>(d->log_b[8].buf);
    const uint8_t* is_sdc = static_cast<const uint8_t*>(d->is_sdc_b.buf);
    const int32_t* obj_types = static_cast<const int32_t*>(d->obj_types_b.buf);
    const float* rg_x = static_cast<const float*>(d->rg_b[0].buf);
    const float* rg_y = static_cast<const float*>(d->rg_b[1].buf);
    const float* rg_z = static_cast<const float*>(d->rg_b[2].buf);
    const float* rg_dx = static_cast<const float*>(d->rg_b[3].buf);
    const float* rg_dy = static_cast<const float*>(d->rg_b[4].buf);
    const int32_t* rg_ids = static_cast<const int32_t*>(d->rg_b[5].buf);
    const int32_t* rg_types = static_cast<const int32_t*>(d->rg_b[6].buf);
    const uint8_t* rg_valid = static_cast<const uint8_t*>(d->rg_b[7].buf);
    const float* sp_x = static_cast<const float*>(d->sp_b[0].buf);
    const float* sp_y = static_cast<const float*>(d->sp_b[1].buf);
    const float* sp_arc = static_cast<const float*>(d->sp_b[2].buf);
    const int32_t* sp_ids = static_cast<const int32_t*>(d->sp_b[3].buf);
    const uint8_t* sp_valid = static_cast<const uint8_t*>(d->sp_b[4].buf);
    const uint8_t* sp_onr = static_cast<const uint8_t*>(d->sp_b[5].buf);
    const float* tl_x = static_cast<const float*>(d->tl_b[0].buf);
    const float* tl_y = static_cast<const float*>(d->tl_b[1].buf);
    const int32_t* tl_st = static_cast<const int32_t*>(d->tl_b[2].buf);
    const int32_t* tl_ids = static_cast<const int32_t*>(d->tl_b[3].buf);
    const uint8_t* tl_v = static_cast<const uint8_t*>(d->tl_b[4].buf);

    for (int k = k0; k < k1; ++k) {
      const bool is_obs_task = (k >= B);
      const int32_t b = is_obs_task ? (k - B) : k;
      const uint8_t was_done = c->prev_done[b];

      if (!is_obs_task) {
        // Metrics + termination + meta outputs
        if (was_done || s < 0 || s >= d->num_steps) {
          const int32_t prev_st = d->steps_buf[static_cast<size_t>(b)];
          if (c->has_out[4]) static_cast<uint8_t*>(c->out_b[4].buf)[b] = was_done;
          if (c->has_out[5]) static_cast<int32_t*>(c->out_b[5].buf)[b] = prev_st;
          if (c->has_out[6]) static_cast<int32_t*>(c->out_b[6].buf)[b] = t0 + prev_st;
          continue;
        }
        const auto& st = d->statics[static_cast<size_t>(b)];
        const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
        const float* cs32 = d->sdc_cs32.data() + static_cast<int64_t>(b) * 2 * T;
        const double* cs64 = is_math ? (d->sdc_cs64.data() + static_cast<int64_t>(b) * 2 * T) : nullptr;
        VmaxStepMetricsOut mo{};
        eval_vmax_step_metrics(
            b, t_next, t0, N, T, P, M, L, N_tl, sb, cs32, cs64,
            lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv, is_sdc, obj_types,
            rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr, tl_st, tl_ids,
            d->grids[static_cast<size_t>(b)], st, true, d->prev_rl[static_cast<size_t>(b)],
            is_math, mo, tl_v, d->allow_inj);
        const double new_pmax = fmaxd_nan(d->prog_max[static_cast<size_t>(b)], mo.step_proj);
        d->prog_max[static_cast<size_t>(b)] = new_pmax;
        const int32_t t_prog0 = std::min(10, T - 1);
        const size_t tot_idx = static_cast<size_t>(std::max(0, T - 1 - t_prog0));
        if (is_math && !st.has_sdc) {
          mo.m[13] = 0.0f;
        } else if (is_math) {
          const double tot = st.exp_cum_f64[tot_idx];
          mo.m[13] = (tot < 0.5) ? 1.0f : static_cast<float>(new_pmax / tot);
        } else {
          const float tot = st.exp_cum[tot_idx];
          mo.m[13] = (tot < 0.5f) ? 1.0f : (static_cast<float>(new_pmax) / tot);
        }
        d->prev_rl[static_cast<size_t>(b)] = mo.cur_rl_id;
        float tsum = 0.0f;
        for (int m = 0; m < 14; ++m) {
          d->ep_metrics[(static_cast<int64_t>(m) * B + b) * d->num_steps + s] = mo.m[m];
          if (d->term_mask & (1 << m)) tsum += mo.m[m];
        }
        const uint8_t nd = ((tsum > 0.0f) || (s >= d->num_steps - 1)) ? 1u : 0u;
        const int32_t nst = s + 1;
        d->done_buf[static_cast<size_t>(b)] = nd;
        d->steps_buf[static_cast<size_t>(b)] = nst;
        if (c->has_out[4]) static_cast<uint8_t*>(c->out_b[4].buf)[b] = nd;
        if (c->has_out[5]) static_cast<int32_t*>(c->out_b[5].buf)[b] = nst;
        if (c->has_out[6]) static_cast<int32_t*>(c->out_b[6].buf)[b] = t0 + nst;
      } else {
        // Obs / state_window extraction (concurrent with metrics!)
        if (d->obs_mode == 1) {
          float* ob_cache = d->last_obs.data() + static_cast<int64_t>(b) * d->obs_cfg.obs_dim;
          if (!was_done && s >= 0 && s < d->num_steps) {
            const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
            extract_vec_obs_one(
                b, t_next, t0, N, T, P, M, L, N_tl, sb,
                lx, ly, lvx, lvy, lyaw, ll, lw, lv, obj_types,
                rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
                sp_x, sp_y, sp_valid, sp_onr, tl_x, tl_y, tl_st, tl_ids, tl_v,
                d->grids[static_cast<size_t>(b)], d->statics[static_cast<size_t>(b)],
                d->obs_cfg, is_math, ob_cache, d->allow_inj);
          }
          if (c->has_out[0]) {
            std::memcpy(static_cast<float*>(c->out_b[0].buf) + static_cast<int64_t>(b) * d->obs_cfg.obs_dim,
                        ob_cache, static_cast<size_t>(d->obs_cfg.obs_dim) * sizeof(float));
          }
        } else if (d->obs_mode == 2) {
          const int64_t v_str = static_cast<int64_t>(7) * N * d->win_steps;
          const int64_t m_str = static_cast<int64_t>(N) * d->win_steps;
          if (c->has_out[1] && c->has_out[2] && c->has_out[3]) {
            const auto& st = d->statics[static_cast<size_t>(b)];
            const float* sb = d->sdc_buf.data() + static_cast<int64_t>(b) * 6 * T;
            const int32_t t_win = (!was_done && s >= 0 && s < d->num_steps) ? t_next : (t0 + c->prev_steps[b]);
            extract_state_window_one(
                b, t_win, t0, N, T, d->win_steps, st.sdc_idx, st.has_sdc, sb,
                lx, ly, lvx, lvy, lyaw, ll, lw, lv,
                static_cast<float*>(c->out_b[1].buf) + static_cast<int64_t>(b) * v_str,
                static_cast<uint8_t*>(c->out_b[2].buf) + static_cast<int64_t>(b) * m_str,
                static_cast<int32_t*>(c->out_b[3].buf) + b, d->allow_inj);
          }
        }
      }
    }
  }, &ctx2);
  d->step_idx++;
  int any_done = 0;
  int all_done = 1;
  int done_changed = 0;
  int ws_eq_steps = (d->obs_mode == 2 && has_out[3] && has_out[5]) ? 1 : 0;
  const int32_t* ws_p = ws_eq_steps ? static_cast<const int32_t*>(out_b[3].buf) : nullptr;
  const int32_t* st_p = ws_eq_steps ? static_cast<const int32_t*>(out_b[5].buf) : nullptr;
  for (int32_t b = 0; b < B; ++b) {
    uint8_t cur_d = d->done_buf[static_cast<size_t>(b)];
    if (cur_d) any_done = 1;
    else all_done = 0;
    if (cur_d != d->prev_done_snap[static_cast<size_t>(b)]) done_changed = 1;
    if (ws_eq_steps && ws_p[b] != st_p[b]) ws_eq_steps = 0;
  }
  status_flags = ((!any_done) ? 1 : 0) | ((!done_changed) ? 2 : 0) | (all_done ? 4 : 0) | (ws_eq_steps ? 8 : 0);
  Py_END_ALLOW_THREADS

  PyBuffer_Release(&act_b);
  for (int i = 0; i < 7; ++i) if (has_out[i]) PyBuffer_Release(&out_b[i]);
  return PyLong_FromLong(status_flags);
}

static PyObject* VmaxCpuSession_all_done(VmaxCpuSessionObject* self, PyObject* Py_UNUSED(ignored)) {
  VmaxCpuSessionData* d = self->data;
  if (!d || !d->pinned) Py_RETURN_TRUE;
  for (uint8_t v : d->done_buf) {
    if (!v) Py_RETURN_FALSE;
  }
  Py_RETURN_TRUE;
}

static PyObject* VmaxCpuSession_finalize(VmaxCpuSessionObject* self, PyObject* args) {
  PyObject* ep_obj = nullptr;
  Py_buffer st_b;
  if (!PyArg_ParseTuple(args, "Oy*", &ep_obj, &st_b)) return nullptr;
  VmaxCpuSessionData* d = self->data;
  if (!d->pinned) {
    PyBuffer_Release(&st_b);
    PyErr_SetString(PyExc_RuntimeError, "VmaxCpuSession not reset");
    return nullptr;
  }
  if (PyList_Check(ep_obj) || PyTuple_Check(ep_obj)) {
    Py_buffer m_b[14];
    bool has_m[14] = {false};
    if (!get_opt_buf_seq(ep_obj, 14, m_b, has_m)) {
      PyBuffer_Release(&st_b);
      return nullptr;
    }
    const size_t plane_bytes = static_cast<size_t>(d->B) * static_cast<size_t>(d->num_steps) * sizeof(float);
    for (int m = 0; m < 14; ++m) {
      if (has_m[m]) {
        std::memcpy(m_b[m].buf,
                    d->ep_metrics.data() + static_cast<size_t>(m) * static_cast<size_t>(d->B) * d->num_steps,
                    plane_bytes);
        PyBuffer_Release(&m_b[m]);
      }
    }
  } else {
    Py_buffer ep_b;
    if (PyObject_GetBuffer(ep_obj, &ep_b, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
      PyBuffer_Release(&st_b);
      return nullptr;
    }
    std::memcpy(ep_b.buf, d->ep_metrics.data(), d->ep_metrics.size() * sizeof(float));
    PyBuffer_Release(&ep_b);
  }
  std::memcpy(st_b.buf, d->steps_buf.data(), d->steps_buf.size() * sizeof(int32_t));
  PyBuffer_Release(&st_b);
  Py_RETURN_NONE;
}

static PyObject* VmaxCpuSession_sdc_trajectory(VmaxCpuSessionObject* self, PyObject* args) {
  Py_buffer out_b;
  if (!PyArg_ParseTuple(args, "y*", &out_b)) return nullptr;
  VmaxCpuSessionData* d = self->data;
  if (!d->pinned) {
    PyBuffer_Release(&out_b);
    PyErr_SetString(PyExc_RuntimeError, "VmaxCpuSession not reset");
    return nullptr;
  }
  std::memcpy(out_b.buf, d->sdc_buf.data(), d->sdc_buf.size() * sizeof(float));
  PyBuffer_Release(&out_b);
  Py_RETURN_NONE;
}

static PyObject* VmaxCpuSession_close(VmaxCpuSessionObject* self, PyObject* Py_UNUSED(ignored)) {
  if (self->data) self->data->release_buffers();
  Py_RETURN_NONE;
}

static PyMethodDef VmaxCpuSession_methods[] = {
    {"reset", reinterpret_cast<PyCFunction>(VmaxCpuSession_reset), METH_VARARGS, "Reset session."},
    {"step", reinterpret_cast<PyCFunction>(VmaxCpuSession_step), METH_VARARGS, "Advance 1 step."},
    {"all_done", reinterpret_cast<PyCFunction>(VmaxCpuSession_all_done), METH_NOARGS, "Check all_done."},
    {"finalize", reinterpret_cast<PyCFunction>(VmaxCpuSession_finalize), METH_VARARGS, "Copy finalized metrics."},
    {"sdc_trajectory", reinterpret_cast<PyCFunction>(VmaxCpuSession_sdc_trajectory), METH_VARARGS, "Copy SDC traj."},
    {"close", reinterpret_cast<PyCFunction>(VmaxCpuSession_close), METH_NOARGS, "Release buffers."},
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject VmaxCpuSessionType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

/* ---------------- Whole-Episode Expert / Constant XLA CPU FFI ---------------- */

#ifdef VMAX_HAVE_XLA_FFI

struct VmaxExpertCoreArgs {
  const float* lx; const float* ly; const float* lz;
  const float* lvx; const float* lvy; const float* lyaw;
  const float* ll; const float* lw; const uint8_t* lv;
  const uint8_t* is_sdc; const int32_t* obj_types;
  const float* rg_x; const float* rg_y; const float* rg_z;
  const float* rg_dx; const float* rg_dy;
  const int32_t* rg_ids; const int32_t* rg_types; const uint8_t* rg_valid;
  const float* sp_x; const float* sp_y; const float* sp_arc;
  const int32_t* sp_ids; const uint8_t* sp_valid; const uint8_t* sp_on_route;
  const int32_t* tl_state; const int32_t* tl_lane_ids; const uint8_t* tl_valid;
  float* out_ep; int32_t* out_steps;
  int32_t B, N, T, P, M_paths, L_pts, N_tl;
  int32_t action_mode, init_steps, num_steps, norm_act, allow_inj, term_mask, math_exact;
  float dt, dt2, max_acc, max_steer;
  double dt_d, max_acc_d, max_steer_d;
};

struct VmaxFfiScratchPool {
#if VM_CPU_HAVE_POSIX
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
#endif
  std::vector<VmaxScenarioGrid> grids;
  std::vector<VmaxScenarioStatic> statics;
  std::vector<float> sdc_buf;
  std::vector<double> step_proj;
  void clear() {
#if VM_CPU_HAVE_POSIX
    pthread_mutex_lock(&mu);
#endif
    grids.clear(); grids.shrink_to_fit();
    statics.clear(); statics.shrink_to_fit();
    sdc_buf.clear(); sdc_buf.shrink_to_fit();
    step_proj.clear(); step_proj.shrink_to_fit();
#if VM_CPU_HAVE_POSIX
    pthread_mutex_unlock(&mu);
#endif
  }
};

static VmaxFfiScratchPool g_vmax_ffi_scratch;

static inline void rollout_expert_sdc_one(
    const VmaxExpertCoreArgs& a, int32_t b, const VmaxScenarioStatic& st,
    int32_t t0, bool is_math, float* sb, float* cs32, double* cs64) {
  const int32_t N = a.N, T = a.T, S = a.num_steps;
  const int64_t off_sdc = (static_cast<int64_t>(b) * N + st.sdc_idx) * T;
  for (int32_t t = 0; t <= t0; ++t) {
    sb[0 * T + t] = a.lx[off_sdc + t]; sb[1 * T + t] = a.ly[off_sdc + t];
    sb[2 * T + t] = a.lvx[off_sdc + t]; sb[3 * T + t] = a.lvy[off_sdc + t];
    const float yt = a.lyaw[off_sdc + t];
    sb[4 * T + t] = yt; sb[5 * T + t] = a.lv[off_sdc + t] ? 1.0f : 0.0f;
    const double ct = std::cos(static_cast<double>(yt));
    const double st_v = std::sin(static_cast<double>(yt));
    if (cs32) { cs32[0 * T + t] = static_cast<float>(ct); cs32[1 * T + t] = static_cast<float>(st_v); }
    if (cs64) { cs64[0 * T + t] = ct; cs64[1 * T + t] = st_v; }
  }
  double x64 = sb[0 * T + t0], y64 = sb[1 * T + t0];
  double vx64 = sb[2 * T + t0], vy64 = sb[3 * T + t0], yaw64 = sb[4 * T + t0];
  float x = sb[0 * T + t0], y = sb[1 * T + t0], vx = sb[2 * T + t0], vy = sb[3 * T + t0], yaw = sb[4 * T + t0];
  uint8_t cv = (sb[5 * T + t0] != 0.0f) ? 1u : 0u;

  for (int32_t s = 0; s < S; ++s) {
    const int32_t tn = a.init_steps + s;
    if (!st.has_sdc) {
      x = a.lx[off_sdc + tn]; y = a.ly[off_sdc + tn];
      vx = a.lvx[off_sdc + tn]; vy = a.lvy[off_sdc + tn];
      yaw = a.lyaw[off_sdc + tn]; cv = a.lv[off_sdc + tn] ? 1u : 0u;
      x64 = x; y64 = y; vx64 = vx; vy64 = vy; yaw64 = yaw;
    } else {
      float a0 = 0.0f, a1 = 0.0f;
      const uint8_t lv1 = a.lv[off_sdc + tn] ? 1u : 0u;
      if (a.action_mode == 0) {
        const bool valid = (cv != 0u) && (lv1 != 0u);
        const float lvx1 = a.lvx[off_sdc + tn], lvy1 = a.lvy[off_sdc + tn], lyaw1 = a.lyaw[off_sdc + tn];
        const float spd0 = std::sqrt(xla_fmaf(vx, vx, vy * vy));
        const float spd1 = std::sqrt(xla_fmaf(lvx1, lvx1, lvy1 * lvy1));
        const float acc_raw = (spd1 - spd0) / a.dt;
        const float ny = wrap_yaw_f32(lyaw1), y0 = wrap_yaw_f32(yaw);
        float real_ny = atan2_exact_f32(lvy1, lvx1);
        if (std::fabs(spd1) <= kSpeedLimit) real_ny = ny;
        const float dyaw = wrap_yaw_f32(real_ny - y0);
        const float arc = xla_fmaf(spd0, a.dt, (acc_raw * 0.5f) * a.dt2);
        float str_raw = dyaw / arc;
        if (std::fabs(spd0) < kSpeedLimit || std::fabs(spd1) < kSpeedLimit) str_raw = 0.0f;
        a0 = valid ? acc_raw : 0.0f;
        a1 = valid ? str_raw : 0.0f;
        if (a.norm_act) {
          a0 = clamp_nan_f32(a0 / a.max_acc, -1.0f, 1.0f);
          a1 = clamp_nan_f32(a1 / a.max_steer, -1.0f, 1.0f);
        } else {
          a0 = clamp_nan_f32(a0, -a.max_acc, a.max_acc);
          a1 = clamp_nan_f32(a1, -a.max_steer, a.max_steer);
        }
      }
      if (is_math) {
        double nxd, nyd, nvxd, nvyd, nyawd;
        bicycle_forward_math_f64(
            x64, y64, vx64, vy64, yaw64, static_cast<double>(a0), static_cast<double>(a1),
            a.dt_d, a.max_acc_d, a.max_steer_d, a.norm_act, nxd, nyd, nvxd, nvyd, nyawd);
        x64 = nxd; y64 = nyd; vx64 = nvxd; vy64 = nvyd; yaw64 = nyawd;
        x = static_cast<float>(x64); y = static_cast<float>(y64);
        vx = static_cast<float>(vx64); vy = static_cast<float>(vy64); yaw = static_cast<float>(yaw64);
      } else {
        float nx, ny, nvx, nvy, nyaw;
        bicycle_forward_algo_f32(
            x, y, vx, vy, yaw, a0, a1, a.dt, a.dt2, a.max_acc, a.max_steer, a.norm_act,
            nx, ny, nvx, nvy, nyaw);
        x = nx; y = ny; vx = nvx; vy = nvy; yaw = nyaw;
      }
      cv = cv ? 1u : (a.allow_inj ? lv1 : 0u);
    }
    sb[0 * T + tn] = x; sb[1 * T + tn] = y;
    sb[2 * T + tn] = vx; sb[3 * T + tn] = vy;
    sb[4 * T + tn] = yaw; sb[5 * T + tn] = cv ? 1.0f : 0.0f;
    const double c_y = std::cos(static_cast<double>(yaw));
    const double s_y = std::sin(static_cast<double>(yaw));
    if (cs32) { cs32[0 * T + tn] = static_cast<float>(c_y); cs32[1 * T + tn] = static_cast<float>(s_y); }
    if (cs64) { cs64[0 * T + tn] = c_y; cs64[1 * T + tn] = s_y; }
  }
}

static void run_vmax_expert_episode_core(const VmaxExpertCoreArgs& a) {
  const int32_t B = a.B, T = a.T, S = a.num_steps;
  if (B <= 0 || S <= 0) return;

  // Fused L2-hot per-scenario execution when B >= 16:
  // - Single parallel_for (eliminates inter-phase barrier)
  // - Thread-local VmaxScenarioGrid & VmaxScenarioStatic stay L2-resident
  // - Cached prev_rl_id halves run_red_light searches
  // - Early exit on termination skips all post-termination metric evaluations!
  if (B >= 16 || g_pool.desired_threads.load(std::memory_order_relaxed) <= 1) {
    struct FusedCtx { const VmaxExpertCoreArgs* a; } fctx{&a};
    g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
      const auto& a = *static_cast<FusedCtx*>(raw)->a;
      const int32_t N = a.N, T = a.T, P = a.P, M = a.M_paths, L = a.L_pts, S = a.num_steps;
      const int32_t t0 = clamp_i32(a.init_steps - 1, 0, T - 1);
      const bool is_math = (a.math_exact != 0);
      thread_local VmaxScenarioGrid tl_grid;
      thread_local VmaxScenarioStatic tl_st;
      thread_local std::vector<float> tl_sb;
      thread_local std::vector<float> tl_cs32;
      thread_local std::vector<double> tl_cs64;
      if (static_cast<int32_t>(tl_sb.size()) < 6 * T) tl_sb.resize(static_cast<size_t>(6) * T);
      if (static_cast<int32_t>(tl_cs32.size()) < 2 * T) tl_cs32.resize(static_cast<size_t>(2) * T);
      if (is_math && static_cast<int32_t>(tl_cs64.size()) < 2 * T) tl_cs64.resize(static_cast<size_t>(2) * T);
      float* sb = tl_sb.data();
      float* cs32 = tl_cs32.data();
      double* cs64 = is_math ? tl_cs64.data() : nullptr;

      for (int b = b0; b < b1; ++b) {
        tl_st.build(b, N, T, M, L, a.init_steps, a.lx, a.ly, a.lvx, a.lvy, a.lv, a.is_sdc,
                    a.sp_x, a.sp_y, a.sp_arc, a.sp_ids, a.sp_valid, a.sp_on_route,
                    false, is_math, true);
        rollout_expert_sdc_one(a, b, tl_st, t0, is_math, sb, cs32, cs64);
        const int64_t off_sdc = (static_cast<int64_t>(b) * N + tl_st.sdc_idx) * T;
        const int64_t bp = static_cast<int64_t>(b) * P;
        const float ex0 = tl_st.has_sdc ? a.lx[off_sdc + t0] : 0.0f;
        const float ey0 = tl_st.has_sdc ? a.ly[off_sdc + t0] : 0.0f;
        tl_grid.build(a.rg_x + bp, a.rg_y + bp, a.rg_z + bp, a.rg_dx + bp, a.rg_dy + bp,
                      a.rg_types + bp, a.rg_ids + bp, a.rg_valid + bp, P, ex0, ey0, false, is_math);

        const int32_t t_prog0 = std::min(10, T - 1);
        const size_t tot_idx = static_cast<size_t>(std::max(0, T - 1 - t_prog0));
        double run_max = (is_math && !tl_st.has_sdc) ? 0.0 : fmaxd_nan(0.0, tl_st.eval_progress_proj(
            a.lx[off_sdc + t_prog0], a.ly[off_sdc + t_prog0], a.lv[off_sdc + t_prog0],
            a.lx + off_sdc, a.ly + off_sdc, a.lv + off_sdc, T, is_math));
        const float hl0 = 0.5f * a.ll[off_sdc + t0];
        const float fx0 = sb[0 * T + t0] + hl0 * cs32[0 * T + t0];
        const float fy0 = sb[1 * T + t0] + hl0 * cs32[1 * T + t0];
        const int64_t sp_base = static_cast<int64_t>(b) * M * L;
        int32_t prev_rl = tl_st.closest_rl_id_on_long_path(
            fx0, fy0, a.sp_x + sp_base, a.sp_y + sp_base, a.sp_valid + sp_base, a.sp_ids + sp_base, is_math);

        int32_t term_s = S - 1;
        for (int32_t s = 0; s < S; ++s) {
          VmaxStepMetricsOut mo{};
          eval_vmax_step_metrics(
              b, a.init_steps + s, t0, N, T, P, M, L, a.N_tl, sb, cs32, cs64,
              a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv, a.is_sdc, a.obj_types,
              a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
              a.sp_x, a.sp_y, a.sp_arc, a.sp_ids, a.sp_valid, a.sp_on_route,
              a.tl_state, a.tl_lane_ids, tl_grid, tl_st, true, prev_rl, is_math, mo,
              a.tl_valid, a.allow_inj);
          prev_rl = mo.cur_rl_id;
          run_max = fmaxd_nan(run_max, mo.step_proj);
          if (is_math && !tl_st.has_sdc) {
            mo.m[13] = 0.0f;
          } else if (is_math) {
            double tot = tl_st.exp_cum_f64[tot_idx];
            mo.m[13] = (tot < 0.5) ? 1.0f : static_cast<float>(run_max / tot);
          } else {
            float tot = tl_st.exp_cum[tot_idx];
            mo.m[13] = (tot < 0.5f) ? 1.0f : (static_cast<float>(run_max) / tot);
          }
          float tsum = 0.0f;
          for (int m = 0; m < 14; ++m) {
            a.out_ep[(static_cast<int64_t>(m) * a.B + b) * S + s] = mo.m[m];
            if (a.term_mask & (1 << m)) tsum += mo.m[m];
          }
          if (tsum > 0.0f) { term_s = s; break; }
        }
        a.out_steps[b] = term_s + 1;
        for (int m = 0; m < 14; ++m) {
          float* row = a.out_ep + (static_cast<int64_t>(m) * a.B + b) * S;
          for (int32_t s = term_s + 1; s < S; ++s) row[s] = -2.0f;
        }
      }
    }, &fctx);
    return;
  }

  // Small-batch (B < 16) 2-phase (B*S) parallelism with persistent scratch!
#if VM_CPU_HAVE_POSIX
  pthread_mutex_lock(&g_vmax_ffi_scratch.mu);
#endif
  if (static_cast<int32_t>(g_vmax_ffi_scratch.grids.size()) < B) {
    g_vmax_ffi_scratch.grids.resize(static_cast<size_t>(B));
    g_vmax_ffi_scratch.statics.resize(static_cast<size_t>(B));
  }
  const size_t sb_need = static_cast<size_t>(B) * 6 * T;
  if (g_vmax_ffi_scratch.sdc_buf.size() < sb_need) g_vmax_ffi_scratch.sdc_buf.resize(sb_need);
  const size_t sp_need = static_cast<size_t>(B) * (S + 1);
  if (g_vmax_ffi_scratch.step_proj.size() < sp_need) g_vmax_ffi_scratch.step_proj.resize(sp_need);

  struct P1Ctx {
    const VmaxExpertCoreArgs* a;
    VmaxScenarioGrid* grids;
    VmaxScenarioStatic* statics;
    float* sdc_buf;
    double* step_proj;
  } p1{&a, g_vmax_ffi_scratch.grids.data(), g_vmax_ffi_scratch.statics.data(),
       g_vmax_ffi_scratch.sdc_buf.data(), g_vmax_ffi_scratch.step_proj.data()};

  g_pool.parallel_for(B, 1, [](void* raw, int b0, int b1) {
    auto* c = static_cast<P1Ctx*>(raw);
    const auto& a = *c->a;
    const int32_t N = a.N, T = a.T, P = a.P, M = a.M_paths, L = a.L_pts, S = a.num_steps;
    const int32_t t0 = clamp_i32(a.init_steps - 1, 0, T - 1);
    const bool is_math = (a.math_exact != 0);

    for (int b = b0; b < b1; ++b) {
      auto& st = c->statics[b];
      st.build(b, N, T, M, L, a.init_steps, a.lx, a.ly, a.lvx, a.lvy, a.lv, a.is_sdc,
               a.sp_x, a.sp_y, a.sp_arc, a.sp_ids, a.sp_valid, a.sp_on_route,
               false, is_math, true);
      float* sb = c->sdc_buf + static_cast<int64_t>(b) * 6 * T;
      rollout_expert_sdc_one(a, b, st, t0, is_math, sb, nullptr, nullptr);
      const int64_t off_sdc = (static_cast<int64_t>(b) * N + st.sdc_idx) * T;
      const int64_t bp = static_cast<int64_t>(b) * P;
      const float ex0 = st.has_sdc ? a.lx[off_sdc + t0] : 0.0f;
      const float ey0 = st.has_sdc ? a.ly[off_sdc + t0] : 0.0f;
      c->grids[b].build(a.rg_x + bp, a.rg_y + bp, a.rg_z + bp, a.rg_dx + bp, a.rg_dy + bp,
                        a.rg_types + bp, a.rg_ids + bp, a.rg_valid + bp, P, ex0, ey0, false, is_math);
      const int32_t t_prog0 = std::min(10, T - 1);
      c->step_proj[static_cast<int64_t>(b) * (S + 1) + S] = (is_math && !st.has_sdc) ? 0.0 : st.eval_progress_proj(
          a.lx[off_sdc + t_prog0], a.ly[off_sdc + t_prog0], a.lv[off_sdc + t_prog0],
          a.lx + off_sdc, a.ly + off_sdc, a.lv + off_sdc, T, is_math);
    }
  }, &p1);

  struct P2Ctx {
    const VmaxExpertCoreArgs* a;
    const VmaxScenarioGrid* grids;
    const VmaxScenarioStatic* statics;
    const float* sdc_buf;
    double* step_proj;
  } p2{&a, g_vmax_ffi_scratch.grids.data(), g_vmax_ffi_scratch.statics.data(),
       g_vmax_ffi_scratch.sdc_buf.data(), g_vmax_ffi_scratch.step_proj.data()};

  const int total_bs = B * S;
  const int chunk_bs = std::max(
      1, std::min(16, total_bs / std::max(1, g_pool.desired_threads.load(std::memory_order_relaxed) * 4)));
  g_pool.parallel_for(total_bs, chunk_bs, [](void* raw, int k0, int k1) {
    auto* c = static_cast<P2Ctx*>(raw);
    const auto& a = *c->a;
    const int32_t B = a.B, S = a.num_steps, t0 = clamp_i32(a.init_steps - 1, 0, a.T - 1);
    const bool is_math = (a.math_exact != 0);
    for (int k = k0; k < k1; ++k) {
      const int32_t b = k / S;
      const int32_t s = k - b * S;
      VmaxStepMetricsOut mo{};
      eval_vmax_step_metrics(
          b, a.init_steps + s, t0, a.N, a.T, a.P, a.M_paths, a.L_pts, a.N_tl,
          c->sdc_buf + static_cast<int64_t>(b) * 6 * a.T, nullptr, nullptr,
          a.lx, a.ly, a.lz, a.lvx, a.lvy, a.lyaw, a.ll, a.lw, a.lv, a.is_sdc, a.obj_types,
          a.rg_x, a.rg_y, a.rg_z, a.rg_dx, a.rg_dy, a.rg_ids, a.rg_types, a.rg_valid,
          a.sp_x, a.sp_y, a.sp_arc, a.sp_ids, a.sp_valid, a.sp_on_route,
          a.tl_state, a.tl_lane_ids,
          c->grids[b], c->statics[b], false, 0, is_math, mo, a.tl_valid, a.allow_inj);
      for (int m = 0; m < 13; ++m) {
        a.out_ep[(static_cast<int64_t>(m) * B + b) * S + s] = mo.m[m];
      }
      c->step_proj[static_cast<int64_t>(b) * (S + 1) + s] = mo.step_proj;
    }
  }, &p2);

  const bool is_math = (a.math_exact != 0);
  const int32_t t_prog0 = std::min(10, T - 1);
  const size_t tot_idx = static_cast<size_t>(std::max(0, T - 1 - t_prog0));
  for (int32_t b = 0; b < B; ++b) {
    const auto& st = g_vmax_ffi_scratch.statics[static_cast<size_t>(b)];
    double run_max = fmaxd_nan(0.0, g_vmax_ffi_scratch.step_proj[static_cast<size_t>(b) * (S + 1) + S]);
    int32_t term_s = S - 1;
    for (int32_t s = 0; s < S; ++s) {
      run_max = fmaxd_nan(run_max, g_vmax_ffi_scratch.step_proj[static_cast<size_t>(b) * (S + 1) + s]);
      float pr;
      if (is_math && !st.has_sdc) {
        pr = 0.0f;
      } else if (is_math) {
        double tot = st.exp_cum_f64[tot_idx];
        pr = (tot < 0.5) ? 1.0f : static_cast<float>(run_max / tot);
      } else {
        float tot = st.exp_cum[tot_idx];
        pr = (tot < 0.5f) ? 1.0f : (static_cast<float>(run_max) / tot);
      }
      a.out_ep[(13LL * B + b) * S + s] = pr;
      float tsum = 0.0f;
      for (int m = 0; m < 14; ++m) {
        if (a.term_mask & (1 << m)) tsum += a.out_ep[(static_cast<int64_t>(m) * B + b) * S + s];
      }
      if (tsum > 0.0f) { term_s = s; break; }
    }
    a.out_steps[b] = term_s + 1;
    for (int m = 0; m < 14; ++m) {
      float* row = a.out_ep + (static_cast<int64_t>(m) * B + b) * S;
      for (int32_t s = term_s + 1; s < S; ++s) row[s] = -2.0f;
    }
  }
#if VM_CPU_HAVE_POSIX
  pthread_mutex_unlock(&g_vmax_ffi_scratch.mu);
#endif
}

ffi::Error VmaxExpertEpisodeCpuImpl(
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::ResultBuffer<ffi::F32> out_ep_metrics,
    ffi::ResultBuffer<ffi::S32> out_steps_done,
    int32_t action_mode, int32_t init_steps, int32_t num_steps,
    double dt, double max_accel, double max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask, int32_t math_exact) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  auto epd = out_ep_metrics->dimensions();
  auto std_d = out_steps_done->dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3 ||
      epd.size() != 3 || std_d.size() != 1) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cpu: invalid ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  if (B < 0 || num_steps < 0 || init_steps < 1 || N < 1 || T < 1 || P < 1 ||
      M_paths < 1 || L_pts < 1 || N_tl < 1 || init_steps + num_steps > T) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cpu: invalid dimensions or step range");
  }
  if (static_cast<int32_t>(rgd[0]) != B || static_cast<int32_t>(spd[0]) != B ||
      static_cast<int32_t>(tld[0]) != B || static_cast<int32_t>(tld[2]) != T ||
      static_cast<int32_t>(epd[0]) != 14 || static_cast<int32_t>(epd[1]) != B ||
      static_cast<int32_t>(epd[2]) != num_steps || static_cast<int32_t>(std_d[0]) != B) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cpu: mismatched buffer shapes");
  }
  if (B == 0 || num_steps == 0) return ffi::Error::Success();

  VmaxExpertCoreArgs args{};
  args.lx = log_x.typed_data(); args.ly = log_y.typed_data(); args.lz = log_z.typed_data();
  args.lvx = log_vx.typed_data(); args.lvy = log_vy.typed_data(); args.lyaw = log_yaw.typed_data();
  args.ll = log_l.typed_data(); args.lw = log_w.typed_data();
  args.lv = reinterpret_cast<const uint8_t*>(log_v.typed_data());
  args.is_sdc = reinterpret_cast<const uint8_t*>(is_sdc.typed_data());
  args.obj_types = obj_types.typed_data();
  args.rg_x = rg_x.typed_data(); args.rg_y = rg_y.typed_data(); args.rg_z = rg_z.typed_data();
  args.rg_dx = rg_dx.typed_data(); args.rg_dy = rg_dy.typed_data();
  args.rg_ids = rg_ids.typed_data(); args.rg_types = rg_types.typed_data();
  args.rg_valid = reinterpret_cast<const uint8_t*>(rg_valid.typed_data());
  args.sp_x = sp_x.typed_data(); args.sp_y = sp_y.typed_data(); args.sp_arc = sp_arc.typed_data();
  args.sp_ids = sp_ids.typed_data();
  args.sp_valid = reinterpret_cast<const uint8_t*>(sp_valid.typed_data());
  args.sp_on_route = reinterpret_cast<const uint8_t*>(sp_on_route.typed_data());
  args.tl_state = tl_state.typed_data(); args.tl_lane_ids = tl_lane_ids.typed_data();
  args.tl_valid = reinterpret_cast<const uint8_t*>(tl_valid.typed_data());
  args.out_ep = out_ep_metrics->typed_data(); args.out_steps = out_steps_done->typed_data();
  args.B = B; args.N = N; args.T = T; args.P = P; args.M_paths = M_paths; args.L_pts = L_pts; args.N_tl = N_tl;
  args.action_mode = action_mode; args.init_steps = init_steps; args.num_steps = num_steps;
  args.norm_act = normalize_actions; args.allow_inj = allow_injection;
  args.term_mask = term_mask; args.math_exact = math_exact;
  args.dt_d = dt;
  args.dt = static_cast<float>(dt);
  args.dt2 = static_cast<float>(dt * dt);
  args.max_acc_d = max_accel; args.max_acc = static_cast<float>(max_accel);
  args.max_steer_d = max_steering; args.max_steer = static_cast<float>(max_steering);

  run_vmax_expert_episode_core(args);
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxExpertEpisodeCpuFfi, VmaxExpertEpisodeCpuImpl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::PRED>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::S32>>()
        .Attr<int32_t>("action_mode").Attr<int32_t>("init_steps").Attr<int32_t>("num_steps")
        .Attr<double>("dt").Attr<double>("max_accel").Attr<double>("max_steering")
        .Attr<int32_t>("normalize_actions").Attr<int32_t>("allow_injection")
        .Attr<int32_t>("term_mask").Attr<int32_t>("math_exact"));

#endif  // VMAX_HAVE_XLA_FFI

/* ---------------- Module Methods ---------------- */

static PyObject* mod_set_num_threads(PyObject* Py_UNUSED(self), PyObject* args) {
  int n = 1;
  if (!PyArg_ParseTuple(args, "i", &n)) return nullptr;
  if (n < 1) n = 1;
  if (n > 64) n = 64;
  g_pool.desired_threads.store(n, std::memory_order_relaxed);
  Py_RETURN_NONE;
}

static PyObject* mod_get_num_threads(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  return PyLong_FromLong(g_pool.desired_threads.load(std::memory_order_relaxed));
}

static PyObject* mod_shutdown_pool(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  g_pool.shutdown();
  slab_pool_clear();
#ifdef VMAX_HAVE_XLA_FFI
  g_vmax_ffi_scratch.clear();
#endif
  Py_RETURN_NONE;
}

static PyObject* mod_ffi_capsules(PyObject* Py_UNUSED(self), PyObject* Py_UNUSED(ignored)) {
  PyObject* d = PyDict_New();
  if (!d) return nullptr;
#ifdef VMAX_HAVE_XLA_FFI
  PyObject* c1 = PyCapsule_New(reinterpret_cast<void*>(&VmaxExpertEpisodeCpuFfi), "xla._CUSTOM_CALL_TARGET", nullptr);
  if (!c1) { Py_DECREF(d); return nullptr; }
  PyDict_SetItemString(d, "vmax_expert_episode_cpu", c1);
  Py_DECREF(c1);
#endif
  return d;
}

static PyMethodDef vmax_cpu_eval_methods[] = {
    {"set_num_threads", mod_set_num_threads, METH_VARARGS, "Set worker thread count."},
    {"get_num_threads", mod_get_num_threads, METH_NOARGS, "Get worker thread count."},
    {"shutdown_pool", mod_shutdown_pool, METH_NOARGS, "Shutdown worker pool & clear slab cache."},
    {"ffi_capsules", mod_ffi_capsules, METH_NOARGS, "Return XLA CPU FFI PyCapsules."},
    {"alloc_aligned_slab", mod_alloc_aligned_slab, METH_VARARGS, "Acquire 64B-aligned recycled slab."},
    {"clear_aligned_slab_pool", mod_clear_aligned_slab_pool, METH_NOARGS, "Free cached aligned slabs."},
    {"set_aligned_slab_pool_limit", mod_set_aligned_slab_pool_limit, METH_VARARGS, "Set slab pool byte cap."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef vmax_cpu_eval_module = {
    PyModuleDef_HEAD_INIT,
    "_cpu_eval_c",
    "High-throughput C++17/AVX2 CPU simulation, obs, and all-14 metrics engine for V-MaxFX.",
    -1,
    vmax_cpu_eval_methods,
    nullptr, nullptr, nullptr, nullptr,
};

#if VM_CPU_HAVE_POSIX
static std::once_flag g_vmax_atfork_once;
// Acquire in strict runtime lock order:
// g_vmax_ffi_scratch.mu -> g_pool (call_mu -> mu) -> g_slab_mu.
static void vmax_atfork_prepare(void) {
  pthread_mutex_lock(&g_vmax_ffi_scratch.mu);
  g_pool.atfork_prepare();
  pthread_mutex_lock(&g_slab_mu);
}
static void vmax_atfork_parent(void) {
  pthread_mutex_unlock(&g_slab_mu);
  g_pool.atfork_parent();
  pthread_mutex_unlock(&g_vmax_ffi_scratch.mu);
}
static void vmax_atfork_child(void) {
  pthread_mutex_init(&g_slab_mu, nullptr);
  g_pool.atfork_child();
  pthread_mutex_init(&g_vmax_ffi_scratch.mu, nullptr);
}
#endif

}  // namespace

PyMODINIT_FUNC PyInit__cpu_eval_c(void) {
#if VM_CPU_HAVE_POSIX
  std::call_once(g_vmax_atfork_once, []() {
    pthread_atfork(vmax_atfork_prepare, vmax_atfork_parent, vmax_atfork_child);
  });
#endif
#if VM_CPU_HAVE_X86_SIMD
  __builtin_cpu_init();
  g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
  g_has_fma = __builtin_cpu_supports("fma") ? 1 : 0;
#endif
  AlignedSlabType.tp_name = "vmax._cpu_eval_c.AlignedSlab";
  AlignedSlabType.tp_basicsize = sizeof(AlignedSlabObject);
  AlignedSlabType.tp_dealloc = reinterpret_cast<destructor>(AlignedSlab_dealloc);
  AlignedSlabType.tp_as_buffer = &AlignedSlab_as_buffer;
  AlignedSlabType.tp_flags = Py_TPFLAGS_DEFAULT;
  AlignedSlabType.tp_doc = "64-byte aligned recycled memory slab.";
  if (PyType_Ready(&AlignedSlabType) < 0) return nullptr;
  VmaxCpuSessionType.tp_name = "vmax._cpu_eval_c.VmaxCpuSession";
  VmaxCpuSessionType.tp_basicsize = sizeof(VmaxCpuSessionObject);
  VmaxCpuSessionType.tp_dealloc = reinterpret_cast<destructor>(VmaxCpuSession_dealloc);
  VmaxCpuSessionType.tp_flags = Py_TPFLAGS_DEFAULT;
  VmaxCpuSessionType.tp_doc = "Zero-copy multi-threaded C++/AVX2 CPU evaluation session for V-MaxFX.";
  VmaxCpuSessionType.tp_methods = VmaxCpuSession_methods;
  VmaxCpuSessionType.tp_init = reinterpret_cast<initproc>(VmaxCpuSession_init);
  VmaxCpuSessionType.tp_new = PyType_GenericNew;
  if (PyType_Ready(&VmaxCpuSessionType) < 0) return nullptr;
  PyObject* m = PyModule_Create(&vmax_cpu_eval_module);
  if (!m) return nullptr;
  Py_INCREF(&AlignedSlabType);
  if (PyModule_AddObject(m, "AlignedSlab", reinterpret_cast<PyObject*>(&AlignedSlabType)) < 0) {
    Py_DECREF(&AlignedSlabType);
    Py_DECREF(m);
    return nullptr;
  }
  Py_INCREF(&VmaxCpuSessionType);
  if (PyModule_AddObject(m, "VmaxCpuSession", reinterpret_cast<PyObject*>(&VmaxCpuSessionType)) < 0) {
    Py_DECREF(&VmaxCpuSessionType);
    Py_DECREF(m);
    return nullptr;
  }
  return m;
}
