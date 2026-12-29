// Copyright 2026 V-MaxFX Contributors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
//
// Optional XLA FFI CUDA kernels for V-MaxFX (stateless, arbitrary batch rank,
// strict IEEE-754 fused roadgraph scan, all-14 V-Max algo_exact metrics CTA,
// and O(P) radix-select sorted roadgraph top-k, with transparent pure-JAX
// fallback on non-CUDA backends, under autodiff, or on unsupported dtypes).

#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kMaxRgSlots = 13;  // 1 lane + 4 al + 4 mi + 4 ed
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kDeg30Rad = 0.5235987901687622f;   // 0x3f060a92
constexpr float kDeg150Rad = 2.6179938316345215f;  // 0x40278d36
constexpr float kLaneThresh = 2.05f;               // 3.7 / 2 + 0.2
constexpr float kTimeDelta = 0.1f;

__device__ __forceinline__ int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ bool is_road_edge_type(int32_t t) {
  return (t == 15) | (t == 16);
}

__device__ __forceinline__ bool is_lane_center_type(int32_t t) {
  return (t == 1) | (t == 2);
}

__device__ __forceinline__ float canonicalize_sq(float sq) {
  return isnan(sq) ? -INFINITY : sq;
}

__device__ __forceinline__ bool argmin_better(float d_new, int32_t i_new, float d_cur, int32_t i_cur) {
  return (d_new < d_cur) | ((d_new == d_cur) & (i_new < i_cur));
}

__device__ __forceinline__ float sign_f32(float x) {
  if (isnan(x)) return x;
  return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

// NaN-propagating max/min matching JAX jnp.max / jnp.min / jnp.maximum semantics.
__device__ __forceinline__ float fmaxf_nan(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ float fminf_nan(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fminf(a, b);
}

// Exact match to JAX/XLA jnp.hypot(x, y) lowering (0-ULP parity, IEEE-754 Inf/NaN).
__device__ __forceinline__ float xla_hypot(float x, float y) {
  const float ax = fabsf(x), ay = fabsf(y);
  if (isinf(ax) || isinf(ay)) return INFINITY;
  if (isnan(ax) || isnan(ay)) return NAN;
  const float hi = fmaxf(ax, ay);
  const float lo = fminf(ax, ay);
  if (hi == 0.0f) return 0.0f;
  const float r = __fdiv_rn(lo, hi);
  return __fmul_rn(hi, sqrtf(__fadd_rn(1.0f, __fmul_rn(r, r))));
}

__device__ __forceinline__ void warp_reduce_argmin(float& val, int32_t& idx) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
    int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
    if (argmin_better(ov, oi, val, idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__device__ __noinline__ bool upstream_corner_overlap_1v1(
    float ax, float ay, float al, float aw, float ayaw,
    float bx, float by, float bl, float bw, float byaw) {
  const float ca = cosf(ayaw), sa = sinf(ayaw);
  const float cb = cosf(byaw), sb = sinf(byaw);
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
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float pa0 = __fadd_rn(__fmul_rn(cax[i], c), __fmul_rn(cay[i], s));
      float pa1 = __fadd_rn(__fmul_rn(cax[i], -s), __fmul_rn(cay[i], c));
      a0_min = fminf_nan(a0_min, pa0); a0_max = fmaxf_nan(a0_max, pa0);
      a1_min = fminf_nan(a1_min, pa1); a1_max = fmaxf_nan(a1_max, pa1);

      float pb0 = __fadd_rn(__fmul_rn(cbx[i], c), __fmul_rn(cby[i], s));
      float pb1 = __fadd_rn(__fmul_rn(cbx[i], -s), __fmul_rn(cby[i], c));
      b0_min = fminf_nan(b0_min, pb0); b0_max = fmaxf_nan(b0_max, pb0);
      b1_min = fminf_nan(b1_min, pb1); b1_max = fmaxf_nan(b1_max, pb1);
    }
    return ((fminf_nan(a0_max, b0_max) - fmaxf_nan(a0_min, b0_min)) > 0.0f) &&
           ((fminf_nan(a1_max, b1_max) - fmaxf_nan(a1_min, b1_min)) > 0.0f);
  };
  return check_axes(ca, sa) && check_axes(cb, sb);
}

__device__ __forceinline__ bool rel_center_overlap_1v1(
    float xa, float ya, float hla, float hwa, float ca, float sa,
    float xb, float yb, float hlb, float hwb, float cb, float sb) {
  if (!(hla > 0.0f && hwa > 0.0f && hlb > 0.0f && hwb > 0.0f)) return false;
  const float dx = xb - xa;
  const float dy = yb - ya;
  const float r_cc = fabsf(ca * cb + sa * sb);
  const float r_cs = fabsf(ca * sb - sa * cb);
  const float r1 = hla + hlb * r_cc + hwb * r_cs;
  const float r2 = hwa + hlb * r_cs + hwb * r_cc;
  const float r3 = hlb + hla * r_cc + hwa * r_cs;
  const float r4 = hwb + hla * r_cs + hwa * r_cc;
  const float p1 = fabsf(dx * ca + dy * sa);
  const float p2 = fabsf(-dx * sa + dy * ca);
  const float p3 = fabsf(dx * cb + dy * sb);
  const float p4 = fabsf(-dx * sb + dy * cb);
  return (p1 < r1) && (p2 < r2) && (p3 < r3) && (p4 < r4);
}

__device__ __forceinline__ float rel_angle_f32(float rdx, float rdy, float ca, float sa) {
  if (rdx == 0.0f && rdy == 0.0f) return 0.0f;
  const float n = hypotf(rdx, rdy);
  const float raw = (rdx * ca + rdy * sa) / n;
  if (isnan(raw)) return raw;
  const float dot = fminf(fmaxf(raw, -1.0f), 1.0f);
  return acosf(dot);
}

__device__ __forceinline__ bool non_sdc_valid_at(
    const uint8_t* __restrict__ log_v, int64_t obj_base, int32_t t0, int32_t t, int32_t allow_injection) {
  if (allow_injection || t <= t0) return log_v[obj_base + t] != 0;
  for (int32_t tau = t0; tau <= t; ++tau) {
    if (!log_v[obj_base + tau]) return false;
  }
  return true;
}

__device__ __forceinline__ void eval_ego_corners_4(
    float ex, float ey, float el, float ew, float ca, float sa, float* cx, float* cy) {
  const float hl = el * 0.5f, hw = ew * 0.5f;
  const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
  cx[0] = (lc + ws) + ex; cy[0] = (ls - wc) + ey;
  cx[1] = (lc - ws) + ex; cy[1] = (ls + wc) + ey;
  cx[2] = (-lc - ws) + ex; cy[2] = (-ls + wc) + ey;
  cx[3] = (-lc + ws) + ex; cy[3] = (-ls - wc) + ey;
}

template <bool USE_PRIOR>
__device__ __forceinline__ float eval_ed_offroad_4(
    const float* cx, const float* cy, const int32_t* ed_idx, int64_t base_p,
    const float* rg_x, const float* rg_y, const float* rg_dx, const float* rg_dy,
    const int32_t* rg_ids, const float* prior_dx = nullptr, const float* prior_dy = nullptr,
    const uint8_t* prior_same = nullptr) {
  bool any_off = false;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int32_t ie = ed_idx[c];
    const float nx = rg_x[base_p + ie], ny = rg_y[base_p + ie];
    const float nvx = rg_dx[base_p + ie], nvy = rg_dy[base_p + ie];
    float pvx, pvy;
    bool psame;
    if constexpr (USE_PRIOR) {
      pvx = prior_dx[base_p + ie];
      pvy = prior_dy[base_p + ie];
      psame = (prior_same[base_p + ie] != 0);
    } else {
      const int32_t ip = (ie > 0) ? (ie - 1) : 0;
      pvx = rg_dx[base_p + ip];
      pvy = rg_dy[base_p + ip];
      psame = (rg_ids[base_p + ie] == rg_ids[base_p + ip]);
    }
    const float tex = cx[c] - nx, tey = cy[c] - ny;
    const float cp = tex * nvy - tey * nvx;
    const float cp_prior = tex * pvy - tey * pvx;
    const float chosen = (psame && (cp_prior < cp)) ? cp_prior : cp;
    const float dx = nx - cx[c], dy = ny - cy[c];
    if (sqrtf(dx * dx + dy * dy) * sign_f32(chosen) > 0.0f) any_off = true;
  }
  return any_off ? 1.0f : 0.0f;
}

template <bool FULL_SIM>
__device__ __forceinline__ void warp_eval_kinematics(
    int32_t lane, int32_t b, int32_t N, int32_t T, int32_t sdc_idx, int32_t has_sdc,
    int32_t t_cur, int32_t t_dim, int32_t t0, int32_t allow_injection,
    float xa, float ya, float vxa, float vya, float eyaw, float el, float ew, float ca, float sa,
    const float* sdc_buf, int64_t sb,
    const float* log_x, const float* log_y, const float* log_vx, const float* log_vy,
    const float* log_yaw, const float* log_l, const float* log_w, const uint8_t* log_v,
    const uint8_t* is_sdc, const int32_t* obj_types,
    uint32_t& any_ov_out, int32_t& af_cert_out, int32_t& af_lat_out, float& min_ttc_out) {
  const float hla = 0.5f * fabsf(el), hwa = 0.5f * fabsf(ew);
  const float ra_bound = hla + hwa;
  const float rear_x = xa - (el * 0.4f) * ca, rear_y = ya - (el * 0.4f) * sa;
  const float bump_x = xa + (el * 0.5f) * ca, bump_y = ya + (el * 0.5f) * sa;
  const bool ego_stopped = (vxa * vxa + vya * vya) < 2.5e-3f;
  const bool ego_nonzero = (hla > 0.0f) && (hwa > 0.0f);
  const int64_t b_obj = static_cast<int64_t>(b) * N;

  uint32_t ov_hit = 0u;
  int32_t af_cert = 0, af_lat = 0;
  float min_ttc = 5.0f;

  for (int32_t j = lane; j < N; j += 32) {
    const bool is_self = (j == sdc_idx);
    const bool is_sdc_j = (is_sdc[b_obj + j] != 0);
    if (is_self && is_sdc_j) continue;

    const int64_t jbase = (b_obj + j) * T;
    const int64_t joff = jbase + t_cur;
    if constexpr (FULL_SIM) {
      if (!log_v[joff]) continue;
    } else {
      const uint8_t jv = (is_self && has_sdc)
          ? (sdc_buf[sb + 5 * T + t_cur] != 0.0f ? 1u : 0u)
          : (non_sdc_valid_at(log_v, jbase, t0, t_cur, allow_injection) ? 1u : 0u);
      if (!jv) continue;
    }

    const bool use_sdc_ego = !FULL_SIM && is_self && (has_sdc != 0);
    const float xb = use_sdc_ego ? xa : log_x[joff];
    const float yb = use_sdc_ego ? ya : log_y[joff];
    const float vxb = use_sdc_ego ? vxa : log_vx[joff];
    const float vyb = use_sdc_ego ? vya : log_vy[joff];
    const float yawb = use_sdc_ego ? eyaw : log_yaw[joff];
    const int64_t jdim = FULL_SIM ? joff : (jbase + t_dim);
    const float lb = log_l[jdim], wb = log_w[jdim];
    const float hlb = 0.5f * fabsf(lb), hwb = 0.5f * fabsf(wb);
    const float cb = cosf(yawb), sb_ang = sinf(yawb);

    bool hit_ov = false;
    if (has_sdc && !is_self && ego_nonzero && hlb > 0.0f && hwb > 0.0f) {
      const float r_sum = ra_bound + hlb + hwb + 1e-3f;
      if (fabsf(xb - xa) <= r_sum && fabsf(yb - ya) <= r_sum) {
        hit_ov = rel_center_overlap_1v1(xa, ya, hla, hwa, ca, sa, xb, yb, hlb, hwb, cb, sb_ang);
        if (hit_ov && !is_sdc_j) ov_hit = 1u;
      }
    }

    if (hit_ov && !is_self && j >= 1) {
      const int32_t ot = obj_types[b_obj + j];
      const bool is_vru = (ot == 2) || (ot == 3);
      const bool j_stopped = (vxb * vxb + vyb * vyb) < 2.5e-3f;
      if (is_vru || j_stopped) {
        af_cert += 1;
      } else if (!ego_stopped) {
        const float rel_ang = rel_angle_f32(xb - rear_x, yb - rear_y, ca, sa);
        const bool is_rear = (rel_ang > kDeg150Rad);
        const bool is_front = upstream_corner_overlap_1v1(bump_x, bump_y, 0.0f, ew, eyaw, xb, yb, lb, wb, yawb);
        if (is_front) af_cert += 1;
        else if (!is_rear) af_lat += 1;
      }
    }

    if (!is_self && ego_nonzero && hlb > 0.0f && hwb > 0.0f) {
      const float rel_ang = rel_angle_f32(xb - rear_x, yb - rear_y, ca, sa);
      if (rel_ang < kDeg30Rad) {
        const float r_cc = fabsf(ca * cb + sa * sb_ang), r_cs = fabsf(ca * sb_ang - sa * cb);
        const float r1 = hla + hlb * r_cc + hwb * r_cs, r2 = hwa + hlb * r_cs + hwb * r_cc;
        const float r3 = hlb + hla * r_cc + hwa * r_cs, r4 = hwb + hla * r_cs + hwa * r_cc;
        const float dx0 = xb - xa, dy0 = yb - ya, dvx = vxb - vxa, dvy = vyb - vya;
        const float a1 = dx0 * ca + dy0 * sa, b1 = dvx * ca + dvy * sa;
        const float a2 = -dx0 * sa + dy0 * ca, b2 = -dvx * sa + dvy * ca;
        const float a3 = dx0 * cb + dy0 * sb_ang, b3 = dvx * cb + dvy * sb_ang;
        const float a4 = -dx0 * sb_ang + dy0 * cb, b4 = -dvx * sb_ang + dvy * cb;
        for (int k = 0; k < 50; ++k) {
          const float tk = static_cast<float>(k) * kTimeDelta;
          if (tk >= min_ttc) break;
          if (fabsf(a1 + b1 * tk) < r1 && fabsf(a2 + b2 * tk) < r2 &&
              fabsf(a3 + b3 * tk) < r3 && fabsf(a4 + b4 * tk) < r4) {
            min_ttc = tk;
            break;
          }
        }
      }
    }
  }
  any_ov_out = __ballot_sync(0xFFFFFFFFu, ov_hit != 0u);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    af_cert += __shfl_down_sync(0xFFFFFFFFu, af_cert, off);
    af_lat += __shfl_down_sync(0xFFFFFFFFu, af_lat, off);
    min_ttc = fminf(min_ttc, __shfl_down_sync(0xFFFFFFFFu, min_ttc, off));
  }
  af_cert_out = af_cert;
  af_lat_out = af_lat;
  min_ttc_out = min_ttc;
}

template <bool FROM_SDC_BUF>
__device__ __forceinline__ void warp_eval_comfort_window(
    int32_t lane, int32_t c_start, int32_t T, int64_t off_base,
    const float* yaw_p, const float* vx_p, const float* vy_p, const uint8_t* v_p,
    float* s_cmf_uy, float* s_cmf_tv, float* s_cmf_lv,
    int32_t need_rew, float* out_v, uint8_t* out_m, float* out_rew) {
  uint32_t cmf_valid_lane = 1u;
  if (lane < 10) {
    const int32_t kt = c_start + lane;
    const float yk = FROM_SDC_BUF ? yaw_p[off_base + 4 * T + kt] : yaw_p[off_base + kt];
    const float vxk = FROM_SDC_BUF ? vx_p[off_base + 2 * T + kt] : vx_p[off_base + kt];
    const float vyk = FROM_SDC_BUF ? vy_p[off_base + 3 * T + kt] : vy_p[off_base + kt];
    const float ck = cosf(yk), sk = sinf(yk);
    s_cmf_uy[lane] = yk;
    s_cmf_tv[lane] = -sk * vxk + ck * vyk;
    s_cmf_lv[lane] = ck * vxk + sk * vyk;
    if (!FROM_SDC_BUF && v_p != nullptr) cmf_valid_lane = v_p[off_base + kt] ? 1u : 0u;
  }
  const uint32_t cmf_v_ballot = FROM_SDC_BUF ? 0x3FFu : __ballot_sync(0xFFFFFFFFu, cmf_valid_lane != 0u);
  __syncwarp();
  if (lane == 0) {
    float adj = 0.0f, prev_y = s_cmf_uy[0];
    for (int k = 1; k < 10; ++k) {
      const float cur_y = s_cmf_uy[k];
      adj += nearbyintf((cur_y - prev_y) / kTwoPi);
      prev_y = cur_y;
      s_cmf_uy[k] = cur_y - kTwoPi * adj;
    }
    const float d1_c2 = __uint_as_float(0x27278ddeu);
    const float d2_p = __uint_as_float(0x41e49249u);
    const float d2_m = __uint_as_float(0xc1649249u);
    const float d2_c = __uint_as_float(0xc1e49249u);
    float max_abs_lat_a = 0.0f, min_lon_a = INFINITY, max_lon_a = -INFINITY;
    float max_abs_jerk = 0.0f, max_abs_yr = 0.0f, max_abs_ya = 0.0f;
    for (int k = 0; k < 6; ++k) {
      float la = -2.0f * s_cmf_tv[k] - s_cmf_tv[k + 1] + d1_c2 * s_cmf_tv[k + 2] + s_cmf_tv[k + 3] + 2.0f * s_cmf_tv[k + 4];
      float lo = -2.0f * s_cmf_lv[k] - s_cmf_lv[k + 1] + d1_c2 * s_cmf_lv[k + 2] + s_cmf_lv[k + 3] + 2.0f * s_cmf_lv[k + 4];
      float jk = d2_p * s_cmf_lv[k] + d2_m * s_cmf_lv[k + 1] + d2_c * s_cmf_lv[k + 2] + d2_m * s_cmf_lv[k + 3] + d2_p * s_cmf_lv[k + 4];
      float yr = -2.0f * s_cmf_uy[k] - s_cmf_uy[k + 1] + d1_c2 * s_cmf_uy[k + 2] + s_cmf_uy[k + 3] + 2.0f * s_cmf_uy[k + 4];
      float ya = d2_p * s_cmf_uy[k] + d2_m * s_cmf_uy[k + 1] + d2_c * s_cmf_uy[k + 2] + d2_m * s_cmf_uy[k + 3] + d2_p * s_cmf_uy[k + 4];
      max_abs_lat_a = fmaxf_nan(max_abs_lat_a, fabsf(la));
      min_lon_a = fminf_nan(min_lon_a, lo);
      max_lon_a = fmaxf_nan(max_lon_a, lo);
      max_abs_jerk = fmaxf_nan(max_abs_jerk, fabsf(jk));
      max_abs_yr = fmaxf_nan(max_abs_yr, fabsf(yr));
      max_abs_ya = fmaxf_nan(max_abs_ya, fabsf(ya));
    }
    const bool comf_ok = (max_abs_lat_a <= 2.0f) && (min_lon_a >= -4.05f) && (max_lon_a <= 2.40f) &&
                         (max_abs_jerk <= 8.3f) && (max_abs_ya <= 2.2f) && (max_abs_yr <= 0.95f);
    *out_v = comf_ok ? 1.0f : 0.0f;
    if (out_m != nullptr) *out_m = ((cmf_v_ballot & 0x3FFu) == 0x3FFu) ? 1u : 0u;
    if (out_rew != nullptr) {
      if (need_rew) {
        float v0 = expf(-fmaxf_nan(0.0f, max_abs_lat_a - 2.0f));
        float v1 = expf(-fmaxf_nan(0.0f, -min_lon_a - 4.05f)) * expf(-fmaxf_nan(0.0f, max_lon_a - 2.40f));
        float v2 = expf(-fmaxf_nan(0.0f, max_abs_jerk - 8.3f));
        float v3 = expf(-fmaxf_nan(0.0f, max_abs_ya - 2.2f));
        float v4 = expf(-fmaxf_nan(0.0f, max_abs_yr - 0.95f));
        float w0 = expf(-v0), w1 = expf(-v1), w2 = expf(-v2), w3 = expf(-v3), w4 = expf(-v4);
        *out_rew = (v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4) / (w0 + w1 + w2 + w3 + w4);
      } else {
        *out_rew = 0.0f;
      }
    }
  }
}

__device__ __forceinline__ float warp_eval_redlight_tl(
    int32_t lane, int32_t b, int32_t t_cur, int32_t T, int32_t N_tl,
    int32_t cur_id, int32_t last_id, const int32_t* tl_state, const int32_t* tl_lane_ids) {
  bool closed_hit = false;
  const int64_t tl_base = static_cast<int64_t>(b) * N_tl;
  for (int32_t k = lane; k < N_tl; k += 32) {
    const int64_t toff = (tl_base + k) * T + t_cur;
    const int32_t st = tl_state[toff];
    const bool is_red = (st == 1) || (st == 4) || (st == 7);
    if (is_red && tl_lane_ids[toff] == cur_id) closed_hit = true;
  }
  const uint32_t any_closed = __ballot_sync(0xFFFFFFFFu, closed_hit);
  return ((last_id != cur_id) && (any_closed != 0u)) ? 1.0f : 0.0f;
}

__device__ __forceinline__ void eval_lane_metrics_scalar(
    int64_t base_p, int32_t lane_idx, const int32_t* al_idx, const int32_t* mi_idx,
    float espd, float max_exp_spd, int32_t af_cert, int32_t af_lat,
    const float* s_cx, const float* s_cy,
    const float* rg_x, const float* rg_y, const float* rg_dx, const float* rg_dy, const int32_t* rg_types,
    float& out_sl, float& out_oml, float& out_afc, float& out_ddc) {
  const int32_t ltype = rg_types[base_p + lane_idx];
  const float sl_rg = (ltype == 1) ? static_cast<float>(70.0 / 2.237) : static_cast<float>(45.0 / 2.237);
  const float lims[4] = {
      static_cast<float>(25.0 / 2.237), static_cast<float>(35.0 / 2.237),
      static_cast<float>(45.0 / 2.237), static_cast<float>(70.0 / 2.237),
  };
  int32_t sl_i = 0;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (!(lims[k] >= max_exp_spd)) sl_i += 1;
  }
  if (sl_i > 3) sl_i = 3;
  const float sl_eff = (ltype == 1) ? fmaxf(sl_rg, lims[sl_i]) : fminf(sl_rg, lims[sl_i]);
  const float over = espd - sl_eff;
  out_sl = (over > 0.0f) ? over : 0.0f;

  const float lcx = rg_x[base_p + lane_idx], lcy = rg_y[base_p + lane_idx];
  const float ltx = rg_dx[base_p + lane_idx], lty = rg_dy[base_p + lane_idx];
  float max_lat_ml = 0.0f;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    max_lat_ml = fmaxf_nan(max_lat_ml, fabsf((s_cx[c] - lcx) * (-lty) + (s_cy[c] - lcy) * ltx));
  }
  const bool ego_on_ml = (max_lat_ml > kLaneThresh);
  out_oml = ego_on_ml ? __fmul_rn(espd, kTimeDelta) : 0.0f;
  out_afc = static_cast<float>(af_cert + (ego_on_ml ? af_lat : 0));

  float max_lat_al = 0.0f, max_lat_mi = 0.0f;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int32_t ia = al_idx[c], im = mi_idx[c];
    max_lat_al = fmaxf_nan(max_lat_al, fabsf((s_cx[c] - rg_x[base_p + ia]) * (-rg_dy[base_p + ia]) +
                                              (s_cy[c] - rg_y[base_p + ia]) * rg_dx[base_p + ia]));
    max_lat_mi = fmaxf_nan(max_lat_mi, fabsf((s_cx[c] - rg_x[base_p + im]) * (-rg_dy[base_p + im]) +
                                              (s_cy[c] - rg_y[base_p + im]) * rg_dx[base_p + im]));
  }
  const bool ego_ww = (max_lat_al > kLaneThresh) && (max_lat_mi <= kLaneThresh);
  out_ddc = ego_ww ? __fmul_rn(kTimeDelta, espd) : 0.0f;
}

// ============================================================================
// 1. Standalone fused 1D roadgraph scan (lane center + DDC + algo_exact offroad)
// ============================================================================

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 4) void vmax_fused_rg_scan_kernel(
    const float* __restrict__ ego_x,
    const float* __restrict__ ego_y,
    const float* __restrict__ ego_z,
    const float* __restrict__ ego_dir_x,
    const float* __restrict__ ego_dir_y,
    const float* __restrict__ ego_corners_xy,  // [B, 4, 2]
    const float* __restrict__ rg_x,            // [B, P]
    const float* __restrict__ rg_y,            // [B, P]
    const float* __restrict__ rg_z,            // [B, P]
    const float* __restrict__ rg_dx,           // [B, P]
    const float* __restrict__ rg_dy,           // [B, P]
    const int32_t* __restrict__ rg_types,      // [B, P]
    const uint8_t* __restrict__ rg_valid,      // [B, P]
    int32_t* __restrict__ out_lane_idx,        // [B]
    int32_t* __restrict__ out_idx_al,          // [B, 4]
    int32_t* __restrict__ out_idx_mi,          // [B, 4]
    int32_t* __restrict__ out_idx_ed,          // [B, 4]
    float* __restrict__ out_max_win_sq,        // [B]
    int64_t P,
    int32_t need_lane_idx,
    int32_t need_ddc,
    int32_t need_offroad) {
  constexpr int kWarps = BLOCK_THREADS / 32;
  const int64_t b = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float ex = ego_x[b];
  const float ey = ego_y[b];
  const float ez = ego_z[b];
  const float edx = ego_dir_x[b];
  const float edy = ego_dir_y[b];

  float cx[4], cy[4];
  const float* c_ptr = ego_corners_xy + b * 8;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    cx[c] = c_ptr[2 * c];
    cy[c] = c_ptr[2 * c + 1];
  }

  float best_d[kMaxRgSlots];
  int32_t best_i[kMaxRgSlots];
  #pragma unroll
  for (int s = 0; s < kMaxRgSlots; ++s) {
    best_d[s] = INFINITY;
    best_i[s] = INT_MAX;
  }

  const int64_t base = b * P;
  const float* rx = rg_x + base;
  const float* ry = rg_y + base;
  const float* rz = rg_z + base;
  const float* rdx = rg_dx + base;
  const float* rdy = rg_dy + base;
  const int32_t* rty = rg_types + base;
  const uint8_t* rv = rg_valid + base;

  const bool do_lane = (need_lane_idx != 0);
  const bool do_ddc = (need_ddc != 0);
  const bool do_off = (need_offroad != 0);
  const bool do_lc = do_lane || do_ddc;
  const bool do_corners = do_ddc || do_off;

  auto process_pt = [&](int32_t pi) {
    const int32_t t = rty[pi];
    const bool is_lc = do_lc && is_lane_center_type(t);
    const bool is_ed = do_off && is_road_edge_type(t);
    if (!is_lc && !is_ed) return;

    const float px = rx[pi];
    const float py = ry[pi];
    const float dz = (rz[pi] - ez) * 2.0f;
    const float dz2 = dz * dz;

    if (do_lane && is_lc) {
      const float dx = px - ex;
      const float dy = py - ey;
      const float d = canonicalize_sq(dx * dx + dy * dy + dz2);
      if (argmin_better(d, pi, best_d[0], best_i[0])) {
        best_d[0] = d;
        best_i[0] = pi;
      }
    }

    if (do_corners) {
      bool is_al = false;
      bool is_mi = false;
      if (do_ddc && is_lc) {
        const bool dot_ge = (rdx[pi] * edx + rdy[pi] * edy) >= 0.0f;
        is_al = dot_ge;
        is_mi = !dot_ge;
      }
      if (is_al || is_mi || is_ed) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float dx = px - cx[c];
          const float dy = py - cy[c];
          const float dc = canonicalize_sq(dx * dx + dy * dy + dz2);
          if (is_al && argmin_better(dc, pi, best_d[1 + c], best_i[1 + c])) {
            best_d[1 + c] = dc;
            best_i[1 + c] = pi;
          }
          if (is_mi && argmin_better(dc, pi, best_d[5 + c], best_i[5 + c])) {
            best_d[5 + c] = dc;
            best_i[5 + c] = pi;
          }
          if (is_ed && argmin_better(dc, pi, best_d[9 + c], best_i[9 + c])) {
            best_d[9 + c] = dc;
            best_i[9 + c] = pi;
          }
        }
      }
    }
  };

  const int64_t p_vec = P & ~15LL;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(rv) & 15u) == 0u);
  for (int64_t i = static_cast<int64_t>(tid) * 16; i < p_vec; i += static_cast<int64_t>(BLOCK_THREADS) * 16) {
    uint4 v16;
    if (aligned16) {
      v16 = *reinterpret_cast<const uint4*>(rv + i);
    } else {
      uint32_t w[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        int64_t o = i + k * 4;
        w[k] = static_cast<uint32_t>(rv[o]) |
               (static_cast<uint32_t>(rv[o + 1]) << 8) |
               (static_cast<uint32_t>(rv[o + 2]) << 16) |
               (static_cast<uint32_t>(rv[o + 3]) << 24);
      }
      v16 = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
    uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t v4 = words[k];
      if (v4 == 0u) continue;
      int32_t base4 = static_cast<int32_t>(i + k * 4);
      #pragma unroll
      for (int ln = 0; ln < 4; ++ln) {
        if ((v4 & (0xFFu << (ln * 8))) == 0u) continue;
        process_pt(base4 + ln);
      }
    }
  }
  if (tid < (P - p_vec)) {
    const int32_t pi = static_cast<int32_t>(p_vec + tid);
    if (rv[pi]) process_pt(pi);
  }

  __shared__ float smem_d[kMaxRgSlots][kWarps];
  __shared__ int32_t smem_i[kMaxRgSlots][kWarps];

  #pragma unroll
  for (int s = 0; s < kMaxRgSlots; ++s) {
    warp_reduce_argmin(best_d[s], best_i[s]);
    if (lane == 0) {
      smem_d[s][warp] = best_d[s];
      smem_i[s][warp] = best_i[s];
    }
  }
  __syncthreads();

  if (tid < kMaxRgSlots) {
    float bd = smem_d[tid][0];
    int32_t bi = smem_i[tid][0];
    #pragma unroll
    for (int w = 1; w < kWarps; ++w) {
      float wd = smem_d[tid][w];
      int32_t wi = smem_i[tid][w];
      if (argmin_better(wd, wi, bd, bi)) {
        bd = wd;
        bi = wi;
      }
    }
    smem_d[tid][0] = bd;
    smem_i[tid][0] = (bi == INT_MAX) ? 0 : bi;
  }
  __syncthreads();

  if (tid == 0) {
    out_lane_idx[b] = do_lane ? smem_i[0][0] : 0;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      out_idx_al[b * 4 + c] = do_ddc ? smem_i[1 + c][0] : 0;
      out_idx_mi[b * 4 + c] = do_ddc ? smem_i[5 + c][0] : 0;
      out_idx_ed[b * 4 + c] = do_off ? smem_i[9 + c][0] : 0;
    }

    bool any_active = false;
    float max_w = -INFINITY;
    if (do_lane) {
      max_w = smem_d[0][0];
      any_active = true;
    }
    if (do_ddc) {
      #pragma unroll
      for (int s = 1; s <= 8; ++s) {
        max_w = any_active ? fmaxf(max_w, smem_d[s][0]) : smem_d[s][0];
        any_active = true;
      }
    }
    if (do_off) {
      #pragma unroll
      for (int s = 9; s <= 12; ++s) {
        max_w = any_active ? fmaxf(max_w, smem_d[s][0]) : smem_d[s][0];
        any_active = true;
      }
    }
    out_max_win_sq[b] = any_active ? max_w : 0.0f;
  }
}

ffi::Error VmaxFusedRgScanImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> ego_x,
    ffi::Buffer<ffi::F32> ego_y,
    ffi::Buffer<ffi::F32> ego_z,
    ffi::Buffer<ffi::F32> ego_dir_x,
    ffi::Buffer<ffi::F32> ego_dir_y,
    ffi::Buffer<ffi::F32> ego_corners_xy,
    ffi::Buffer<ffi::F32> rg_x,
    ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx,
    ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_types,
    ffi::Buffer<ffi::PRED> rg_valid,
    ffi::ResultBuffer<ffi::S32> out_lane_idx,
    ffi::ResultBuffer<ffi::S32> out_idx_al,
    ffi::ResultBuffer<ffi::S32> out_idx_mi,
    ffi::ResultBuffer<ffi::S32> out_idx_ed,
    ffi::ResultBuffer<ffi::F32> out_max_win_sq,
    int32_t need_lane_idx,
    int32_t need_ddc,
    int32_t need_offroad) {
  auto dims = rg_x.dimensions();
  if (dims.size() < 1) {
    return ffi::Error::InvalidArgument("rg_x must have at least 1 dimension");
  }
  const int64_t P = dims[dims.size() - 1];
  if (P <= 0) {
    return ffi::Error::InvalidArgument("roadgraph num_points must be > 0");
  }
  int64_t B = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    B *= dims[i];
  }
  if (B == 0) return ffi::Error::Success();
  if (P <= 4096) {
    vmax_fused_rg_scan_kernel<128><<<static_cast<unsigned int>(B), 128, 0, stream>>>(
        ego_x.typed_data(), ego_y.typed_data(), ego_z.typed_data(),
        ego_dir_x.typed_data(), ego_dir_y.typed_data(), ego_corners_xy.typed_data(),
        rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
        rg_dx.typed_data(), rg_dy.typed_data(), rg_types.typed_data(),
        reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
        out_lane_idx->typed_data(), out_idx_al->typed_data(), out_idx_mi->typed_data(),
        out_idx_ed->typed_data(), out_max_win_sq->typed_data(),
        P, need_lane_idx, need_ddc, need_offroad);
  } else {
    vmax_fused_rg_scan_kernel<256><<<static_cast<unsigned int>(B), 256, 0, stream>>>(
        ego_x.typed_data(), ego_y.typed_data(), ego_z.typed_data(),
        ego_dir_x.typed_data(), ego_dir_y.typed_data(), ego_corners_xy.typed_data(),
        rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
        rg_dx.typed_data(), rg_dy.typed_data(), rg_types.typed_data(),
        reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
        out_lane_idx->typed_data(), out_idx_al->typed_data(), out_idx_mi->typed_data(),
        out_idx_ed->typed_data(), out_max_win_sq->typed_data(),
        P, need_lane_idx, need_ddc, need_offroad);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 2. Fused ALL-14 V-Max algo_exact metrics + comfort_reward + prev_prog + max_rg_sq
//    High-occupancy (__launch_bounds__(256, 3)), balanced warp assignment,
//    0-ULP xla_hypot parity, zero local-memory stack frame!
// ============================================================================

template <int RG_WARPS>
__global__ void vmax_all14_metrics_algo_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y, const float* __restrict__ sim_z,
    const float* __restrict__ sim_vx, const float* __restrict__ sim_vy, const float* __restrict__ sim_yaw,
    const float* __restrict__ sim_l, const float* __restrict__ sim_w, const uint8_t* __restrict__ sim_v,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const int32_t* __restrict__ timestep,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y, const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ prior_dx, const float* __restrict__ prior_dy, const uint8_t* __restrict__ prior_same,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    float* __restrict__ out_logdiv_v, uint8_t* __restrict__ out_logdiv_m,
    float* __restrict__ out_overlap_v, uint8_t* __restrict__ out_overlap_m,
    float* __restrict__ out_offroad_v,
    float* __restrict__ out_ww_v, uint8_t* __restrict__ out_ww_m,
    float* __restrict__ out_prog_v, uint8_t* __restrict__ out_prog_m,
    float* __restrict__ out_offroute_v, uint8_t* __restrict__ out_offroute_m,
    float* __restrict__ out_redlight_v,
    float* __restrict__ out_ttc_v,
    float* __restrict__ out_afc_v,
    float* __restrict__ out_comfort_v, uint8_t* __restrict__ out_comfort_m,
    float* __restrict__ out_speedlim_v,
    float* __restrict__ out_oml_v,
    float* __restrict__ out_ddc_v,
    float* __restrict__ out_progratio_v,
    float* __restrict__ out_comfort_rew,
    float* __restrict__ out_prev_prog,
    float* __restrict__ out_max_rg_sq,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t N_tl,
    int32_t ts_is_scalar, int32_t use_rg_prior, int32_t need_comfort_reward, int32_t need_prev_prog) {
  constexpr int kRgThreads = RG_WARPS * 32;
  constexpr int kSpWarps = 6 - RG_WARPS;  // RG_WARPS=2 -> 4 SP warps; RG_WARPS=4 -> 2 SP warps
  constexpr int kSpEnd = 192;            // Warps 0..5 = RG + SP; Warp 6 = kin; Warp 7 = progratio + comfort + max_spd
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;  // 256 threads

  __shared__ int32_t s_t_raw, s_t_cur, s_sdc_idx;
  __shared__ uint8_t s_has_sdc, s_sdc_valid, s_sdc_prev_valid;
  __shared__ float s_ego[17];
  __shared__ float s_cx[4], s_cy[4];
  __shared__ float s_front_cur[2], s_front_prev[2];
  __shared__ float s_max_exp_spd;
  __shared__ int32_t s_af_certain, s_af_lat_only;

  __shared__ float s_rg_d[kMaxRgSlots][RG_WARPS];
  __shared__ int32_t s_rg_i[kMaxRgSlots][RG_WARPS];
  __shared__ float s_sp_min_cur[128], s_sp_min_prev[128];
  __shared__ int32_t s_sp_arg_cur[128], s_sp_arg_prev[128];
  __shared__ int32_t s_sp_vcnt[128];
  __shared__ uint8_t s_sp_onr[128];
  __shared__ float s_exp_cum[128];
  __shared__ float s_cmf_lvel[10], s_cmf_tvel[10], s_cmf_uyaw[10];

  if (tid == 0) {
    const int32_t t_raw = ts_is_scalar ? timestep[0] : timestep[b];
    const int32_t t_cur = clamp_i32((t_raw < 0) ? (t_raw + T) : t_raw, 0, T - 1);
    const int32_t raw_prev = t_raw - 1;
    const int32_t t_prev_ds = clamp_i32((raw_prev < 0) ? (raw_prev + T) : raw_prev, 0, T - 1);
    const int32_t t_prev_rl = t_prev_ds;
    s_t_raw = t_raw;
    s_t_cur = t_cur;

    const int64_t b_off = static_cast<int64_t>(b) * N;
    int32_t sdc_idx = 0;
    uint8_t has_sdc = 0;
    for (int32_t i = 0; i < N; ++i) {
      if (is_sdc[b_off + i]) { sdc_idx = i; has_sdc = 1; break; }
    }
    s_sdc_idx = sdc_idx;
    s_has_sdc = has_sdc;

    const int64_t off = (b_off + sdc_idx) * T;
    const float ex = sim_x[off + t_cur], ey = sim_y[off + t_cur], ez = sim_z[off + t_cur];
    const float evx = sim_vx[off + t_cur], evy = sim_vy[off + t_cur];
    const float eyaw = sim_yaw[off + t_cur], el = sim_l[off + t_cur], ew = sim_w[off + t_cur];
    const uint8_t esv = sim_v[off + t_cur] ? 1 : 0;
    const float ca = cosf(eyaw), sa = sinf(eyaw);
    const float espd = xla_hypot(evx, evy);

    const float oh_x = has_sdc ? ex : 0.0f;
    const float oh_y = has_sdc ? ey : 0.0f;
    const uint8_t oh_sv = has_sdc ? esv : 0;
    const float oh_px = has_sdc ? sim_x[off + t_prev_ds] : 0.0f;
    const float oh_py = has_sdc ? sim_y[off + t_prev_ds] : 0.0f;
    const uint8_t oh_psv = (has_sdc && sim_v[off + t_prev_ds]) ? 1 : 0;
    const float lx_cur = has_sdc ? log_x[off + t_cur] : 0.0f;
    const float ly_cur = has_sdc ? log_y[off + t_cur] : 0.0f;
    const uint8_t lv_cur = (has_sdc && log_v[off + t_cur]) ? 1 : 0;

    s_ego[0] = ex; s_ego[1] = ey; s_ego[2] = ez;
    s_ego[3] = evx; s_ego[4] = evy; s_ego[5] = eyaw;
    s_ego[6] = el; s_ego[7] = ew; s_ego[8] = ca; s_ego[9] = sa;
    s_ego[10] = espd;
    s_ego[11] = oh_px; s_ego[12] = oh_py;
    s_ego[13] = has_sdc ? log_x[off + 0] : 0.0f;
    s_ego[14] = has_sdc ? log_y[off + 0] : 0.0f;
    s_ego[15] = has_sdc ? log_x[off + (T - 1)] : 0.0f;
    s_ego[16] = has_sdc ? log_y[off + (T - 1)] : 0.0f;
    s_sdc_valid = oh_sv;
    s_sdc_prev_valid = oh_psv;

    eval_ego_corners_4(ex, ey, el, ew, ca, sa, s_cx, s_cy);

    const float hl = 0.5f * el;
    s_front_cur[0] = ex + hl * ca;
    s_front_cur[1] = ey + hl * sa;
    const float pyaw_rl = sim_yaw[off + t_prev_rl];
    const float phl_rl = 0.5f * sim_l[off + t_prev_rl];
    s_front_prev[0] = sim_x[off + t_prev_rl] + phl_rl * cosf(pyaw_rl);
    s_front_prev[1] = sim_y[off + t_prev_rl] + phl_rl * sinf(pyaw_rl);

    const float ldx = oh_x - lx_cur, ldy = oh_y - ly_cur;
    out_logdiv_v[b] = sqrtf(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
    out_logdiv_m[b] = (oh_sv & lv_cur) ? 1 : 0;
  }
  __syncthreads();

  const int32_t t_cur = s_t_cur;
  const int32_t sdc_idx = s_sdc_idx;

  if (tid < kRgThreads) {
    // Warps 0 .. RG_WARPS-1: Fused 13-slot Roadgraph Scan
    const float ex = s_ego[0], ey = s_ego[1], ez = s_ego[2];
    const float edx = s_ego[8], edy = s_ego[9];
    const float c0x = s_cx[0], c0y = s_cy[0], c1x = s_cx[1], c1y = s_cy[1];
    const float c2x = s_cx[2], c2y = s_cy[2], c3x = s_cx[3], c3y = s_cy[3];

    float best_d[kMaxRgSlots];
    int32_t best_i[kMaxRgSlots];
    #pragma unroll
    for (int s = 0; s < kMaxRgSlots; ++s) { best_d[s] = INFINITY; best_i[s] = INT_MAX; }

    const int64_t base_p = static_cast<int64_t>(b) * P;
    const float* rx = rg_x + base_p;
    const float* ry = rg_y + base_p;
    const float* rz = rg_z + base_p;
    const float* rdx = rg_dx + base_p;
    const float* rdy = rg_dy + base_p;
    const int32_t* rty = rg_types + base_p;
    const uint8_t* rv = rg_valid + base_p;

    auto process_pt = [&](int32_t pi) {
      const int32_t t = rty[pi];
      const bool is_lc = is_lane_center_type(t);
      const bool is_ed = is_road_edge_type(t);
      if (!is_lc && !is_ed) return;
      const float px = rx[pi], py = ry[pi];
      const float dz = (rz[pi] - ez) * 2.0f;
      const float dz2 = dz * dz;
      if (is_lc) {
        const float dx = px - ex, dy = py - ey;
        const float d = canonicalize_sq(dx * dx + dy * dy + dz2);
        if (argmin_better(d, pi, best_d[0], best_i[0])) { best_d[0] = d; best_i[0] = pi; }
        const bool dot_ge = (rdx[pi] * edx + rdy[pi] * edy) >= 0.0f;
        const int bs = dot_ge ? 1 : 5;
        const float d0 = canonicalize_sq((px - c0x) * (px - c0x) + (py - c0y) * (py - c0y) + dz2);
        if (argmin_better(d0, pi, best_d[bs + 0], best_i[bs + 0])) { best_d[bs + 0] = d0; best_i[bs + 0] = pi; }
        const float d1 = canonicalize_sq((px - c1x) * (px - c1x) + (py - c1y) * (py - c1y) + dz2);
        if (argmin_better(d1, pi, best_d[bs + 1], best_i[bs + 1])) { best_d[bs + 1] = d1; best_i[bs + 1] = pi; }
        const float d2 = canonicalize_sq((px - c2x) * (px - c2x) + (py - c2y) * (py - c2y) + dz2);
        if (argmin_better(d2, pi, best_d[bs + 2], best_i[bs + 2])) { best_d[bs + 2] = d2; best_i[bs + 2] = pi; }
        const float d3 = canonicalize_sq((px - c3x) * (px - c3x) + (py - c3y) * (py - c3y) + dz2);
        if (argmin_better(d3, pi, best_d[bs + 3], best_i[bs + 3])) { best_d[bs + 3] = d3; best_i[bs + 3] = pi; }
      }
      if (is_ed) {
        const float d0 = canonicalize_sq((px - c0x) * (px - c0x) + (py - c0y) * (py - c0y) + dz2);
        if (argmin_better(d0, pi, best_d[9], best_i[9])) { best_d[9] = d0; best_i[9] = pi; }
        const float d1 = canonicalize_sq((px - c1x) * (px - c1x) + (py - c1y) * (py - c1y) + dz2);
        if (argmin_better(d1, pi, best_d[10], best_i[10])) { best_d[10] = d1; best_i[10] = pi; }
        const float d2 = canonicalize_sq((px - c2x) * (px - c2x) + (py - c2y) * (py - c2y) + dz2);
        if (argmin_better(d2, pi, best_d[11], best_i[11])) { best_d[11] = d2; best_i[11] = pi; }
        const float d3 = canonicalize_sq((px - c3x) * (px - c3x) + (py - c3y) * (py - c3y) + dz2);
        if (argmin_better(d3, pi, best_d[12], best_i[12])) { best_d[12] = d3; best_i[12] = pi; }
      }
    };

    const int32_t p_vec = P & ~15;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(rv) & 15u) == 0u);
    for (int32_t i = tid * 16; i < p_vec; i += kRgThreads * 16) {
      uint4 v16;
      if (aligned16) {
        v16 = *reinterpret_cast<const uint4*>(rv + i);
      } else {
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          int32_t o = i + k * 4;
          w[k] = static_cast<uint32_t>(rv[o]) | (static_cast<uint32_t>(rv[o + 1]) << 8) |
                 (static_cast<uint32_t>(rv[o + 2]) << 16) | (static_cast<uint32_t>(rv[o + 3]) << 24);
        }
        v16 = make_uint4(w[0], w[1], w[2], w[3]);
      }
      if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
      uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t v4 = words[k];
        if (v4 == 0u) continue;
        int32_t base4 = i + k * 4;
        #pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
          if ((v4 & (0xFFu << (ln * 8))) == 0u) continue;
          process_pt(base4 + ln);
        }
      }
    }
    if (tid < (P - p_vec)) {
      const int32_t pi = p_vec + tid;
      if (rv[pi]) process_pt(pi);
    }

    const int wid = tid >> 5;
    const int ln = tid & 31;
    #pragma unroll
    for (int s = 0; s < kMaxRgSlots; ++s) {
      warp_reduce_argmin(best_d[s], best_i[s]);
      if (ln == 0) {
        s_rg_d[s][wid] = best_d[s];
        s_rg_i[s][wid] = best_i[s];
      }
    }
  } else if (tid < kSpEnd) {
    // Warps RG_WARPS .. 5: sdc_paths scan (cur + prev + valid_cnt in ONE pass!)
    const int rtid = tid - kRgThreads;
    const int rwid = rtid >> 5;
    const int rlane = rtid & 31;
    const float sx = s_has_sdc ? s_ego[0] : 0.0f;
    const float sy = s_has_sdc ? s_ego[1] : 0.0f;
    const float px_prev = s_ego[11], py_prev = s_ego[12];
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;

    for (int32_t p = rwid; p < M_paths; p += kSpWarps) {
      const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
      const uint8_t* pv = sp_valid + prow;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      float msq_c = INFINITY, msq_p = INFINITY;
      int32_t midx_c = INT_MAX, midx_p = INT_MAX;
      int32_t vcnt = 0;
      for (int32_t l = rlane; l < L_pts; l += 32) {
        if (!pv[l]) continue;
        vcnt += 1;
        const float lx = px[l], ly = py[l];
        const float dxc = lx - sx, dyc = ly - sy;
        const float sqc = canonicalize_sq(__fadd_rn(__fmul_rn(dxc, dxc), __fmul_rn(dyc, dyc)));
        if (argmin_better(sqc, l, msq_c, midx_c)) { msq_c = sqc; midx_c = l; }
        if (need_prev_prog) {
          const float dxp = lx - px_prev, dyp = ly - py_prev;
          const float sqp = canonicalize_sq(__fadd_rn(__fmul_rn(dxp, dxp), __fmul_rn(dyp, dyp)));
          if (argmin_better(sqp, l, msq_p, midx_p)) { msq_p = sqp; midx_p = l; }
        }
      }
      warp_reduce_argmin(msq_c, midx_c);
      if (need_prev_prog) warp_reduce_argmin(msq_p, midx_p);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vcnt += __shfl_down_sync(0xFFFFFFFFu, vcnt, off);
      }
      if (rlane == 0 && p < 128) {
        s_sp_min_cur[p] = msq_c;
        s_sp_arg_cur[p] = (midx_c == INT_MAX) ? 0 : midx_c;
        s_sp_min_prev[p] = msq_p;
        s_sp_arg_prev[p] = (midx_p == INT_MAX) ? 0 : midx_p;
        s_sp_vcnt[p] = vcnt;
        s_sp_onr[p] = sp_on_route[static_cast<int64_t>(b) * M_paths + p];
      }
    }
  } else if (tid < 224) {
    // Warp 6 (192..223): overlap + at_fault_collision + TTC
    const int lane = tid - 192;
    uint32_t any_ov = 0u;
    int32_t af_cert = 0, af_lat = 0;
    float min_ttc = 5.0f;
    warp_eval_kinematics<true>(
        lane, b, N, T, sdc_idx, s_has_sdc, t_cur, t_cur, 0, 1,
        s_ego[0], s_ego[1], s_ego[3], s_ego[4], s_ego[5], s_ego[6], s_ego[7], s_ego[8], s_ego[9],
        nullptr, 0, sim_x, sim_y, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
        is_sdc, obj_types, any_ov, af_cert, af_lat, min_ttc);
    if (lane == 0) {
      out_overlap_v[b] = (any_ov != 0u) ? 1.0f : 0.0f;
      out_overlap_m[b] = s_sdc_valid;
      out_ttc_v[b] = min_ttc;
      s_af_certain = af_cert;
      s_af_lat_only = af_lat;
    }
  } else {
    // Warp 7 (224..255): progress_ratio_nuplan + comfort + max_expert_speed concurrently!
    const int lane = tid - 224;
    const int64_t off_sdc = (static_cast<int64_t>(b) * N + sdc_idx) * T;

    // 7a. Max expert speed (parallel across 32 lanes)
    float my_max_s2 = -INFINITY;
    for (int32_t t = lane; t < T; t += 32) {
      const float lvx = log_vx[off_sdc + t], lvy = log_vy[off_sdc + t];
      const float s2 = __fadd_rn(__fmul_rn(lvx, lvx), __fmul_rn(lvy, lvy));
      if (isnan(s2) || s2 > my_max_s2) my_max_s2 = s2;
    }
    #pragma unroll
    for (int w = 16; w > 0; w >>= 1) {
      const float os2 = __shfl_down_sync(0xFFFFFFFFu, my_max_s2, w);
      if (isnan(os2) || (!isnan(my_max_s2) && os2 > my_max_s2)) my_max_s2 = os2;
    }
    if (lane == 0) s_max_exp_spd = sqrtf(my_max_s2);

    // 7b. Comfort (10-step window in shared memory, matching jax.lax.dynamic_slice negative wrap!)
    const int32_t raw_c_start = s_t_raw - 9;
    const int32_t c_start = clamp_i32((raw_c_start < 0) ? (raw_c_start + T) : raw_c_start, 0, T - 10);
    warp_eval_comfort_window<false>(
        lane, c_start, T, off_sdc, sim_yaw, sim_vx, sim_vy, sim_v,
        s_cmf_uyaw, s_cmf_tvel, s_cmf_lvel, need_comfort_reward,
        out_comfort_v + b, out_comfort_m + b, out_comfort_rew + b);

    // 7c. progress_ratio_nuplan
    const int32_t M = T - 10;
    const int64_t off10 = off_sdc + 10;
    if (lane == 0) {
      float acc = 0.0f;
      s_exp_cum[0] = 0.0f;
      for (int32_t k = 1; k < M; ++k) {
        acc += xla_hypot(log_x[off10 + k] - log_x[off10 + k - 1], log_y[off10 + k] - log_y[off10 + k - 1]);
        s_exp_cum[k] = acc;
      }
    }
    __syncwarp();

    float max_p = 0.0f;
    for (int32_t i = lane; i < M; i += 32) {
      if (!sim_v[off10 + i]) continue;
      const float sx_i = sim_x[off10 + i], sy_i = sim_y[off10 + i];
      float bd = INFINITY;
      int32_t bi = INT_MAX;
      for (int32_t j = 0; j < M; ++j) {
        const float dx = sx_i - log_x[off10 + j], dy = sy_i - log_y[off10 + j];
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      if (bi == INT_MAX) bi = 0;
      max_p = fmaxf_nan(max_p, s_exp_cum[bi]);
    }
    #pragma unroll
    for (int w = 16; w > 0; w >>= 1) {
      max_p = fmaxf_nan(max_p, __shfl_down_sync(0xFFFFFFFFu, max_p, w));
    }
    if (lane == 0) {
      const float total = s_exp_cum[M - 1];
      out_progratio_v[b] = (total < 0.5f) ? 1.0f : __fdiv_rn(max_p, total);
    }
  }

  __syncthreads();

  // Post-sync finalization across 3 independent warps:
  if (tid < 32) {
    if (tid < kMaxRgSlots) {
      float bd = s_rg_d[tid][0];
      int32_t bi = s_rg_i[tid][0];
      #pragma unroll
      for (int w = 1; w < RG_WARPS; ++w) {
        if (argmin_better(s_rg_d[tid][w], s_rg_i[tid][w], bd, bi)) {
          bd = s_rg_d[tid][w];
          bi = s_rg_i[tid][w];
        }
      }
      s_rg_d[tid][0] = bd;
      s_rg_i[tid][0] = (bi == INT_MAX) ? 0 : bi;
    }
    __syncwarp();
    if (tid == 0) {
      const int64_t base_p = static_cast<int64_t>(b) * P;
      float max_w = s_rg_d[0][0];
      #pragma unroll
      for (int s = 1; s < kMaxRgSlots; ++s) max_w = fmaxf(max_w, s_rg_d[s][0]);
      out_max_rg_sq[b] = max_w;

      const int32_t al_i[4] = {s_rg_i[1][0], s_rg_i[2][0], s_rg_i[3][0], s_rg_i[4][0]};
      const int32_t mi_i[4] = {s_rg_i[5][0], s_rg_i[6][0], s_rg_i[7][0], s_rg_i[8][0]};
      const int32_t ed_i[4] = {s_rg_i[9][0], s_rg_i[10][0], s_rg_i[11][0], s_rg_i[12][0]};
      eval_lane_metrics_scalar(
          base_p, s_rg_i[0][0], al_i, mi_i, s_ego[10], s_max_exp_spd, s_af_certain, s_af_lat_only,
          s_cx, s_cy, rg_x, rg_y, rg_dx, rg_dy, rg_types,
          out_speedlim_v[b], out_oml_v[b], out_afc_v[b], out_ddc_v[b]);
      out_offroad_v[b] = use_rg_prior
          ? eval_ed_offroad_4<true>(s_cx, s_cy, ed_i, base_p, rg_x, rg_y, rg_dx, rg_dy, rg_ids,
                                    prior_dx, prior_dy, prior_same)
          : eval_ed_offroad_4<false>(s_cx, s_cy, ed_i, base_p, rg_x, rg_y, rg_dx, rg_dy, rg_ids);
    }
  } else if (tid >= 32 && tid < 64) {
    // Warp 1: sdc_wrongway, sdc_off_route, sdc_progression (+ prev_progression)
    const int lane = tid - 32;
    __shared__ int32_t s_bp_cur, s_bp_prev;
    __shared__ float s_min_on_cur, s_min_on_prev;
    if (lane == 0) {
      float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY, min_on_p = INFINITY;
      int32_t bp_c = 0, bp_p = 0;
      const bool sv = (s_sdc_valid != 0);
      const bool psv = (s_sdc_prev_valid != 0);
      const int32_t mp = M_paths < 128 ? M_paths : 128;
      for (int32_t p = 0; p < mp; ++p) {
        const float msq = s_sp_min_cur[p];
        if (msq < min_all) min_all = msq;
        const float sq_v = sv ? msq : INFINITY;
        if (s_sp_onr[p]) {
          if (sq_v < min_on) { min_on = sq_v; bp_c = p; }
          if (need_prev_prog) {
            const float sq_pv = psv ? s_sp_min_prev[p] : INFINITY;
            if (sq_pv < min_on_p) { min_on_p = sq_pv; bp_p = p; }
          }
        } else {
          if (sq_v < min_off) min_off = sq_v;
        }
      }
      const float ww_dist = sqrtf(min_all);
      const bool ww_v = isfinite(ww_dist);
      out_ww_v[b] = (!ww_v || ww_dist < 3.5f) ? 0.0f : ww_dist;
      out_ww_m[b] = ww_v ? 1 : 0;

      const float d_on = sqrtf(min_on), d_off = sqrtf(min_off);
      const bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
      const float off_val = off_r ? d_on : 0.0f;
      const bool off_v = isfinite(off_val);
      out_offroute_v[b] = off_v ? off_val : 0.0f;
      out_offroute_m[b] = off_v ? 1 : 0;

      s_bp_cur = bp_c;
      s_bp_prev = bp_p;
      s_min_on_cur = min_on;
      s_min_on_prev = min_on_p;
    }
    __syncwarp();

    auto compute_prog = [&](int32_t bp, int32_t cidx, float min_on, float* out_v, uint8_t* out_m) {
      const int64_t prow = (static_cast<int64_t>(b) * M_paths + bp) * L_pts;
      const float sx0 = s_ego[13], sy0 = s_ego[14];
      const float sx1 = s_ego[15], sy1 = s_ego[16];
      float bsq_s = INFINITY, bsq_e = INFINITY;
      int32_t bidx_s = INT_MAX, bidx_e = INT_MAX;
      for (int32_t l = lane; l < L_pts; l += 32) {
        if (!sp_valid[prow + l]) continue;
        const float px = sp_x[prow + l], py = sp_y[prow + l];
        const float dxs = sx0 - px, dys = sy0 - py;
        const float sqs = canonicalize_sq(__fadd_rn(__fmul_rn(dxs, dxs), __fmul_rn(dys, dys)));
        if (argmin_better(sqs, l, bsq_s, bidx_s)) { bsq_s = sqs; bidx_s = l; }
        const float dxe = sx1 - px, dye = sy1 - py;
        const float sqe = canonicalize_sq(__fadd_rn(__fmul_rn(dxe, dxe), __fmul_rn(dye, dye)));
        if (argmin_better(sqe, l, bsq_e, bidx_e)) { bsq_e = sqe; bidx_e = l; }
      }
      warp_reduce_argmin(bsq_s, bidx_s);
      warp_reduce_argmin(bsq_e, bidx_e);
      if (lane == 0) {
        if (bidx_s == INT_MAX) bidx_s = 0;
        if (bidx_e == INT_MAX) bidx_e = 0;
        const float start_d = sp_arc[prow + bidx_s];
        const float end_d = sp_arc[prow + bidx_e];
        const float curr_d = sp_arc[prow + cidx];
        const bool pv = isfinite(min_on);
        const float denom = end_d - start_d;
        const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
        const float prog = ((end_d == start_d) || (curr_d == end_d))
                               ? 1.0f
                               : __fdiv_rn(__fsub_rn(curr_d, start_d), safe_denom);
        *out_v = pv ? prog : 0.0f;
        if (out_m != nullptr) *out_m = pv ? 1 : 0;
      }
    };
    compute_prog(s_bp_cur, s_sp_arg_cur[s_bp_cur], s_min_on_cur, out_prog_v + b, out_prog_m + b);
    if (need_prev_prog) {
      compute_prog(s_bp_prev, s_sp_arg_prev[s_bp_prev], s_min_on_prev, out_prev_prog + b, nullptr);
    } else if (lane == 0) {
      out_prev_prog[b] = 0.0f;
    }
  } else if (tid >= 64 && tid < 96) {
    // Warp 2: run_red_light
    const int lane = tid - 64;
    __shared__ int32_t s_long_p;
    if (lane == 0) {
      int32_t best_p = 0, best_c = -1;
      const int32_t mp = M_paths < 128 ? M_paths : 128;
      for (int32_t p = 0; p < mp; ++p) {
        const int32_t cnt = s_sp_onr[p] ? s_sp_vcnt[p] : 0;
        if (cnt > best_c) { best_c = cnt; best_p = p; }
      }
      s_long_p = best_p;
    }
    __syncwarp();
    const int64_t prow = (static_cast<int64_t>(b) * M_paths + s_long_p) * L_pts;
    const float fcx = s_front_cur[0], fcy = s_front_cur[1];
    const float fpx = s_front_prev[0], fpy = s_front_prev[1];
    float bsq_c = INFINITY, bsq_p = INFINITY;
    int32_t bidx_c = INT_MAX, bidx_p = INT_MAX;
    for (int32_t l = lane; l < L_pts; l += 32) {
      if (!sp_valid[prow + l]) continue;
      const float px = sp_x[prow + l], py = sp_y[prow + l];
      const float dxc = fcx - px, dyc = fcy - py;
      const float sqc = canonicalize_sq(__fadd_rn(__fmul_rn(dxc, dxc), __fmul_rn(dyc, dyc)));
      if (argmin_better(sqc, l, bsq_c, bidx_c)) { bsq_c = sqc; bidx_c = l; }
      const float dxp = fpx - px, dyp = fpy - py;
      const float sqp = canonicalize_sq(__fadd_rn(__fmul_rn(dxp, dxp), __fmul_rn(dyp, dyp)));
      if (argmin_better(sqp, l, bsq_p, bidx_p)) { bsq_p = sqp; bidx_p = l; }
    }
    warp_reduce_argmin(bsq_c, bidx_c);
    warp_reduce_argmin(bsq_p, bidx_p);
    int32_t cur_id = 0, last_id = 0;
    if (lane == 0) {
      if (bidx_c == INT_MAX) bidx_c = 0;
      if (bidx_p == INT_MAX) bidx_p = 0;
      cur_id = sp_ids[prow + bidx_c];
      last_id = sp_ids[prow + bidx_p];
    }
    cur_id = __shfl_sync(0xFFFFFFFFu, cur_id, 0);
    last_id = __shfl_sync(0xFFFFFFFFu, last_id, 0);
    const float rl_val = warp_eval_redlight_tl(lane, b, t_cur, T, N_tl, cur_id, last_id, tl_state, tl_lane_ids);
    if (lane == 0) out_redlight_v[b] = rl_val;
  }
}

ffi::Error VmaxAll14MetricsAlgoImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types, ffi::Buffer<ffi::S32> timestep,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> prior_dx, ffi::Buffer<ffi::F32> prior_dy, ffi::Buffer<ffi::PRED> prior_same,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids,
    ffi::ResultBuffer<ffi::F32> out_logdiv_v, ffi::ResultBuffer<ffi::PRED> out_logdiv_m,
    ffi::ResultBuffer<ffi::F32> out_overlap_v, ffi::ResultBuffer<ffi::PRED> out_overlap_m,
    ffi::ResultBuffer<ffi::F32> out_offroad_v,
    ffi::ResultBuffer<ffi::F32> out_ww_v, ffi::ResultBuffer<ffi::PRED> out_ww_m,
    ffi::ResultBuffer<ffi::F32> out_prog_v, ffi::ResultBuffer<ffi::PRED> out_prog_m,
    ffi::ResultBuffer<ffi::F32> out_offroute_v, ffi::ResultBuffer<ffi::PRED> out_offroute_m,
    ffi::ResultBuffer<ffi::F32> out_redlight_v,
    ffi::ResultBuffer<ffi::F32> out_ttc_v,
    ffi::ResultBuffer<ffi::F32> out_afc_v,
    ffi::ResultBuffer<ffi::F32> out_comfort_v, ffi::ResultBuffer<ffi::PRED> out_comfort_m,
    ffi::ResultBuffer<ffi::F32> out_speedlim_v,
    ffi::ResultBuffer<ffi::F32> out_oml_v,
    ffi::ResultBuffer<ffi::F32> out_ddc_v,
    ffi::ResultBuffer<ffi::F32> out_progratio_v,
    ffi::ResultBuffer<ffi::F32> out_comfort_rew,
    ffi::ResultBuffer<ffi::F32> out_prev_prog,
    ffi::ResultBuffer<ffi::F32> out_max_rg_sq,
    int32_t use_rg_prior, int32_t need_comfort_reward, int32_t need_prev_prog) {
  auto sd = sim_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (sd.size() < 2 || rgd.size() < 1 || spd.size() < 2 || tld.size() < 2) {
    return ffi::Error::InvalidArgument("vmax_all14_metrics_algo_cuda: invalid tensor ranks");
  }
  const int32_t T = static_cast<int32_t>(sd[sd.size() - 1]);
  const int32_t N = static_cast<int32_t>(sd[sd.size() - 2]);
  int64_t B64 = 1;
  for (size_t i = 0; i + 2 < sd.size(); ++i) {
    B64 *= sd[i];
  }
  const int32_t B = static_cast<int32_t>(B64);
  const int32_t P = static_cast<int32_t>(rgd[rgd.size() - 1]);
  const int32_t L_pts = static_cast<int32_t>(spd[spd.size() - 1]);
  const int32_t M_paths = static_cast<int32_t>(spd[spd.size() - 2]);
  const int32_t N_tl = static_cast<int32_t>(tld[tld.size() - 2]);
  const int32_t ts_is_scalar = (timestep.element_count() == 1) ? 1 : 0;
  if (N == 0 || T < 11 || T > 128 || P == 0 || M_paths == 0 || M_paths > 128 || L_pts == 0 || N_tl == 0) {
    return ffi::Error::InvalidArgument("vmax_all14_metrics_algo_cuda: invalid or unsupported tensor dimensions");
  }
  if (B == 0) {
    return ffi::Error::Success();
  }
  if (P <= 4096) {
    vmax_all14_metrics_algo_kernel<2><<<B, 256, 0, stream>>>(
        sim_x.typed_data(), sim_y.typed_data(), sim_z.typed_data(),
        sim_vx.typed_data(), sim_vy.typed_data(), sim_yaw.typed_data(),
        sim_l.typed_data(), sim_w.typed_data(), reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
        log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
        reinterpret_cast<const uint8_t*>(log_v.typed_data()),
        reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(), timestep.typed_data(),
        rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
        rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
        prior_dx.typed_data(), prior_dy.typed_data(), reinterpret_cast<const uint8_t*>(prior_same.typed_data()),
        sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
        reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
        reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
        tl_state.typed_data(), tl_lane_ids.typed_data(),
        out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
        out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
        out_offroad_v->typed_data(),
        out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
        out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
        out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
        out_redlight_v->typed_data(), out_ttc_v->typed_data(), out_afc_v->typed_data(),
        out_comfort_v->typed_data(), reinterpret_cast<uint8_t*>(out_comfort_m->typed_data()),
        out_speedlim_v->typed_data(), out_oml_v->typed_data(), out_ddc_v->typed_data(),
        out_progratio_v->typed_data(), out_comfort_rew->typed_data(), out_prev_prog->typed_data(),
        out_max_rg_sq->typed_data(),
        B, N, T, P, M_paths, L_pts, N_tl, ts_is_scalar, use_rg_prior, need_comfort_reward, need_prev_prog);
  } else {
    vmax_all14_metrics_algo_kernel<4><<<B, 256, 0, stream>>>(
        sim_x.typed_data(), sim_y.typed_data(), sim_z.typed_data(),
        sim_vx.typed_data(), sim_vy.typed_data(), sim_yaw.typed_data(),
        sim_l.typed_data(), sim_w.typed_data(), reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
        log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
        reinterpret_cast<const uint8_t*>(log_v.typed_data()),
        reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(), timestep.typed_data(),
        rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
        rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
        prior_dx.typed_data(), prior_dy.typed_data(), reinterpret_cast<const uint8_t*>(prior_same.typed_data()),
        sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
        reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
        reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
        tl_state.typed_data(), tl_lane_ids.typed_data(),
        out_logdiv_v->typed_data(), reinterpret_cast<uint8_t*>(out_logdiv_m->typed_data()),
        out_overlap_v->typed_data(), reinterpret_cast<uint8_t*>(out_overlap_m->typed_data()),
        out_offroad_v->typed_data(),
        out_ww_v->typed_data(), reinterpret_cast<uint8_t*>(out_ww_m->typed_data()),
        out_prog_v->typed_data(), reinterpret_cast<uint8_t*>(out_prog_m->typed_data()),
        out_offroute_v->typed_data(), reinterpret_cast<uint8_t*>(out_offroute_m->typed_data()),
        out_redlight_v->typed_data(), out_ttc_v->typed_data(), out_afc_v->typed_data(),
        out_comfort_v->typed_data(), reinterpret_cast<uint8_t*>(out_comfort_m->typed_data()),
        out_speedlim_v->typed_data(), out_oml_v->typed_data(), out_ddc_v->typed_data(),
        out_progratio_v->typed_data(), out_comfort_rew->typed_data(), out_prev_prog->typed_data(),
        out_max_rg_sq->typed_data(),
        B, N, T, P, M_paths, L_pts, N_tl, ts_is_scalar, use_rg_prior, need_comfort_reward, need_prev_prog);
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 3. O(P) Radix-Select + Ascending Stream-Compaction Roadgraph Top-K
//    with uint4 invalid-skip (zero bin-255 atomic contention!)
// ============================================================================

constexpr uint32_t kInfKey = 0xFF800000u;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;
  uint32_t u = __float_as_uint(f);
  uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t k) {
  uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(k ^ mask);
}

__device__ __forceinline__ uint32_t compute_valid_rg_key(
    float px, float py, float pz, float cx, float cy, int32_t pull_z_nan) {
  const float dx = px - cx;
  const float dy = py - cy;
  const float sq = __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy));
  if (pull_z_nan) {
    if (isnan(sq) || isnan(pz)) return float_to_ordered_u32(-INFINITY);
    return float_to_ordered_u32(sq);
  }
  if (isnan(sq)) return 0xFFFFFFFFu;
  return float_to_ordered_u32(sq);
}

__global__ __launch_bounds__(256, 4) void vmax_rg_topk_sorted_kernel(
    const float* __restrict__ rg_x,       // [B, P]
    const float* __restrict__ rg_y,       // [B, P]
    const float* __restrict__ rg_z,       // [B, P]
    const uint8_t* __restrict__ rg_valid, // [B, P]
    const float* __restrict__ cx,         // [B]
    const float* __restrict__ cy,         // [B]
    int32_t* __restrict__ out_idx,        // [B, K] (strictly ascending!)
    float* __restrict__ out_kth_sq,       // [B]
    int32_t B, int32_t P, int32_t K, int32_t pull_z_nan, int32_t return_kplus1) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const float ex = cx[b], ey = cy[b];
  const int64_t base = static_cast<int64_t>(b) * P;
  const float* rx = rg_x + base;
  const float* ry = rg_y + base;
  const float* rz = rg_z + base;
  const uint8_t* rv = rg_valid + base;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_less_total;
  __shared__ uint32_t s_valid_cnt;

  if (tid == 0) {
    s_prefix = 0u;
    s_rem = static_cast<uint32_t>(K - 1);
    s_less_total = 0u;
    s_valid_cnt = 0u;
  }
  __syncthreads();

  const int32_t p_vec = P & ~15;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(rv) & 15u) == 0u);

  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
    const uint32_t pref = s_prefix;
    s_hist[tid] = 0u;
    __syncthreads();

    // If invalid points (kInfKey) match the current prefix, add (P - valid_cnt) once instead of atomicAdd!
    uint32_t local_valid = 0u;
    auto hist_pt = [&](int32_t p) {
      if (pass == 0) local_valid += 1u;
      const uint32_t key = compute_valid_rg_key(rx[p], ry[p], rz[p], ex, ey, pull_z_nan);
      if (pass == 0 || ((key & mask) == pref)) {
        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
      }
    };

    for (int32_t i = tid * 16; i < p_vec; i += 256 * 16) {
      uint4 v16;
      if (aligned16) {
        v16 = *reinterpret_cast<const uint4*>(rv + i);
      } else {
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          int32_t o = i + k * 4;
          w[k] = static_cast<uint32_t>(rv[o]) | (static_cast<uint32_t>(rv[o + 1]) << 8) |
                 (static_cast<uint32_t>(rv[o + 2]) << 16) | (static_cast<uint32_t>(rv[o + 3]) << 24);
        }
        v16 = make_uint4(w[0], w[1], w[2], w[3]);
      }
      if ((v16.x | v16.y | v16.z | v16.w) == 0u) continue;
      uint32_t words[4] = {v16.x, v16.y, v16.z, v16.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t v4 = words[k];
        if (v4 == 0u) continue;
        int32_t base4 = i + k * 4;
        #pragma unroll
        for (int ln = 0; ln < 4; ++ln) {
          if ((v4 & (0xFFu << (ln * 8))) == 0u) continue;
          hist_pt(base4 + ln);
        }
      }
    }
    if (tid < (P - p_vec)) {
      const int32_t p = p_vec + tid;
      if (rv[p]) hist_pt(p);
    }

    if (pass == 0) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_valid += __shfl_down_sync(0xFFFFFFFFu, local_valid, off);
      }
      if ((tid & 31) == 0) atomicAdd(&s_valid_cnt, local_valid);
    }
    __syncthreads();

    if (tid == 0) {
      if (pass == 0 || ((kInfKey & mask) == pref)) {
        s_hist[(kInfKey >> shift) & 0xFFu] += (static_cast<uint32_t>(P) - s_valid_cnt);
      }
      uint32_t acc = 0u;
      uint32_t target = s_rem;
      uint32_t chosen = 255u;
      for (uint32_t bin = 0; bin < 256u; ++bin) {
        uint32_t c = s_hist[bin];
        if (acc + c > target) { chosen = bin; break; }
        acc += c;
      }
      s_less_total += acc;
      s_rem = target - acc;
      s_prefix = pref | (chosen << shift);
    }
    __syncthreads();
  }

  const uint32_t tau = s_prefix;
  const uint32_t eq_quota = static_cast<uint32_t>(K) - s_less_total;

  __shared__ int32_t s_out_pos;
  __shared__ uint32_t s_eq_seen;
  __shared__ uint32_t s_min_gt;
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_eq_warp_cnt[8];
  if (tid == 0) {
    s_out_pos = 0;
    s_eq_seen = 0u;
    s_min_gt = 0xFFFFFFFFu;
  }
  __syncthreads();

  int32_t* out_row = out_idx + static_cast<int64_t>(b) * K;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  uint32_t local_min_gt = 0xFFFFFFFFu;

  for (int32_t base_p = 0; base_p < P; base_p += 256) {
    const int32_t p = base_p + tid;
    uint32_t key = 0xFFFFFFFFu;
    bool is_lt = false;
    bool is_eq = false;
    if (p < P) {
      key = rv[p] ? compute_valid_rg_key(rx[p], ry[p], rz[p], ex, ey, pull_z_nan) : kInfKey;
      is_lt = (key < tau);
      is_eq = (key == tau);
      if (return_kplus1 && key > tau && key < local_min_gt) local_min_gt = key;
    }

    const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
    const int32_t eq_in_warp = __popc(eq_ballot & ((1u << lane) - 1u));
    if (lane == 0) s_eq_warp_cnt[wid] = __popc(eq_ballot);
    __syncthreads();

    int32_t eq_before_warp = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < wid) eq_before_warp += s_eq_warp_cnt[w];
    }
    const uint32_t eq_rank = s_eq_seen + static_cast<uint32_t>(eq_before_warp + eq_in_warp);
    const bool take = is_lt || (is_eq && (eq_rank < eq_quota));

    const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t tk_in_warp = __popc(tk_ballot & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[wid] = __popc(tk_ballot);
    __syncthreads();

    int32_t tk_before_warp = 0;
    int32_t chunk_total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < wid) tk_before_warp += s_warp_cnt[w];
      chunk_total += s_warp_cnt[w];
    }
    const int32_t dst = s_out_pos + tk_before_warp + tk_in_warp;
    if (take && dst < K) out_row[dst] = p;
    __syncthreads();
    if (tid == 0) {
      s_out_pos += chunk_total;
      int32_t eq_chunk_total = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) eq_chunk_total += s_eq_warp_cnt[w];
      s_eq_seen += static_cast<uint32_t>(eq_chunk_total);
    }
    __syncthreads();
  }

  if (return_kplus1) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      uint32_t ov = __shfl_down_sync(0xFFFFFFFFu, local_min_gt, off);
      if (ov < local_min_gt) local_min_gt = ov;
    }
    if (lane == 0) atomicMin(&s_min_gt, local_min_gt);
    __syncthreads();
  }

  if (tid == 0) {
    uint32_t ans_key = tau;
    if (return_kplus1) {
      ans_key = (s_eq_seen > eq_quota) ? tau : s_min_gt;
    }
    out_kth_sq[b] = (ans_key == 0xFFFFFFFFu) ? NAN : ordered_u32_to_float(ans_key);
  }
}

ffi::Error VmaxRgTopkSortedImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> rg_x,
    ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> cx,
    ffi::Buffer<ffi::F32> cy,
    ffi::ResultBuffer<ffi::S32> out_idx,
    ffi::ResultBuffer<ffi::F32> out_kth_sq,
    int32_t k,
    int32_t pull_z_nan,
    int32_t return_kplus1) {
  auto dims = rg_x.dimensions();
  if (dims.size() < 1) return ffi::Error::InvalidArgument("rg_x must have >= 1 dim");
  const int32_t P = static_cast<int32_t>(dims[dims.size() - 1]);
  int64_t B64 = 1;
  for (size_t i = 0; i + 1 < dims.size(); ++i) {
    B64 *= dims[i];
  }
  const int32_t B = static_cast<int32_t>(B64);
  if (P <= 0 || k <= 0 || k > P || (return_kplus1 && k >= P)) {
    return ffi::Error::InvalidArgument("invalid topk k vs P");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_rg_topk_sorted_kernel<<<B, 256, 0, stream>>>(
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(),
      reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      cx.typed_data(), cy.typed_data(),
      out_idx->typed_data(), out_kth_sq->typed_data(),
      B, P, k, pull_z_nan, return_kplus1);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

#include "_cuda_r15_episode.cuh"

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxFusedRgScanFfi,
    VmaxFusedRgScanImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::S32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("need_lane_idx")
        .Attr<int32_t>("need_ddc")
        .Attr<int32_t>("need_offroad"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxAll14MetricsAlgoFfi,
    VmaxAll14MetricsAlgoImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_z
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_l
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // sim_v
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::S32>>()   // timestep
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_z
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // prior_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // prior_dy
        .Arg<ffi::Buffer<ffi::PRED>>()  // prior_same
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_lane_ids
        .Ret<ffi::Buffer<ffi::F32>>()   // logdiv_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // logdiv_m
        .Ret<ffi::Buffer<ffi::F32>>()   // overlap_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // overlap_m
        .Ret<ffi::Buffer<ffi::F32>>()   // offroad_v
        .Ret<ffi::Buffer<ffi::F32>>()   // ww_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // ww_m
        .Ret<ffi::Buffer<ffi::F32>>()   // prog_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // prog_m
        .Ret<ffi::Buffer<ffi::F32>>()   // offroute_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // offroute_m
        .Ret<ffi::Buffer<ffi::F32>>()   // redlight_v
        .Ret<ffi::Buffer<ffi::F32>>()   // ttc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // afc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // comfort_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // comfort_m
        .Ret<ffi::Buffer<ffi::F32>>()   // speedlim_v
        .Ret<ffi::Buffer<ffi::F32>>()   // oml_v
        .Ret<ffi::Buffer<ffi::F32>>()   // ddc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // progratio_v
        .Ret<ffi::Buffer<ffi::F32>>()   // comfort_rew
        .Ret<ffi::Buffer<ffi::F32>>()   // prev_prog
        .Ret<ffi::Buffer<ffi::F32>>()   // max_rg_sq
        .Attr<int32_t>("use_rg_prior")
        .Attr<int32_t>("need_comfort_reward")
        .Attr<int32_t>("need_prev_prog"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxRgTopkSortedFfi,
    VmaxRgTopkSortedImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::PRED>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::S32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
        .Attr<int32_t>("k")
        .Attr<int32_t>("pull_z_nan")
        .Attr<int32_t>("return_kplus1"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxRgGridBuildFfi,
    VmaxRgGridBuildImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_z
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Ret<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Ret<ffi::Buffer<ffi::F32>>()   // g_dir
        .Ret<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Ret<ffi::Buffer<ffi::U8>>()    // lc_qmask
        .Ret<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Ret<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Ret<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Ret<ffi::Buffer<ffi::F32>>()   // max_exp_spd
        .Ret<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Ret<ffi::Buffer<ffi::F32>>()   // sp_start_d
        .Ret<ffi::Buffer<ffi::F32>>()   // sp_end_d
        .Ret<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Ret<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("build_other"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxExpertEpisodeFfi,
    VmaxExpertEpisodeImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_z
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // log_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // log_l
        .Arg<ffi::Buffer<ffi::F32>>()   // log_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_lane_ids
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::F32>>()   // g_dir
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U8>>()    // lc_qm
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // max_exp_spd
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_start_d
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_end_d
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ep_metrics
        .Ret<ffi::Buffer<ffi::S32>>()   // out_steps_done
        .Ret<ffi::Buffer<ffi::F32>>()   // scratch_sdc
        .Ret<ffi::Buffer<ffi::F32>>()   // scratch_proj
        .Attr<int32_t>("action_mode")
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("num_steps")
        .Attr<float>("dt")
        .Attr<float>("max_accel")
        .Attr<float>("max_steering")
        .Attr<int32_t>("normalize_actions")
        .Attr<int32_t>("allow_injection")
        .Attr<int32_t>("term_mask"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxAiInitFfi,
    VmaxAiInitImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // log_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // log_l
        .Arg<ffi::Buffer<ffi::F32>>()   // log_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_x
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_y
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // tl_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_sdc_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_obs
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prog_max
        .Ret<ffi::Buffer<ffi::S32>>()   // out_prev_rl
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("past_steps")
        .Attr<int32_t>("num_closest_obj")
        .Attr<int32_t>("rg_top_k")
        .Attr<int32_t>("num_closest_tl")
        .Attr<int32_t>("num_target_pts")
        .Attr<int32_t>("points_gap")
        .Attr<float>("max_meters")
        .Attr<int64_t>("obj_feat_packed")
        .Attr<int32_t>("rg_feat_packed")
        .Attr<int32_t>("tl_feat_packed")
        .Attr<int32_t>("has_path_target")
        .Attr<int32_t>("obj_feat_dim")
        .Attr<int32_t>("rg_feat_dim")
        .Attr<int32_t>("tl_feat_dim")
        .Attr<int32_t>("obs_dim"));


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxAiStepFfi,
    VmaxAiStepImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // in_sdc_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_obs_buf
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_done_buf
        .Arg<ffi::Buffer<ffi::S32>>()   // in_steps_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_prog_max_buf
        .Arg<ffi::Buffer<ffi::S32>>()   // in_prev_rl_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_ep_metrics
        .Arg<ffi::Buffer<ffi::F32>>()   // actions
        .Arg<ffi::Buffer<ffi::S32>>()   // step_s_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_z
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // log_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // log_l
        .Arg<ffi::Buffer<ffi::F32>>()   // log_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_x
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_y
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_lane_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // tl_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::F32>>()   // g_dir
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U8>>()    // lc_qm
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // max_exp_spd
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_start_d
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_end_d
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_sdc_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_obs_buf
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_done_buf
        .Ret<ffi::Buffer<ffi::S32>>()   // out_steps_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prog_max_buf
        .Ret<ffi::Buffer<ffi::S32>>()   // out_prev_rl_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ep_metrics
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("num_steps")
        .Attr<float>("dt")
        .Attr<float>("max_accel")
        .Attr<float>("max_steering")
        .Attr<int32_t>("normalize_actions")
        .Attr<int32_t>("allow_injection")
        .Attr<int32_t>("term_mask")
        .Attr<int32_t>("past_steps")
        .Attr<int32_t>("num_closest_obj")
        .Attr<int32_t>("rg_top_k")
        .Attr<int32_t>("num_closest_tl")
        .Attr<int32_t>("num_target_pts")
        .Attr<int32_t>("points_gap")
        .Attr<float>("max_meters")
        .Attr<int64_t>("obj_feat_packed")
        .Attr<int32_t>("rg_feat_packed")
        .Attr<int32_t>("tl_feat_packed")
        .Attr<int32_t>("has_path_target")
        .Attr<int32_t>("obj_feat_dim")
        .Attr<int32_t>("rg_feat_dim")
        .Attr<int32_t>("tl_feat_dim")
        .Attr<int32_t>("obs_dim"));


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxAll14MetricsGridFfi,
    VmaxAll14MetricsGridImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_z
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_l
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // sim_v
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::S32>>()   // timestep
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_lane_ids
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::F32>>()   // g_dir
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U8>>()    // lc_qm
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // max_exp_spd
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_start_d
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_end_d
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_logdiv_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_logdiv_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_overlap_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_overlap_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_offroad_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ww_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_ww_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prog_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_prog_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_offroute_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_offroute_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_redlight_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ttc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_afc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_comfort_v
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_comfort_m
        .Ret<ffi::Buffer<ffi::F32>>()   // out_speedlim_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_oml_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ddc_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_progratio_v
        .Ret<ffi::Buffer<ffi::F32>>()   // out_comfort_rew
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prev_prog
        .Ret<ffi::Buffer<ffi::F32>>()   // out_max_rg_sq
        .Attr<int32_t>("need_comfort_reward")
        .Attr<int32_t>("need_prev_prog"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxVecObsGridFfi,
    VmaxVecObsGridImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_l
        .Arg<ffi::Buffer<ffi::F32>>()   // sim_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // sim_v
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::S32>>()   // timestep
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_x
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_y
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // tl_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_obs
        .Attr<int32_t>("past_steps")
        .Attr<int32_t>("num_closest_obj")
        .Attr<int32_t>("rg_top_k")
        .Attr<int32_t>("num_closest_tl")
        .Attr<int32_t>("num_target_pts")
        .Attr<int32_t>("points_gap")
        .Attr<float>("max_meters")
        .Attr<int64_t>("obj_feat_packed")
        .Attr<int32_t>("rg_feat_packed")
        .Attr<int32_t>("tl_feat_packed")
        .Attr<int32_t>("has_path_target")
        .Attr<int32_t>("obj_feat_dim")
        .Attr<int32_t>("rg_feat_dim")
        .Attr<int32_t>("tl_feat_dim")
        .Attr<int32_t>("obs_dim"));


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxExtInitFfi,
    VmaxExtInitImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // log_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // log_l
        .Arg<ffi::Buffer<ffi::F32>>()   // log_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_x
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_y
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // tl_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_sdc_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_obs
        .Ret<ffi::Buffer<ffi::F32>>()   // out_win_vals
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_win_valid
        .Ret<ffi::Buffer<ffi::S32>>()   // out_win_start
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prog_max
        .Ret<ffi::Buffer<ffi::S32>>()   // out_prev_rl
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("obs_mode")
        .Attr<int32_t>("win_steps")
        .Attr<int32_t>("past_steps")
        .Attr<int32_t>("num_closest_obj")
        .Attr<int32_t>("rg_top_k")
        .Attr<int32_t>("num_closest_tl")
        .Attr<int32_t>("num_target_pts")
        .Attr<int32_t>("points_gap")
        .Attr<float>("max_meters")
        .Attr<int64_t>("obj_feat_packed")
        .Attr<int32_t>("rg_feat_packed")
        .Attr<int32_t>("tl_feat_packed")
        .Attr<int32_t>("has_path_target")
        .Attr<int32_t>("obj_feat_dim")
        .Attr<int32_t>("rg_feat_dim")
        .Attr<int32_t>("tl_feat_dim")
        .Attr<int32_t>("obs_dim"));


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    VmaxExtStepFfi,
    VmaxExtStepImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F32>>()   // in_sdc_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_obs_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_win_vals_buf
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_win_valid_buf
        .Arg<ffi::Buffer<ffi::S32>>()   // in_win_start_buf
        .Arg<ffi::Buffer<ffi::PRED>>()  // in_done_buf
        .Arg<ffi::Buffer<ffi::S32>>()   // in_steps_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_prog_max_buf
        .Arg<ffi::Buffer<ffi::S32>>()   // in_prev_rl_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // in_ep_metrics
        .Arg<ffi::Buffer<ffi::F32>>()   // actions
        .Arg<ffi::Buffer<ffi::S32>>()   // step_s_buf
        .Arg<ffi::Buffer<ffi::F32>>()   // log_x
        .Arg<ffi::Buffer<ffi::F32>>()   // log_y
        .Arg<ffi::Buffer<ffi::F32>>()   // log_z
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vx
        .Arg<ffi::Buffer<ffi::F32>>()   // log_vy
        .Arg<ffi::Buffer<ffi::F32>>()   // log_yaw
        .Arg<ffi::Buffer<ffi::F32>>()   // log_l
        .Arg<ffi::Buffer<ffi::F32>>()   // log_w
        .Arg<ffi::Buffer<ffi::PRED>>()  // log_v
        .Arg<ffi::Buffer<ffi::PRED>>()  // is_sdc
        .Arg<ffi::Buffer<ffi::S32>>()   // obj_types
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_x
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_y
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dx
        .Arg<ffi::Buffer<ffi::F32>>()   // rg_dy
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_ids
        .Arg<ffi::Buffer<ffi::S32>>()   // rg_types
        .Arg<ffi::Buffer<ffi::PRED>>()  // rg_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_x
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_y
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_arc
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_valid
        .Arg<ffi::Buffer<ffi::PRED>>()  // sp_on_route
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_x
        .Arg<ffi::Buffer<ffi::F32>>()   // tl_y
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_state
        .Arg<ffi::Buffer<ffi::S32>>()   // tl_lane_ids
        .Arg<ffi::Buffer<ffi::PRED>>()  // tl_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // g_xyzi
        .Arg<ffi::Buffer<ffi::F32>>()   // g_dir
        .Arg<ffi::Buffer<ffi::S32>>()   // cell_offs
        .Arg<ffi::Buffer<ffi::U8>>()    // lc_qm
        .Arg<ffi::Buffer<ffi::U32>>()   // occ_bits
        .Arg<ffi::Buffer<ffi::F32>>()   // grid_origin
        .Arg<ffi::Buffer<ffi::S32>>()   // sdc_info
        .Arg<ffi::Buffer<ffi::F32>>()   // max_exp_spd
        .Arg<ffi::Buffer<ffi::F32>>()   // exp_cum
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_start_d
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_end_d
        .Arg<ffi::Buffer<ffi::S32>>()   // sp_last_valid
        .Arg<ffi::Buffer<ffi::F32>>()   // sp_chunk_bbox
        .Ret<ffi::Buffer<ffi::F32>>()   // out_sdc_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_obs_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_win_vals_buf
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_win_valid_buf
        .Ret<ffi::Buffer<ffi::S32>>()   // out_win_start_buf
        .Ret<ffi::Buffer<ffi::PRED>>()  // out_done_buf
        .Ret<ffi::Buffer<ffi::S32>>()   // out_steps_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_prog_max_buf
        .Ret<ffi::Buffer<ffi::S32>>()   // out_prev_rl_buf
        .Ret<ffi::Buffer<ffi::F32>>()   // out_ep_metrics
        .Attr<int32_t>("init_steps")
        .Attr<int32_t>("num_steps")
        .Attr<int32_t>("dynamics_mode")
        .Attr<int32_t>("obs_mode")
        .Attr<int32_t>("win_steps")
        .Attr<float>("dt")
        .Attr<float>("max_accel")
        .Attr<float>("max_steering")
        .Attr<int32_t>("normalize_actions")
        .Attr<int32_t>("allow_injection")
        .Attr<int32_t>("term_mask")
        .Attr<int32_t>("past_steps")
        .Attr<int32_t>("num_closest_obj")
        .Attr<int32_t>("rg_top_k")
        .Attr<int32_t>("num_closest_tl")
        .Attr<int32_t>("num_target_pts")
        .Attr<int32_t>("points_gap")
        .Attr<float>("max_meters")
        .Attr<int64_t>("obj_feat_packed")
        .Attr<int32_t>("rg_feat_packed")
        .Attr<int32_t>("tl_feat_packed")
        .Attr<int32_t>("has_path_target")
        .Attr<int32_t>("obj_feat_dim")
        .Attr<int32_t>("rg_feat_dim")
        .Attr<int32_t>("tl_feat_dim")
        .Attr<int32_t>("obs_dim"));

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectStreamSync(
    int32_t device_id, void* stream_ptr) {
  return VmaxDirectStreamSyncImpl(device_id, stream_ptr);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxExtStepDirect(
    const void* raw_args) {
  return VmaxExtStepDirectImpl(raw_args);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectAllocDevice(
    int32_t device_id, int64_t nbytes, void** out_ptr) {
  return VmaxDirectAllocDeviceImpl(device_id, nbytes, out_ptr);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectFreeDevice(
    int32_t device_id, void* ptr) {
  return VmaxDirectFreeDeviceImpl(device_id, ptr);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectCreateStream(
    int32_t device_id, void** out_stream) {
  return VmaxDirectCreateStreamImpl(device_id, out_stream);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectDestroyStream(
    int32_t device_id, void* stream_ptr) {
  return VmaxDirectDestroyStreamImpl(device_id, stream_ptr);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectReduceEpisodeMetrics(
    int32_t device_id, void* stream_ptr,
    const float* ep_metrics, const int32_t* steps_dev, float* reduced_dev,
    int32_t* steps_host, float* reduced_host, int32_t B, int32_t S) {
  return VmaxDirectReduceEpisodeMetricsImpl(
      device_id, stream_ptr, ep_metrics, steps_dev, reduced_dev,
      steps_host, reduced_host, B, S);
}

extern "C" __attribute__((visibility("default"))) int32_t VmaxDirectExtStepHost(
    const void* raw_args, const float* act_host, float* act_dev_buf, int32_t act_dim,
    const uint8_t* dev_out_slab, uint8_t* host_out_slab, int64_t total_out_bytes) {
  return VmaxDirectExtStepHostImpl(
      raw_args, act_host, act_dev_buf, act_dim, dev_out_slab, host_out_slab, total_out_bytes);
}
