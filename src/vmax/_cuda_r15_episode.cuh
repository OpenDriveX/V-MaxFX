// Copyright 2026 V-MaxFX Contributors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
//
// R15 unified exact 2D spatial roadgraph grid (32x32 + overflow + NaN cell)
// and fused single-launch episode / AI-step CUDA kernels with 0-ULP upstream
// corner-projection overlap/TTC parity and exact VecFeaturesExtractor obs.
// Included directly by _cuda_kernels.cu inside the anonymous namespace.

#pragma once

constexpr int32_t kGridG = 32;
constexpr int32_t kGridCellsReg = kGridG * kGridG;  // 1024
constexpr int32_t kCellOverflow = 1024;
constexpr int32_t kCellNan = 1025;
constexpr int32_t kNumGridCells = 1026;
constexpr int32_t kCellOffStride = 1027;
constexpr float kGridCellSize = 16.0f;
constexpr float kGridInvCellSize = 0.0625f;
constexpr float kGridHalfSpan = 256.0f;  // 16 * 16.0f
constexpr float kGridFullSpan = 512.0f;  // 32 * 16.0f
constexpr float kPiF32 = 3.14159265358979323846f;

// Packed VecFeaturesExtractor feature codes (4 bits per feature, LSB first, 0 = end).
// Object: 1=xy, 2=vel_xy, 3=yaw, 4=length, 5=width, 6=object_types, 7=valid
// RG:     1=xy, 2=dir_xy, 3=types, 4=ids, 5=valid
// TL:     1=xy, 2=state, 3=ids, 4=valid

__device__ __constant__ int8_t kRgTypeMap[20] = {
    0, 1, 2, 3, 0, 4, 4, 4, 4, 4, 4, 4, 4, 0, 5, 5, 6, 7, 8, 0};

__device__ __forceinline__ float xla_sqrtf(float x) {
  float r;
  asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float wrap_yaws_f32(float y) {
  if (isnan(y) || isinf(y)) return NAN;
  const float a = y + kPiF32;
  float r = fmodf(a, kTwoPi);
  if (r < 0.0f) r += kTwoPi;
  if (r == kTwoPi) r = 0.0f;
  return r - kPiF32;
}

__device__ __forceinline__ float clip_nan_f32(float v, float lo, float hi) {
  if (isnan(v)) return NAN;
  return fminf(fmaxf(v, lo), hi);
}

template <int BAR_ID>
__device__ __forceinline__ void sync_group() {
  if constexpr (BAR_ID == 0) {
    __syncthreads();
  } else {
    asm volatile("bar.sync %0, 128;" : : "n"(BAR_ID) : "memory");
  }
}

__device__ __forceinline__ uint32_t range_mask_u32(int32_t lo, int32_t hi) {
  const uint32_t width = static_cast<uint32_t>(hi - lo + 1);
  const uint32_t ones = (width >= 32u) ? 0xFFFFFFFFu : ((1u << width) - 1u);
  return ones << static_cast<uint32_t>(lo);
}

__device__ __forceinline__ uint32_t lc_dir_qmask(float dx, float dy) {
  if (isnan(dx) || isnan(dy)) return 0xFu;
  const uint32_t xm = (dx > 1e-18f) ? 0x9u : ((dx < -1e-18f) ? 0x6u : 0xFu);
  const uint32_t ym = (dy > 1e-18f) ? 0x3u : ((dy < -1e-18f) ? 0xCu : 0xFu);
  return xm & ym;
}

__device__ __forceinline__ void lc_query_qmasks(float edx, float edy, uint32_t& can_al, uint32_t& can_mi) {
  can_al = 0xFu;
  can_mi = 0xFu;
  if (!isnan(edx) && !isnan(edy) && fabsf(edx) > 1e-18f && fabsf(edy) > 1e-18f) {
    if (edx > 0.0f && edy > 0.0f) {
      can_al = 0xBu;
      can_mi = 0xEu;
    } else if (edx < 0.0f && edy > 0.0f) {
      can_al = 0x7u;
      can_mi = 0xDu;
    } else if (edx < 0.0f && edy < 0.0f) {
      can_al = 0xEu;
      can_mi = 0xBu;
    } else if (edx > 0.0f && edy < 0.0f) {
      can_al = 0xDu;
      can_mi = 0x7u;
    }
  }
}

__device__ __forceinline__ int32_t classify_rg_cell(
    float px, float py, float pz, float ox, float oy) {
  if (isnan(px) || isnan(py) || isnan(pz)) return kCellNan;
  if (!isfinite(px) || !isfinite(py)) return kCellOverflow;
  const float fx = floorf((px - ox) * kGridInvCellSize);
  const float fy = floorf((py - oy) * kGridInvCellSize);
  if (fx >= 0.0f && fx < 32.0f && fy >= 0.0f && fy < 32.0f) {
    return static_cast<int32_t>(fy) * kGridG + static_cast<int32_t>(fx);
  }
  return kCellOverflow;
}

__device__ __forceinline__ int32_t safe_floor_clamp_grid(float q, float o) {
  const float f = floorf((q - o) * kGridInvCellSize);
  if (!(f >= 0.0f)) return 0;
  if (f >= static_cast<float>(kGridG - 1)) return kGridG - 1;
  return static_cast<int32_t>(f);
}

__device__ __forceinline__ bool non_sdc_valid_at(
    const uint8_t* __restrict__ log_v, int64_t obj_base, int32_t t0, int32_t t, int32_t allow_injection) {
  if (allow_injection || t <= t0) return log_v[obj_base + t] != 0;
  for (int32_t tau = t0; tau <= t; ++tau) {
    if (!log_v[obj_base + tau]) return false;
  }
  return true;
}

__device__ __forceinline__ float box_cell_min_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max,
    float ox, float oy, int32_t gx, int32_t gy) {
  const float rx_min = qx_min - ox;
  const float rx_max = qx_max - ox;
  const float ry_min = qy_min - oy;
  const float ry_max = qy_max - oy;
  if (!isfinite(rx_min) || !isfinite(rx_max) || !isfinite(ry_min) || !isfinite(ry_max)) return 0.0f;
  const float x_lo = static_cast<float>(gx) * kGridCellSize;
  const float x_hi = x_lo + kGridCellSize;
  const float y_lo = static_cast<float>(gy) * kGridCellSize;
  const float y_hi = y_lo + kGridCellSize;
  const float mx = 1e-4f + 1e-6f * fmaxf(fabsf(rx_min), fabsf(rx_max));
  const float my = 1e-4f + 1e-6f * fmaxf(fabsf(ry_min), fabsf(ry_max));
  const float dx_raw = (rx_max < x_lo) ? (x_lo - rx_max) : ((rx_min > x_hi) ? (rx_min - x_hi) : 0.0f);
  const float dy_raw = (ry_max < y_lo) ? (y_lo - ry_max) : ((ry_min > y_hi) ? (ry_min - y_hi) : 0.0f);
  const float dx = fmaxf(0.0f, dx_raw - mx);
  const float dy = fmaxf(0.0f, dy_raw - my);
  return (dx * dx + dy * dy) * 0.9995f;
}

__device__ __forceinline__ float box_ring_lb_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max,
    float ox, float oy, int32_t gcx, int32_t gcy, int32_t r_next) {
  const float rx_min = qx_min - ox;
  const float rx_max = qx_max - ox;
  const float ry_min = qy_min - oy;
  const float ry_max = qy_max - oy;
  if (!isfinite(rx_min) || !isfinite(rx_max) || !isfinite(ry_min) || !isfinite(ry_max)) return 0.0f;
  const int32_t lo_x = max(0, gcx - (r_next - 1));
  const int32_t hi_x = min(kGridG, gcx + r_next);
  const int32_t lo_y = max(0, gcy - (r_next - 1));
  const int32_t hi_y = min(kGridG, gcy + r_next);
  const float bx_lo = static_cast<float>(lo_x) * kGridCellSize;
  const float bx_hi = static_cast<float>(hi_x) * kGridCellSize;
  const float by_lo = static_cast<float>(lo_y) * kGridCellSize;
  const float by_hi = static_cast<float>(hi_y) * kGridCellSize;
  const float mx = 1e-4f + 1e-6f * fmaxf(fabsf(rx_min), fabsf(rx_max));
  const float my = 1e-4f + 1e-6f * fmaxf(fabsf(ry_min), fabsf(ry_max));
  const float dx = fminf(rx_min - bx_lo, bx_hi - rx_max) - mx;
  const float dy = fminf(ry_min - by_lo, by_hi - ry_max) - my;
  const float d = fminf(dx, dy);
  if (!(d > 0.0f)) return 0.0f;
  return d * d * 0.9995f;
}

__device__ __forceinline__ float box_overflow_lb_sq_2d(
    float qx_min, float qx_max, float qy_min, float qy_max, float ox, float oy) {
  const float rx_min = qx_min - ox;
  const float rx_max = qx_max - ox;
  const float ry_min = qy_min - oy;
  const float ry_max = qy_max - oy;
  if (!isfinite(rx_min) || !isfinite(rx_max) || !isfinite(ry_min) || !isfinite(ry_max)) return 0.0f;
  const float mx = 1e-4f + 1e-6f * fmaxf(fabsf(rx_min), fabsf(rx_max));
  const float my = 1e-4f + 1e-6f * fmaxf(fabsf(ry_min), fabsf(ry_max));
  const float dx = fminf(rx_min, kGridFullSpan - rx_max) - mx;
  const float dy = fminf(ry_min, kGridFullSpan - ry_max) - my;
  const float d = fminf(dx, dy);
  if (!(d > 0.0f)) return 0.0f;
  return d * d * 0.9995f;
}

// ============================================================================
// 4. Unified Exact 2D Spatial Roadgraph Grid Build + Static Episode Cache
//    1 block (256 threads) per scenario. Zero global atomics!
// ============================================================================

__global__ __launch_bounds__(256, 4) void vmax_rg_grid_build_kernel(
    const float* __restrict__ log_x,
    const float* __restrict__ log_y,
    const float* __restrict__ log_vx,
    const float* __restrict__ log_vy,
    const uint8_t* __restrict__ is_sdc,
    const float* __restrict__ rg_x,
    const float* __restrict__ rg_y,
    const float* __restrict__ rg_z,
    const float* __restrict__ rg_dx,
    const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x,
    const float* __restrict__ sp_y,
    const float* __restrict__ sp_arc,
    const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    float* __restrict__ out_g_xyzi,          // [B, P, 4]
    float* __restrict__ out_g_dir,           // [B, P, 2]
    int32_t* __restrict__ out_cell_offs,     // [B, 3, 1027]
    uint8_t* __restrict__ out_lc_qmask,      // [B, 1026]
    uint32_t* __restrict__ out_occ_bits,     // [B, 3, 32] (0=ed, 1=lc, 2=any)
    float* __restrict__ out_grid_origin,     // [B, 2]
    int32_t* __restrict__ out_sdc_info,      // [B, 4]: sdc_idx, has_sdc, sp_long_p, lc_global_qmask
    float* __restrict__ out_max_exp_spd,     // [B]
    float* __restrict__ out_exp_cum,         // [B, T]
    float* __restrict__ out_sp_start_d,      // [B, M_paths]
    float* __restrict__ out_sp_end_d,        // [B, M_paths]
    int32_t* __restrict__ out_sp_last_valid, // [B, M_paths]
    float* __restrict__ out_sp_chunk_bbox,   // [B, M_paths, C_ch, 4]
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch,
    int32_t init_steps, int32_t build_other) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ uint32_t s_cnt[3][kNumGridCells];
  __shared__ uint32_t s_qmask[257];
  __shared__ uint32_t s_occ[3][32];
  __shared__ uint32_t s_cat_tot[3];
  __shared__ uint32_t s_lc_global_qm;
  __shared__ int32_t s_sdc_idx, s_has_sdc;
  __shared__ float s_ox, s_oy, s_sx0, s_sy0, s_sx1, s_sy1;
  __shared__ int32_t s_sp_vcnt[128];

  // Zero shared histograms + find SDC index & grid origin
  for (int32_t i = tid; i < 3 * kNumGridCells; i += 256) {
    s_cnt[i / kNumGridCells][i % kNumGridCells] = 0u;
  }
  for (int32_t i = tid; i < 257; i += 256) {
    s_qmask[i] = 0u;
  }
  if (tid < 96) {
    s_occ[tid >> 5][tid & 31] = 0u;
  }
  if (tid == 0) {
    s_lc_global_qm = 0u;
    const int64_t b_off = static_cast<int64_t>(b) * N;
    int32_t sdc_idx = 0;
    int32_t has_sdc = 0;
    for (int32_t i = 0; i < N; ++i) {
      if (is_sdc[b_off + i]) {
        if (!has_sdc) { sdc_idx = i; has_sdc = 1; }
      }
    }
    s_sdc_idx = sdc_idx;
    s_has_sdc = has_sdc;
    const int32_t t0 = clamp_i32(init_steps - 1, 0, T - 1);
    const int64_t off_sdc = (b_off + sdc_idx) * T;
    const float ex0 = has_sdc ? log_x[off_sdc + t0] : 0.0f;
    const float ey0 = has_sdc ? log_y[off_sdc + t0] : 0.0f;
    s_ox = isfinite(ex0) ? (ex0 - kGridHalfSpan) : -kGridHalfSpan;
    s_oy = isfinite(ey0) ? (ey0 - kGridHalfSpan) : -kGridHalfSpan;
    s_sx0 = has_sdc ? log_x[off_sdc + 0] : 0.0f;
    s_sy0 = has_sdc ? log_y[off_sdc + 0] : 0.0f;
    s_sx1 = has_sdc ? log_x[off_sdc + (T - 1)] : 0.0f;
    s_sy1 = has_sdc ? log_y[off_sdc + (T - 1)] : 0.0f;
    out_grid_origin[b * 2 + 0] = s_ox;
    out_grid_origin[b * 2 + 1] = s_oy;
  }
  __syncthreads();

  const float ox = s_ox, oy = s_oy;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const float* rx = rg_x + base_p;
  const float* ry = rg_y + base_p;
  const float* rz = rg_z + base_p;
  const float* rdx = rg_dx + base_p;
  const float* rdy = rg_dy + base_p;
  const int32_t* rty = rg_types + base_p;
  const uint8_t* rv = rg_valid + base_p;

  // Pass 1: Count per-cell points in shared memory
  const int32_t p_vec = P & ~15;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(rv) & 15u) == 0u);
  auto count_pt = [&](int32_t p) {
    const int32_t t = rty[p];
    int32_t cat = 2;
    if (is_road_edge_type(t)) cat = 0;
    else if (is_lane_center_type(t)) cat = 1;
    else if (!build_other) return;
    const int32_t cell = classify_rg_cell(rx[p], ry[p], rz[p], ox, oy);
    atomicAdd(&s_cnt[cat][cell], 1u);
    if (cat == 1) {
      const uint32_t qm = lc_dir_qmask(rdx[p], rdy[p]);
      atomicOr(&s_qmask[cell >> 2], qm << ((cell & 3) * 8));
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
        count_pt(base4 + ln);
      }
    }
  }
  if (tid < (P - p_vec)) {
    const int32_t p = p_vec + tid;
    if (rv[p]) count_pt(p);
  }
  __syncthreads();

  // Pass 2: Parallel prefix sum + row occupancy bitmasks (warps 0..2) + static caches (warps 3..7)!
  if (wid < 3) {
    uint32_t running = 0u;
    for (int32_t base_c = 0; base_c < kNumGridCells; base_c += 32) {
      const int32_t c = base_c + lane;
      uint32_t v = (c < kNumGridCells) ? s_cnt[wid][c] : 0u;
      if (base_c < kGridCellsReg) {
        const uint32_t row_occ = __ballot_sync(0xFFFFFFFFu, v > 0u);
        if (lane == 0) s_occ[wid][base_c >> 5] = row_occ;
      }
      uint32_t inc = v;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
      }
      if (c < kNumGridCells) {
        s_cnt[wid][c] = running + (inc - v);
      }
      running += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    if (lane == 0) s_cat_tot[wid] = running;
  } else if (wid == 3) {
    // Warp 3: max_expert_speed + exp_cum
    const int64_t off_sdc = (static_cast<int64_t>(b) * N + s_sdc_idx) * T;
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
    if (lane == 0) {
      out_max_exp_spd[b] = sqrtf(my_max_s2);
      const int32_t M_exp = T - 10;
      const int64_t off10 = off_sdc + 10;
      float* ec_row = out_exp_cum + static_cast<int64_t>(b) * T;
      float acc = 0.0f;
      ec_row[0] = 0.0f;
      for (int32_t k = 1; k < M_exp; ++k) {
        acc += xla_hypot(log_x[off10 + k] - log_x[off10 + k - 1], log_y[off10 + k] - log_y[off10 + k - 1]);
        ec_row[k] = acc;
      }
      for (int32_t k = M_exp; k < T; ++k) ec_row[k] = acc;
    }
  } else {
    // Warps 4..7: sdc_paths static caches (start_d, end_d, last_valid, vcnt, 32-pt chunk bboxes!)
    // Plane 0: valid-only chunk bboxes (metrics + red_light).
    // Plane 1 (only when build_other != 0): all-point chunk bboxes (VecObs path_target argmin).
    const int32_t p_wid = wid - 4;  // 0..3
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    float4* bb_base0 = reinterpret_cast<float4*>(out_sp_chunk_bbox) + static_cast<int64_t>(b) * 2 * M_paths * C_ch;
    float4* bb_base1 = bb_base0 + static_cast<int64_t>(M_paths) * C_ch;
    const float sx0 = s_sx0, sy0 = s_sy0, sx1 = s_sx1, sy1 = s_sy1;
    for (int32_t p = p_wid; p < M_paths; p += 4) {
      const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
      float4* bb_row0 = bb_base0 + static_cast<int64_t>(p) * C_ch;
      float4* bb_row1 = bb_base1 + static_cast<int64_t>(p) * C_ch;
      const uint8_t* pv = sp_valid + prow;
      const float* px = sp_x + prow;
      const float* py = sp_y + prow;
      float bsq_s = INFINITY, bsq_e = INFINITY;
      int32_t bidx_s = INT_MAX, bidx_e = INT_MAX;
      int32_t vcnt = 0;
      int32_t last_v = 0;
      for (int32_t c = 0; c < C_ch; ++c) {
        const int32_t l = (c << 5) + lane;
        const bool in_b = (l < L_pts);
        const bool v = in_b && (pv[l] != 0);
        float bx0 = INFINITY, bx1 = -INFINITY, by0 = INFINITY, by1 = -INFINITY;
        bool nonfin = false;
        float ax0 = INFINITY, ax1 = -INFINITY, ay0 = INFINITY, ay1 = -INFINITY;
        bool anonfin = false;
        if (v) {
          vcnt += 1;
          if (l + 1 > last_v) last_v = l + 1;
          const float lx = px[l], ly = py[l];
          if (isfinite(lx) && isfinite(ly)) {
            bx0 = lx; bx1 = lx; by0 = ly; by1 = ly;
            ax0 = lx; ax1 = lx; ay0 = ly; ay1 = ly;
          } else {
            nonfin = true;
            anonfin = true;
          }
          const float dxs = sx0 - lx, dys = sy0 - ly;
          const float sqs = canonicalize_sq(__fadd_rn(__fmul_rn(dxs, dxs), __fmul_rn(dys, dys)));
          if (argmin_better(sqs, l, bsq_s, bidx_s)) { bsq_s = sqs; bidx_s = l; }
          const float dxe = sx1 - lx, dye = sy1 - ly;
          const float sqe = canonicalize_sq(__fadd_rn(__fmul_rn(dxe, dxe), __fmul_rn(dye, dye)));
          if (argmin_better(sqe, l, bsq_e, bidx_e)) { bsq_e = sqe; bidx_e = l; }
        } else if (build_other && in_b) {
          const float lx = px[l], ly = py[l];
          if (isfinite(lx) && isfinite(ly)) {
            ax0 = lx; ax1 = lx; ay0 = ly; ay1 = ly;
          } else {
            anonfin = true;
          }
        }
        const uint32_t any_v = __ballot_sync(0xFFFFFFFFu, v);
        const uint32_t any_nf = __ballot_sync(0xFFFFFFFFu, nonfin);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          bx0 = fminf(bx0, __shfl_down_sync(0xFFFFFFFFu, bx0, off));
          bx1 = fmaxf(bx1, __shfl_down_sync(0xFFFFFFFFu, bx1, off));
          by0 = fminf(by0, __shfl_down_sync(0xFFFFFFFFu, by0, off));
          by1 = fmaxf(by1, __shfl_down_sync(0xFFFFFFFFu, by1, off));
        }
        if (lane == 0) {
          if (any_v == 0u) bb_row0[c] = make_float4(INFINITY, -INFINITY, INFINITY, -INFINITY);
          else if (any_nf != 0u) bb_row0[c] = make_float4(NAN, NAN, NAN, NAN);
          else bb_row0[c] = make_float4(bx0, bx1, by0, by1);
        }
        if (build_other) {
          const uint32_t any_in = __ballot_sync(0xFFFFFFFFu, in_b);
          const uint32_t any_anf = __ballot_sync(0xFFFFFFFFu, anonfin);
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            ax0 = fminf(ax0, __shfl_down_sync(0xFFFFFFFFu, ax0, off));
            ax1 = fmaxf(ax1, __shfl_down_sync(0xFFFFFFFFu, ax1, off));
            ay0 = fminf(ay0, __shfl_down_sync(0xFFFFFFFFu, ay0, off));
            ay1 = fmaxf(ay1, __shfl_down_sync(0xFFFFFFFFu, ay1, off));
          }
          if (lane == 0) {
            if (any_in == 0u) bb_row1[c] = make_float4(INFINITY, -INFINITY, INFINITY, -INFINITY);
            else if (any_anf != 0u) bb_row1[c] = make_float4(NAN, NAN, NAN, NAN);
            else bb_row1[c] = make_float4(ax0, ax1, ay0, ay1);
          }
        }
      }
      warp_reduce_argmin(bsq_s, bidx_s);
      warp_reduce_argmin(bsq_e, bidx_e);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vcnt += __shfl_down_sync(0xFFFFFFFFu, vcnt, off);
        int32_t olv = __shfl_down_sync(0xFFFFFFFFu, last_v, off);
        if (olv > last_v) last_v = olv;
      }
      if (lane == 0) {
        if (bidx_s == INT_MAX) bidx_s = 0;
        if (bidx_e == INT_MAX) bidx_e = 0;
        out_sp_start_d[static_cast<int64_t>(b) * M_paths + p] = sp_arc[prow + bidx_s];
        out_sp_end_d[static_cast<int64_t>(b) * M_paths + p] = sp_arc[prow + bidx_e];
        out_sp_last_valid[static_cast<int64_t>(b) * M_paths + p] = last_v;
        if (p < 128) s_sp_vcnt[p] = vcnt;
      }
    }
  }
  __syncthreads();

  // Add category base offsets + write cell_offs, lc_qmask, occ_bits, sdc_info
  const uint32_t base_cat[3] = {0u, s_cat_tot[0], s_cat_tot[0] + s_cat_tot[1]};
  int32_t* co_b = out_cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride;
  for (int32_t i = tid; i < 3 * kNumGridCells; i += 256) {
    const int32_t cat = i / kNumGridCells;
    const int32_t c = i % kNumGridCells;
    const uint32_t off = s_cnt[cat][c] + base_cat[cat];
    s_cnt[cat][c] = off;
    co_b[cat * kCellOffStride + c] = static_cast<int32_t>(off);
  }
  uint32_t my_gqm = 0u;
  for (int32_t c = tid; c < kNumGridCells; c += 256) {
    const uint32_t qm = (s_qmask[c >> 2] >> ((c & 3) * 8)) & 0xFFu;
    out_lc_qmask[static_cast<int64_t>(b) * kNumGridCells + c] = static_cast<uint8_t>(qm);
    my_gqm |= qm;
  }
  if (my_gqm != 0u) atomicOr(&s_lc_global_qm, my_gqm);
  if (tid < 32) {
    uint32_t* ob = out_occ_bits + static_cast<int64_t>(b) * 3 * 32;
    const uint32_t o0 = s_occ[0][tid], o1 = s_occ[1][tid], o2 = s_occ[2][tid];
    ob[0 * 32 + tid] = o0;
    ob[1 * 32 + tid] = o1;
    ob[2 * 32 + tid] = o0 | o1 | o2;
  }
  if (tid < 3) {
    co_b[tid * kCellOffStride + kNumGridCells] = static_cast<int32_t>(base_cat[tid] + s_cat_tot[tid]);
  }
  __syncthreads();
  if (tid == 0) {
    int32_t best_p = 0, best_c = -1;
    const int32_t mp = M_paths < 128 ? M_paths : 128;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M_paths;
    for (int32_t p = 0; p < mp; ++p) {
      const int32_t cnt = onr_b[p] ? s_sp_vcnt[p] : 0;
      if (cnt > best_c) { best_c = cnt; best_p = p; }
    }
    out_sdc_info[b * 4 + 0] = s_sdc_idx;
    out_sdc_info[b * 4 + 1] = s_has_sdc;
    out_sdc_info[b * 4 + 2] = best_p;
    out_sdc_info[b * 4 + 3] = static_cast<int32_t>(s_lc_global_qm & 0xFu);
  }
  __syncthreads();

  // Pass 3: Scatter valid points into cell-major packed float4 / float2 arrays
  float4* dst_xyzi = reinterpret_cast<float4*>(out_g_xyzi) + base_p;
  float2* dst_dir = reinterpret_cast<float2*>(out_g_dir) + base_p;
  auto scatter_pt = [&](int32_t p) {
    const int32_t t = rty[p];
    int32_t cat = 2;
    if (is_road_edge_type(t)) cat = 0;
    else if (is_lane_center_type(t)) cat = 1;
    else if (!build_other) return;
    const float px = rx[p], py = ry[p], pz = rz[p];
    const int32_t cell = classify_rg_cell(px, py, pz, ox, oy);
    const uint32_t dst = atomicAdd(&s_cnt[cat][cell], 1u);
    dst_xyzi[dst] = make_float4(px, py, pz, __int_as_float(p));
    if (cat == 1) {
      dst_dir[dst] = make_float2(rdx[p], rdy[p]);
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
        scatter_pt(base4 + ln);
      }
    }
  }
  if (tid < (P - p_vec)) {
    const int32_t p = p_vec + tid;
    if (rv[p]) scatter_pt(p);
  }
}

// ============================================================================
// Exact Warp-Level 2D Spatial Grid Search Helpers (0-ULP Exact, Zero Fallback!)
// ============================================================================

// Warp-collaborative exact lane-center (bucket 1) search:
// Finds lane_idx (slot 0), idx_al[0..3] (slots 1..4), idx_mi[0..3] (slots 5..8).
__device__ __forceinline__ void warp_grid_search_lc(
    int32_t lane,
    float ex, float ey, float ez, float edx, float edy,
    const float* cx, const float* cy,
    float ox, float oy,
    const float4* __restrict__ g_xyzi,
    const float2* __restrict__ g_dir,
    const int32_t* __restrict__ lc_offs,  // [1027]
    const uint8_t* __restrict__ lc_qm,    // [1026]
    const uint32_t* __restrict__ lc_occ,  // [32]
    uint32_t lc_global_qm,
    int32_t* out_idx9) {
  float bd[9];
  int32_t bi[9];
  #pragma unroll
  for (int s = 0; s < 9; ++s) { bd[s] = INFINITY; bi[s] = INT_MAX; }

  const float c0x = cx[0], c0y = cy[0], c1x = cx[1], c1y = cy[1];
  const float c2x = cx[2], c2y = cy[2], c3x = cx[3], c3y = cy[3];
  const bool q_finite = isfinite(ex) && isfinite(ey) && isfinite(ez) &&
                        isfinite(c0x) && isfinite(c0y) && isfinite(c1x) && isfinite(c1y) &&
                        isfinite(c2x) && isfinite(c2y) && isfinite(c3x) && isfinite(c3y);
  const float qx_min = fminf(ex, fminf(fminf(c0x, c1x), fminf(c2x, c3x)));
  const float qx_max = fmaxf(ex, fmaxf(fmaxf(c0x, c1x), fmaxf(c2x, c3x)));
  const float qy_min = fminf(ey, fminf(fminf(c0y, c1y), fminf(c2y, c3y)));
  const float qy_max = fmaxf(ey, fmaxf(fmaxf(c0y, c1y), fmaxf(c2y, c3y)));

  uint32_t can_al = 0xFu, can_mi = 0xFu;
  lc_query_qmasks(edx, edy, can_al, can_mi);

  auto scan_cell = [&](int32_t cell, bool do_lane, bool do_al, bool do_mi) {
    const int32_t s0 = lc_offs[cell];
    const int32_t s1 = lc_offs[cell + 1];
    for (int32_t idx = s0 + lane; idx < s1; idx += 32) {
      const float4 p4 = g_xyzi[idx];
      const int32_t pi = __float_as_int(p4.w);
      const float px = p4.x, py = p4.y;
      const float dz = (p4.z - ez) * 2.0f;
      const float dz2 = dz * dz;
      if (do_lane) {
        const float dx = px - ex, dy = py - ey;
        const float d = canonicalize_sq(dx * dx + dy * dy + dz2);
        if (argmin_better(d, pi, bd[0], bi[0])) { bd[0] = d; bi[0] = pi; }
      }
      if (do_al || do_mi) {
        const float2 dv = g_dir[idx];
        const bool dot_ge = (dv.x * edx + dv.y * edy) >= 0.0f;
        if (dot_ge && do_al) {
          const float d0 = canonicalize_sq((px - c0x) * (px - c0x) + (py - c0y) * (py - c0y) + dz2);
          if (argmin_better(d0, pi, bd[1], bi[1])) { bd[1] = d0; bi[1] = pi; }
          const float d1 = canonicalize_sq((px - c1x) * (px - c1x) + (py - c1y) * (py - c1y) + dz2);
          if (argmin_better(d1, pi, bd[2], bi[2])) { bd[2] = d1; bi[2] = pi; }
          const float d2 = canonicalize_sq((px - c2x) * (px - c2x) + (py - c2y) * (py - c2y) + dz2);
          if (argmin_better(d2, pi, bd[3], bi[3])) { bd[3] = d2; bi[3] = pi; }
          const float d3 = canonicalize_sq((px - c3x) * (px - c3x) + (py - c3y) * (py - c3y) + dz2);
          if (argmin_better(d3, pi, bd[4], bi[4])) { bd[4] = d3; bi[4] = pi; }
        } else if (!dot_ge && do_mi) {
          const float d0 = canonicalize_sq((px - c0x) * (px - c0x) + (py - c0y) * (py - c0y) + dz2);
          if (argmin_better(d0, pi, bd[5], bi[5])) { bd[5] = d0; bi[5] = pi; }
          const float d1 = canonicalize_sq((px - c1x) * (px - c1x) + (py - c1y) * (py - c1y) + dz2);
          if (argmin_better(d1, pi, bd[6], bi[6])) { bd[6] = d1; bi[6] = pi; }
          const float d2 = canonicalize_sq((px - c2x) * (px - c2x) + (py - c2y) * (py - c2y) + dz2);
          if (argmin_better(d2, pi, bd[7], bi[7])) { bd[7] = d2; bi[7] = pi; }
          const float d3 = canonicalize_sq((px - c3x) * (px - c3x) + (py - c3y) * (py - c3y) + dz2);
          if (argmin_better(d3, pi, bd[8], bi[8])) { bd[8] = d3; bi[8] = pi; }
        }
      }
    }
  };

  auto warp_max_group = [&](int s_lo, int s_hi) -> float {
    float gmax = -INFINITY;
    for (int s = s_lo; s <= s_hi; ++s) {
      float v = bd[s];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
      }
      v = __shfl_sync(0xFFFFFFFFu, v, 0);
      if (v > gmax) gmax = v;
    }
    return gmax;
  };

  if (lc_offs[kNumGridCells] == lc_offs[0]) {
    if (lane == 0) {
      #pragma unroll
      for (int s = 0; s < 9; ++s) out_idx9[s] = 0;
    }
    return;
  }

  // Always check NaN cell 1025 first!
  if (lc_offs[kCellNan + 1] > lc_offs[kCellNan]) {
    scan_cell(kCellNan, true, true, true);
  }

  if (!q_finite) {
    // Query itself contains NaN/Inf -> scan all non-empty cells for exact smallest orig_idx
    for (int32_t gy = 0; gy < kGridG; ++gy) {
      uint32_t rm = lc_occ[gy];
      while (rm != 0u) {
        const int32_t gx = __ffs(rm) - 1;
        rm &= rm - 1u;
        scan_cell(gy * kGridG + gx, true, true, true);
      }
    }
    if (lc_offs[kCellOverflow + 1] > lc_offs[kCellOverflow]) scan_cell(kCellOverflow, true, true, true);
  } else {
    const int32_t gcx = safe_floor_clamp_grid(ex, ox);
    const int32_t gcy = safe_floor_clamp_grid(ey, oy);
    const int32_t max_r = max(max(gcx, kGridG - 1 - gcx), max(gcy, kGridG - 1 - gcy));

    float d_lane = warp_max_group(0, 0);
    float d_al = warp_max_group(1, 4);
    float d_mi = warp_max_group(5, 8);
    // If finite query hit a NaN point in cell 1025 (d == -INF) OR no point in the entire
    // scenario matches the quadrant mask, that group is ALREADY certified!
    bool need_lane = (d_lane != -INFINITY);
    bool need_al = (d_al != -INFINITY) && ((lc_global_qm & can_al) != 0u);
    bool need_mi = (d_mi != -INFINITY) && ((lc_global_qm & can_mi) != 0u);

    for (int32_t r = 0; r <= max_r && (need_lane || need_al || need_mi); ++r) {
      const float max_need = fmaxf(need_lane ? d_lane : -INFINITY,
                                   fmaxf(need_al ? d_al : -INFINITY, need_mi ? d_mi : -INFINITY));
      const uint32_t req_qm = (need_al ? can_al : 0u) | (need_mi ? can_mi : 0u);
      const int32_t y_lo = max(0, gcy - r);
      const int32_t y_hi = min(kGridG - 1, gcy + r);
      const int32_t x_lo = max(0, gcx - r);
      const int32_t x_hi = min(kGridG - 1, gcx + r);
      const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
      const uint32_t side_xmask =
          ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
      for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
        const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
        uint32_t rm = lc_occ[gy] & (is_edge_y ? edge_xmask : side_xmask);
        while (rm != 0u) {
          const int32_t gx = __ffs(rm) - 1;
          rm &= rm - 1u;
          const int32_t cell = gy * kGridG + gx;
          if (!need_lane && ((static_cast<uint32_t>(lc_qm[cell]) & req_qm) == 0u)) continue;
          if (isfinite(max_need)) {
            const float clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy);
            if (clb > max_need) continue;
          }
          scan_cell(cell, need_lane, need_al, need_mi);
        }
      }
      const float next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
      if (need_lane) {
        d_lane = warp_max_group(0, 0);
        if (d_lane < next_lb) need_lane = false;
      }
      if (need_al) {
        d_al = warp_max_group(1, 4);
        if (d_al < next_lb) need_al = false;
      }
      if (need_mi) {
        d_mi = warp_max_group(5, 8);
        if (d_mi < next_lb) need_mi = false;
      }
    }
    // Check overflow cell 1024 if any group is not strictly certified inside grid box!
    if ((need_lane || need_al || need_mi) && lc_offs[kCellOverflow + 1] > lc_offs[kCellOverflow]) {
      const float ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
      const bool ov_lane = need_lane && !(d_lane < ov_lb);
      const bool ov_al = need_al && !(d_al < ov_lb);
      const bool ov_mi = need_mi && !(d_mi < ov_lb);
      if (ov_lane || ov_al || ov_mi) {
        scan_cell(kCellOverflow, ov_lane, ov_al, ov_mi);
      }
    }
  }

  #pragma unroll
  for (int s = 0; s < 9; ++s) {
    warp_reduce_argmin(bd[s], bi[s]);
    if (lane == 0) out_idx9[s] = (bi[s] == INT_MAX) ? 0 : bi[s];
  }
}

// Warp-collaborative exact road-edge (bucket 0) search for 4 corners!
__device__ __forceinline__ void warp_grid_search_ed(
    int32_t lane,
    float ez,
    const float* cx, const float* cy,
    float ox, float oy,
    const float4* __restrict__ g_xyzi,
    const int32_t* __restrict__ ed_offs,  // [1027]
    const uint32_t* __restrict__ ed_occ,  // [32]
    int32_t* out_idx4) {
  float bd[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
  int32_t bi[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};

  const float c0x = cx[0], c0y = cy[0], c1x = cx[1], c1y = cy[1];
  const float c2x = cx[2], c2y = cy[2], c3x = cx[3], c3y = cy[3];
  const bool q_finite = isfinite(ez) &&
                        isfinite(c0x) && isfinite(c0y) && isfinite(c1x) && isfinite(c1y) &&
                        isfinite(c2x) && isfinite(c2y) && isfinite(c3x) && isfinite(c3y);
  const float qx_min = fminf(fminf(c0x, c1x), fminf(c2x, c3x));
  const float qx_max = fmaxf(fmaxf(c0x, c1x), fmaxf(c2x, c3x));
  const float qy_min = fminf(fminf(c0y, c1y), fminf(c2y, c3y));
  const float qy_max = fmaxf(fmaxf(c0y, c1y), fmaxf(c2y, c3y));
  const float ex = 0.5f * (qx_min + qx_max);
  const float ey = 0.5f * (qy_min + qy_max);

  auto scan_cell = [&](int32_t cell) {
    const int32_t s0 = ed_offs[cell];
    const int32_t s1 = ed_offs[cell + 1];
    for (int32_t idx = s0 + lane; idx < s1; idx += 32) {
      const float4 p4 = g_xyzi[idx];
      const int32_t pi = __float_as_int(p4.w);
      const float px = p4.x, py = p4.y;
      const float dz = (p4.z - ez) * 2.0f;
      const float dz2 = dz * dz;
      const float d0 = canonicalize_sq((px - c0x) * (px - c0x) + (py - c0y) * (py - c0y) + dz2);
      if (argmin_better(d0, pi, bd[0], bi[0])) { bd[0] = d0; bi[0] = pi; }
      const float d1 = canonicalize_sq((px - c1x) * (px - c1x) + (py - c1y) * (py - c1y) + dz2);
      if (argmin_better(d1, pi, bd[1], bi[1])) { bd[1] = d1; bi[1] = pi; }
      const float d2 = canonicalize_sq((px - c2x) * (px - c2x) + (py - c2y) * (py - c2y) + dz2);
      if (argmin_better(d2, pi, bd[2], bi[2])) { bd[2] = d2; bi[2] = pi; }
      const float d3 = canonicalize_sq((px - c3x) * (px - c3x) + (py - c3y) * (py - c3y) + dz2);
      if (argmin_better(d3, pi, bd[3], bi[3])) { bd[3] = d3; bi[3] = pi; }
    }
  };

  auto warp_max4 = [&]() -> float {
    float gmax = -INFINITY;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      float v = bd[s];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
      }
      v = __shfl_sync(0xFFFFFFFFu, v, 0);
      if (v > gmax) gmax = v;
    }
    return gmax;
  };

  if (ed_offs[kNumGridCells] == ed_offs[0]) {
    if (lane == 0) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) out_idx4[s] = 0;
    }
    return;
  }

  if (ed_offs[kCellNan + 1] > ed_offs[kCellNan]) {
    scan_cell(kCellNan);
  }

  if (!q_finite) {
    for (int32_t gy = 0; gy < kGridG; ++gy) {
      uint32_t rm = ed_occ[gy];
      while (rm != 0u) {
        const int32_t gx = __ffs(rm) - 1;
        rm &= rm - 1u;
        scan_cell(gy * kGridG + gx);
      }
    }
    if (ed_offs[kCellOverflow + 1] > ed_offs[kCellOverflow]) scan_cell(kCellOverflow);
  } else {
    float d_max = warp_max4();
    bool need_ed = (d_max != -INFINITY);
    const int32_t gcx = safe_floor_clamp_grid(ex, ox);
    const int32_t gcy = safe_floor_clamp_grid(ey, oy);
    const int32_t max_r = max(max(gcx, kGridG - 1 - gcx), max(gcy, kGridG - 1 - gcy));

    for (int32_t r = 0; r <= max_r && need_ed; ++r) {
      const int32_t y_lo = max(0, gcy - r);
      const int32_t y_hi = min(kGridG - 1, gcy + r);
      const int32_t x_lo = max(0, gcx - r);
      const int32_t x_hi = min(kGridG - 1, gcx + r);
      const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
      const uint32_t side_xmask =
          ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
      for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
        const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
        uint32_t rm = ed_occ[gy] & (is_edge_y ? edge_xmask : side_xmask);
        while (rm != 0u) {
          const int32_t gx = __ffs(rm) - 1;
          rm &= rm - 1u;
          const int32_t cell = gy * kGridG + gx;
          if (isfinite(d_max)) {
            const float clb = box_cell_min_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gx, gy);
            if (clb > d_max) continue;
          }
          scan_cell(cell);
        }
      }
      d_max = warp_max4();
      const float next_lb = box_ring_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy, gcx, gcy, r + 1);
      if (d_max < next_lb) need_ed = false;
    }
    if (need_ed && ed_offs[kCellOverflow + 1] > ed_offs[kCellOverflow]) {
      const float ov_lb = box_overflow_lb_sq_2d(qx_min, qx_max, qy_min, qy_max, ox, oy);
      if (!(d_max < ov_lb)) scan_cell(kCellOverflow);
    }
  }

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    warp_reduce_argmin(bd[s], bi[s]);
    if (lane == 0) out_idx4[s] = (bi[s] == INT_MAX) ? 0 : bi[s];
  }
}

// ============================================================================
// Shared 128-Thread Step Metrics Evaluator (used by BOTH expert_episode & ai_step!)
// Reads SDC from tiny sdc_buf[B, 6, T] and non-SDC from log_trajectory[B, N, T]
// with z/l/w clamped at min(t, t0) for 0-ULP PlanningAgentEnvironment parity!
// Outputs 13 raw metrics (all except progress_ratio_nuplan) + step_proj for
// O(M) running progress_ratio_nuplan + cur_rl_id for cached red-light checks.
// ============================================================================

struct StepMetricsOut {
  float m[14];       // 0..12 filled here; 13 filled by caller from running prog_max
  float step_proj;
  int32_t cur_rl_id;
};

// Exact 0-ULP warp-collaborative search along a single sdc_path using 32-pt chunk bboxes.
template <bool CHECK_VALID = true>
__device__ __forceinline__ void warp_search_sp_path(
    int32_t lane,
    float qx, float qy,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const uint8_t* __restrict__ pv,
    const float4* __restrict__ bb_row,
    int32_t L_pts, int32_t l_lim, int32_t C_ch,
    float& out_msq, int32_t& out_midx) {
  float msq = INFINITY;
  int32_t midx = INT_MAX;
  if (l_lim <= 0) {
    out_msq = INFINITY;
    out_midx = INT_MAX;
    return;
  }
  const int32_t c_lim = (l_lim + 31) >> 5;
  if (c_lim <= 32 && isfinite(qx) && isfinite(qy)) {
    float clb = INFINITY;
    if (lane < c_lim) {
      const float4 bb = bb_row[lane];
      if (bb.x == INFINITY) {
        clb = INFINITY;
      } else if (!isfinite(bb.x)) {
        clb = -INFINITY;
      } else {
        const float dx = (qx < bb.x) ? (bb.x - qx) : ((qx > bb.y) ? (qx - bb.y) : 0.0f);
        const float dy = (qy < bb.z) ? (bb.z - qy) : ((qy > bb.w) ? (qy - bb.w) : 0.0f);
        clb = (dx * dx + dy * dy) * 0.9995f;
      }
    }
    float best_lb = clb;
    int32_t best_c = (lane < c_lim) ? lane : INT_MAX;
    warp_reduce_argmin(best_lb, best_c);
    best_lb = __shfl_sync(0xFFFFFFFFu, best_lb, 0);
    best_c = __shfl_sync(0xFFFFFFFFu, best_c, 0);
    if (best_lb == INFINITY || best_c == INT_MAX) {
      out_msq = INFINITY;
      out_midx = INT_MAX;
      return;
    }
    auto scan_chunk = [&](int32_t c) -> float {
      const int32_t l = (c << 5) + lane;
      if (l < l_lim && (!CHECK_VALID || pv[l])) {
        const float dx = px[l] - qx, dy = py[l] - qy;
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, l, msq, midx)) { msq = sq; midx = l; }
      }
      float cur_min = msq;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        cur_min = fminf(cur_min, __shfl_down_sync(0xFFFFFFFFu, cur_min, off));
      }
      return __shfl_sync(0xFFFFFFFFu, cur_min, 0);
    };
    float cur_min = scan_chunk(best_c);
    uint32_t todo = __ballot_sync(
        0xFFFFFFFFu, (lane < c_lim) && (lane != best_c) && (clb != INFINITY) && !(clb > cur_min));
    while (todo != 0u) {
      const int32_t c = __ffs(todo) - 1;
      todo &= todo - 1u;
      const float lb_c = __shfl_sync(0xFFFFFFFFu, clb, c);
      if (lb_c > cur_min) continue;
      cur_min = scan_chunk(c);
    }
    warp_reduce_argmin(msq, midx);
  } else {
    for (int32_t l = lane; l < l_lim; l += 32) {
      if (CHECK_VALID && !pv[l]) continue;
      const float dx = px[l] - qx, dy = py[l] - qy;
      const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
      if (argmin_better(sq, l, msq, midx)) { msq = sq; midx = l; }
    }
    warp_reduce_argmin(msq, midx);
  }
  out_msq = msq;
  out_midx = midx;
}

template <int BAR_ID>
__device__ __forceinline__ void block128_eval_step_metrics(
    int32_t tid,
    int32_t b, int32_t t_cur, int32_t t0,
    int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    const float* __restrict__ sdc_buf,  // [B, 6, T]: x, y, vx, vy, yaw, valid_f
    const float* __restrict__ log_x, const float* __restrict__ log_y, const float* __restrict__ log_z,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    const float4* __restrict__ g_xyzi_b,
    const float2* __restrict__ g_dir_b,
    const int32_t* __restrict__ cell_offs_b,  // [3, 1027]
    const uint8_t* __restrict__ lc_qm_b,      // [1026]
    const uint32_t* __restrict__ occ_bits_b,  // [3, 32]
    float ox, float oy,
    int32_t sdc_idx, int32_t has_sdc, int32_t sp_long_p, uint32_t lc_global_qm,
    float max_exp_spd,
    const float* __restrict__ exp_cum_b,
    const float* __restrict__ sp_start_d_b,
    const float* __restrict__ sp_end_d_b,
    const int32_t* __restrict__ sp_last_valid_b,
    const float4* __restrict__ sp_chunk_bbox_b,  // [M_paths, C_ch]
    bool use_cached_rl_prev, int32_t cached_prev_rl_id,
    StepMetricsOut* __restrict__ s_out,
    int32_t allow_injection = 1) {
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_ego[12];  // ex, ey, ez, evx, evy, eyaw, el, ew, ca, sa, espd, sv
  __shared__ float s_cx[4], s_cy[4];
  __shared__ float s_fcur[2], s_fprev[2];
  __shared__ int32_t s_lc_idx[9];
  __shared__ int32_t s_ed_idx[4];
  __shared__ int32_t s_af_cert, s_af_lat;
  __shared__ float s_cmf_lv[10], s_cmf_tv[10], s_cmf_uy[10];

  const int64_t sb = static_cast<int64_t>(b) * 6 * T;
  const int32_t t_prev = clamp_i32(t_cur - 1, 0, T - 1);
  const int32_t t_dim = (t_cur <= t0) ? t_cur : t0;
  const int32_t t_dim_prev = (t_prev <= t0) ? t_prev : t0;
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t off_sdc_log = (b_obj + sdc_idx) * T;

  if (tid == 0) {
    const float ex = sdc_buf[sb + 0 * T + t_cur];
    const float ey = sdc_buf[sb + 1 * T + t_cur];
    const float ez = log_z[off_sdc_log + t_dim];
    const float evx = sdc_buf[sb + 2 * T + t_cur];
    const float evy = sdc_buf[sb + 3 * T + t_cur];
    const float eyaw = sdc_buf[sb + 4 * T + t_cur];
    const float el = log_l[off_sdc_log + t_dim];
    const float ew = log_w[off_sdc_log + t_dim];
    const float esv = (has_sdc && (sdc_buf[sb + 5 * T + t_cur] != 0.0f)) ? 1.0f : 0.0f;
    const float ca = cosf(eyaw), sa = sinf(eyaw);
    const float espd = xla_hypot(evx, evy);

    s_ego[0] = ex; s_ego[1] = ey; s_ego[2] = ez;
    s_ego[3] = evx; s_ego[4] = evy; s_ego[5] = eyaw;
    s_ego[6] = el; s_ego[7] = ew; s_ego[8] = ca; s_ego[9] = sa;
    s_ego[10] = espd; s_ego[11] = esv;

    const float hl = el * 0.5f, hw = ew * 0.5f;
    const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
    s_cx[0] = (lc + ws) + ex; s_cy[0] = (ls - wc) + ey;
    s_cx[1] = (lc - ws) + ex; s_cy[1] = (ls + wc) + ey;
    s_cx[2] = (-lc - ws) + ex; s_cy[2] = (-ls + wc) + ey;
    s_cx[3] = (-lc + ws) + ex; s_cy[3] = (-ls - wc) + ey;

    s_fcur[0] = ex + hl * ca;
    s_fcur[1] = ey + hl * sa;
    if (!use_cached_rl_prev) {
      const float pyaw = sdc_buf[sb + 4 * T + t_prev];
      const float phl = 0.5f * log_l[off_sdc_log + t_dim_prev];
      s_fprev[0] = sdc_buf[sb + 0 * T + t_prev] + phl * cosf(pyaw);
      s_fprev[1] = sdc_buf[sb + 1 * T + t_prev] + phl * sinf(pyaw);
    }

    const float oh_x = has_sdc ? ex : 0.0f;
    const float oh_y = has_sdc ? ey : 0.0f;
    const float lx_c = has_sdc ? log_x[off_sdc_log + t_cur] : 0.0f;
    const float ly_c = has_sdc ? log_y[off_sdc_log + t_cur] : 0.0f;
    const float ldx = oh_x - lx_c, ldy = oh_y - ly_c;
    s_out->m[0] = sqrtf(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));  // log_divergence
  }
  sync_group<BAR_ID>();

  if (wid == 0) {
    // Warp 0: Exact 2D grid lane-center search (lane_idx + 4 al + 4 mi)
    warp_grid_search_lc(
        lane, s_ego[0], s_ego[1], s_ego[2], s_ego[8], s_ego[9],
        s_cx, s_cy, ox, oy, g_xyzi_b, g_dir_b,
        cell_offs_b + 1 * kCellOffStride, lc_qm_b,
        occ_bits_b + 1 * 32, lc_global_qm, s_lc_idx);
  } else if (wid == 1) {
    // Warp 1: Exact 2D grid road-edge search (4 corners) + chunk-pruned run_red_light
    warp_grid_search_ed(
        lane, s_ego[2], s_cx, s_cy, ox, oy, g_xyzi_b,
        cell_offs_b + 0 * kCellOffStride, occ_bits_b + 0 * 32, s_ed_idx);
    if (lane == 0) {
      const int64_t base_p = static_cast<int64_t>(b) * P;
      bool any_off = false;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int32_t ie = s_ed_idx[c];
        const int32_t ip = (ie > 0) ? (ie - 1) : 0;
        const float nx = rg_x[base_p + ie], ny = rg_y[base_p + ie];
        const float nvx = rg_dx[base_p + ie], nvy = rg_dy[base_p + ie];
        const float pvx = rg_dx[base_p + ip], pvy = rg_dy[base_p + ip];
        const bool psame = (rg_ids[base_p + ie] == rg_ids[base_p + ip]);
        const float tex = s_cx[c] - nx, tey = s_cy[c] - ny;
        const float cp = tex * nvy - tey * nvx;
        const float cp_prior = tex * pvy - tey * pvx;
        const float chosen = (psame && (cp_prior < cp)) ? cp_prior : cp;
        const float sgn = sign_f32(chosen);
        const float dx = nx - s_cx[c], dy = ny - s_cy[c];
        if (sqrtf(dx * dx + dy * dy) * sgn > 0.0f) any_off = true;
      }
      s_out->m[2] = any_off ? 1.0f : 0.0f;  // offroad
    }
    // run_red_light on sp_long_p (chunk-bbox pruned!)
    const int64_t prow = (static_cast<int64_t>(b) * M_paths + sp_long_p) * L_pts;
    const int32_t l_lim = sp_last_valid_b[sp_long_p];
    const float4* bb_long = sp_chunk_bbox_b + static_cast<int64_t>(sp_long_p) * C_ch;
    float bsq_c = INFINITY, bsq_p = INFINITY;
    int32_t bidx_c = INT_MAX, bidx_p = INT_MAX;
    warp_search_sp_path(
        lane, s_fcur[0], s_fcur[1], sp_x + prow, sp_y + prow, sp_valid + prow,
        bb_long, L_pts, l_lim, C_ch, bsq_c, bidx_c);
    if (!use_cached_rl_prev) {
      warp_search_sp_path(
          lane, s_fprev[0], s_fprev[1], sp_x + prow, sp_y + prow, sp_valid + prow,
          bb_long, L_pts, l_lim, C_ch, bsq_p, bidx_p);
    }
    int32_t cur_id = 0, last_id = cached_prev_rl_id;
    if (lane == 0) {
      if (bidx_c == INT_MAX) bidx_c = 0;
      cur_id = sp_ids[prow + bidx_c];
      if (!use_cached_rl_prev) {
        if (bidx_p == INT_MAX) bidx_p = 0;
        last_id = sp_ids[prow + bidx_p];
      }
      s_out->cur_rl_id = cur_id;
    }
    cur_id = __shfl_sync(0xFFFFFFFFu, cur_id, 0);
    last_id = __shfl_sync(0xFFFFFFFFu, last_id, 0);
    bool closed_hit = false;
    const int64_t tl_base = static_cast<int64_t>(b) * N_tl;
    for (int32_t k = lane; k < N_tl; k += 32) {
      const int64_t toff = (tl_base + k) * T + t_cur;
      const int32_t st = tl_state[toff];
      const bool is_red = (st == 1) || (st == 4) || (st == 7);
      if (is_red && tl_lane_ids[toff] == cur_id) closed_hit = true;
    }
    const uint32_t any_closed = __ballot_sync(0xFFFFFFFFu, closed_hit);
    if (lane == 0) {
      s_out->m[6] = ((last_id != cur_id) && (any_closed != 0u)) ? 1.0f : 0.0f;  // run_red_light
    }
  } else if (wid == 2) {
    // Warp 2: Exact upstream 4-corner overlap + at_fault_collision + grazing-exact TTC + comfort + prog_ratio_step
    const float xa = s_ego[0], ya = s_ego[1];
    const float vxa = s_ego[3], vya = s_ego[4];
    const float eyaw = s_ego[5], el = s_ego[6], ew = s_ego[7];
    const float ca = s_ego[8], sa = s_ego[9];
    const float hla = 0.5f * fabsf(el), hwa = 0.5f * fabsf(ew);
    const float ra_bound = hla + hwa;
    const float rear_x = xa - (el * 0.4f) * ca;
    const float rear_y = ya - (el * 0.4f) * sa;
    const float bump_x = xa + (el * 0.5f) * ca;
    const float bump_y = ya + (el * 0.5f) * sa;
    const bool ego_stopped = (vxa * vxa + vya * vya) < 2.5e-3f;
    const bool ego_nonzero = (hla > 0.0f) && (hwa > 0.0f);

    uint32_t ov_hit = 0u;
    int32_t af_cert = 0, af_lat = 0;
    float min_ttc = 5.0f;

    for (int32_t j = lane; j < N; j += 32) {
      const bool is_self = (j == sdc_idx);
      const bool is_sdc_j = (is_sdc[b_obj + j] != 0);
      if (is_self && is_sdc_j) continue;

      const int64_t jbase = (b_obj + j) * T;
      const int64_t joff = jbase + t_cur;
      const uint8_t jv = (is_self && has_sdc)
          ? (sdc_buf[sb + 5 * T + t_cur] != 0.0f ? 1u : 0u)
          : (non_sdc_valid_at(log_v, jbase, t0, t_cur, allow_injection) ? 1u : 0u);
      if (!jv) continue;

      const float xb = (is_self && has_sdc) ? xa : log_x[joff];
      const float yb = (is_self && has_sdc) ? ya : log_y[joff];
      const float vxb = (is_self && has_sdc) ? vxa : log_vx[joff];
      const float vyb = (is_self && has_sdc) ? vya : log_vy[joff];
      const float yawb = (is_self && has_sdc) ? eyaw : log_yaw[joff];
      const int64_t jdim = (b_obj + j) * T + t_dim;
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
          const float rdx = xb - rear_x, rdy = yb - rear_y;
          const float rel_ang = rel_angle_f32(rdx, rdy, ca, sa);
          const bool is_rear = (rel_ang > kDeg150Rad);
          const bool is_front = upstream_corner_overlap_1v1(bump_x, bump_y, 0.0f, ew, eyaw, xb, yb, lb, wb, yawb);
          if (is_front) af_cert += 1;
          else if (!is_rear) af_lat += 1;
        }
      }

      if (!is_self && ego_nonzero && hlb > 0.0f && hwb > 0.0f) {
        const float rdx = xb - rear_x, rdy = yb - rear_y;
        const float rel_ang = rel_angle_f32(rdx, rdy, ca, sa);
        if (rel_ang < kDeg30Rad) {
          const float r_cc = fabsf(ca * cb + sa * sb_ang);
          const float r_cs = fabsf(ca * sb_ang - sa * cb);
          const float r1 = hla + hlb * r_cc + hwb * r_cs;
          const float r2 = hwa + hlb * r_cs + hwb * r_cc;
          const float r3 = hlb + hla * r_cc + hwa * r_cs;
          const float r4 = hwb + hla * r_cs + hwa * r_cc;
          const float dx0 = xb - xa, dy0 = yb - ya;
          const float dvx = vxb - vxa, dvy = vyb - vya;
          const float a1 = dx0 * ca + dy0 * sa, b1 = dvx * ca + dvy * sa;
          const float a2 = -dx0 * sa + dy0 * ca, b2 = -dvx * sa + dvy * ca;
          const float a3 = dx0 * cb + dy0 * sb_ang, b3 = dvx * cb + dvy * sb_ang;
          const float a4 = -dx0 * sb_ang + dy0 * cb, b4 = -dvx * sb_ang + dvy * cb;
          for (int k = 0; k < 50; ++k) {
            const float tk = static_cast<float>(k) * kTimeDelta;
            if (tk >= min_ttc) break;
            const float p1 = fabsf(a1 + b1 * tk);
            const float p2 = fabsf(a2 + b2 * tk);
            const float p3 = fabsf(a3 + b3 * tk);
            const float p4 = fabsf(a4 + b4 * tk);
            if (p1 < r1 && p2 < r2 && p3 < r3 && p4 < r4) {
              min_ttc = tk;
              break;
            }
          }
        }
      }
    }
    const uint32_t any_ov = __ballot_sync(0xFFFFFFFFu, ov_hit != 0u);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      af_cert += __shfl_down_sync(0xFFFFFFFFu, af_cert, off);
      af_lat += __shfl_down_sync(0xFFFFFFFFu, af_lat, off);
      min_ttc = fminf(min_ttc, __shfl_down_sync(0xFFFFFFFFu, min_ttc, off));
    }
    if (lane == 0) {
      s_out->m[1] = (any_ov != 0u) ? 1.0f : 0.0f;  // overlap
      s_out->m[7] = min_ttc;                       // ttc
      s_af_cert = af_cert;
      s_af_lat = af_lat;
    }

    // Comfort (10-step window from tiny sdc_buf!)
    const int32_t c_start = clamp_i32(t_cur - 9, 0, T - 10);
    if (lane < 10) {
      const int32_t kt = c_start + lane;
      const float yk = sdc_buf[sb + 4 * T + kt];
      const float vxk = sdc_buf[sb + 2 * T + kt];
      const float vyk = sdc_buf[sb + 3 * T + kt];
      const float ck = cosf(yk), sk = sinf(yk);
      s_cmf_uy[lane] = yk;
      s_cmf_tv[lane] = -sk * vxk + ck * vyk;
      s_cmf_lv[lane] = ck * vxk + sk * vyk;
    }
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
      s_out->m[9] = comf_ok ? 1.0f : 0.0f;  // comfort
    }

    // Single-step O(M) projection for progress_ratio_nuplan!
    const bool sv_cur = (sdc_buf[sb + 5 * T + t_cur] != 0.0f);
    if (sv_cur) {
      const int32_t M_exp = T - 10;
      const int64_t off10 = off_sdc_log + 10;
      float bd = INFINITY;
      int32_t bi = INT_MAX;
      for (int32_t j = lane; j < M_exp; j += 32) {
        const float dx = xa - log_x[off10 + j], dy = ya - log_y[off10 + j];
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      warp_reduce_argmin(bd, bi);
      if (lane == 0) {
        s_out->step_proj = exp_cum_b[(bi == INT_MAX) ? 0 : bi];
      }
    } else if (lane == 0) {
      s_out->step_proj = 0.0f;
    }
  } else {
    // Warp 3: sdc_paths scan (clipped by sp_last_valid_b!) -> sdc_wrongway, sdc_progression, sdc_off_route
    const float sx = has_sdc ? s_ego[0] : 0.0f;
    const float sy = has_sdc ? s_ego[1] : 0.0f;
    const bool sv = (s_ego[11] != 0.0f);
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M_paths;

    float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY;
    int32_t bp_c = 0, barg_c = 0;

    for (int32_t p = 0; p < M_paths; ++p) {
      const int32_t l_lim = sp_last_valid_b[p];
      float msq = INFINITY;
      int32_t midx = INT_MAX;
      if (l_lim > 0) {
        const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
        warp_search_sp_path(
            lane, sx, sy, sp_x + prow, sp_y + prow, sp_valid + prow,
            sp_chunk_bbox_b + static_cast<int64_t>(p) * C_ch,
            L_pts, l_lim, C_ch, msq, midx);
      }
      if (lane == 0) {
        if (msq < min_all) min_all = msq;
        const float sq_v = sv ? msq : INFINITY;
        if (onr_b[p]) {
          if (sq_v < min_on) {
            min_on = sq_v;
            bp_c = p;
            barg_c = (midx == INT_MAX) ? 0 : midx;
          }
        } else {
          if (sq_v < min_off) min_off = sq_v;
        }
      }
    }
    if (lane == 0) {
      const float ww_dist = sqrtf(min_all);
      const bool ww_v = isfinite(ww_dist);
      s_out->m[3] = (!ww_v || ww_dist < 3.5f) ? 0.0f : ww_dist;  // sdc_wrongway

      const float d_on = sqrtf(min_on), d_off = sqrtf(min_off);
      const bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
      const float off_val = off_r ? d_on : 0.0f;
      s_out->m[5] = isfinite(off_val) ? off_val : 0.0f;  // sdc_off_route

      const float start_d = sp_start_d_b[bp_c];
      const float end_d = sp_end_d_b[bp_c];
      const float curr_d = sp_arc[sp_base + static_cast<int64_t>(bp_c) * L_pts + barg_c];
      const bool pv = isfinite(min_on);
      const float denom = end_d - start_d;
      const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
      const float prog = ((end_d == start_d) || (curr_d == end_d))
                             ? 1.0f
                             : __fdiv_rn(__fsub_rn(curr_d, start_d), safe_denom);
      s_out->m[4] = pv ? prog : 0.0f;  // sdc_progression
    }
  }

  sync_group<BAR_ID>();

  if (tid == 0) {
    const int64_t base_p = static_cast<int64_t>(b) * P;
    const float espd = s_ego[10];
    const int32_t lane_idx = s_lc_idx[0];

    // speed_limit (exact XLA constant-reciprocal FP32 thresholds)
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
    s_out->m[10] = (over > 0.0f) ? over : 0.0f;  // speed_limit

    // on_multiple_lanes + at_fault_collision
    const float lcx = rg_x[base_p + lane_idx], lcy = rg_y[base_p + lane_idx];
    const float ltx = rg_dx[base_p + lane_idx], lty = rg_dy[base_p + lane_idx];
    float max_lat_ml = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      max_lat_ml = fmaxf_nan(max_lat_ml, fabsf((s_cx[c] - lcx) * (-lty) + (s_cy[c] - lcy) * ltx));
    }
    const bool ego_on_ml = (max_lat_ml > kLaneThresh);
    s_out->m[11] = ego_on_ml ? __fmul_rn(espd, kTimeDelta) : 0.0f;  // on_multiple_lanes
    s_out->m[8] = static_cast<float>(s_af_cert + (ego_on_ml ? s_af_lat : 0));  // at_fault_collision

    // driving_direction_compliance
    float max_lat_al = 0.0f, max_lat_mi = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int32_t ia = s_lc_idx[1 + c];
      const int32_t im = s_lc_idx[5 + c];
      max_lat_al = fmaxf_nan(
          max_lat_al,
          fabsf((s_cx[c] - rg_x[base_p + ia]) * (-rg_dy[base_p + ia]) +
                (s_cy[c] - rg_y[base_p + ia]) * rg_dx[base_p + ia]));
      max_lat_mi = fmaxf_nan(
          max_lat_mi,
          fabsf((s_cx[c] - rg_x[base_p + im]) * (-rg_dy[base_p + im]) +
                (s_cy[c] - rg_y[base_p + im]) * rg_dx[base_p + im]));
    }
    const bool ego_ww = (max_lat_al > kLaneThresh) && (max_lat_mi <= kLaneThresh);
    s_out->m[12] = ego_ww ? __fmul_rn(kTimeDelta, espd) : 0.0f;  // driving_direction_compliance
  }
}

// ============================================================================
// 5. Complete Single-Call Expert / Constant Episode Kernel (3 lightweight phases)
//    Phase A: Rollout SDC bicycle trajectory (B blocks x 32 threads)
//    Phase B: All 14 metrics across all (B x 80) steps concurrently!
//    Phase C: Prefix-max progress_ratio_nuplan + termination + -2.0 fill!
// ============================================================================

__device__ __forceinline__ void bicycle_forward_step(
    float x, float y, float vx, float vy, float yaw, uint8_t cur_v, uint8_t log_v_next,
    float a0, float a1, float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection,
    float& nx, float& ny, float& nvx, float& nvy, float& nyaw, uint8_t& nv) {
  float acc, steer;
  if (normalize_actions) {
    acc = clip_nan_f32(a0, -1.0f, 1.0f) * max_accel;
    steer = clip_nan_f32(a1, -1.0f, 1.0f) * max_steering;
  } else {
    acc = clip_nan_f32(a0, -max_accel, max_accel);
    steer = clip_nan_f32(a1, -max_steering, max_steering);
  }
  const float speed = xla_sqrtf(vx * vx + vy * vy);
  const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
  const float arc_len = speed * dt + 0.5f * acc * dt2;
  const float delta_yaw = steer * arc_len;
  nyaw = wrap_yaws_f32(yaw + delta_yaw);
  const float new_vel = speed + acc * dt;
  nvx = new_vel * cosf(nyaw);
  nvy = new_vel * sinf(nyaw);
  nx = x + vx * dt + 0.5f * acc * cosf(yaw) * dt2;
  ny = y + vy * dt + 0.5f * acc * sinf(yaw) * dt2;
  nv = cur_v ? 1u : (allow_injection ? log_v_next : 0u);
}

__global__ __launch_bounds__(32, 8) void vmax_expert_phase_a_rollout_kernel(
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ sdc_info,
    const float* __restrict__ exp_cum,
    float* __restrict__ sdc_buf,   // [B, 6, T]
    float* __restrict__ init_proj, // [B, num_steps + 1] (writes slot num_steps)
    int32_t B, int32_t N, int32_t T, int32_t init_steps, int32_t num_steps,
    int32_t action_mode, float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t lane = threadIdx.x;
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];
  const int64_t off_log = (static_cast<int64_t>(b) * N + sdc_idx) * T;
  const int64_t sb = static_cast<int64_t>(b) * 6 * T;

  if (lane == 0) {
    // Copy warmup steps [0 .. init_steps-1]
    for (int32_t t = 0; t < init_steps; ++t) {
      sdc_buf[sb + 0 * T + t] = log_x[off_log + t];
      sdc_buf[sb + 1 * T + t] = log_y[off_log + t];
      sdc_buf[sb + 2 * T + t] = log_vx[off_log + t];
      sdc_buf[sb + 3 * T + t] = log_vy[off_log + t];
      sdc_buf[sb + 4 * T + t] = log_yaw[off_log + t];
      sdc_buf[sb + 5 * T + t] = log_v[off_log + t] ? 1.0f : 0.0f;
    }
    float x = sdc_buf[sb + 0 * T + (init_steps - 1)];
    float y = sdc_buf[sb + 1 * T + (init_steps - 1)];
    float vx = sdc_buf[sb + 2 * T + (init_steps - 1)];
    float vy = sdc_buf[sb + 3 * T + (init_steps - 1)];
    float yaw = sdc_buf[sb + 4 * T + (init_steps - 1)];
    uint8_t cv = (sdc_buf[sb + 5 * T + (init_steps - 1)] != 0.0f) ? 1u : 0u;

    for (int32_t s = 0; s < num_steps; ++s) {
      const int32_t t_next = init_steps + s;
      if (!has_sdc) {
        x = log_x[off_log + t_next];
        y = log_y[off_log + t_next];
        vx = log_vx[off_log + t_next];
        vy = log_vy[off_log + t_next];
        yaw = log_yaw[off_log + t_next];
        cv = log_v[off_log + t_next] ? 1u : 0u;
      } else {
        float a0 = 0.0f, a1 = 0.0f;
        const uint8_t lv1 = log_v[off_log + t_next] ? 1u : 0u;
        if (action_mode == 0) {
          // Expert action: InvertibleBicycleModel.inverse([sim[t], log[t+1]])
          const bool valid = (cv != 0u) && (lv1 != 0u);
          const float lvx1 = log_vx[off_log + t_next], lvy1 = log_vy[off_log + t_next];
          const float lyaw1 = log_yaw[off_log + t_next];
          const float speed0 = xla_sqrtf(vx * vx + vy * vy);
          const float new_speed = xla_sqrtf(lvx1 * lvx1 + lvy1 * lvy1);
          const float inv_dt = static_cast<float>(1.0 / static_cast<double>(dt));
          const float dt2 = static_cast<float>(static_cast<double>(dt) * static_cast<double>(dt));
          const float accel_raw = (new_speed - speed0) * inv_dt;
          const float new_yaw = wrap_yaws_f32(lyaw1);
          const float yaw0 = wrap_yaws_f32(yaw);
          float real_new_yaw = atan2f(lvy1, lvx1);
          if (fabsf(new_speed) <= 0.6f) real_new_yaw = new_yaw;
          const float delta_yaw = wrap_yaws_f32(real_new_yaw - yaw0);
          const float arc_len = speed0 * dt + 0.5f * accel_raw * dt2;
          float steer_raw = __fdiv_rn(delta_yaw, arc_len);
          if (fabsf(speed0) < 0.6f) steer_raw = 0.0f;
          if (fabsf(new_speed) < 0.6f) steer_raw = 0.0f;
          a0 = valid ? accel_raw : 0.0f;
          a1 = valid ? steer_raw : 0.0f;
          if (normalize_actions) {
            a0 = clip_nan_f32(a0 * static_cast<float>(1.0 / static_cast<double>(max_accel)), -1.0f, 1.0f);
            a1 = clip_nan_f32(a1 * static_cast<float>(1.0 / static_cast<double>(max_steering)), -1.0f, 1.0f);
          } else {
            a0 = clip_nan_f32(a0, -max_accel, max_accel);
            a1 = clip_nan_f32(a1, -max_steering, max_steering);
          }
        }
        float nx, ny, nvx, nvy, nyaw;
        uint8_t nv;
        bicycle_forward_step(
            x, y, vx, vy, yaw, cv, lv1, a0, a1, dt, max_accel, max_steering,
            normalize_actions, allow_injection, nx, ny, nvx, nvy, nyaw, nv);
        x = nx; y = ny; vx = nvx; vy = nvy; yaw = nyaw; cv = nv;
      }
      sdc_buf[sb + 0 * T + t_next] = x;
      sdc_buf[sb + 1 * T + t_next] = y;
      sdc_buf[sb + 2 * T + t_next] = vx;
      sdc_buf[sb + 3 * T + t_next] = vy;
      sdc_buf[sb + 4 * T + t_next] = yaw;
      sdc_buf[sb + 5 * T + t_next] = cv ? 1.0f : 0.0f;
    }
  }
  __syncwarp();

  // Compute initial progress projection at t = 10 (index 0 of sdc_traj[10:])
  const uint8_t v10 = (log_v[off_log + 10] != 0) ? 1u : 0u;
  if (v10) {
    const float sx10 = log_x[off_log + 10], sy10 = log_y[off_log + 10];
    const int32_t M_exp = T - 10;
    const int64_t off10 = off_log + 10;
    float bd = INFINITY;
    int32_t bi = INT_MAX;
    for (int32_t j = lane; j < M_exp; j += 32) {
      const float dx = sx10 - log_x[off10 + j], dy = sy10 - log_y[off10 + j];
      const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
      if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
    }
    warp_reduce_argmin(bd, bi);
    if (lane == 0) {
      init_proj[static_cast<int64_t>(b) * (num_steps + 1) + num_steps] =
          exp_cum[static_cast<int64_t>(b) * T + ((bi == INT_MAX) ? 0 : bi)];
    }
  } else if (lane == 0) {
    init_proj[static_cast<int64_t>(b) * (num_steps + 1) + num_steps] = 0.0f;
  }
}

__global__ __launch_bounds__(128, 4) void vmax_expert_phase_b_metrics_kernel(
    const float* __restrict__ sdc_buf,
    const float* __restrict__ log_x, const float* __restrict__ log_y, const float* __restrict__ log_z,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    const float* __restrict__ g_xyzi, const float* __restrict__ g_dir,
    const int32_t* __restrict__ cell_offs, const uint8_t* __restrict__ lc_qm,
    const uint32_t* __restrict__ occ_bits,
    const float* __restrict__ grid_origin, const int32_t* __restrict__ sdc_info,
    const float* __restrict__ max_exp_spd, const float* __restrict__ exp_cum,
    const float* __restrict__ sp_start_d, const float* __restrict__ sp_end_d,
    const int32_t* __restrict__ sp_last_valid, const float* __restrict__ sp_chunk_bbox,
    float* __restrict__ out_ep_metrics,  // [14, B, num_steps]
    float* __restrict__ step_proj,       // [B, num_steps + 1]
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    int32_t init_steps, int32_t num_steps, int32_t allow_injection) {
  const int32_t bs = blockIdx.x;
  const int32_t b = bs / num_steps;
  const int32_t s = bs - b * num_steps;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t t_cur = init_steps + s;
  const int32_t t0 = init_steps - 1;

  __shared__ StepMetricsOut s_out;
  block128_eval_step_metrics<0>(
      tid, b, t_cur, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
      sdc_buf, log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
      is_sdc, obj_types, rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types,
      sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route, tl_state, tl_lane_ids,
      reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
      reinterpret_cast<const float2*>(g_dir) + static_cast<int64_t>(b) * P,
      cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
      lc_qm + static_cast<int64_t>(b) * kNumGridCells,
      occ_bits + static_cast<int64_t>(b) * 3 * 32,
      grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
      sdc_info[b * 4 + 0], sdc_info[b * 4 + 1], sdc_info[b * 4 + 2],
      static_cast<uint32_t>(sdc_info[b * 4 + 3]),
      max_exp_spd[b],
      exp_cum + static_cast<int64_t>(b) * T,
      sp_start_d + static_cast<int64_t>(b) * M_paths,
      sp_end_d + static_cast<int64_t>(b) * M_paths,
      sp_last_valid + static_cast<int64_t>(b) * M_paths,
      reinterpret_cast<const float4*>(sp_chunk_bbox) + static_cast<int64_t>(b) * 2 * M_paths * C_ch,
      false, 0, &s_out, allow_injection);

  if (tid < 13) {
    out_ep_metrics[(static_cast<int64_t>(tid) * B + b) * num_steps + s] = s_out.m[tid];
  } else if (tid == 13) {
    step_proj[static_cast<int64_t>(b) * (num_steps + 1) + s] = s_out.step_proj;
  }
}

__global__ __launch_bounds__(128, 8) void vmax_expert_phase_c_finalize_kernel(
    const float* __restrict__ step_proj,   // [B, num_steps + 1]
    const float* __restrict__ exp_cum,     // [B, T]
    float* __restrict__ out_ep_metrics,    // [14, B, num_steps]
    int32_t* __restrict__ out_steps_done,  // [B]
    int32_t B, int32_t T, int32_t num_steps, int32_t term_mask) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  __shared__ int32_t s_term;

  if (tid == 0) {
    const float total = exp_cum[static_cast<int64_t>(b) * T + (T - 11)];
    float run_max = fmaxf_nan(0.0f, step_proj[static_cast<int64_t>(b) * (num_steps + 1) + num_steps]);
    int32_t term_step = num_steps - 1;
    for (int32_t s = 0; s < num_steps; ++s) {
      run_max = fmaxf_nan(run_max, step_proj[static_cast<int64_t>(b) * (num_steps + 1) + s]);
      const float pr = (total < 0.5f) ? 1.0f : __fdiv_rn(run_max, total);
      out_ep_metrics[(13LL * B + b) * num_steps + s] = pr;

      float tsum = 0.0f;
      #pragma unroll
      for (int m = 0; m < 14; ++m) {
        if (term_mask & (1 << m)) {
          tsum += out_ep_metrics[(static_cast<int64_t>(m) * B + b) * num_steps + s];
        }
      }
      if (tsum > 0.0f) {
        term_step = s;
        break;
      }
    }
    s_term = term_step;
    out_steps_done[b] = term_step + 1;
  }
  __syncthreads();

  const int32_t ts = s_term;
  const int32_t tail = num_steps - 1 - ts;
  if (tail > 0) {
    const int32_t total_fill = 14 * tail;
    for (int32_t i = tid; i < total_fill; i += 128) {
      const int32_t m = i / tail;
      const int32_t s = ts + 1 + (i - m * tail);
      out_ep_metrics[(static_cast<int64_t>(m) * B + b) * num_steps + s] = -2.0f;
    }
  }
}

// ============================================================================
// 6. Exact 0-ULP VecFeaturesExtractor CUDA Observation Extractor (128 threads)
//    Used by BOTH vmax_ai_init_cuda (t=10) AND vmax_ai_step_cuda (t=11..89)!
// ============================================================================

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

__device__ __forceinline__ bool pair_lt(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
  return (ka < kb) || (ka == kb && ia < ib);
}

// 1-warp (32-lane) in-register bitonic sort of 32 (uint32_t key, int32_t idx) pairs.
// Zero shared memory, zero block barriers!
__device__ __forceinline__ void warp32_bitonic_sort_kv_dir(
    int32_t lane, uint32_t& key, int32_t& idx, bool asc32) {
  #pragma unroll
  for (int size = 2; size <= 16; size <<= 1) {
    const bool dir = ((lane & size) == 0);
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t okey = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
      const bool take_min = dir ^ ((lane & stride) != 0);
      const bool swap = take_min ? pair_lt(okey, oidx, key, idx) : pair_lt(key, idx, okey, oidx);
      if (swap) { key = okey; idx = oidx; }
    }
  }
  #pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const uint32_t okey = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
    const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    const bool take_min = asc32 ^ ((lane & stride) != 0);
    const bool swap = take_min ? pair_lt(okey, oidx, key, idx) : pair_lt(key, idx, okey, oidx);
    if (swap) { key = okey; idx = oidx; }
  }
}

__device__ __forceinline__ void warp32_bitonic_sort_kv(int32_t lane, uint32_t& key, int32_t& idx) {
  warp32_bitonic_sort_kv_dir(lane, key, idx, true);
}

__device__ __forceinline__ void warp32_bitonic_merge_kv(
    int32_t lane, uint32_t& key, int32_t& idx, bool asc32) {
  #pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    const uint32_t okey = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
    const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    const bool take_min = asc32 ^ ((lane & stride) != 0);
    const bool swap = take_min ? pair_lt(okey, oidx, key, idx) : pair_lt(key, idx, okey, oidx);
    if (swap) { key = okey; idx = oidx; }
  }
}

// Warp-accelerated 128-thread bitonic sort of N_SORT (128, 256, 512, or 1024) pairs ascending.
// Zero integer divisions; stages size<=32 and stride<=16 execute in registers via __shfl_xor_sync.
template <int N_SORT, int BAR_ID>
__device__ __noinline__ void block128_bitonic_sort_kv(
    int32_t tid, uint32_t* s_key, int32_t* s_idx) {
  constexpr int kHalf = N_SORT / 2;
  constexpr int kChunks = N_SORT / 32;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  sync_group<BAR_ID>();
  // Phase 0: Sort each 32-element chunk in registers (alternating asc/desc for size=64 merge).
  #pragma unroll
  for (int c = wid; c < kChunks; c += 4) {
    const int base = c << 5;
    uint32_t k = s_key[base + lane];
    int32_t v = s_idx[base + lane];
    warp32_bitonic_sort_kv_dir(lane, k, v, (c & 1) == 0);
    s_key[base + lane] = k;
    s_idx[base + lane] = v;
  }

  for (int size_log = 6; (1 << size_log) <= N_SORT; ++size_log) {
    const int size = 1 << size_log;
    for (int s_log = size_log - 1; s_log >= 5; --s_log) {
      const int stride = 1 << s_log;
      const int mask = stride - 1;
      sync_group<BAR_ID>();
      #pragma unroll
      for (int p = tid; p < kHalf; p += 128) {
        const int i = ((p & ~mask) << 1) | (p & mask);
        const int j = i | stride;
        const bool asc = ((i & size) == 0);
        const uint32_t ki = s_key[i], kj = s_key[j];
        const int32_t ii = s_idx[i], ij = s_idx[j];
        const bool swap = asc ? pair_lt(kj, ij, ki, ii) : pair_lt(ki, ii, kj, ij);
        if (swap) {
          s_key[i] = kj; s_idx[i] = ij;
          s_key[j] = ki; s_idx[j] = ii;
        }
      }
    }
    sync_group<BAR_ID>();
    #pragma unroll
    for (int c = wid; c < kChunks; c += 4) {
      const int base = c << 5;
      uint32_t k = s_key[base + lane];
      int32_t v = s_idx[base + lane];
      warp32_bitonic_merge_kv(lane, k, v, ((base & size) == 0));
      s_key[base + lane] = k;
      s_idx[base + lane] = v;
    }
  }
  sync_group<BAR_ID>();
}

template <int BAR_ID>
__device__ __noinline__ void block128_bitonic_sort_i32_256(int32_t tid, int32_t* s_arr) {
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  sync_group<BAR_ID>();
  #pragma unroll
  for (int c = wid; c < 8; c += 4) {
    const int base = c << 5;
    int32_t v = s_arr[base + lane];
    #pragma unroll
    for (int size = 2; size <= 16; size <<= 1) {
      const bool dir = ((lane & size) == 0);
      #pragma unroll
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        const bool take_min = dir ^ ((lane & stride) != 0);
        if (take_min ? (ov < v) : (v < ov)) v = ov;
      }
    }
    const bool asc32 = ((c & 1) == 0);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      const bool take_min = asc32 ^ ((lane & stride) != 0);
      if (take_min ? (ov < v) : (v < ov)) v = ov;
    }
    s_arr[base + lane] = v;
  }
  for (int size_log = 6; size_log <= 8; ++size_log) {
    const int size = 1 << size_log;
    for (int s_log = size_log - 1; s_log >= 5; --s_log) {
      const int stride = 1 << s_log;
      const int mask = stride - 1;
      sync_group<BAR_ID>();
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int j = i | stride;
      const bool asc = ((i & size) == 0);
      const int32_t vi = s_arr[i], vj = s_arr[j];
      if (asc ? (vj < vi) : (vi < vj)) {
        s_arr[i] = vj;
        s_arr[j] = vi;
      }
    }
    sync_group<BAR_ID>();
    #pragma unroll
    for (int c = wid; c < 8; c += 4) {
      const int base = c << 5;
      int32_t v = s_arr[base + lane];
      const bool asc32 = ((base & size) == 0);
      #pragma unroll
      for (int stride = 16; stride > 0; stride >>= 1) {
        const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        const bool take_min = asc32 ^ ((lane & stride) != 0);
        if (take_min ? (ov < v) : (v < ov)) v = ov;
      }
      s_arr[base + lane] = v;
    }
  }
  sync_group<BAR_ID>();
}

template <int BAR_ID, bool USE_FULL_SIM = false>
__device__ __noinline__ void block128_extract_vec_obs(
    int32_t tid,
    int32_t b, int32_t t_cur, int32_t t0,
    int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    const float* __restrict__ sdc_buf,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_ids,
    const uint8_t* __restrict__ tl_valid,
    const float4* __restrict__ g_xyzi_b,
    const int32_t* __restrict__ cell_offs_b,
    const uint32_t* __restrict__ all_occ_b,  // [32] (ed|lc|ot)
    const float4* __restrict__ sp_all_bbox_b,  // [M_paths, C_ch] (plane 1)
    float ox, float oy,
    int32_t sdc_idx, int32_t has_sdc,
    const ObsConfig& cfg,
    float* __restrict__ out_obs_b,
    int32_t allow_injection = 1) {
  __shared__ uint32_t s_key[1024];
  __shared__ int32_t s_idx[1024];
  __shared__ int32_t s_orig[256];
  __shared__ float s_lx[256];
  __shared__ float s_ly[256];
  __shared__ uint8_t s_gv[256];
  __shared__ uint32_t s_buf_cnt;
  __shared__ uint32_t s_seen_cnt;
  __shared__ uint32_t s_tau_key;
  __shared__ int32_t s_tau_idx;
  __shared__ int32_t s_sp_near[128];
  __shared__ int32_t s_sp_cnt[128];

  const int64_t sb = static_cast<int64_t>(b) * 6 * T;
  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const int64_t off_sdc_full = (b_obj + sdc_idx) * T;
  const float sdc_x = USE_FULL_SIM ? log_x[off_sdc_full + t_cur] : sdc_buf[sb + 0 * T + t_cur];
  const float sdc_y = USE_FULL_SIM ? log_y[off_sdc_full + t_cur] : sdc_buf[sb + 1 * T + t_cur];
  const float sdc_yaw = USE_FULL_SIM ? log_yaw[off_sdc_full + t_cur] : sdc_buf[sb + 4 * T + t_cur];
  const bool pose_valid =
      USE_FULL_SIM ? (log_v[off_sdc_full + t_cur] != 0) : (sdc_buf[sb + 5 * T + t_cur] != 0.0f);
  const float pose_yaw = -sdc_yaw;
  const float pc = cosf(pose_yaw);
  const float ps = sinf(pose_yaw);
  const float ptx = -(pc * sdc_x - ps * sdc_y);
  const float pty = -(ps * sdc_x + pc * sdc_y);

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

  // --- 1. Objects features (SDC + num_closest_obj) ---
  if (cfg.obj_feat_dim > 0) {
    if (N <= 32) {
      if (tid < 32) {
        uint32_t k = 0xFFFFFFFFu;
        int32_t idx_v = INT_MAX;
        if (tid < N) {
          const bool is_ctrl = (!USE_FULL_SIM) && (has_sdc && (tid == sdc_idx));
          const int64_t jbase = (b_obj + tid) * T;
          const int64_t joff = jbase + (start_t + H - 1);
          const bool v = (is_ctrl
              ? (sdc_buf[sb + 5 * T + (start_t + H - 1)] != 0.0f)
              : (USE_FULL_SIM ? (log_v[joff] != 0) : non_sdc_valid_at(log_v, jbase, t0, start_t + H - 1, allow_injection))) && pose_valid;
          k = kInfKey;
          idx_v = tid;
          if (v) {
            const float gx = is_ctrl ? sdc_buf[sb + 0 * T + (start_t + H - 1)] : log_x[joff];
            const float gy = is_ctrl ? sdc_buf[sb + 1 * T + (start_t + H - 1)] : log_y[joff];
            const float lx = gx * pc + gy * (-ps) + ptx;
            const float ly = gx * ps + gy * pc + pty;
            const float sq = lx * lx + ly * ly;
            k = isnan(sq) ? 0xFFFFFFFFu : float_to_ordered_u32(sq);
          }
        }
        warp32_bitonic_sort_kv(tid, k, idx_v);
        s_idx[tid] = idx_v;
      }
      sync_group<BAR_ID>();
    } else if (N <= 128) {
      uint32_t k = 0xFFFFFFFFu;
      int32_t idx_v = INT_MAX;
      if (tid < N) {
        const bool is_ctrl = (!USE_FULL_SIM) && (has_sdc && (tid == sdc_idx));
        const int64_t jbase = (b_obj + tid) * T;
        const int64_t joff = jbase + (start_t + H - 1);
        const bool v = (is_ctrl
            ? (sdc_buf[sb + 5 * T + (start_t + H - 1)] != 0.0f)
            : (USE_FULL_SIM ? (log_v[joff] != 0) : non_sdc_valid_at(log_v, jbase, t0, start_t + H - 1, allow_injection))) && pose_valid;
        k = kInfKey;
        idx_v = tid;
        if (v) {
          const float gx = is_ctrl ? sdc_buf[sb + 0 * T + (start_t + H - 1)] : log_x[joff];
          const float gy = is_ctrl ? sdc_buf[sb + 1 * T + (start_t + H - 1)] : log_y[joff];
          const float lx = gx * pc + gy * (-ps) + ptx;
          const float ly = gx * ps + gy * pc + pty;
          const float sq = lx * lx + ly * ly;
          k = isnan(sq) ? 0xFFFFFFFFu : float_to_ordered_u32(sq);
        }
      }
      s_key[tid] = k;
      s_idx[tid] = idx_v;
      block128_bitonic_sort_kv<128, BAR_ID>(tid, s_key, s_idx);
    } else {
      for (int32_t j = tid; j < 256; j += 128) {
        if (j < N) {
          const bool is_ctrl = (!USE_FULL_SIM) && (has_sdc && (j == sdc_idx));
          const int64_t jbase = (b_obj + j) * T;
          const int64_t joff = jbase + (start_t + H - 1);
          const bool v = (is_ctrl
              ? (sdc_buf[sb + 5 * T + (start_t + H - 1)] != 0.0f)
              : (USE_FULL_SIM ? (log_v[joff] != 0) : non_sdc_valid_at(log_v, jbase, t0, start_t + H - 1, allow_injection))) && pose_valid;
          uint32_t k = kInfKey;
          if (v) {
            const float gx = is_ctrl ? sdc_buf[sb + 0 * T + (start_t + H - 1)] : log_x[joff];
            const float gy = is_ctrl ? sdc_buf[sb + 1 * T + (start_t + H - 1)] : log_y[joff];
            const float lx = gx * pc + gy * (-ps) + ptx;
            const float ly = gx * ps + gy * pc + pty;
            const float sq = lx * lx + ly * ly;
            k = isnan(sq) ? 0xFFFFFFFFu : float_to_ordered_u32(sq);
          }
          s_key[j] = k;
          s_idx[j] = j;
        } else {
          s_key[j] = 0xFFFFFFFFu;
          s_idx[j] = INT_MAX;
        }
      }
      block128_bitonic_sort_kv<256, BAR_ID>(tid, s_key, s_idx);
    }
    // Emit K_obj * H rows in parallel
    const int32_t total_obj_rows = K_obj * H;
    for (int32_t r = tid; r < total_obj_rows; r += 128) {
      const int32_t m = r / H;
      const int32_t h = r - m * H;
      const int32_t j = s_idx[m];
      const int32_t ts = start_t + h;
      const int32_t tdim = USE_FULL_SIM ? ts : ((ts <= t0) ? ts : t0);
      const bool is_ctrl = (!USE_FULL_SIM) && (has_sdc && (j == sdc_idx));
      const int64_t jbase = (b_obj + j) * T;
      const int64_t joff = jbase + ts;
      const int64_t jdim = jbase + tdim;

      const float gx = is_ctrl ? sdc_buf[sb + 0 * T + ts] : log_x[joff];
      const float gy = is_ctrl ? sdc_buf[sb + 1 * T + ts] : log_y[joff];
      const float gvx = is_ctrl ? sdc_buf[sb + 2 * T + ts] : log_vx[joff];
      const float gvy = is_ctrl ? sdc_buf[sb + 3 * T + ts] : log_vy[joff];
      const float gyaw = is_ctrl ? sdc_buf[sb + 4 * T + ts] : log_yaw[joff];
      const bool gv = (is_ctrl
          ? (sdc_buf[sb + 5 * T + ts] != 0.0f)
          : (USE_FULL_SIM ? (log_v[joff] != 0) : non_sdc_valid_at(log_v, jbase, t0, ts, allow_injection))) && pose_valid;

      const float lx = gx * pc + gy * (-ps) + ptx;
      const float ly = gx * ps + gy * pc + pty;
      const float lvx = gvx * pc + gvy * (-ps);
      const float lvy = gvx * ps + gvy * pc;

      float* dst = out_obs_b + off_obj + r * cfg.obj_feat_dim;
      int64_t fpack = cfg.obj_feat_packed;
      int32_t c = 0;
      while (fpack != 0) {
        const int32_t fc = static_cast<int32_t>(fpack & 0xF);
        fpack >>= 4;
        if (fc == 1) {  // xy
          dst[c++] = clip_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          dst[c++] = clip_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
        } else if (fc == 2) {  // vel_xy (note upstream clips to [0, 30] / 30!)
          dst[c++] = clip_nan_f32(lvx, 0.0f, 30.0f) * kInvMaxSpd;
          dst[c++] = clip_nan_f32(lvy, 0.0f, 30.0f) * kInvMaxSpd;
        } else if (fc == 3) {  // yaw
          dst[c++] = gyaw + pose_yaw;
        } else if (fc == 4) {  // length
          dst[c++] = log_l[jdim] * inv_max_m;
        } else if (fc == 5) {  // width
          dst[c++] = log_w[jdim] * inv_max_m;
        } else if (fc == 6) {  // object_types (4-col onehot)
          int32_t ot = obj_types[b_obj + j];
          if (ot < 0) ot += 5;
          ot = clamp_i32(ot, 0, 4);
          dst[c++] = (ot == 1) ? 1.0f : 0.0f;
          dst[c++] = (ot == 2) ? 1.0f : 0.0f;
          dst[c++] = (ot == 3) ? 1.0f : 0.0f;
          dst[c++] = (ot == 4) ? 1.0f : 0.0f;
        } else if (fc == 7) {  // valid
          dst[c++] = gv ? 1.0f : 0.0f;
        }
      }
    }
  }
  sync_group<BAR_ID>();

  // --- 2. Roadgraph features (exact 2D grid ring-search top-K <= 256 with 768-slot staging!) ---
  if (cfg.rg_feat_dim > 0 && cfg.rg_top_k > 0) {
    const int32_t K = cfg.rg_top_k;
    for (int32_t i = tid; i < 1024; i += 128) {
      s_key[i] = 0xFFFFFFFFu;
      s_idx[i] = INT_MAX;
    }
    if (tid == 0) {
      s_buf_cnt = 0u;
      s_seen_cnt = 0u;
      s_tau_key = kInfKey;
      s_tau_idx = P;
    }
    sync_group<BAR_ID>();

    uint32_t max_possible_buf = 0u;

    auto flush_staging = [&]() {
      sync_group<BAR_ID>();
      const uint32_t cnt = min(s_buf_cnt, 768u);
      if (cnt == 0u) {
        max_possible_buf = 0u;
        // Must synchronize before returning so no warp can atomicAdd(&s_buf_cnt)
        // in subsequent scans/fallbacks while another warp is still reading s_buf_cnt == 0.
        sync_group<BAR_ID>();
        return;
      }
      for (int32_t i = tid + K; i < 256; i += 128) {
        s_key[i] = 0xFFFFFFFFu;
        s_idx[i] = INT_MAX;
      }
      if (cnt <= 256u) {
        for (int32_t i = tid + static_cast<int32_t>(cnt); i < 256; i += 128) {
          s_key[256 + i] = 0xFFFFFFFFu;
          s_idx[256 + i] = INT_MAX;
        }
        block128_bitonic_sort_kv<512, BAR_ID>(tid, s_key, s_idx);
      } else {
        for (int32_t i = tid + static_cast<int32_t>(cnt); i < 768; i += 128) {
          s_key[256 + i] = 0xFFFFFFFFu;
          s_idx[256 + i] = INT_MAX;
        }
        block128_bitonic_sort_kv<1024, BAR_ID>(tid, s_key, s_idx);
      }
      if (tid == 0) {
        s_buf_cnt = 0u;
        s_seen_cnt = min(s_seen_cnt + cnt, static_cast<uint32_t>(K));
        if (s_key[K - 1] < kInfKey) {
          s_tau_key = s_key[K - 1];
          s_tau_idx = s_idx[K - 1];
        } else {
          s_tau_key = kInfKey;
          s_tau_idx = P;
        }
      }
      max_possible_buf = 0u;
      sync_group<BAR_ID>();
    };

    const int32_t lane_obs = tid & 31;
    auto scan_grid_cell_all3 = [&](int32_t cell) {
      for (int32_t cat = 0; cat < 3; ++cat) {
        const int32_t s0 = cell_offs_b[cat * kCellOffStride + cell];
        const int32_t s1 = cell_offs_b[cat * kCellOffStride + cell + 1];
        if (s0 >= s1) continue;
        for (int32_t base_i = s0; base_i < s1; base_i += 128) {
          const uint32_t chunk_n = static_cast<uint32_t>(min(128, s1 - base_i));
          if (max_possible_buf + chunk_n > 768u) {
            sync_group<BAR_ID>();
            const uint32_t cur_cnt = s_buf_cnt;
            if (cur_cnt + chunk_n > 768u || cur_cnt >= 640u) {
              flush_staging();
            } else {
              max_possible_buf = cur_cnt;
              sync_group<BAR_ID>();
            }
          }
          const int32_t i = base_i + tid;
          bool keep = false;
          uint32_t key = 0xFFFFFFFFu;
          int32_t pi = INT_MAX;
          if (i < s1) {
            const float4 p4 = g_xyzi_b[i];
            pi = __float_as_int(p4.w);
            const float dx = sdc_x - p4.x;
            const float dy = sdc_y - p4.y;
            const float sq = dx * dx + dy * dy;
            if (isfinite(sq)) {
              key = float_to_ordered_u32(sq);
              keep = pair_lt(key, pi, s_tau_key, s_tau_idx);
            }
          }
          const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, keep);
          uint32_t base_pos = 0u;
          if (lane_obs == 0 && wmask != 0u) {
            base_pos = atomicAdd(&s_buf_cnt, static_cast<uint32_t>(__popc(wmask)));
          }
          base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0);
          if (keep) {
            const uint32_t pos = base_pos + static_cast<uint32_t>(__popc(wmask & ((1u << lane_obs) - 1u)));
            if (pos < 768u) {
              s_key[256 + pos] = key;
              s_idx[256 + pos] = pi;
            }
          }
          max_possible_buf += chunk_n;
        }
      }
    };

    const bool q_xy_fin = isfinite(sdc_x) && isfinite(sdc_y);
    // Scan kCellNan first in case a point has NaN z but finite (x, y) (pull_z_nan=false)!
    if (q_xy_fin) {
      scan_grid_cell_all3(kCellNan);
      if (max_possible_buf > 0u) flush_staging();
    }
    if (q_xy_fin) {
      const int32_t gcx = safe_floor_clamp_grid(sdc_x, ox);
      const int32_t gcy = safe_floor_clamp_grid(sdc_y, oy);
      const int32_t max_r = max(max(gcx, kGridG - 1 - gcx), max(gcy, kGridG - 1 - gcy));
      bool need_more = true;

      for (int32_t r = 0; r <= max_r && need_more; ++r) {
        const float cur_tau_f = (s_tau_key < kInfKey) ? ordered_u32_to_float(s_tau_key) : INFINITY;
        const int32_t y_lo = max(0, gcy - r);
        const int32_t y_hi = min(kGridG - 1, gcy + r);
        const int32_t x_lo = max(0, gcx - r);
        const int32_t x_hi = min(kGridG - 1, gcx + r);
        const uint32_t edge_xmask = range_mask_u32(x_lo, x_hi);
        const uint32_t side_xmask =
            ((gcx - r >= 0) ? (1u << (gcx - r)) : 0u) | ((gcx + r < kGridG) ? (1u << (gcx + r)) : 0u);
        for (int32_t gy = y_lo; gy <= y_hi; ++gy) {
          const bool is_edge_y = (gy == gcy - r) || (gy == gcy + r);
          uint32_t rm = all_occ_b[gy] & (is_edge_y ? edge_xmask : side_xmask);
          while (rm != 0u) {
            const int32_t gx = __ffs(rm) - 1;
            rm &= rm - 1u;
            const int32_t cell = gy * kGridG + gx;
            if (isfinite(cur_tau_f)) {
              const float clb = box_cell_min_sq_2d(sdc_x, sdc_x, sdc_y, sdc_y, ox, oy, gx, gy);
              if (clb > cur_tau_f) continue;
            }
            scan_grid_cell_all3(cell);
          }
        }
        // Only sync/sort at end of ring when we could have >= K candidates (or on the final ring)!
        if (max_possible_buf > 0u && (r == max_r || (s_seen_cnt + max_possible_buf) >= static_cast<uint32_t>(K))) {
          sync_group<BAR_ID>();
          const uint32_t cur_cnt = s_buf_cnt;
          if (cur_cnt > 0u && (r == max_r || (s_seen_cnt + cur_cnt) >= static_cast<uint32_t>(K))) {
            flush_staging();
          } else {
            max_possible_buf = cur_cnt;
            sync_group<BAR_ID>();
          }
        }
        if (s_tau_key < kInfKey) {
          const float tau_f = ordered_u32_to_float(s_tau_key);
          const float next_lb = box_ring_lb_sq_2d(sdc_x, sdc_x, sdc_y, sdc_y, ox, oy, gcx, gcy, r + 1);
          if (tau_f < next_lb) need_more = false;
        }
      }
      if (max_possible_buf > 0u) flush_staging();
      if (need_more) {
        const float ov_lb = box_overflow_lb_sq_2d(sdc_x, sdc_x, sdc_y, sdc_y, ox, oy);
        const float tau_f = (s_tau_key < kInfKey) ? ordered_u32_to_float(s_tau_key) : INFINITY;
        if (!(tau_f < ov_lb)) {
          scan_grid_cell_all3(kCellOverflow);
          if (max_possible_buf > 0u) flush_staging();
        }
      }
    }

    // Rare fallback: fewer than K finite valid points (or sdc_xy is NaN/Inf) ->
    // fill with invalid / +inf-distance points (kInfKey), then valid NaN points (0xFFFFFFFFu),
    // matching jnp.where(rg.valid, dx*dx + dy*dy, jnp.inf) top_k(-sq, K) tie-breaking!
    if (s_key[K - 1] >= kInfKey) {
      for (int32_t base_p0 = 0; base_p0 < P && s_key[K - 1] > kInfKey; base_p0 += 128) {
        const int32_t p = base_p0 + tid;
        bool is_inf_bucket = false;
        if (p < P) {
          if (!rg_valid[base_p + p]) {
            is_inf_bucket = true;
          } else {
            const float dx = sdc_x - rg_x[base_p + p];
            const float dy = sdc_y - rg_y[base_p + p];
            const float sq = dx * dx + dy * dy;
            is_inf_bucket = isinf(sq);
          }
        }
        if (is_inf_bucket) {
          const uint32_t pos = atomicAdd(&s_buf_cnt, 1u);
          if (pos < 768u) {
            s_key[256 + pos] = kInfKey;
            s_idx[256 + pos] = p;
          }
        }
        sync_group<BAR_ID>();
        const uint32_t cur_inf_cnt = s_buf_cnt;
        sync_group<BAR_ID>();
        if (cur_inf_cnt >= 640u) flush_staging();
      }
      const uint32_t rem_inf_cnt = s_buf_cnt;
      sync_group<BAR_ID>();
      if (rem_inf_cnt > 0u) flush_staging();
      // If still slots unfilled (INT_MAX), fill with valid NaN points in ascending orig_idx
      if (s_idx[K - 1] == INT_MAX) {
        for (int32_t base_p0 = 0; base_p0 < P && s_idx[K - 1] == INT_MAX; base_p0 += 128) {
          const int32_t p = base_p0 + tid;
          if (p < P && rg_valid[base_p + p]) {
            const float dx = sdc_x - rg_x[base_p + p];
            const float dy = sdc_y - rg_y[base_p + p];
            if (isnan(dx * dx + dy * dy)) {
              const uint32_t pos = atomicAdd(&s_buf_cnt, 1u);
              if (pos < 768u) {
                s_key[256 + pos] = 0xFFFFFFFFu;
                s_idx[256 + pos] = p;
              }
            }
          }
          sync_group<BAR_ID>();
          const uint32_t cur_nan_cnt = s_buf_cnt;
          sync_group<BAR_ID>();
          if (cur_nan_cnt >= 640u) flush_staging();
        }
        const uint32_t rem_nan_cnt = s_buf_cnt;
        sync_group<BAR_ID>();
        if (rem_nan_cnt > 0u) flush_staging();
      }
    }

    // Step 2b: Sort K winning orig_idx ascending (matches jnp.sort(top_idx)),
    // transform into local frame, re-sort by local sq_dist (matches top_k(-sq_dist, K))!
    for (int32_t i = tid; i < 256; i += 128) {
      s_orig[i] = (i < K) ? s_idx[i] : INT_MAX;
    }
    block128_bitonic_sort_i32_256<BAR_ID>(tid, s_orig);

    for (int32_t i = tid; i < 256; i += 128) {
      if (i < K) {
        const int32_t pi = s_orig[i];
        const bool pi_ok = (pi >= 0 && pi < P);
        const bool gv = pi_ok && (rg_valid[base_p + pi] != 0) && pose_valid;
        const float gx = pi_ok ? rg_x[base_p + pi] : 0.0f;
        const float gy = pi_ok ? rg_y[base_p + pi] : 0.0f;
        const float lx = gx * pc + gy * (-ps) + ptx;
        const float ly = gx * ps + gy * pc + pty;
        s_lx[i] = lx;
        s_ly[i] = ly;
        s_gv[i] = gv ? 1u : 0u;
        uint32_t lk = kInfKey;
        if (gv) {
          const float lsq = lx * lx + ly * ly;
          lk = isnan(lsq) ? 0xFFFFFFFFu : float_to_ordered_u32(lsq);
        }
        s_key[i] = lk;
        s_idx[i] = i;  // position in sorted top_idx for exact tie-breaking
      } else {
        s_key[i] = 0xFFFFFFFFu;
        s_idx[i] = INT_MAX;
      }
    }
    block128_bitonic_sort_kv<256, BAR_ID>(tid, s_key, s_idx);

    // Emit K roadgraph rows (reusing cached s_lx/s_ly/s_gv!)
    for (int32_t i = tid; i < K; i += 128) {
      const int32_t ord = s_idx[i];
      const bool ord_ok = (ord >= 0 && ord < K);
      const int32_t pi = ord_ok ? s_orig[ord] : -1;
      const bool pi_ok = (pi >= 0 && pi < P);
      const float lx = ord_ok ? s_lx[ord] : 0.0f;
      const float ly = ord_ok ? s_ly[ord] : 0.0f;
      const bool gv = ord_ok && (s_gv[ord] != 0u);

      float* dst = out_obs_b + off_rg + i * cfg.rg_feat_dim;
      int32_t fpack = cfg.rg_feat_packed;
      int32_t c = 0;
      while (fpack != 0) {
        const int32_t fc = fpack & 0xF;
        fpack >>= 4;
        if (fc == 1) {  // xy
          dst[c++] = clip_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          dst[c++] = clip_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
        } else if (fc == 2) {  // dir_xy
          const float rdx = pi_ok ? rg_dx[base_p + pi] : 0.0f;
          const float rdy = pi_ok ? rg_dy[base_p + pi] : 0.0f;
          dst[c++] = rdx * pc + rdy * (-ps);
          dst[c++] = rdx * ps + rdy * pc;
        } else if (fc == 3) {  // types (8-col onehot via RG_MAPPING)
          int32_t rt = pi_ok ? rg_types[base_p + pi] : 0;
          if (rt < 0) rt += 20;
          rt = clamp_i32(rt, 0, 19);
          const int32_t mapped = static_cast<int32_t>(kRgTypeMap[rt]);
          #pragma unroll
          for (int col = 1; col <= 8; ++col) {
            dst[c++] = (mapped == col) ? 1.0f : 0.0f;
          }
        } else if (fc == 4) {  // ids
          dst[c++] = pi_ok ? static_cast<float>(rg_ids[base_p + pi]) : 0.0f;
        } else if (fc == 5) {  // valid
          dst[c++] = gv ? 1.0f : 0.0f;
        }
      }
    }
  }
  sync_group<BAR_ID>();

  // --- 3. Traffic lights features ---
  if (cfg.tl_feat_dim > 0 && cfg.num_closest_tl > 0) {
    const int64_t b_tl = static_cast<int64_t>(b) * N_tl;
    const int32_t t_last = start_t + H - 1;
    if (N_tl <= 32) {
      if (tid < 32) {
        uint32_t k = 0xFFFFFFFFu;
        int32_t idx_v = INT_MAX;
        if (tid < N_tl) {
          const int64_t toff = (b_tl + tid) * T + t_last;
          const bool v = (tl_valid[toff] != 0) && pose_valid;
          k = kInfKey;
          idx_v = tid;
          if (v) {
            const float lx = tl_x[toff] * pc + tl_y[toff] * (-ps) + ptx;
            const float ly = tl_x[toff] * ps + tl_y[toff] * pc + pty;
            const float sq = lx * lx + ly * ly;
            k = isnan(sq) ? 0xFFFFFFFFu : float_to_ordered_u32(sq);
          }
        }
        warp32_bitonic_sort_kv(tid, k, idx_v);
        s_idx[tid] = idx_v;
      }
      sync_group<BAR_ID>();
    } else {
      for (int32_t j = tid; j < 256; j += 128) {
        if (j < N_tl) {
          const int64_t toff = (b_tl + j) * T + t_last;
          const bool v = (tl_valid[toff] != 0) && pose_valid;
          uint32_t k = kInfKey;
          if (v) {
            const float lx = tl_x[toff] * pc + tl_y[toff] * (-ps) + ptx;
            const float ly = tl_x[toff] * ps + tl_y[toff] * pc + pty;
            const float sq = lx * lx + ly * ly;
            k = isnan(sq) ? 0xFFFFFFFFu : float_to_ordered_u32(sq);
          }
          s_key[j] = k;
          s_idx[j] = j;
        } else {
          s_key[j] = 0xFFFFFFFFu;
          s_idx[j] = INT_MAX;
        }
      }
      block128_bitonic_sort_kv<256, BAR_ID>(tid, s_key, s_idx);
    }

    const int32_t total_tl_rows = cfg.num_closest_tl * H;
    for (int32_t r = tid; r < total_tl_rows; r += 128) {
      const int32_t m = r / H;
      const int32_t h = r - m * H;
      const int32_t j = s_idx[m];
      const int64_t toff = (b_tl + j) * T + (start_t + h);
      const float lx = tl_x[toff] * pc + tl_y[toff] * (-ps) + ptx;
      const float ly = tl_x[toff] * ps + tl_y[toff] * pc + pty;
      const bool gv = (tl_valid[toff] != 0) && pose_valid;

      float* dst = out_obs_b + off_tl + r * cfg.tl_feat_dim;
      int32_t fpack = cfg.tl_feat_packed;
      int32_t c = 0;
      while (fpack != 0) {
        const int32_t fc = fpack & 0xF;
        fpack >>= 4;
        if (fc == 1) {  // xy
          dst[c++] = clip_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
          dst[c++] = clip_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
        } else if (fc == 2) {  // state (8-col onehot, TL_MAPPING = 0..8)
          int32_t st = tl_state[toff];
          if (st < 0) st += 9;
          st = clamp_i32(st, 0, 8);
          #pragma unroll
          for (int col = 1; col <= 8; ++col) {
            dst[c++] = (st == col) ? 1.0f : 0.0f;
          }
        } else if (fc == 3) {  // ids
          dst[c++] = static_cast<float>(tl_ids[toff]);
        } else if (fc == 4) {  // valid
          dst[c++] = gv ? 1.0f : 0.0f;
        }
      }
    }
  }
  sync_group<BAR_ID>();

  // --- 4. Path target features (exact match to _build_target_features_direct; skip off-route paths!) ---
  if (cfg.has_path_target && cfg.num_target_pts > 0) {
    constexpr int32_t kNumPtsFilter = 299;
    const int32_t wid = tid >> 5;
    const int32_t lane = tid & 31;
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M_paths;

    for (int32_t p = wid; p < M_paths; p += 4) {
      const bool onr_pose = (onr_b[p] != 0) && pose_valid;
      int32_t near_i = 0;
      int32_t vcnt = 0;
      if (onr_pose) {
        const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
        if (kNumPtsFilter < L_pts) {
          float bd = INFINITY;
          int32_t bi = INT_MAX;
          // Exact 0-ULP chunk-bbox pruned argmin over all L_pts (upstream ignores sp_valid!).
          warp_search_sp_path<false>(
              lane, sdc_x, sdc_y, sp_x + prow, sp_y + prow, sp_valid + prow,
              sp_all_bbox_b + static_cast<int64_t>(p) * C_ch,
              L_pts, L_pts, C_ch, bd, bi);
          near_i = __shfl_sync(0xFFFFFFFFu, (bi == INT_MAX) ? 0 : bi, 0);
          for (int32_t k = lane; k < kNumPtsFilter; k += 32) {
            const int32_t gi = near_i + 1 + k;
            // algo_exact: out-of-bounds fills -1.0 -> truthy!
            const bool gv = (gi < L_pts) ? (sp_valid[prow + gi] != 0) : true;
            if (gv) vcnt += 1;
          }
        } else {
          for (int32_t k = lane; k < L_pts; k += 32) {
            if (sp_valid[prow + k]) vcnt += 1;
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          vcnt += __shfl_down_sync(0xFFFFFFFFu, vcnt, off);
        }
      }
      if (lane == 0 && p < 128) {
        s_sp_near[p] = near_i;
        s_sp_cnt[p] = vcnt;
      }
    }
    sync_group<BAR_ID>();

    int32_t best_p = 0, best_c = -1;
    const int32_t mp = M_paths < 128 ? M_paths : 128;
    for (int32_t p = 0; p < mp; ++p) {
      if (s_sp_cnt[p] > best_c) { best_c = s_sp_cnt[p]; best_p = p; }
    }
    const int64_t prow = sp_base + static_cast<int64_t>(best_p) * L_pts;
    const bool best_onr = (onr_b[best_p] != 0) && pose_valid;
    const int32_t best_near = s_sp_near[best_p];
    for (int32_t k = tid; k < cfg.num_target_pts; k += 128) {
      const int32_t sample_off = cfg.points_gap * (k + 1);
      float gx = 0.0f, gy = 0.0f;
      bool gv = false;
      if (kNumPtsFilter < L_pts) {
        const int32_t gi = best_near + 1 + sample_off;
        if (gi >= 0 && gi < L_pts) {
          gx = sp_x[prow + gi];
          gy = sp_y[prow + gi];
          gv = (sp_valid[prow + gi] != 0);
        } else {
          gx = -1.0f;
          gy = -1.0f;
          gv = true;
        }
      } else if (sample_off >= 0 && sample_off < L_pts) {
        gx = sp_x[prow + sample_off];
        gy = sp_y[prow + sample_off];
        gv = (sp_valid[prow + sample_off] != 0);
      }
      const bool keep = best_onr && gv;
      const float lx = keep ? (gx * pc + gy * (-ps) + ptx) : 0.0f;
      const float ly = keep ? (gx * ps + gy * pc + pty) : 0.0f;
      out_obs_b[off_pt + k * 2 + 0] = clip_nan_f32(lx, -cfg.max_meters, cfg.max_meters) * inv_max_m;
      out_obs_b[off_pt + k * 2 + 1] = clip_nan_f32(ly, -cfg.max_meters, cfg.max_meters) * inv_max_m;
    }
  }
}

// ============================================================================
// 7. AI Episode Init Kernel: initializes tiny sdc_buf + init_obs + prog_max + rl_id
// ============================================================================

__global__ __launch_bounds__(128, 4) void vmax_ai_init_kernel(
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_ids,
    const uint8_t* __restrict__ tl_valid,
    const float* __restrict__ g_xyzi, const int32_t* __restrict__ cell_offs,
    const uint32_t* __restrict__ occ_bits,
    const float* __restrict__ grid_origin, const int32_t* __restrict__ sdc_info,
    const float* __restrict__ exp_cum, const int32_t* __restrict__ sp_last_valid,
    const float* __restrict__ sp_chunk_bbox,
    float* __restrict__ out_sdc_buf,     // [B, 6, T]
    float* __restrict__ out_obs,         // [B, obs_dim]
    float* __restrict__ out_prog_max,    // [B]
    int32_t* __restrict__ out_prev_rl,   // [B]
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    int32_t init_steps, ObsConfig cfg) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];
  const int32_t sp_long_p = sdc_info[b * 4 + 2];
  const int32_t t0 = init_steps - 1;
  const int64_t off_log = (static_cast<int64_t>(b) * N + sdc_idx) * T;
  const int64_t sb = static_cast<int64_t>(b) * 6 * T;

  // Initialize tiny sdc_buf: [0..t0] from log, [t0+1..T-1] invalid (-1 / 0)
  for (int32_t t = tid; t < T; t += 128) {
    if (t <= t0) {
      out_sdc_buf[sb + 0 * T + t] = log_x[off_log + t];
      out_sdc_buf[sb + 1 * T + t] = log_y[off_log + t];
      out_sdc_buf[sb + 2 * T + t] = log_vx[off_log + t];
      out_sdc_buf[sb + 3 * T + t] = log_vy[off_log + t];
      out_sdc_buf[sb + 4 * T + t] = log_yaw[off_log + t];
      out_sdc_buf[sb + 5 * T + t] = log_v[off_log + t] ? 1.0f : 0.0f;
    } else {
      out_sdc_buf[sb + 0 * T + t] = -1.0f;
      out_sdc_buf[sb + 1 * T + t] = -1.0f;
      out_sdc_buf[sb + 2 * T + t] = -1.0f;
      out_sdc_buf[sb + 3 * T + t] = -1.0f;
      out_sdc_buf[sb + 4 * T + t] = -1.0f;
      out_sdc_buf[sb + 5 * T + t] = 0.0f;
    }
  }
  __syncthreads();

  // Warp 0: init prog_max at t=10; Warp 1: init prev_rl_id at t=t0!
  if (tid < 32) {
    const uint8_t v10 = (log_v[off_log + 10] != 0) ? 1u : 0u;
    if (v10) {
      const float sx10 = log_x[off_log + 10], sy10 = log_y[off_log + 10];
      const int32_t M_exp = T - 10;
      const int64_t off10 = off_log + 10;
      float bd = INFINITY;
      int32_t bi = INT_MAX;
      for (int32_t j = tid; j < M_exp; j += 32) {
        const float dx = sx10 - log_x[off10 + j], dy = sy10 - log_y[off10 + j];
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      warp_reduce_argmin(bd, bi);
      if (tid == 0) {
        out_prog_max[b] = fmaxf_nan(0.0f, exp_cum[static_cast<int64_t>(b) * T + ((bi == INT_MAX) ? 0 : bi)]);
      }
    } else if (tid == 0) {
      out_prog_max[b] = 0.0f;
    }
  } else if (tid < 64) {
    const int32_t lane = tid - 32;
    const float yaw0 = out_sdc_buf[sb + 4 * T + t0];
    const float hl0 = 0.5f * log_l[off_log + t0];
    const float fx0 = out_sdc_buf[sb + 0 * T + t0] + hl0 * cosf(yaw0);
    const float fy0 = out_sdc_buf[sb + 1 * T + t0] + hl0 * sinf(yaw0);
    const int64_t prow = (static_cast<int64_t>(b) * M_paths + sp_long_p) * L_pts;
    const int32_t l_lim = sp_last_valid[static_cast<int64_t>(b) * M_paths + sp_long_p];
    float bd = INFINITY;
    int32_t bi = INT_MAX;
    for (int32_t l = lane; l < l_lim; l += 32) {
      if (!sp_valid[prow + l]) continue;
      const float dx = fx0 - sp_x[prow + l], dy = fy0 - sp_y[prow + l];
      const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
      if (argmin_better(sq, l, bd, bi)) { bd = sq; bi = l; }
    }
    warp_reduce_argmin(bd, bi);
    if (lane == 0) {
      out_prev_rl[b] = sp_ids[prow + ((bi == INT_MAX) ? 0 : bi)];
    }
  }
  __syncthreads();

  block128_extract_vec_obs<0>(
      tid, b, t0, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
      out_sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
      rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_valid, sp_on_route,
      tl_x, tl_y, tl_state, tl_ids, tl_valid,
      reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
      cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
      occ_bits + (static_cast<int64_t>(b) * 3 + 2) * 32,
      reinterpret_cast<const float4*>(sp_chunk_bbox) + (static_cast<int64_t>(b) * 2 + 1) * M_paths * C_ch,
      grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
      sdc_idx, has_sdc, cfg, out_obs + static_cast<int64_t>(b) * cfg.obs_dim);
}

// ============================================================================
// 8. Fused Single-Step AI Kernel (256 threads, in-place donated state!):
//    Early-exits done scenarios -> bicycle step -> CONCURRENT all-14 exact 2D
//    grid metrics (Warps 0..3, bar.sync 1) + next-step VecObs (Warps 4..7,
//    bar.sync 2) -> ep_metrics write + termination/done/steps!
// ============================================================================

__global__ __launch_bounds__(256, 2) void vmax_ai_step_kernel(
    float* __restrict__ sdc_buf,        // [B, 6, T] (in-place)
    float* __restrict__ obs_buf,        // [B, obs_dim] (in-place)
    uint8_t* __restrict__ done_buf,     // [B] (in-place)
    int32_t* __restrict__ steps_buf,    // [B] (in-place)
    float* __restrict__ prog_max_buf,   // [B] (in-place)
    int32_t* __restrict__ prev_rl_buf,  // [B] (in-place)
    float* __restrict__ ep_metrics,     // [14, B, num_steps] (in-place)
    const float* __restrict__ actions,  // [B, 2]
    const int32_t* __restrict__ step_s_ptr,  // scalar [1]
    const float* __restrict__ log_x, const float* __restrict__ log_y, const float* __restrict__ log_z,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    const uint8_t* __restrict__ tl_valid,
    const float* __restrict__ g_xyzi, const float* __restrict__ g_dir,
    const int32_t* __restrict__ cell_offs, const uint8_t* __restrict__ lc_qm,
    const uint32_t* __restrict__ occ_bits,
    const float* __restrict__ grid_origin, const int32_t* __restrict__ sdc_info,
    const float* __restrict__ max_exp_spd, const float* __restrict__ exp_cum,
    const float* __restrict__ sp_start_d, const float* __restrict__ sp_end_d,
    const int32_t* __restrict__ sp_last_valid, const float* __restrict__ sp_chunk_bbox,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    int32_t init_steps, int32_t num_steps, float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask, ObsConfig cfg) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  if (done_buf[b]) return;  // Instant zero-work exit for already-terminated scenarios!

  const int32_t tid = threadIdx.x;
  const int32_t s = step_s_ptr[0];
  if (s < 0 || s >= num_steps) return;
  const int32_t t0 = init_steps - 1;
  const int32_t t_prev = t0 + s;
  const int32_t t_next = t_prev + 1;
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];
  const int32_t sp_long_p = sdc_info[b * 4 + 2];
  const uint32_t lc_global_qm = static_cast<uint32_t>(sdc_info[b * 4 + 3]);

  // Step 1: Advance SDC by 1 bicycle step
  if (tid == 0) {
    const int64_t sb = static_cast<int64_t>(b) * 6 * T;
    const int64_t off_log = (static_cast<int64_t>(b) * N + sdc_idx) * T;
    float nx, ny, nvx, nvy, nyaw;
    uint8_t nv;
    if (!has_sdc) {
      nx = log_x[off_log + t_next];
      ny = log_y[off_log + t_next];
      nvx = log_vx[off_log + t_next];
      nvy = log_vy[off_log + t_next];
      nyaw = log_yaw[off_log + t_next];
      nv = log_v[off_log + t_next] ? 1u : 0u;
    } else {
      bicycle_forward_step(
          sdc_buf[sb + 0 * T + t_prev], sdc_buf[sb + 1 * T + t_prev],
          sdc_buf[sb + 2 * T + t_prev], sdc_buf[sb + 3 * T + t_prev],
          sdc_buf[sb + 4 * T + t_prev],
          (sdc_buf[sb + 5 * T + t_prev] != 0.0f) ? 1u : 0u,
          log_v[off_log + t_next] ? 1u : 0u,
          actions[b * 2 + 0], actions[b * 2 + 1],
          dt, max_accel, max_steering, normalize_actions, allow_injection,
          nx, ny, nvx, nvy, nyaw, nv);
    }
    sdc_buf[sb + 0 * T + t_next] = nx;
    sdc_buf[sb + 1 * T + t_next] = ny;
    sdc_buf[sb + 2 * T + t_next] = nvx;
    sdc_buf[sb + 3 * T + t_next] = nvy;
    sdc_buf[sb + 4 * T + t_next] = nyaw;
    sdc_buf[sb + 5 * T + t_next] = nv ? 1.0f : 0.0f;
  }
  __syncthreads();

  // Step 2 (CONCURRENT!): Warps 0..3 evaluate all 14 metrics while Warps 4..7 extract next VecObs!
  __shared__ StepMetricsOut s_out;
  if (tid < 128) {
    block128_eval_step_metrics<1>(
        tid, b, t_next, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
        sdc_buf, log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        is_sdc, obj_types, rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route, tl_state, tl_lane_ids,
        reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
        reinterpret_cast<const float2*>(g_dir) + static_cast<int64_t>(b) * P,
        cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
        lc_qm + static_cast<int64_t>(b) * kNumGridCells,
        occ_bits + static_cast<int64_t>(b) * 3 * 32,
        grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
        sdc_idx, has_sdc, sp_long_p, lc_global_qm,
        max_exp_spd[b],
        exp_cum + static_cast<int64_t>(b) * T,
        sp_start_d + static_cast<int64_t>(b) * M_paths,
        sp_end_d + static_cast<int64_t>(b) * M_paths,
        sp_last_valid + static_cast<int64_t>(b) * M_paths,
        reinterpret_cast<const float4*>(sp_chunk_bbox) + static_cast<int64_t>(b) * 2 * M_paths * C_ch,
        true, prev_rl_buf[b], &s_out, allow_injection);
  } else if (s + 1 < num_steps) {
    block128_extract_vec_obs<2>(
        tid - 128, b, t_next, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
        sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_lane_ids, tl_valid,
        reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
        cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
        occ_bits + (static_cast<int64_t>(b) * 3 + 2) * 32,
        reinterpret_cast<const float4*>(sp_chunk_bbox) + (static_cast<int64_t>(b) * 2 + 1) * M_paths * C_ch,
        grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
        sdc_idx, has_sdc, cfg, obs_buf + static_cast<int64_t>(b) * cfg.obs_dim, allow_injection);
  }
  __syncthreads();

  if (tid < 32) {
    if (tid == 0) {
      const float new_pmax = fmaxf_nan(prog_max_buf[b], s_out.step_proj);
      prog_max_buf[b] = new_pmax;
      const float total = exp_cum[static_cast<int64_t>(b) * T + (T - 11)];
      s_out.m[13] = (total < 0.5f) ? 1.0f : __fdiv_rn(new_pmax, total);
      prev_rl_buf[b] = s_out.cur_rl_id;

      float tsum = 0.0f;
      #pragma unroll
      for (int m = 0; m < 14; ++m) {
        if (term_mask & (1 << m)) tsum += s_out.m[m];
      }
      const bool nd = (tsum > 0.0f) || (s >= num_steps - 1);
      done_buf[b] = nd ? 1u : 0u;
      steps_buf[b] = s + 1;
    }
    __syncwarp();
    if (tid < 14) {
      ep_metrics[(static_cast<int64_t>(tid) * B + b) * num_steps + s] = s_out.m[tid];
    }
  }
}

// ============================================================================
// XLA FFI Entrypoint Implementations for R15 Kernels
// ============================================================================

template <typename BufT>
inline bool r15_dims_1d(const BufT& buf, int64_t d0) {
  auto d = buf.dimensions();
  return d.size() == 1 && d[0] == d0;
}

template <typename BufT>
inline bool r15_dims_2d(const BufT& buf, int64_t d0, int64_t d1) {
  auto d = buf.dimensions();
  return d.size() == 2 && d[0] == d0 && d[1] == d1;
}

template <typename BufT>
inline bool r15_dims_3d(const BufT& buf, int64_t d0, int64_t d1, int64_t d2) {
  auto d = buf.dimensions();
  return d.size() == 3 && d[0] == d0 && d[1] == d1 && d[2] == d2;
}

template <typename BufT>
inline bool r15_dims_5d(const BufT& buf, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4) {
  auto d = buf.dimensions();
  return d.size() == 5 && d[0] == d0 && d[1] == d1 && d[2] == d2 && d[3] == d3 && d[4] == d4;
}

inline bool r15_validate_obs_config(
    const ObsConfig& cfg, int32_t N, int32_t P, int32_t L_pts, int32_t N_tl, int32_t init_steps) {
  if (cfg.past_steps < 1 || cfg.past_steps > init_steps) return false;
  if (cfg.num_closest_obj < 0 || cfg.num_closest_obj + 1 > N) return false;
  if (cfg.rg_top_k < 0 || cfg.rg_top_k > 256 || cfg.rg_top_k > P) return false;
  if (cfg.num_closest_tl < 0 || cfg.num_closest_tl > N_tl) return false;
  if (cfg.num_target_pts < 0 || cfg.points_gap < 0) return false;
  if (!isfinite(cfg.max_meters) || !(cfg.max_meters > 0.0f)) return false;
  if (cfg.has_path_target != 0 && cfg.has_path_target != 1) return false;
  if (cfg.has_path_target) {
    if (L_pts < 299) return false;
    if (cfg.num_target_pts > 0) {
      if (cfg.points_gap < 1) return false;
      if (static_cast<int64_t>(cfg.points_gap) * static_cast<int64_t>(cfg.num_target_pts) >= 299) return false;
    }
  }
  auto check_pack = [](int64_t pack, const int8_t* dims, int max_code, int32_t expected_dim) -> bool {
    if (pack < 0) return false;
    int32_t sum = 0;
    int64_t p = pack;
    int count = 0;
    while (p != 0) {
      if (++count > 15) return false;
      const int32_t code = static_cast<int32_t>(p & 0xF);
      if (code < 1 || code > max_code) return false;
      sum += dims[code];
      p >>= 4;
    }
    return sum == expected_dim;
  };
  static constexpr int8_t kObjDims[8] = {0, 2, 2, 1, 1, 1, 4, 1};
  static constexpr int8_t kRgDims[6] = {0, 2, 2, 8, 1, 1};
  static constexpr int8_t kTlDims[5] = {0, 2, 8, 1, 1};
  if (!check_pack(cfg.obj_feat_packed, kObjDims, 7, cfg.obj_feat_dim) ||
      !check_pack(static_cast<int64_t>(cfg.rg_feat_packed), kRgDims, 5, cfg.rg_feat_dim) ||
      !check_pack(static_cast<int64_t>(cfg.tl_feat_packed), kTlDims, 4, cfg.tl_feat_dim)) {
    return false;
  }
  const int64_t expect_obs =
      static_cast<int64_t>(cfg.num_closest_obj + 1) * cfg.past_steps * cfg.obj_feat_dim +
      static_cast<int64_t>(cfg.rg_top_k) * cfg.rg_feat_dim +
      static_cast<int64_t>(cfg.num_closest_tl) * cfg.past_steps * cfg.tl_feat_dim +
      (cfg.has_path_target ? static_cast<int64_t>(cfg.num_target_pts) * 2 : 0);
  return cfg.obs_dim > 0 && expect_obs == static_cast<int64_t>(cfg.obs_dim);
}

template <typename BufT>
inline bool r15_has_batch_suffix_0d(const BufT& buf, const int64_t* batch_dims, int b_rank) {
  auto d = buf.dimensions();
  if (static_cast<int>(d.size()) != b_rank) return false;
  for (int i = 0; i < b_rank; ++i) {
    if (d[i] != batch_dims[i]) return false;
  }
  return true;
}

template <typename BufT>
inline bool r15_has_batch_suffix_1d(const BufT& buf, const int64_t* batch_dims, int b_rank, int64_t s0) {
  auto d = buf.dimensions();
  if (static_cast<int>(d.size()) != b_rank + 1) return false;
  for (int i = 0; i < b_rank; ++i) {
    if (d[i] != batch_dims[i]) return false;
  }
  return d[b_rank] == s0;
}

template <typename BufT>
inline bool r15_has_batch_suffix_2d(
    const BufT& buf, const int64_t* batch_dims, int b_rank, int64_t s0, int64_t s1) {
  auto d = buf.dimensions();
  if (static_cast<int>(d.size()) != b_rank + 2) return false;
  for (int i = 0; i < b_rank; ++i) {
    if (d[i] != batch_dims[i]) return false;
  }
  return d[b_rank] == s0 && d[b_rank + 1] == s1;
}

template <typename BufT>
inline bool r15_has_batch_suffix_4d(
    const BufT& buf, const int64_t* batch_dims, int b_rank, int64_t s0, int64_t s1, int64_t s2, int64_t s3) {
  auto d = buf.dimensions();
  if (static_cast<int>(d.size()) != b_rank + 4) return false;
  for (int i = 0; i < b_rank; ++i) {
    if (d[i] != batch_dims[i]) return false;
  }
  return d[b_rank] == s0 && d[b_rank + 1] == s1 && d[b_rank + 2] == s2 && d[b_rank + 3] == s3;
}

ffi::Error VmaxRgGridBuildImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy,
    ffi::Buffer<ffi::PRED> is_sdc,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y, ffi::Buffer<ffi::F32> rg_z,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::ResultBuffer<ffi::F32> out_g_xyzi,
    ffi::ResultBuffer<ffi::F32> out_g_dir,
    ffi::ResultBuffer<ffi::S32> out_cell_offs,
    ffi::ResultBuffer<ffi::U8> out_lc_qmask,
    ffi::ResultBuffer<ffi::U32> out_occ_bits,
    ffi::ResultBuffer<ffi::F32> out_grid_origin,
    ffi::ResultBuffer<ffi::S32> out_sdc_info,
    ffi::ResultBuffer<ffi::F32> out_max_exp_spd,
    ffi::ResultBuffer<ffi::F32> out_exp_cum,
    ffi::ResultBuffer<ffi::F32> out_sp_start_d,
    ffi::ResultBuffer<ffi::F32> out_sp_end_d,
    ffi::ResultBuffer<ffi::S32> out_sp_last_valid,
    ffi::ResultBuffer<ffi::F32> out_sp_chunk_bbox,
    int32_t init_steps, int32_t build_other) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  const int b_rank = static_cast<int>(ld.size()) - 2;
  if (b_rank < 0 || b_rank > 8 || static_cast<int>(rgd.size()) != b_rank + 1 ||
      static_cast<int>(spd.size()) != b_rank + 2) {
    return ffi::Error::InvalidArgument("vmax_rg_grid_build_cuda: invalid tensor ranks");
  }
  int64_t b_dims[8];
  int64_t B64 = 1;
  for (int i = 0; i < b_rank; ++i) {
    b_dims[i] = ld[i];
    if (b_dims[i] < 0) return ffi::Error::InvalidArgument("vmax_rg_grid_build_cuda: negative batch dim");
    B64 *= b_dims[i];
  }
  const int32_t B = static_cast<int32_t>(B64);
  const int32_t N = static_cast<int32_t>(ld[b_rank]);
  const int32_t T = static_cast<int32_t>(ld[b_rank + 1]);
  const int32_t P = static_cast<int32_t>(rgd[b_rank]);
  const int32_t M_paths = static_cast<int32_t>(spd[b_rank]);
  const int32_t L_pts = static_cast<int32_t>(spd[b_rank + 1]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  if (B < 0 || init_steps != 11 || (build_other != 0 && build_other != 1) ||
      N <= 0 || T < 11 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 || L_pts <= 0 ||
      !r15_has_batch_suffix_1d(rg_x, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_x, b_dims, b_rank, M_paths, L_pts)) {
    return ffi::Error::InvalidArgument("vmax_rg_grid_build_cuda: invalid tensor dims or attrs");
  }
  if (!r15_has_batch_suffix_2d(log_y, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(log_vx, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(log_vy, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_1d(is_sdc, b_dims, b_rank, N) ||
      !r15_has_batch_suffix_1d(rg_y, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_z, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dx, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dy, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_types, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_valid, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_y, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_arc, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_valid, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_1d(sp_on_route, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_2d(*out_g_xyzi, b_dims, b_rank, P, 4) ||
      !r15_has_batch_suffix_2d(*out_g_dir, b_dims, b_rank, P, 2) ||
      !r15_has_batch_suffix_2d(*out_cell_offs, b_dims, b_rank, 3, kCellOffStride) ||
      !r15_has_batch_suffix_1d(*out_lc_qmask, b_dims, b_rank, kNumGridCells) ||
      !r15_has_batch_suffix_2d(*out_occ_bits, b_dims, b_rank, 3, 32) ||
      !r15_has_batch_suffix_1d(*out_grid_origin, b_dims, b_rank, 2) ||
      !r15_has_batch_suffix_1d(*out_sdc_info, b_dims, b_rank, 4) ||
      !r15_has_batch_suffix_0d(*out_max_exp_spd, b_dims, b_rank) ||
      !r15_has_batch_suffix_1d(*out_exp_cum, b_dims, b_rank, T) ||
      !r15_has_batch_suffix_1d(*out_sp_start_d, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_1d(*out_sp_end_d, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_1d(*out_sp_last_valid, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_4d(*out_sp_chunk_bbox, b_dims, b_rank, 2, M_paths, C_ch, 4)) {
    return ffi::Error::InvalidArgument("vmax_rg_grid_build_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_rg_grid_build_kernel<<<B, 256, 0, stream>>>(
      log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()),
      rg_x.typed_data(), rg_y.typed_data(), rg_z.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      out_g_xyzi->typed_data(), out_g_dir->typed_data(), out_cell_offs->typed_data(),
      out_lc_qmask->typed_data(), out_occ_bits->typed_data(), out_grid_origin->typed_data(),
      out_sdc_info->typed_data(), out_max_exp_spd->typed_data(), out_exp_cum->typed_data(),
      out_sp_start_d->typed_data(), out_sp_end_d->typed_data(), out_sp_last_valid->typed_data(),
      out_sp_chunk_bbox->typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, init_steps, build_other);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error VmaxExpertEpisodeImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::F32> g_dir,
    ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U8> lc_qm, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> max_exp_spd, ffi::Buffer<ffi::F32> exp_cum,
    ffi::Buffer<ffi::F32> sp_start_d, ffi::Buffer<ffi::F32> sp_end_d,
    ffi::Buffer<ffi::S32> sp_last_valid, ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_ep_metrics,
    ffi::ResultBuffer<ffi::S32> out_steps_done,
    ffi::ResultBuffer<ffi::F32> scratch_sdc,
    ffi::ResultBuffer<ffi::F32> scratch_proj,
    int32_t action_mode, int32_t init_steps, int32_t num_steps,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cuda: invalid tensor ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  if (B < 0 || init_steps != 11 || (action_mode != 0 && action_mode != 1) ||
      N <= 0 || T < 12 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 || L_pts <= 0 || N_tl <= 0 ||
      num_steps <= 0 || init_steps + num_steps > T || !isfinite(dt) || !(dt > 0.0f) ||
      rgd[0] != B || spd[0] != B || tld[0] != B || tld[2] != T) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cuda: invalid tensor dims or attrs");
  }
  if (!r15_dims_3d(log_y, B, N, T) || !r15_dims_3d(log_z, B, N, T) ||
      !r15_dims_3d(log_vx, B, N, T) || !r15_dims_3d(log_vy, B, N, T) || !r15_dims_3d(log_yaw, B, N, T) ||
      !r15_dims_3d(log_l, B, N, T) || !r15_dims_3d(log_w, B, N, T) || !r15_dims_3d(log_v, B, N, T) ||
      !r15_dims_2d(is_sdc, B, N) || !r15_dims_2d(obj_types, B, N) ||
      !r15_dims_2d(rg_y, B, P) || !r15_dims_2d(rg_dx, B, P) || !r15_dims_2d(rg_dy, B, P) ||
      !r15_dims_2d(rg_ids, B, P) || !r15_dims_2d(rg_types, B, P) ||
      !r15_dims_3d(sp_y, B, M_paths, L_pts) || !r15_dims_3d(sp_arc, B, M_paths, L_pts) ||
      !r15_dims_3d(sp_ids, B, M_paths, L_pts) || !r15_dims_3d(sp_valid, B, M_paths, L_pts) ||
      !r15_dims_2d(sp_on_route, B, M_paths) || !r15_dims_3d(tl_lane_ids, B, N_tl, T) ||
      !r15_dims_3d(g_xyzi, B, P, 4) || !r15_dims_3d(g_dir, B, P, 2) ||
      !r15_dims_3d(cell_offs, B, 3, kCellOffStride) || !r15_dims_2d(lc_qm, B, kNumGridCells) ||
      !r15_dims_3d(occ_bits, B, 3, 32) || !r15_dims_2d(grid_origin, B, 2) ||
      !r15_dims_2d(sdc_info, B, 4) || !r15_dims_1d(max_exp_spd, B) ||
      !r15_dims_2d(exp_cum, B, T) || !r15_dims_2d(sp_start_d, B, M_paths) ||
      !r15_dims_2d(sp_end_d, B, M_paths) || !r15_dims_2d(sp_last_valid, B, M_paths) ||
      !r15_dims_5d(sp_chunk_bbox, B, 2, M_paths, C_ch, 4) ||
      !r15_dims_3d(*out_ep_metrics, 14, B, num_steps) || !r15_dims_1d(*out_steps_done, B) ||
      !r15_dims_3d(*scratch_sdc, B, 6, T) || !r15_dims_2d(*scratch_proj, B, num_steps + 1)) {
    return ffi::Error::InvalidArgument("vmax_expert_episode_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_expert_phase_a_rollout_kernel<<<B, 32, 0, stream>>>(
      log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      sdc_info.typed_data(), exp_cum.typed_data(),
      scratch_sdc->typed_data(), scratch_proj->typed_data(),
      B, N, T, init_steps, num_steps, action_mode, dt, max_accel, max_steering,
      normalize_actions, allow_injection);
  vmax_expert_phase_b_metrics_kernel<<<B * num_steps, 128, 0, stream>>>(
      scratch_sdc->typed_data(),
      log_x.typed_data(), log_y.typed_data(), log_z.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(), log_yaw.typed_data(),
      log_l.typed_data(), log_w.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_state.typed_data(), tl_lane_ids.typed_data(),
      g_xyzi.typed_data(), g_dir.typed_data(), cell_offs.typed_data(), lc_qm.typed_data(),
      occ_bits.typed_data(),
      grid_origin.typed_data(), sdc_info.typed_data(), max_exp_spd.typed_data(), exp_cum.typed_data(),
      sp_start_d.typed_data(), sp_end_d.typed_data(), sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
      out_ep_metrics->typed_data(), scratch_proj->typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, init_steps, num_steps, allow_injection);
  vmax_expert_phase_c_finalize_kernel<<<B, 128, 0, stream>>>(
      scratch_proj->typed_data(), exp_cum.typed_data(),
      out_ep_metrics->typed_data(), out_steps_done->typed_data(),
      B, T, num_steps, term_mask);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error VmaxAiInitImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::F32> tl_x, ffi::Buffer<ffi::F32> tl_y,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> exp_cum, ffi::Buffer<ffi::S32> sp_last_valid,
    ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_sdc_buf,
    ffi::ResultBuffer<ffi::F32> out_obs,
    ffi::ResultBuffer<ffi::F32> out_prog_max,
    ffi::ResultBuffer<ffi::S32> out_prev_rl,
    int32_t init_steps, int32_t past_steps, int32_t num_closest_obj, int32_t rg_top_k,
    int32_t num_closest_tl, int32_t num_target_pts, int32_t points_gap, float max_meters,
    int64_t obj_feat_packed, int32_t rg_feat_packed, int32_t tl_feat_packed, int32_t has_path_target,
    int32_t obj_feat_dim, int32_t rg_feat_dim, int32_t tl_feat_dim, int32_t obs_dim) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3) {
    return ffi::Error::InvalidArgument("vmax_ai_init_cuda: invalid tensor ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  ObsConfig cfg{past_steps, num_closest_obj, rg_top_k, num_closest_tl, num_target_pts,
                points_gap, max_meters, obj_feat_packed, rg_feat_packed, tl_feat_packed,
                has_path_target, obj_feat_dim, rg_feat_dim, tl_feat_dim, obs_dim};
  if (B < 0 || init_steps != 11 ||
      N <= 0 || N > 256 || T < 11 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || N_tl <= 0 || N_tl > 256 ||
      rgd[0] != B || spd[0] != B || tld[0] != B || tld[2] != T ||
      !r15_validate_obs_config(cfg, N, P, L_pts, N_tl, init_steps)) {
    return ffi::Error::InvalidArgument("vmax_ai_init_cuda: invalid tensor dims or obs config");
  }
  if (!r15_dims_3d(log_y, B, N, T) || !r15_dims_3d(log_vx, B, N, T) || !r15_dims_3d(log_vy, B, N, T) ||
      !r15_dims_3d(log_yaw, B, N, T) || !r15_dims_3d(log_l, B, N, T) || !r15_dims_3d(log_w, B, N, T) ||
      !r15_dims_3d(log_v, B, N, T) || !r15_dims_2d(obj_types, B, N) ||
      !r15_dims_2d(rg_y, B, P) || !r15_dims_2d(rg_dx, B, P) || !r15_dims_2d(rg_dy, B, P) ||
      !r15_dims_2d(rg_ids, B, P) || !r15_dims_2d(rg_types, B, P) || !r15_dims_2d(rg_valid, B, P) ||
      !r15_dims_3d(sp_y, B, M_paths, L_pts) || !r15_dims_3d(sp_ids, B, M_paths, L_pts) ||
      !r15_dims_3d(sp_valid, B, M_paths, L_pts) || !r15_dims_2d(sp_on_route, B, M_paths) ||
      !r15_dims_3d(tl_x, B, N_tl, T) || !r15_dims_3d(tl_y, B, N_tl, T) ||
      !r15_dims_3d(tl_ids, B, N_tl, T) || !r15_dims_3d(tl_valid, B, N_tl, T) ||
      !r15_dims_3d(g_xyzi, B, P, 4) || !r15_dims_3d(cell_offs, B, 3, kCellOffStride) ||
      !r15_dims_3d(occ_bits, B, 3, 32) || !r15_dims_2d(grid_origin, B, 2) ||
      !r15_dims_2d(sdc_info, B, 4) || !r15_dims_2d(exp_cum, B, T) ||
      !r15_dims_2d(sp_last_valid, B, M_paths) || !r15_dims_5d(sp_chunk_bbox, B, 2, M_paths, C_ch, 4) ||
      !r15_dims_3d(*out_sdc_buf, B, 6, T) || !r15_dims_2d(*out_obs, B, obs_dim) ||
      !r15_dims_1d(*out_prog_max, B) || !r15_dims_1d(*out_prev_rl, B)) {
    return ffi::Error::InvalidArgument("vmax_ai_init_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_ai_init_kernel<<<B, 128, 0, stream>>>(
      log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), log_l.typed_data(), log_w.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()), obj_types.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_x.typed_data(), tl_y.typed_data(), tl_state.typed_data(), tl_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(tl_valid.typed_data()),
      g_xyzi.typed_data(), cell_offs.typed_data(), occ_bits.typed_data(), grid_origin.typed_data(),
      sdc_info.typed_data(), exp_cum.typed_data(), sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
      out_sdc_buf->typed_data(), out_obs->typed_data(), out_prog_max->typed_data(),
      out_prev_rl->typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, init_steps, cfg);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error VmaxAiStepImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_sdc_buf,
    ffi::Buffer<ffi::F32> in_obs_buf,
    ffi::Buffer<ffi::PRED> in_done_buf,
    ffi::Buffer<ffi::S32> in_steps_buf,
    ffi::Buffer<ffi::F32> in_prog_max_buf,
    ffi::Buffer<ffi::S32> in_prev_rl_buf,
    ffi::Buffer<ffi::F32> in_ep_metrics,
    ffi::Buffer<ffi::F32> actions,
    ffi::Buffer<ffi::S32> step_s_buf,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::F32> tl_x, ffi::Buffer<ffi::F32> tl_y,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::F32> g_dir,
    ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U8> lc_qm, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> max_exp_spd, ffi::Buffer<ffi::F32> exp_cum,
    ffi::Buffer<ffi::F32> sp_start_d, ffi::Buffer<ffi::F32> sp_end_d,
    ffi::Buffer<ffi::S32> sp_last_valid, ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_sdc_buf,
    ffi::ResultBuffer<ffi::F32> out_obs_buf,
    ffi::ResultBuffer<ffi::PRED> out_done_buf,
    ffi::ResultBuffer<ffi::S32> out_steps_buf,
    ffi::ResultBuffer<ffi::F32> out_prog_max_buf,
    ffi::ResultBuffer<ffi::S32> out_prev_rl_buf,
    ffi::ResultBuffer<ffi::F32> out_ep_metrics,
    int32_t init_steps, int32_t num_steps, float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask,
    int32_t past_steps, int32_t num_closest_obj, int32_t rg_top_k,
    int32_t num_closest_tl, int32_t num_target_pts, int32_t points_gap, float max_meters,
    int64_t obj_feat_packed, int32_t rg_feat_packed, int32_t tl_feat_packed, int32_t has_path_target,
    int32_t obj_feat_dim, int32_t rg_feat_dim, int32_t tl_feat_dim, int32_t obs_dim) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3) {
    return ffi::Error::InvalidArgument("vmax_ai_step_cuda: invalid tensor ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  ObsConfig cfg{past_steps, num_closest_obj, rg_top_k, num_closest_tl, num_target_pts,
                points_gap, max_meters, obj_feat_packed, rg_feat_packed, tl_feat_packed,
                has_path_target, obj_feat_dim, rg_feat_dim, tl_feat_dim, obs_dim};
  if (B < 0 || init_steps != 11 ||
      N <= 0 || N > 256 || T < 12 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || N_tl <= 0 || N_tl > 256 ||
      num_steps <= 0 || init_steps + num_steps > T || !isfinite(dt) || !(dt > 0.0f) ||
      rgd[0] != B || spd[0] != B || tld[0] != B || tld[2] != T ||
      !r15_validate_obs_config(cfg, N, P, L_pts, N_tl, init_steps)) {
    return ffi::Error::InvalidArgument("vmax_ai_step_cuda: invalid tensor dims or obs config");
  }
  if (!r15_dims_3d(in_sdc_buf, B, 6, T) || !r15_dims_3d(*out_sdc_buf, B, 6, T) ||
      !r15_dims_2d(in_obs_buf, B, obs_dim) || !r15_dims_2d(*out_obs_buf, B, obs_dim) ||
      !r15_dims_1d(in_done_buf, B) || !r15_dims_1d(*out_done_buf, B) ||
      !r15_dims_1d(in_steps_buf, B) || !r15_dims_1d(*out_steps_buf, B) ||
      !r15_dims_1d(in_prog_max_buf, B) || !r15_dims_1d(*out_prog_max_buf, B) ||
      !r15_dims_1d(in_prev_rl_buf, B) || !r15_dims_1d(*out_prev_rl_buf, B) ||
      !r15_dims_3d(in_ep_metrics, 14, B, num_steps) || !r15_dims_3d(*out_ep_metrics, 14, B, num_steps) ||
      !r15_dims_2d(actions, B, 2) || step_s_buf.element_count() != 1 ||
      !r15_dims_3d(log_y, B, N, T) || !r15_dims_3d(log_z, B, N, T) ||
      !r15_dims_3d(log_vx, B, N, T) || !r15_dims_3d(log_vy, B, N, T) || !r15_dims_3d(log_yaw, B, N, T) ||
      !r15_dims_3d(log_l, B, N, T) || !r15_dims_3d(log_w, B, N, T) || !r15_dims_3d(log_v, B, N, T) ||
      !r15_dims_2d(is_sdc, B, N) || !r15_dims_2d(obj_types, B, N) ||
      !r15_dims_2d(rg_y, B, P) || !r15_dims_2d(rg_dx, B, P) || !r15_dims_2d(rg_dy, B, P) ||
      !r15_dims_2d(rg_ids, B, P) || !r15_dims_2d(rg_types, B, P) || !r15_dims_2d(rg_valid, B, P) ||
      !r15_dims_3d(sp_y, B, M_paths, L_pts) || !r15_dims_3d(sp_arc, B, M_paths, L_pts) ||
      !r15_dims_3d(sp_ids, B, M_paths, L_pts) || !r15_dims_3d(sp_valid, B, M_paths, L_pts) ||
      !r15_dims_2d(sp_on_route, B, M_paths) ||
      !r15_dims_3d(tl_x, B, N_tl, T) || !r15_dims_3d(tl_y, B, N_tl, T) ||
      !r15_dims_3d(tl_lane_ids, B, N_tl, T) || !r15_dims_3d(tl_valid, B, N_tl, T) ||
      !r15_dims_3d(g_xyzi, B, P, 4) || !r15_dims_3d(g_dir, B, P, 2) ||
      !r15_dims_3d(cell_offs, B, 3, kCellOffStride) || !r15_dims_2d(lc_qm, B, kNumGridCells) ||
      !r15_dims_3d(occ_bits, B, 3, 32) || !r15_dims_2d(grid_origin, B, 2) ||
      !r15_dims_2d(sdc_info, B, 4) || !r15_dims_1d(max_exp_spd, B) ||
      !r15_dims_2d(exp_cum, B, T) || !r15_dims_2d(sp_start_d, B, M_paths) ||
      !r15_dims_2d(sp_end_d, B, M_paths) || !r15_dims_2d(sp_last_valid, B, M_paths) ||
      !r15_dims_5d(sp_chunk_bbox, B, 2, M_paths, C_ch, 4)) {
    return ffi::Error::InvalidArgument("vmax_ai_step_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  // Safe defensive copy if XLA did not alias any buffer (normally zero-copy aliased!).
  auto ensure_alias = [&](const void* src, void* dst, size_t nbytes) -> cudaError_t {
    if (src != dst) return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
    return cudaSuccess;
  };
  if (ensure_alias(in_sdc_buf.typed_data(), out_sdc_buf->typed_data(), in_sdc_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_obs_buf.typed_data(), out_obs_buf->typed_data(), in_obs_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_done_buf.typed_data(), out_done_buf->typed_data(), in_done_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_steps_buf.typed_data(), out_steps_buf->typed_data(), in_steps_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_prog_max_buf.typed_data(), out_prog_max_buf->typed_data(), in_prog_max_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_prev_rl_buf.typed_data(), out_prev_rl_buf->typed_data(), in_prev_rl_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_ep_metrics.typed_data(), out_ep_metrics->typed_data(), in_ep_metrics.size_bytes()) != cudaSuccess) {
    return ffi::Error::Internal("vmax_ai_step_cuda: cudaMemcpyAsync failed");
  }
  vmax_ai_step_kernel<<<B, 256, 0, stream>>>(
      out_sdc_buf->typed_data(), out_obs_buf->typed_data(),
      reinterpret_cast<uint8_t*>(out_done_buf->typed_data()), out_steps_buf->typed_data(),
      out_prog_max_buf->typed_data(), out_prev_rl_buf->typed_data(), out_ep_metrics->typed_data(),
      actions.typed_data(), step_s_buf.typed_data(),
      log_x.typed_data(), log_y.typed_data(), log_z.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(), log_yaw.typed_data(),
      log_l.typed_data(), log_w.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_x.typed_data(), tl_y.typed_data(), tl_state.typed_data(), tl_lane_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(tl_valid.typed_data()),
      g_xyzi.typed_data(), g_dir.typed_data(), cell_offs.typed_data(), lc_qm.typed_data(),
      occ_bits.typed_data(),
      grid_origin.typed_data(), sdc_info.typed_data(), max_exp_spd.typed_data(), exp_cum.typed_data(),
      sp_start_d.typed_data(), sp_end_d.typed_data(), sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, init_steps, num_steps, dt, max_accel, max_steering,
      normalize_actions, allow_injection, term_mask, cfg);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 9. Exact 2D-Grid Single-Step All-14 Metrics Kernel (Full SimulatorState!)
//    Drop-in replacement for vmax_all14_metrics_algo_kernel in BraxWrapper /
//    compute_shared_metrics when a prebuilt 2D spatial grid cache is attached.
//    Reads ALL objects from sim_trajectory (supports arbitrary sim agents and
//    arbitrary batch rank 0..8) with 0-ULP parity on all 23 outputs.
// ============================================================================

__global__ __launch_bounds__(128, 4) void vmax_all14_metrics_grid_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y, const float* __restrict__ sim_z,
    const float* __restrict__ sim_vx, const float* __restrict__ sim_vy, const float* __restrict__ sim_yaw,
    const float* __restrict__ sim_l, const float* __restrict__ sim_w, const uint8_t* __restrict__ sim_v,
    const float* __restrict__ log_x, const float* __restrict__ log_y, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const int32_t* __restrict__ timestep,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    const float* __restrict__ g_xyzi, const float* __restrict__ g_dir,
    const int32_t* __restrict__ cell_offs, const uint8_t* __restrict__ lc_qm,
    const uint32_t* __restrict__ occ_bits,
    const float* __restrict__ grid_origin, const int32_t* __restrict__ sdc_info,
    const float* __restrict__ max_exp_spd, const float* __restrict__ exp_cum,
    const float* __restrict__ sp_start_d, const float* __restrict__ sp_end_d,
    const int32_t* __restrict__ sp_last_valid, const float* __restrict__ sp_chunk_bbox,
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
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    int32_t need_comfort_reward, int32_t need_prev_prog) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_ego[12];
  __shared__ float s_cx[4], s_cy[4];
  __shared__ float s_fcur[2], s_fprev[2], s_prev_xy[2];
  __shared__ int32_t s_lc_idx[9], s_ed_idx[4];
  __shared__ int32_t s_t_raw, s_t_cur, s_sdc_idx, s_has_sdc, s_sp_long_p;
  __shared__ uint32_t s_lc_global_qm;
  __shared__ int32_t s_af_cert, s_af_lat;
  __shared__ uint8_t s_sdc_valid, s_sdc_prev_valid;
  __shared__ float s_cmf_lv[10], s_cmf_tv[10], s_cmf_uy[10];

  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t base_p = static_cast<int64_t>(b) * P;
  const float ox = grid_origin[b * 2 + 0];
  const float oy = grid_origin[b * 2 + 1];

  if (tid == 0) {
    const int32_t t_raw = timestep[b];
    const int32_t t_cur = clamp_i32((t_raw < 0) ? (t_raw + T) : t_raw, 0, T - 1);
    const int32_t raw_prev = t_raw - 1;
    const int32_t t_prev_ds = clamp_i32((raw_prev < 0) ? (raw_prev + T) : raw_prev, 0, T - 1);
    const int32_t sdc_idx = sdc_info[b * 4 + 0];
    const int32_t has_sdc = sdc_info[b * 4 + 1];
    s_t_raw = t_raw;
    s_t_cur = t_cur;
    s_sdc_idx = sdc_idx;
    s_has_sdc = has_sdc;
    s_sp_long_p = sdc_info[b * 4 + 2];
    s_lc_global_qm = static_cast<uint32_t>(sdc_info[b * 4 + 3]);

    const int64_t off = (b_obj + sdc_idx) * T;
    const float ex = sim_x[off + t_cur], ey = sim_y[off + t_cur], ez = sim_z[off + t_cur];
    const float evx = sim_vx[off + t_cur], evy = sim_vy[off + t_cur];
    const float eyaw = sim_yaw[off + t_cur], el = sim_l[off + t_cur], ew = sim_w[off + t_cur];
    const uint8_t esv = sim_v[off + t_cur] ? 1u : 0u;
    const float ca = cosf(eyaw), sa = sinf(eyaw);
    const float espd = xla_hypot(evx, evy);

    const float oh_x = has_sdc ? ex : 0.0f;
    const float oh_y = has_sdc ? ey : 0.0f;
    const uint8_t oh_sv = has_sdc ? esv : 0u;
    const float oh_px = has_sdc ? sim_x[off + t_prev_ds] : 0.0f;
    const float oh_py = has_sdc ? sim_y[off + t_prev_ds] : 0.0f;
    const uint8_t oh_psv = (has_sdc && sim_v[off + t_prev_ds]) ? 1u : 0u;
    const float lx_cur = has_sdc ? log_x[off + t_cur] : 0.0f;
    const float ly_cur = has_sdc ? log_y[off + t_cur] : 0.0f;
    const uint8_t lv_cur = (has_sdc && log_v[off + t_cur]) ? 1u : 0u;

    s_ego[0] = ex; s_ego[1] = ey; s_ego[2] = ez;
    s_ego[3] = evx; s_ego[4] = evy; s_ego[5] = eyaw;
    s_ego[6] = el; s_ego[7] = ew; s_ego[8] = ca; s_ego[9] = sa;
    s_ego[10] = espd; s_ego[11] = oh_sv ? 1.0f : 0.0f;
    s_prev_xy[0] = oh_px; s_prev_xy[1] = oh_py;
    s_sdc_valid = oh_sv;
    s_sdc_prev_valid = oh_psv;

    const float hl = el * 0.5f, hw = ew * 0.5f;
    const float lc = hl * ca, ls = hl * sa, wc = hw * ca, ws = hw * sa;
    s_cx[0] = (lc + ws) + ex; s_cy[0] = (ls - wc) + ey;
    s_cx[1] = (lc - ws) + ex; s_cy[1] = (ls + wc) + ey;
    s_cx[2] = (-lc - ws) + ex; s_cy[2] = (-ls + wc) + ey;
    s_cx[3] = (-lc + ws) + ex; s_cy[3] = (-ls - wc) + ey;

    s_fcur[0] = ex + hl * ca;
    s_fcur[1] = ey + hl * sa;
    const float pyaw = sim_yaw[off + t_prev_ds];
    const float phl = 0.5f * sim_l[off + t_prev_ds];
    s_fprev[0] = sim_x[off + t_prev_ds] + phl * cosf(pyaw);
    s_fprev[1] = sim_y[off + t_prev_ds] + phl * sinf(pyaw);

    const float ldx = oh_x - lx_cur, ldy = oh_y - ly_cur;
    out_logdiv_v[b] = sqrtf(__fadd_rn(__fmul_rn(ldx, ldx), __fmul_rn(ldy, ldy)));
    out_logdiv_m[b] = (oh_sv & lv_cur) ? 1u : 0u;
  }
  __syncthreads();

  const int32_t t_cur = s_t_cur;
  const int32_t sdc_idx = s_sdc_idx;
  const int32_t has_sdc = s_has_sdc;
  const float4* g_xyzi_b = reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P;
  const float2* g_dir_b = reinterpret_cast<const float2*>(g_dir) + static_cast<int64_t>(b) * P;
  const int32_t* cell_offs_b = cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride;
  const uint8_t* lc_qm_b = lc_qm + static_cast<int64_t>(b) * kNumGridCells;
  const uint32_t* occ_bits_b = occ_bits + static_cast<int64_t>(b) * 3 * 32;
  const int32_t* sp_last_valid_b = sp_last_valid + static_cast<int64_t>(b) * M_paths;
  const float4* sp_chunk_bbox_b =
      reinterpret_cast<const float4*>(sp_chunk_bbox) + static_cast<int64_t>(b) * 2 * M_paths * C_ch;

  if (wid == 0) {
    warp_grid_search_lc(
        lane, s_ego[0], s_ego[1], s_ego[2], s_ego[8], s_ego[9],
        s_cx, s_cy, ox, oy, g_xyzi_b, g_dir_b,
        cell_offs_b + 1 * kCellOffStride, lc_qm_b,
        occ_bits_b + 1 * 32, s_lc_global_qm, s_lc_idx);
  } else if (wid == 1) {
    warp_grid_search_ed(
        lane, s_ego[2], s_cx, s_cy, ox, oy, g_xyzi_b,
        cell_offs_b + 0 * kCellOffStride, occ_bits_b + 0 * 32, s_ed_idx);
    if (lane == 0) {
      bool any_off = false;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int32_t ie = s_ed_idx[c];
        const int32_t ip = (ie > 0) ? (ie - 1) : 0;
        const float nx = rg_x[base_p + ie], ny = rg_y[base_p + ie];
        const float nvx = rg_dx[base_p + ie], nvy = rg_dy[base_p + ie];
        const float pvx = rg_dx[base_p + ip], pvy = rg_dy[base_p + ip];
        const bool psame = (rg_ids[base_p + ie] == rg_ids[base_p + ip]);
        const float tex = s_cx[c] - nx, tey = s_cy[c] - ny;
        const float cp = tex * nvy - tey * nvx;
        const float cp_prior = tex * pvy - tey * pvx;
        const float chosen = (psame && (cp_prior < cp)) ? cp_prior : cp;
        const float sgn = sign_f32(chosen);
        const float dx = nx - s_cx[c], dy = ny - s_cy[c];
        if (sqrtf(dx * dx + dy * dy) * sgn > 0.0f) any_off = true;
      }
      out_offroad_v[b] = any_off ? 1.0f : 0.0f;
    }
    const int32_t sp_long_p = s_sp_long_p;
    const int64_t prow = (static_cast<int64_t>(b) * M_paths + sp_long_p) * L_pts;
    const int32_t l_lim = sp_last_valid_b[sp_long_p];
    const float4* bb_long = sp_chunk_bbox_b + static_cast<int64_t>(sp_long_p) * C_ch;
    float bsq_c = INFINITY, bsq_p = INFINITY;
    int32_t bidx_c = INT_MAX, bidx_p = INT_MAX;
    warp_search_sp_path(
        lane, s_fcur[0], s_fcur[1], sp_x + prow, sp_y + prow, sp_valid + prow,
        bb_long, L_pts, l_lim, C_ch, bsq_c, bidx_c);
    warp_search_sp_path(
        lane, s_fprev[0], s_fprev[1], sp_x + prow, sp_y + prow, sp_valid + prow,
        bb_long, L_pts, l_lim, C_ch, bsq_p, bidx_p);
    int32_t cur_id = 0, last_id = 0;
    if (lane == 0) {
      cur_id = sp_ids[prow + ((bidx_c == INT_MAX) ? 0 : bidx_c)];
      last_id = sp_ids[prow + ((bidx_p == INT_MAX) ? 0 : bidx_p)];
    }
    cur_id = __shfl_sync(0xFFFFFFFFu, cur_id, 0);
    last_id = __shfl_sync(0xFFFFFFFFu, last_id, 0);
    bool closed_hit = false;
    const int64_t tl_base = static_cast<int64_t>(b) * N_tl;
    for (int32_t k = lane; k < N_tl; k += 32) {
      const int64_t toff = (tl_base + k) * T + t_cur;
      const int32_t st = tl_state[toff];
      const bool is_red = (st == 1) || (st == 4) || (st == 7);
      if (is_red && tl_lane_ids[toff] == cur_id) closed_hit = true;
    }
    const uint32_t any_closed = __ballot_sync(0xFFFFFFFFu, closed_hit);
    if (lane == 0) {
      out_redlight_v[b] = ((last_id != cur_id) && (any_closed != 0u)) ? 1.0f : 0.0f;
    }
  } else if (wid == 2) {
    // Warp 2: overlap + at_fault_collision + TTC + comfort + progress_ratio_nuplan
    const float xa = s_ego[0], ya = s_ego[1];
    const float vxa = s_ego[3], vya = s_ego[4];
    const float eyaw = s_ego[5], el = s_ego[6], ew = s_ego[7];
    const float ca = s_ego[8], sa = s_ego[9];
    const float hla = 0.5f * fabsf(el), hwa = 0.5f * fabsf(ew);
    const float ra_bound = hla + hwa;
    const float rear_x = xa - (el * 0.4f) * ca;
    const float rear_y = ya - (el * 0.4f) * sa;
    const float bump_x = xa + (el * 0.5f) * ca;
    const float bump_y = ya + (el * 0.5f) * sa;
    const bool ego_stopped = (vxa * vxa + vya * vya) < 2.5e-3f;
    const bool ego_nonzero = (hla > 0.0f) && (hwa > 0.0f);

    uint32_t ov_hit = 0u;
    int32_t af_cert = 0, af_lat = 0;
    float min_ttc = 5.0f;

    for (int32_t j = lane; j < N; j += 32) {
      const int64_t joff = (b_obj + j) * T + t_cur;
      if (!sim_v[joff]) continue;
      const bool is_self = (j == sdc_idx);
      const bool is_sdc_j = (is_sdc[b_obj + j] != 0);
      if (is_self && is_sdc_j) continue;

      const float xb = sim_x[joff], yb = sim_y[joff];
      const float vxb = sim_vx[joff], vyb = sim_vy[joff];
      const float yawb = sim_yaw[joff];
      const float lb = sim_l[joff], wb = sim_w[joff];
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
          const float rdx = xb - rear_x, rdy = yb - rear_y;
          const float rel_ang = rel_angle_f32(rdx, rdy, ca, sa);
          const bool is_rear = (rel_ang > kDeg150Rad);
          const bool is_front = upstream_corner_overlap_1v1(bump_x, bump_y, 0.0f, ew, eyaw, xb, yb, lb, wb, yawb);
          if (is_front) af_cert += 1;
          else if (!is_rear) af_lat += 1;
        }
      }

      if (!is_self && ego_nonzero && hlb > 0.0f && hwb > 0.0f) {
        const float rdx = xb - rear_x, rdy = yb - rear_y;
        const float rel_ang = rel_angle_f32(rdx, rdy, ca, sa);
        if (rel_ang < kDeg30Rad) {
          const float r_cc = fabsf(ca * cb + sa * sb_ang);
          const float r_cs = fabsf(ca * sb_ang - sa * cb);
          const float r1 = hla + hlb * r_cc + hwb * r_cs;
          const float r2 = hwa + hlb * r_cs + hwb * r_cc;
          const float r3 = hlb + hla * r_cc + hwa * r_cs;
          const float r4 = hwb + hla * r_cs + hwa * r_cc;
          const float dx0 = xb - xa, dy0 = yb - ya;
          const float dvx = vxb - vxa, dvy = vyb - vya;
          const float a1 = dx0 * ca + dy0 * sa, b1 = dvx * ca + dvy * sa;
          const float a2 = -dx0 * sa + dy0 * ca, b2 = -dvx * sa + dvy * ca;
          const float a3 = dx0 * cb + dy0 * sb_ang, b3 = dvx * cb + dvy * sb_ang;
          const float a4 = -dx0 * sb_ang + dy0 * cb, b4 = -dvx * sb_ang + dvy * cb;
          for (int k = 0; k < 50; ++k) {
            const float tk = static_cast<float>(k) * kTimeDelta;
            if (tk >= min_ttc) break;
            const float p1 = fabsf(a1 + b1 * tk);
            const float p2 = fabsf(a2 + b2 * tk);
            const float p3 = fabsf(a3 + b3 * tk);
            const float p4 = fabsf(a4 + b4 * tk);
            if (p1 < r1 && p2 < r2 && p3 < r3 && p4 < r4) {
              min_ttc = tk;
              break;
            }
          }
        }
      }
    }
    const uint32_t any_ov = __ballot_sync(0xFFFFFFFFu, ov_hit != 0u);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      af_cert += __shfl_down_sync(0xFFFFFFFFu, af_cert, off);
      af_lat += __shfl_down_sync(0xFFFFFFFFu, af_lat, off);
      min_ttc = fminf(min_ttc, __shfl_down_sync(0xFFFFFFFFu, min_ttc, off));
    }
    if (lane == 0) {
      out_overlap_v[b] = (any_ov != 0u) ? 1.0f : 0.0f;
      out_overlap_m[b] = s_sdc_valid;
      out_ttc_v[b] = min_ttc;
      s_af_cert = af_cert;
      s_af_lat = af_lat;
    }

    // Comfort (exact 10-step SavGol window from sim_trajectory)
    const int64_t off_sdc = (b_obj + sdc_idx) * T;
    const int32_t raw_c_start = s_t_raw - 9;
    const int32_t c_start = clamp_i32((raw_c_start < 0) ? (raw_c_start + T) : raw_c_start, 0, T - 10);
    uint32_t cmf_valid_lane = 1u;
    if (lane < 10) {
      const int64_t ko = off_sdc + c_start + lane;
      const float yk = sim_yaw[ko], vxk = sim_vx[ko], vyk = sim_vy[ko];
      const float ck = cosf(yk), sk = sinf(yk);
      s_cmf_uy[lane] = yk;
      s_cmf_tv[lane] = -sk * vxk + ck * vyk;
      s_cmf_lv[lane] = ck * vxk + sk * vyk;
      cmf_valid_lane = sim_v[ko] ? 1u : 0u;
    }
    const uint32_t cmf_v_ballot = __ballot_sync(0xFFFFFFFFu, cmf_valid_lane != 0u);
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
      out_comfort_v[b] = comf_ok ? 1.0f : 0.0f;
      out_comfort_m[b] = ((cmf_v_ballot & 0x3FFu) == 0x3FFu) ? 1u : 0u;
      if (need_comfort_reward) {
        float v0 = expf(-fmaxf_nan(0.0f, max_abs_lat_a - 2.0f));
        float v1 = expf(-fmaxf_nan(0.0f, -min_lon_a - 4.05f)) * expf(-fmaxf_nan(0.0f, max_lon_a - 2.40f));
        float v2 = expf(-fmaxf_nan(0.0f, max_abs_jerk - 8.3f));
        float v3 = expf(-fmaxf_nan(0.0f, max_abs_ya - 2.2f));
        float v4 = expf(-fmaxf_nan(0.0f, max_abs_yr - 0.95f));
        float w0 = expf(-v0), w1 = expf(-v1), w2 = expf(-v2), w3 = expf(-v3), w4 = expf(-v4);
        out_comfort_rew[b] = (v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4) / (w0 + w1 + w2 + w3 + w4);
      } else {
        out_comfort_rew[b] = 0.0f;
      }
    }

    // Exact progress_ratio_nuplan using precomputed exp_cum_b!
    const int32_t M_exp = T - 10;
    const int64_t off10 = off_sdc + 10;
    const float* exp_cum_b = exp_cum + static_cast<int64_t>(b) * T;
    float max_p = 0.0f;
    for (int32_t i = lane; i < M_exp; i += 32) {
      if (!sim_v[off10 + i]) continue;
      const float sx_i = sim_x[off10 + i], sy_i = sim_y[off10 + i];
      float bd = INFINITY;
      int32_t bi = INT_MAX;
      for (int32_t j = 0; j < M_exp; ++j) {
        const float dx = sx_i - log_x[off10 + j], dy = sy_i - log_y[off10 + j];
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      max_p = fmaxf_nan(max_p, exp_cum_b[(bi == INT_MAX) ? 0 : bi]);
    }
    #pragma unroll
    for (int w = 16; w > 0; w >>= 1) {
      max_p = fmaxf_nan(max_p, __shfl_down_sync(0xFFFFFFFFu, max_p, w));
    }
    if (lane == 0) {
      const float total = exp_cum_b[M_exp - 1];
      out_progratio_v[b] = (total < 0.5f) ? 1.0f : __fdiv_rn(max_p, total);
    }
  } else {
    // Warp 3: sdc_paths chunk-bbox pruned scan -> wrongway, off_route, progression (+ prev_prog)
    const float sx = has_sdc ? s_ego[0] : 0.0f;
    const float sy = has_sdc ? s_ego[1] : 0.0f;
    const bool sv = (s_sdc_valid != 0u);
    const float px_prev = s_prev_xy[0], py_prev = s_prev_xy[1];
    const bool psv = (s_sdc_prev_valid != 0u);
    const int64_t sp_base = static_cast<int64_t>(b) * M_paths * L_pts;
    const uint8_t* onr_b = sp_on_route + static_cast<int64_t>(b) * M_paths;
    const float* sp_start_d_b = sp_start_d + static_cast<int64_t>(b) * M_paths;
    const float* sp_end_d_b = sp_end_d + static_cast<int64_t>(b) * M_paths;

    float min_all = INFINITY, min_on = INFINITY, min_off = INFINITY, min_on_p = INFINITY;
    int32_t bp_c = 0, barg_c = 0, bp_p = 0, barg_p = 0;

    for (int32_t p = 0; p < M_paths; ++p) {
      const int32_t l_lim = sp_last_valid_b[p];
      float msq_c = INFINITY, msq_p = INFINITY;
      int32_t midx_c = INT_MAX, midx_p = INT_MAX;
      if (l_lim > 0) {
        const int64_t prow = sp_base + static_cast<int64_t>(p) * L_pts;
        const float4* bb_p = sp_chunk_bbox_b + static_cast<int64_t>(p) * C_ch;
        warp_search_sp_path(
            lane, sx, sy, sp_x + prow, sp_y + prow, sp_valid + prow,
            bb_p, L_pts, l_lim, C_ch, msq_c, midx_c);
        if (need_prev_prog && onr_b[p]) {
          warp_search_sp_path(
              lane, px_prev, py_prev, sp_x + prow, sp_y + prow, sp_valid + prow,
              bb_p, L_pts, l_lim, C_ch, msq_p, midx_p);
        }
      }
      if (lane == 0) {
        if (msq_c < min_all) min_all = msq_c;
        const float sq_v = sv ? msq_c : INFINITY;
        if (onr_b[p]) {
          if (sq_v < min_on) {
            min_on = sq_v;
            bp_c = p;
            barg_c = (midx_c == INT_MAX) ? 0 : midx_c;
          }
          if (need_prev_prog) {
            const float sq_pv = psv ? msq_p : INFINITY;
            if (sq_pv < min_on_p) {
              min_on_p = sq_pv;
              bp_p = p;
              barg_p = (midx_p == INT_MAX) ? 0 : midx_p;
            }
          }
        } else {
          if (sq_v < min_off) min_off = sq_v;
        }
      }
    }
    if (lane == 0) {
      const float ww_dist = sqrtf(min_all);
      const bool ww_v = isfinite(ww_dist);
      out_ww_v[b] = (!ww_v || ww_dist < 3.5f) ? 0.0f : ww_dist;
      out_ww_m[b] = ww_v ? 1u : 0u;

      const float d_on = sqrtf(min_on), d_off = sqrtf(min_off);
      const bool off_r = (d_on > 5.0f) || ((d_on - d_off) > 2.0f);
      const float off_val = off_r ? d_on : 0.0f;
      const bool off_v = isfinite(off_val);
      out_offroute_v[b] = off_v ? off_val : 0.0f;
      out_offroute_m[b] = off_v ? 1u : 0u;

      auto eval_prog = [&](int32_t bp, int32_t barg, float min_on_v, float& out_v, uint8_t* out_m) {
        const float start_d = sp_start_d_b[bp];
        const float end_d = sp_end_d_b[bp];
        const float curr_d = sp_arc[sp_base + static_cast<int64_t>(bp) * L_pts + barg];
        const bool pv = isfinite(min_on_v);
        const float denom = end_d - start_d;
        const float safe_denom = (denom != 0.0f) ? denom : 1.0f;
        const float prog = ((end_d == start_d) || (curr_d == end_d))
                               ? 1.0f
                               : __fdiv_rn(__fsub_rn(curr_d, start_d), safe_denom);
        out_v = pv ? prog : 0.0f;
        if (out_m != nullptr) *out_m = pv ? 1u : 0u;
      };
      eval_prog(bp_c, barg_c, min_on, out_prog_v[b], out_prog_m + b);
      if (need_prev_prog) {
        eval_prog(bp_p, barg_p, min_on_p, out_prev_prog[b], nullptr);
      } else {
        out_prev_prog[b] = 0.0f;
      }
    }
  }

  __syncthreads();

  if (tid == 0) {
    const float espd = s_ego[10];
    const int32_t lane_idx = s_lc_idx[0];

    const int32_t ltype = rg_types[base_p + lane_idx];
    const float sl_rg = (ltype == 1) ? static_cast<float>(70.0 / 2.237) : static_cast<float>(45.0 / 2.237);
    const float lims[4] = {
        static_cast<float>(25.0 / 2.237), static_cast<float>(35.0 / 2.237),
        static_cast<float>(45.0 / 2.237), static_cast<float>(70.0 / 2.237),
    };
    const float max_es = max_exp_spd[b];
    int32_t sl_i = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (!(lims[k] >= max_es)) sl_i += 1;
    }
    if (sl_i > 3) sl_i = 3;
    const float sl_eff = (ltype == 1) ? fmaxf(sl_rg, lims[sl_i]) : fminf(sl_rg, lims[sl_i]);
    const float over = espd - sl_eff;
    out_speedlim_v[b] = (over > 0.0f) ? over : 0.0f;

    const float lcx = rg_x[base_p + lane_idx], lcy = rg_y[base_p + lane_idx];
    const float ltx = rg_dx[base_p + lane_idx], lty = rg_dy[base_p + lane_idx];
    float max_lat_ml = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      max_lat_ml = fmaxf_nan(max_lat_ml, fabsf((s_cx[c] - lcx) * (-lty) + (s_cy[c] - lcy) * ltx));
    }
    const bool ego_on_ml = (max_lat_ml > kLaneThresh);
    out_oml_v[b] = ego_on_ml ? __fmul_rn(espd, kTimeDelta) : 0.0f;
    out_afc_v[b] = static_cast<float>(s_af_cert + (ego_on_ml ? s_af_lat : 0));

    float max_lat_al = 0.0f, max_lat_mi = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int32_t ia = s_lc_idx[1 + c];
      const int32_t im = s_lc_idx[5 + c];
      max_lat_al = fmaxf_nan(
          max_lat_al,
          fabsf((s_cx[c] - rg_x[base_p + ia]) * (-rg_dy[base_p + ia]) +
                (s_cy[c] - rg_y[base_p + ia]) * rg_dx[base_p + ia]));
      max_lat_mi = fmaxf_nan(
          max_lat_mi,
          fabsf((s_cx[c] - rg_x[base_p + im]) * (-rg_dy[base_p + im]) +
                (s_cy[c] - rg_y[base_p + im]) * rg_dx[base_p + im]));
    }
    const bool ego_ww = (max_lat_al > kLaneThresh) && (max_lat_mi <= kLaneThresh);
    out_ddc_v[b] = ego_ww ? __fmul_rn(kTimeDelta, espd) : 0.0f;
    out_max_rg_sq[b] = 0.0f;
  }
}

ffi::Error VmaxAll14MetricsGridImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y, ffi::Buffer<ffi::F32> sim_z,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types, ffi::Buffer<ffi::S32> timestep,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::F32> g_dir,
    ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U8> lc_qm, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> max_exp_spd, ffi::Buffer<ffi::F32> exp_cum,
    ffi::Buffer<ffi::F32> sp_start_d, ffi::Buffer<ffi::F32> sp_end_d,
    ffi::Buffer<ffi::S32> sp_last_valid, ffi::Buffer<ffi::F32> sp_chunk_bbox,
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
    int32_t need_comfort_reward, int32_t need_prev_prog) {
  auto sd = sim_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  const int b_rank = static_cast<int>(sd.size()) - 2;
  if (b_rank < 0 || b_rank > 8 || static_cast<int>(rgd.size()) != b_rank + 1 ||
      static_cast<int>(spd.size()) != b_rank + 2 || static_cast<int>(tld.size()) != b_rank + 2) {
    return ffi::Error::InvalidArgument("vmax_all14_metrics_grid_cuda: invalid tensor ranks");
  }
  int64_t b_dims[8];
  int64_t B64 = 1;
  for (int i = 0; i < b_rank; ++i) {
    b_dims[i] = sd[i];
    if (b_dims[i] < 0) return ffi::Error::InvalidArgument("vmax_all14_metrics_grid_cuda: negative batch dim");
    B64 *= b_dims[i];
  }
  const int32_t B = static_cast<int32_t>(B64);
  const int32_t N = static_cast<int32_t>(sd[b_rank]);
  const int32_t T = static_cast<int32_t>(sd[b_rank + 1]);
  const int32_t P = static_cast<int32_t>(rgd[b_rank]);
  const int32_t M_paths = static_cast<int32_t>(spd[b_rank]);
  const int32_t L_pts = static_cast<int32_t>(spd[b_rank + 1]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[b_rank]);
  if (B < 0 || N <= 0 || T < 11 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || N_tl <= 0 || tld[b_rank + 1] != T ||
      (need_comfort_reward != 0 && need_comfort_reward != 1) ||
      (need_prev_prog != 0 && need_prev_prog != 1) ||
      !r15_has_batch_suffix_1d(rg_x, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_x, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(tl_state, b_dims, b_rank, N_tl, T)) {
    return ffi::Error::InvalidArgument("vmax_all14_metrics_grid_cuda: invalid tensor dims or attrs");
  }
  if (!r15_has_batch_suffix_2d(sim_y, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_z, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_vx, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_vy, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_yaw, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_l, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_w, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_v, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(log_x, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(log_y, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(log_v, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_1d(is_sdc, b_dims, b_rank, N) ||
      !r15_has_batch_suffix_1d(obj_types, b_dims, b_rank, N) ||
      !r15_has_batch_suffix_0d(timestep, b_dims, b_rank) ||
      !r15_has_batch_suffix_1d(rg_y, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dx, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dy, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_ids, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_types, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_y, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_arc, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_ids, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_valid, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_1d(sp_on_route, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_2d(tl_lane_ids, b_dims, b_rank, N_tl, T) ||
      !r15_has_batch_suffix_2d(g_xyzi, b_dims, b_rank, P, 4) ||
      !r15_has_batch_suffix_2d(g_dir, b_dims, b_rank, P, 2) ||
      !r15_has_batch_suffix_2d(cell_offs, b_dims, b_rank, 3, kCellOffStride) ||
      !r15_has_batch_suffix_1d(lc_qm, b_dims, b_rank, kNumGridCells) ||
      !r15_has_batch_suffix_2d(occ_bits, b_dims, b_rank, 3, 32) ||
      !r15_has_batch_suffix_1d(grid_origin, b_dims, b_rank, 2) ||
      !r15_has_batch_suffix_1d(sdc_info, b_dims, b_rank, 4) ||
      !r15_has_batch_suffix_0d(max_exp_spd, b_dims, b_rank) ||
      !r15_has_batch_suffix_1d(exp_cum, b_dims, b_rank, T) ||
      !r15_has_batch_suffix_1d(sp_start_d, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_1d(sp_end_d, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_1d(sp_last_valid, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_4d(sp_chunk_bbox, b_dims, b_rank, 2, M_paths, C_ch, 4) ||
      !r15_has_batch_suffix_0d(*out_logdiv_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_logdiv_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_overlap_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_overlap_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_offroad_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_ww_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_ww_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_prog_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_prog_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_offroute_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_offroute_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_redlight_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_ttc_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_afc_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_comfort_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_comfort_m, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_speedlim_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_oml_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_ddc_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_progratio_v, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_comfort_rew, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_prev_prog, b_dims, b_rank) ||
      !r15_has_batch_suffix_0d(*out_max_rg_sq, b_dims, b_rank)) {
    return ffi::Error::InvalidArgument("vmax_all14_metrics_grid_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_all14_metrics_grid_kernel<<<B, 128, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_z.typed_data(),
      sim_vx.typed_data(), sim_vy.typed_data(), sim_yaw.typed_data(),
      sim_l.typed_data(), sim_w.typed_data(), reinterpret_cast<const uint8_t*>(sim_v.typed_data()),
      log_x.typed_data(), log_y.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(), timestep.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_state.typed_data(), tl_lane_ids.typed_data(),
      g_xyzi.typed_data(), g_dir.typed_data(), cell_offs.typed_data(), lc_qm.typed_data(),
      occ_bits.typed_data(), grid_origin.typed_data(), sdc_info.typed_data(), max_exp_spd.typed_data(),
      exp_cum.typed_data(), sp_start_d.typed_data(), sp_end_d.typed_data(),
      sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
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
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, need_comfort_reward, need_prev_prog);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 10. Exact 2D-Grid Single-Step VecFeaturesExtractor Kernel (Full SimulatorState!)
// ============================================================================

__global__ __launch_bounds__(128, 2) void vmax_vec_obs_grid_kernel(
    const float* __restrict__ sim_x, const float* __restrict__ sim_y,
    const float* __restrict__ sim_vx, const float* __restrict__ sim_vy,
    const float* __restrict__ sim_yaw, const float* __restrict__ sim_l,
    const float* __restrict__ sim_w, const uint8_t* __restrict__ sim_v,
    const int32_t* __restrict__ obj_types, const int32_t* __restrict__ timestep,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y,
    const uint8_t* __restrict__ sp_valid, const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_ids,
    const uint8_t* __restrict__ tl_valid,
    const float* __restrict__ g_xyzi, const int32_t* __restrict__ cell_offs,
    const uint32_t* __restrict__ occ_bits, const float* __restrict__ grid_origin,
    const int32_t* __restrict__ sdc_info, const float* __restrict__ sp_chunk_bbox,
    float* __restrict__ out_obs,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch,
    int32_t N_tl, ObsConfig cfg) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t t_raw = timestep[b];
  const int32_t t_cur = clamp_i32((t_raw < 0) ? (t_raw + T) : t_raw, 0, T - 1);
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];

  block128_extract_vec_obs<0, true>(
      tid, b, t_cur, t_cur, N, T, P, M_paths, L_pts, C_ch, N_tl,
      nullptr, sim_x, sim_y, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v, obj_types,
      rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
      sp_x, sp_y, sp_valid, sp_on_route,
      tl_x, tl_y, tl_state, tl_ids, tl_valid,
      reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
      cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
      occ_bits + (static_cast<int64_t>(b) * 3 + 2) * 32,
      reinterpret_cast<const float4*>(sp_chunk_bbox) + (static_cast<int64_t>(b) * 2 + 1) * M_paths * C_ch,
      grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
      sdc_idx, has_sdc, cfg, out_obs + static_cast<int64_t>(b) * cfg.obs_dim);
}

ffi::Error VmaxVecObsGridImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> sim_x, ffi::Buffer<ffi::F32> sim_y,
    ffi::Buffer<ffi::F32> sim_vx, ffi::Buffer<ffi::F32> sim_vy, ffi::Buffer<ffi::F32> sim_yaw,
    ffi::Buffer<ffi::F32> sim_l, ffi::Buffer<ffi::F32> sim_w, ffi::Buffer<ffi::PRED> sim_v,
    ffi::Buffer<ffi::S32> obj_types, ffi::Buffer<ffi::S32> timestep,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y,
    ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::F32> tl_x, ffi::Buffer<ffi::F32> tl_y,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_obs,
    int32_t past_steps, int32_t num_closest_obj, int32_t rg_top_k,
    int32_t num_closest_tl, int32_t num_target_pts, int32_t points_gap, float max_meters,
    int64_t obj_feat_packed, int32_t rg_feat_packed, int32_t tl_feat_packed, int32_t has_path_target,
    int32_t obj_feat_dim, int32_t rg_feat_dim, int32_t tl_feat_dim, int32_t obs_dim) {
  auto sd = sim_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  const int b_rank = static_cast<int>(sd.size()) - 2;
  if (b_rank < 0 || b_rank > 8 || static_cast<int>(rgd.size()) != b_rank + 1 ||
      static_cast<int>(spd.size()) != b_rank + 2 || static_cast<int>(tld.size()) != b_rank + 2) {
    return ffi::Error::InvalidArgument("vmax_vec_obs_grid_cuda: invalid tensor ranks");
  }
  int64_t b_dims[8];
  int64_t B64 = 1;
  for (int i = 0; i < b_rank; ++i) {
    b_dims[i] = sd[i];
    if (b_dims[i] < 0) return ffi::Error::InvalidArgument("vmax_vec_obs_grid_cuda: negative batch dim");
    B64 *= b_dims[i];
  }
  const int32_t B = static_cast<int32_t>(B64);
  const int32_t N = static_cast<int32_t>(sd[b_rank]);
  const int32_t T = static_cast<int32_t>(sd[b_rank + 1]);
  const int32_t P = static_cast<int32_t>(rgd[b_rank]);
  const int32_t M_paths = static_cast<int32_t>(spd[b_rank]);
  const int32_t L_pts = static_cast<int32_t>(spd[b_rank + 1]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[b_rank]);
  ObsConfig cfg{past_steps, num_closest_obj, rg_top_k, num_closest_tl, num_target_pts,
                points_gap, max_meters, obj_feat_packed, rg_feat_packed, tl_feat_packed,
                has_path_target, obj_feat_dim, rg_feat_dim, tl_feat_dim, obs_dim};
  if (B < 0 || N <= 0 || N > 256 || T < 1 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || N_tl <= 0 || N_tl > 256 || tld[b_rank + 1] != T ||
      !r15_has_batch_suffix_1d(rg_x, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_x, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(tl_state, b_dims, b_rank, N_tl, T) ||
      !r15_validate_obs_config(cfg, N, P, L_pts, N_tl, T)) {
    return ffi::Error::InvalidArgument("vmax_vec_obs_grid_cuda: invalid tensor dims or obs config");
  }
  if (!r15_has_batch_suffix_2d(sim_y, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_vx, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_vy, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_yaw, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_l, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_w, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_2d(sim_v, b_dims, b_rank, N, T) ||
      !r15_has_batch_suffix_1d(obj_types, b_dims, b_rank, N) ||
      !r15_has_batch_suffix_0d(timestep, b_dims, b_rank) ||
      !r15_has_batch_suffix_1d(rg_y, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dx, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_dy, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_ids, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_types, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_1d(rg_valid, b_dims, b_rank, P) ||
      !r15_has_batch_suffix_2d(sp_y, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_2d(sp_valid, b_dims, b_rank, M_paths, L_pts) ||
      !r15_has_batch_suffix_1d(sp_on_route, b_dims, b_rank, M_paths) ||
      !r15_has_batch_suffix_2d(tl_x, b_dims, b_rank, N_tl, T) ||
      !r15_has_batch_suffix_2d(tl_y, b_dims, b_rank, N_tl, T) ||
      !r15_has_batch_suffix_2d(tl_ids, b_dims, b_rank, N_tl, T) ||
      !r15_has_batch_suffix_2d(tl_valid, b_dims, b_rank, N_tl, T) ||
      !r15_has_batch_suffix_2d(g_xyzi, b_dims, b_rank, P, 4) ||
      !r15_has_batch_suffix_2d(cell_offs, b_dims, b_rank, 3, kCellOffStride) ||
      !r15_has_batch_suffix_2d(occ_bits, b_dims, b_rank, 3, 32) ||
      !r15_has_batch_suffix_1d(grid_origin, b_dims, b_rank, 2) ||
      !r15_has_batch_suffix_1d(sdc_info, b_dims, b_rank, 4) ||
      !r15_has_batch_suffix_4d(sp_chunk_bbox, b_dims, b_rank, 2, M_paths, C_ch, 4) ||
      !r15_has_batch_suffix_1d(*out_obs, b_dims, b_rank, obs_dim)) {
    return ffi::Error::InvalidArgument("vmax_vec_obs_grid_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_vec_obs_grid_kernel<<<B, 128, 0, stream>>>(
      sim_x.typed_data(), sim_y.typed_data(), sim_vx.typed_data(), sim_vy.typed_data(),
      sim_yaw.typed_data(), sim_l.typed_data(), sim_w.typed_data(),
      reinterpret_cast<const uint8_t*>(sim_v.typed_data()), obj_types.typed_data(), timestep.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_x.typed_data(), tl_y.typed_data(), tl_state.typed_data(), tl_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(tl_valid.typed_data()),
      g_xyzi.typed_data(), cell_offs.typed_data(), occ_bits.typed_data(), grid_origin.typed_data(),
      sdc_info.typed_data(), sp_chunk_bbox.typed_data(), out_obs->typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, cfg);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 11. External Custom-Model Fused Session Kernels (Init + In-Place Step):
//     Supports InvertibleBicycleModel (dynamics_mode=0, 2-dim actions) AND
//     StateDynamics (dynamics_mode=1, 5-dim actions [x, y, yaw, vx, vy]),
//     with obs_mode = 0 (none), 1 (VecFeaturesExtractor), or 2 (7-channel
//     sliding trajectory window [x, y, yaw, vx, vy, length, width] + valid).
// ============================================================================

__device__ __forceinline__ void block128_extract_state_window(
    int32_t tid,
    int32_t b, int32_t t_cur, int32_t t0,
    int32_t N, int32_t T, int32_t H_win,
    int32_t sdc_idx, int32_t has_sdc,
    const float* __restrict__ sdc_buf,
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const float* __restrict__ log_l,
    const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    float* __restrict__ out_win_vals_b,     // [7, N, H_win]
    uint8_t* __restrict__ out_win_valid_b,  // [N, H_win]
    int32_t* __restrict__ out_win_start_b,
    int32_t allow_injection = 1) {
  const int32_t start_t = clamp_i32(t_cur - H_win + 1, 0, T - H_win);
  if (tid == 0) *out_win_start_b = start_t;

  const int64_t b_obj = static_cast<int64_t>(b) * N;
  const int64_t sb = static_cast<int64_t>(b) * 6 * T;
  const int64_t plane_stride = static_cast<int64_t>(N) * H_win;
  const int32_t total = N * H_win;
  for (int32_t idx = tid; idx < total; idx += 128) {
    const int32_t j = idx / H_win;
    const int32_t h = idx - j * H_win;
    const int32_t ts = start_t + h;
    if (ts > t_cur) {
      out_win_vals_b[0 * plane_stride + idx] = -1.0f;
      out_win_vals_b[1 * plane_stride + idx] = -1.0f;
      out_win_vals_b[2 * plane_stride + idx] = -1.0f;
      out_win_vals_b[3 * plane_stride + idx] = -1.0f;
      out_win_vals_b[4 * plane_stride + idx] = -1.0f;
      out_win_vals_b[5 * plane_stride + idx] = -1.0f;
      out_win_vals_b[6 * plane_stride + idx] = -1.0f;
      out_win_valid_b[idx] = 0u;
    } else {
      const int32_t tdim = (ts <= t0) ? ts : t0;
      const bool is_ctrl = (has_sdc != 0) && (j == sdc_idx);
      const int64_t jbase = (b_obj + j) * T;
      const int64_t joff = jbase + ts;
      const int64_t jdim = jbase + tdim;

      out_win_vals_b[0 * plane_stride + idx] = is_ctrl ? sdc_buf[sb + 0 * T + ts] : log_x[joff];
      out_win_vals_b[1 * plane_stride + idx] = is_ctrl ? sdc_buf[sb + 1 * T + ts] : log_y[joff];
      out_win_vals_b[2 * plane_stride + idx] = is_ctrl ? sdc_buf[sb + 4 * T + ts] : log_yaw[joff];
      out_win_vals_b[3 * plane_stride + idx] = is_ctrl ? sdc_buf[sb + 2 * T + ts] : log_vx[joff];
      out_win_vals_b[4 * plane_stride + idx] = is_ctrl ? sdc_buf[sb + 3 * T + ts] : log_vy[joff];
      out_win_vals_b[5 * plane_stride + idx] = log_l[jdim];
      out_win_vals_b[6 * plane_stride + idx] = log_w[jdim];
      out_win_valid_b[idx] = is_ctrl
          ? ((sdc_buf[sb + 5 * T + ts] != 0.0f) ? 1u : 0u)
          : (non_sdc_valid_at(log_v, jbase, t0, ts, allow_injection) ? 1u : 0u);
    }
  }
}

__global__ __launch_bounds__(128, 2) void vmax_ext_init_kernel(
    const float* __restrict__ log_x, const float* __restrict__ log_y,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy,
    const float* __restrict__ log_yaw, const float* __restrict__ log_l,
    const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_ids,
    const uint8_t* __restrict__ tl_valid,
    const float* __restrict__ g_xyzi, const int32_t* __restrict__ cell_offs,
    const uint32_t* __restrict__ occ_bits, const float* __restrict__ grid_origin,
    const int32_t* __restrict__ sdc_info, const float* __restrict__ exp_cum,
    const int32_t* __restrict__ sp_last_valid, const float* __restrict__ sp_chunk_bbox,
    float* __restrict__ out_sdc_buf,
    float* __restrict__ out_obs,
    float* __restrict__ out_win_vals,
    uint8_t* __restrict__ out_win_valid,
    int32_t* __restrict__ out_win_start,
    float* __restrict__ out_prog_max,
    int32_t* __restrict__ out_prev_rl,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch,
    int32_t N_tl, int32_t init_steps, int32_t obs_mode, int32_t win_steps, ObsConfig cfg) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const int32_t t0 = init_steps - 1;
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];
  const int32_t sp_long_p = sdc_info[b * 4 + 2];
  const int64_t off_log = (static_cast<int64_t>(b) * N + sdc_idx) * T;
  const int64_t sb = static_cast<int64_t>(b) * 6 * T;

  for (int32_t t = tid; t < T; t += 128) {
    if (t <= t0) {
      out_sdc_buf[sb + 0 * T + t] = log_x[off_log + t];
      out_sdc_buf[sb + 1 * T + t] = log_y[off_log + t];
      out_sdc_buf[sb + 2 * T + t] = log_vx[off_log + t];
      out_sdc_buf[sb + 3 * T + t] = log_vy[off_log + t];
      out_sdc_buf[sb + 4 * T + t] = log_yaw[off_log + t];
      out_sdc_buf[sb + 5 * T + t] = log_v[off_log + t] ? 1.0f : 0.0f;
    } else {
      out_sdc_buf[sb + 0 * T + t] = -1.0f;
      out_sdc_buf[sb + 1 * T + t] = -1.0f;
      out_sdc_buf[sb + 2 * T + t] = -1.0f;
      out_sdc_buf[sb + 3 * T + t] = -1.0f;
      out_sdc_buf[sb + 4 * T + t] = -1.0f;
      out_sdc_buf[sb + 5 * T + t] = 0.0f;
    }
  }
  __syncthreads();

  if (tid < 32) {
    const uint8_t v10 = (log_v[off_log + 10] != 0) ? 1u : 0u;
    if (v10) {
      const float sx10 = log_x[off_log + 10], sy10 = log_y[off_log + 10];
      const int32_t M_exp = T - 10;
      const int64_t off10 = off_log + 10;
      float bd = INFINITY;
      int32_t bi = INT_MAX;
      for (int32_t j = tid; j < M_exp; j += 32) {
        const float dx = sx10 - log_x[off10 + j], dy = sy10 - log_y[off10 + j];
        const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        if (argmin_better(sq, j, bd, bi)) { bd = sq; bi = j; }
      }
      warp_reduce_argmin(bd, bi);
      if (tid == 0) {
        out_prog_max[b] = fmaxf_nan(0.0f, exp_cum[static_cast<int64_t>(b) * T + ((bi == INT_MAX) ? 0 : bi)]);
      }
    } else if (tid == 0) {
      out_prog_max[b] = 0.0f;
    }
  } else if (tid < 64) {
    const int32_t lane = tid - 32;
    const float yaw0 = out_sdc_buf[sb + 4 * T + t0];
    const float hl0 = 0.5f * log_l[off_log + t0];
    const float fx0 = out_sdc_buf[sb + 0 * T + t0] + hl0 * cosf(yaw0);
    const float fy0 = out_sdc_buf[sb + 1 * T + t0] + hl0 * sinf(yaw0);
    const int64_t prow = (static_cast<int64_t>(b) * M_paths + sp_long_p) * L_pts;
    const int32_t l_lim = sp_last_valid[static_cast<int64_t>(b) * M_paths + sp_long_p];
    float bd = INFINITY;
    int32_t bi = INT_MAX;
    for (int32_t l = lane; l < l_lim; l += 32) {
      if (!sp_valid[prow + l]) continue;
      const float dx = fx0 - sp_x[prow + l], dy = fy0 - sp_y[prow + l];
      const float sq = canonicalize_sq(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
      if (argmin_better(sq, l, bd, bi)) { bd = sq; bi = l; }
    }
    warp_reduce_argmin(bd, bi);
    if (lane == 0) {
      out_prev_rl[b] = sp_ids[prow + ((bi == INT_MAX) ? 0 : bi)];
    }
  }
  __syncthreads();

  if (obs_mode == 1) {
    if (tid == 0) {
      out_win_vals[b] = 0.0f;
      out_win_valid[b] = 0u;
      out_win_start[b] = 0;
    }
    block128_extract_vec_obs<0>(
        tid, b, t0, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
        out_sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_ids, tl_valid,
        reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
        cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
        occ_bits + (static_cast<int64_t>(b) * 3 + 2) * 32,
        reinterpret_cast<const float4*>(sp_chunk_bbox) + (static_cast<int64_t>(b) * 2 + 1) * M_paths * C_ch,
        grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
        sdc_idx, has_sdc, cfg, out_obs + static_cast<int64_t>(b) * cfg.obs_dim);
  } else if (obs_mode == 2) {
    if (tid == 0) out_obs[b] = 0.0f;
    block128_extract_state_window(
        tid, b, t0, t0, N, T, win_steps, sdc_idx, has_sdc,
        out_sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        out_win_vals + static_cast<int64_t>(b) * 7 * N * win_steps,
        out_win_valid + static_cast<int64_t>(b) * N * win_steps,
        out_win_start + b);
  } else if (tid == 0) {
    out_obs[b] = 0.0f;
    out_win_vals[b] = 0.0f;
    out_win_valid[b] = 0u;
    out_win_start[b] = 0;
  }
}

__global__ __launch_bounds__(256, 2) void vmax_ext_step_kernel(
    float* __restrict__ sdc_buf,
    const float* in_obs_buf,
    const float* in_win_vals_buf,
    const uint8_t* in_win_valid_buf,
    const int32_t* in_win_start_buf,
    const uint8_t* in_done_buf,
    const int32_t* in_steps_buf,
    float* obs_buf,
    float* win_vals_buf,
    uint8_t* win_valid_buf,
    int32_t* win_start_buf,
    uint8_t* done_buf,
    int32_t* steps_buf,
    int32_t* out_timestep_buf,
    float* __restrict__ prog_max_buf,
    int32_t* __restrict__ prev_rl_buf,
    float* __restrict__ ep_metrics,
    const float* __restrict__ actions,
    const int32_t* __restrict__ step_s_ptr,
    int32_t step_s_val,
    const float* __restrict__ log_x, const float* __restrict__ log_y, const float* __restrict__ log_z,
    const float* __restrict__ log_vx, const float* __restrict__ log_vy, const float* __restrict__ log_yaw,
    const float* __restrict__ log_l, const float* __restrict__ log_w, const uint8_t* __restrict__ log_v,
    const uint8_t* __restrict__ is_sdc, const int32_t* __restrict__ obj_types,
    const float* __restrict__ rg_x, const float* __restrict__ rg_y,
    const float* __restrict__ rg_dx, const float* __restrict__ rg_dy,
    const int32_t* __restrict__ rg_ids, const int32_t* __restrict__ rg_types,
    const uint8_t* __restrict__ rg_valid,
    const float* __restrict__ sp_x, const float* __restrict__ sp_y, const float* __restrict__ sp_arc,
    const int32_t* __restrict__ sp_ids, const uint8_t* __restrict__ sp_valid,
    const uint8_t* __restrict__ sp_on_route,
    const float* __restrict__ tl_x, const float* __restrict__ tl_y,
    const int32_t* __restrict__ tl_state, const int32_t* __restrict__ tl_lane_ids,
    const uint8_t* __restrict__ tl_valid,
    const float* __restrict__ g_xyzi, const float* __restrict__ g_dir,
    const int32_t* __restrict__ cell_offs, const uint8_t* __restrict__ lc_qm,
    const uint32_t* __restrict__ occ_bits,
    const float* __restrict__ grid_origin, const int32_t* __restrict__ sdc_info,
    const float* __restrict__ max_exp_spd, const float* __restrict__ exp_cum,
    const float* __restrict__ sp_start_d, const float* __restrict__ sp_end_d,
    const int32_t* __restrict__ sp_last_valid, const float* __restrict__ sp_chunk_bbox,
    int32_t B, int32_t N, int32_t T, int32_t P, int32_t M_paths, int32_t L_pts, int32_t C_ch, int32_t N_tl,
    int32_t init_steps, int32_t num_steps, int32_t dynamics_mode, int32_t obs_mode, int32_t win_steps,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask, ObsConfig cfg) {
  const int32_t b = blockIdx.x;
  if (b >= B) return;
  const int32_t tid = threadIdx.x;
  const uint8_t was_done = in_done_buf[b];
  const int32_t s = (step_s_ptr != nullptr) ? step_s_ptr[0] : step_s_val;
  if (was_done || s < 0 || s >= num_steps) {
    if (tid == 0) {
      const int32_t prev_st = in_steps_buf[b];
      if (done_buf != in_done_buf) done_buf[b] = was_done;
      if (steps_buf != in_steps_buf) steps_buf[b] = prev_st;
      if (out_timestep_buf != nullptr) out_timestep_buf[b] = (init_steps - 1) + prev_st;
    }
    if (obs_mode == 1) {
      if (obs_buf != in_obs_buf) {
        const int64_t off = static_cast<int64_t>(b) * cfg.obs_dim;
        for (int32_t i = tid; i < cfg.obs_dim; i += 256) {
          obs_buf[off + i] = in_obs_buf[off + i];
        }
      }
      if (tid == 0) {
        if (win_vals_buf != in_win_vals_buf) win_vals_buf[b] = in_win_vals_buf[b];
        if (win_valid_buf != in_win_valid_buf) win_valid_buf[b] = in_win_valid_buf[b];
        if (win_start_buf != in_win_start_buf) win_start_buf[b] = in_win_start_buf[b];
      }
    } else if (obs_mode == 2) {
      if (tid == 0 && obs_buf != in_obs_buf) obs_buf[b] = in_obs_buf[b];
      if (win_vals_buf != in_win_vals_buf) {
        const int64_t n_v = static_cast<int64_t>(7) * N * win_steps;
        const int64_t off_v = static_cast<int64_t>(b) * n_v;
        for (int64_t i = tid; i < n_v; i += 256) {
          win_vals_buf[off_v + i] = in_win_vals_buf[off_v + i];
        }
      }
      if (win_valid_buf != in_win_valid_buf) {
        const int64_t n_m = static_cast<int64_t>(N) * win_steps;
        const int64_t off_m = static_cast<int64_t>(b) * n_m;
        for (int64_t i = tid; i < n_m; i += 256) {
          win_valid_buf[off_m + i] = in_win_valid_buf[off_m + i];
        }
      }
      if (tid == 0 && win_start_buf != in_win_start_buf) win_start_buf[b] = in_win_start_buf[b];
    } else if (tid == 0) {
      if (obs_buf != in_obs_buf) obs_buf[b] = in_obs_buf[b];
      if (win_vals_buf != in_win_vals_buf) win_vals_buf[b] = in_win_vals_buf[b];
      if (win_valid_buf != in_win_valid_buf) win_valid_buf[b] = in_win_valid_buf[b];
      if (win_start_buf != in_win_start_buf) win_start_buf[b] = in_win_start_buf[b];
    }
    return;
  }

  const int32_t t0 = init_steps - 1;
  const int32_t t_prev = t0 + s;
  const int32_t t_next = t_prev + 1;
  const int32_t sdc_idx = sdc_info[b * 4 + 0];
  const int32_t has_sdc = sdc_info[b * 4 + 1];
  const int32_t sp_long_p = sdc_info[b * 4 + 2];
  const uint32_t lc_global_qm = static_cast<uint32_t>(sdc_info[b * 4 + 3]);

  if (tid == 0) {
    const int64_t sb = static_cast<int64_t>(b) * 6 * T;
    const int64_t off_log = (static_cast<int64_t>(b) * N + sdc_idx) * T;
    float nx, ny, nvx, nvy, nyaw;
    uint8_t nv;
    if (!has_sdc) {
      nx = log_x[off_log + t_next];
      ny = log_y[off_log + t_next];
      nvx = log_vx[off_log + t_next];
      nvy = log_vy[off_log + t_next];
      nyaw = log_yaw[off_log + t_next];
      nv = log_v[off_log + t_next] ? 1u : 0u;
    } else if (dynamics_mode == 0) {
      bicycle_forward_step(
          sdc_buf[sb + 0 * T + t_prev], sdc_buf[sb + 1 * T + t_prev],
          sdc_buf[sb + 2 * T + t_prev], sdc_buf[sb + 3 * T + t_prev],
          sdc_buf[sb + 4 * T + t_prev],
          (sdc_buf[sb + 5 * T + t_prev] != 0.0f) ? 1u : 0u,
          log_v[off_log + t_next] ? 1u : 0u,
          actions[b * 2 + 0], actions[b * 2 + 1],
          dt, max_accel, max_steering, normalize_actions, allow_injection,
          nx, ny, nvx, nvy, nyaw, nv);
    } else {
      // StateDynamics: 5-dim global action [x, y, yaw, vel_x, vel_y]
      const uint8_t cur_v = (sdc_buf[sb + 5 * T + t_prev] != 0.0f) ? 1u : 0u;
      const uint8_t log_v_next = log_v[off_log + t_next] ? 1u : 0u;
      nx = actions[b * 5 + 0];
      ny = actions[b * 5 + 1];
      nyaw = actions[b * 5 + 2];
      nvx = actions[b * 5 + 3];
      nvy = actions[b * 5 + 4];
      nv = cur_v ? 1u : (allow_injection ? log_v_next : 0u);
    }
    sdc_buf[sb + 0 * T + t_next] = nx;
    sdc_buf[sb + 1 * T + t_next] = ny;
    sdc_buf[sb + 2 * T + t_next] = nvx;
    sdc_buf[sb + 3 * T + t_next] = nvy;
    sdc_buf[sb + 4 * T + t_next] = nyaw;
    sdc_buf[sb + 5 * T + t_next] = nv ? 1.0f : 0.0f;
    if (obs_mode == 0) {
      obs_buf[b] = 0.0f;
      win_vals_buf[b] = 0.0f;
      win_valid_buf[b] = 0u;
      win_start_buf[b] = 0;
    } else if (obs_mode == 1) {
      win_vals_buf[b] = 0.0f;
      win_valid_buf[b] = 0u;
      win_start_buf[b] = 0;
    } else {
      obs_buf[b] = 0.0f;
    }
  }
  __syncthreads();

  __shared__ StepMetricsOut s_out;
  if (tid < 128) {
    block128_eval_step_metrics<1>(
        tid, b, t_next, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
        sdc_buf, log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        is_sdc, obj_types, rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route, tl_state, tl_lane_ids,
        reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
        reinterpret_cast<const float2*>(g_dir) + static_cast<int64_t>(b) * P,
        cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
        lc_qm + static_cast<int64_t>(b) * kNumGridCells,
        occ_bits + static_cast<int64_t>(b) * 3 * 32,
        grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
        sdc_idx, has_sdc, sp_long_p, lc_global_qm,
        max_exp_spd[b],
        exp_cum + static_cast<int64_t>(b) * T,
        sp_start_d + static_cast<int64_t>(b) * M_paths,
        sp_end_d + static_cast<int64_t>(b) * M_paths,
        sp_last_valid + static_cast<int64_t>(b) * M_paths,
        reinterpret_cast<const float4*>(sp_chunk_bbox) + static_cast<int64_t>(b) * 2 * M_paths * C_ch,
        true, prev_rl_buf[b], &s_out, allow_injection);
  } else if (obs_mode == 1) {
    block128_extract_vec_obs<2>(
        tid - 128, b, t_next, t0, N, T, P, M_paths, L_pts, C_ch, N_tl,
        sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_lane_ids, tl_valid,
        reinterpret_cast<const float4*>(g_xyzi) + static_cast<int64_t>(b) * P,
        cell_offs + static_cast<int64_t>(b) * 3 * kCellOffStride,
        occ_bits + (static_cast<int64_t>(b) * 3 + 2) * 32,
        reinterpret_cast<const float4*>(sp_chunk_bbox) + (static_cast<int64_t>(b) * 2 + 1) * M_paths * C_ch,
        grid_origin[b * 2 + 0], grid_origin[b * 2 + 1],
        sdc_idx, has_sdc, cfg, obs_buf + static_cast<int64_t>(b) * cfg.obs_dim, allow_injection);
  } else if (obs_mode == 2) {
    block128_extract_state_window(
        tid - 128, b, t_next, t0, N, T, win_steps, sdc_idx, has_sdc,
        sdc_buf, log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        win_vals_buf + static_cast<int64_t>(b) * 7 * N * win_steps,
        win_valid_buf + static_cast<int64_t>(b) * N * win_steps,
        win_start_buf + b, allow_injection);
  }
  __syncthreads();

  if (tid < 32) {
    if (tid == 0) {
      const float new_pmax = fmaxf_nan(prog_max_buf[b], s_out.step_proj);
      prog_max_buf[b] = new_pmax;
      const float total = exp_cum[static_cast<int64_t>(b) * T + (T - 11)];
      s_out.m[13] = (total < 0.5f) ? 1.0f : __fdiv_rn(new_pmax, total);
      prev_rl_buf[b] = s_out.cur_rl_id;

      float tsum = 0.0f;
      #pragma unroll
      for (int m = 0; m < 14; ++m) {
        if (term_mask & (1 << m)) tsum += s_out.m[m];
      }
      const bool nd = (tsum > 0.0f) || (s >= num_steps - 1);
      done_buf[b] = nd ? 1u : 0u;
      steps_buf[b] = s + 1;
      if (out_timestep_buf != nullptr) out_timestep_buf[b] = t0 + (s + 1);
    }
    __syncwarp();
    if (tid < 14) {
      ep_metrics[(static_cast<int64_t>(tid) * B + b) * num_steps + s] = s_out.m[tid];
    }
  }
}

template <typename BufT>
inline bool r15_dims_4d(const BufT& buf, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
  auto d = buf.dimensions();
  return d.size() == 4 && d[0] == d0 && d[1] == d1 && d[2] == d2 && d[3] == d3;
}

ffi::Error VmaxExtInitImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::F32> tl_x, ffi::Buffer<ffi::F32> tl_y,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> exp_cum, ffi::Buffer<ffi::S32> sp_last_valid,
    ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_sdc_buf,
    ffi::ResultBuffer<ffi::F32> out_obs,
    ffi::ResultBuffer<ffi::F32> out_win_vals,
    ffi::ResultBuffer<ffi::PRED> out_win_valid,
    ffi::ResultBuffer<ffi::S32> out_win_start,
    ffi::ResultBuffer<ffi::F32> out_prog_max,
    ffi::ResultBuffer<ffi::S32> out_prev_rl,
    int32_t init_steps, int32_t obs_mode, int32_t win_steps,
    int32_t past_steps, int32_t num_closest_obj, int32_t rg_top_k,
    int32_t num_closest_tl, int32_t num_target_pts, int32_t points_gap, float max_meters,
    int64_t obj_feat_packed, int32_t rg_feat_packed, int32_t tl_feat_packed, int32_t has_path_target,
    int32_t obj_feat_dim, int32_t rg_feat_dim, int32_t tl_feat_dim, int32_t obs_dim) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3) {
    return ffi::Error::InvalidArgument("vmax_ext_init_cuda: invalid tensor ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  ObsConfig cfg{past_steps, num_closest_obj, rg_top_k, num_closest_tl, num_target_pts,
                points_gap, max_meters, obj_feat_packed, rg_feat_packed, tl_feat_packed,
                has_path_target, obj_feat_dim, rg_feat_dim, tl_feat_dim, obs_dim};
  if (B < 0 || init_steps != 11 || obs_mode < 0 || obs_mode > 2 ||
      N <= 0 || T < 11 || T > 128 || P <= 0 || M_paths <= 0 || M_paths > 128 ||
      L_pts <= 0 || N_tl <= 0 || rgd[0] != B || spd[0] != B || tld[0] != B || tld[2] != T) {
    return ffi::Error::InvalidArgument("vmax_ext_init_cuda: invalid tensor dims or attrs");
  }
  if (obs_mode == 1) {
    if (N > 256 || N_tl > 256 || !r15_validate_obs_config(cfg, N, P, L_pts, N_tl, init_steps)) {
      return ffi::Error::InvalidArgument("vmax_ext_init_cuda: invalid vec obs config");
    }
  } else if (obs_mode == 2) {
    if (win_steps < 1 || win_steps > T) {
      return ffi::Error::InvalidArgument("vmax_ext_init_cuda: invalid win_steps");
    }
  }
  const int32_t exp_obs_dim = (obs_mode == 1) ? obs_dim : 1;
  const int32_t exp_wn = (obs_mode == 2) ? N : 1;
  const int32_t exp_wh = (obs_mode == 2) ? win_steps : 1;
  const int32_t exp_wc = (obs_mode == 2) ? 7 : 1;
  if (!r15_dims_3d(log_y, B, N, T) || !r15_dims_3d(log_vx, B, N, T) || !r15_dims_3d(log_vy, B, N, T) ||
      !r15_dims_3d(log_yaw, B, N, T) || !r15_dims_3d(log_l, B, N, T) || !r15_dims_3d(log_w, B, N, T) ||
      !r15_dims_3d(log_v, B, N, T) || !r15_dims_2d(obj_types, B, N) ||
      !r15_dims_2d(rg_y, B, P) || !r15_dims_2d(rg_dx, B, P) || !r15_dims_2d(rg_dy, B, P) ||
      !r15_dims_2d(rg_ids, B, P) || !r15_dims_2d(rg_types, B, P) || !r15_dims_2d(rg_valid, B, P) ||
      !r15_dims_3d(sp_y, B, M_paths, L_pts) || !r15_dims_3d(sp_ids, B, M_paths, L_pts) ||
      !r15_dims_3d(sp_valid, B, M_paths, L_pts) || !r15_dims_2d(sp_on_route, B, M_paths) ||
      !r15_dims_3d(tl_x, B, N_tl, T) || !r15_dims_3d(tl_y, B, N_tl, T) ||
      !r15_dims_3d(tl_ids, B, N_tl, T) || !r15_dims_3d(tl_valid, B, N_tl, T) ||
      !r15_dims_3d(g_xyzi, B, P, 4) || !r15_dims_3d(cell_offs, B, 3, kCellOffStride) ||
      !r15_dims_3d(occ_bits, B, 3, 32) || !r15_dims_2d(grid_origin, B, 2) ||
      !r15_dims_2d(sdc_info, B, 4) || !r15_dims_2d(exp_cum, B, T) ||
      !r15_dims_2d(sp_last_valid, B, M_paths) || !r15_dims_5d(sp_chunk_bbox, B, 2, M_paths, C_ch, 4) ||
      !r15_dims_3d(*out_sdc_buf, B, 6, T) || !r15_dims_2d(*out_obs, B, exp_obs_dim) ||
      !r15_dims_4d(*out_win_vals, B, exp_wc, exp_wn, exp_wh) ||
      !r15_dims_3d(*out_win_valid, B, exp_wn, exp_wh) ||
      !r15_dims_1d(*out_win_start, B) ||
      !r15_dims_1d(*out_prog_max, B) || !r15_dims_1d(*out_prev_rl, B)) {
    return ffi::Error::InvalidArgument("vmax_ext_init_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  vmax_ext_init_kernel<<<B, 128, 0, stream>>>(
      log_x.typed_data(), log_y.typed_data(), log_vx.typed_data(), log_vy.typed_data(),
      log_yaw.typed_data(), log_l.typed_data(), log_w.typed_data(),
      reinterpret_cast<const uint8_t*>(log_v.typed_data()), obj_types.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_x.typed_data(), tl_y.typed_data(), tl_state.typed_data(), tl_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(tl_valid.typed_data()),
      g_xyzi.typed_data(), cell_offs.typed_data(), occ_bits.typed_data(), grid_origin.typed_data(),
      sdc_info.typed_data(), exp_cum.typed_data(), sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
      out_sdc_buf->typed_data(), out_obs->typed_data(), out_win_vals->typed_data(),
      reinterpret_cast<uint8_t*>(out_win_valid->typed_data()), out_win_start->typed_data(),
      out_prog_max->typed_data(), out_prev_rl->typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, init_steps, obs_mode, win_steps, cfg);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

ffi::Error VmaxExtStepImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F32> in_sdc_buf,
    ffi::Buffer<ffi::F32> in_obs_buf,
    ffi::Buffer<ffi::F32> in_win_vals_buf,
    ffi::Buffer<ffi::PRED> in_win_valid_buf,
    ffi::Buffer<ffi::S32> in_win_start_buf,
    ffi::Buffer<ffi::PRED> in_done_buf,
    ffi::Buffer<ffi::S32> in_steps_buf,
    ffi::Buffer<ffi::F32> in_prog_max_buf,
    ffi::Buffer<ffi::S32> in_prev_rl_buf,
    ffi::Buffer<ffi::F32> in_ep_metrics,
    ffi::Buffer<ffi::F32> actions,
    ffi::Buffer<ffi::S32> step_s_buf,
    ffi::Buffer<ffi::F32> log_x, ffi::Buffer<ffi::F32> log_y, ffi::Buffer<ffi::F32> log_z,
    ffi::Buffer<ffi::F32> log_vx, ffi::Buffer<ffi::F32> log_vy, ffi::Buffer<ffi::F32> log_yaw,
    ffi::Buffer<ffi::F32> log_l, ffi::Buffer<ffi::F32> log_w, ffi::Buffer<ffi::PRED> log_v,
    ffi::Buffer<ffi::PRED> is_sdc, ffi::Buffer<ffi::S32> obj_types,
    ffi::Buffer<ffi::F32> rg_x, ffi::Buffer<ffi::F32> rg_y,
    ffi::Buffer<ffi::F32> rg_dx, ffi::Buffer<ffi::F32> rg_dy,
    ffi::Buffer<ffi::S32> rg_ids, ffi::Buffer<ffi::S32> rg_types, ffi::Buffer<ffi::PRED> rg_valid,
    ffi::Buffer<ffi::F32> sp_x, ffi::Buffer<ffi::F32> sp_y, ffi::Buffer<ffi::F32> sp_arc,
    ffi::Buffer<ffi::S32> sp_ids, ffi::Buffer<ffi::PRED> sp_valid, ffi::Buffer<ffi::PRED> sp_on_route,
    ffi::Buffer<ffi::F32> tl_x, ffi::Buffer<ffi::F32> tl_y,
    ffi::Buffer<ffi::S32> tl_state, ffi::Buffer<ffi::S32> tl_lane_ids, ffi::Buffer<ffi::PRED> tl_valid,
    ffi::Buffer<ffi::F32> g_xyzi, ffi::Buffer<ffi::F32> g_dir,
    ffi::Buffer<ffi::S32> cell_offs, ffi::Buffer<ffi::U8> lc_qm, ffi::Buffer<ffi::U32> occ_bits,
    ffi::Buffer<ffi::F32> grid_origin, ffi::Buffer<ffi::S32> sdc_info,
    ffi::Buffer<ffi::F32> max_exp_spd, ffi::Buffer<ffi::F32> exp_cum,
    ffi::Buffer<ffi::F32> sp_start_d, ffi::Buffer<ffi::F32> sp_end_d,
    ffi::Buffer<ffi::S32> sp_last_valid, ffi::Buffer<ffi::F32> sp_chunk_bbox,
    ffi::ResultBuffer<ffi::F32> out_sdc_buf,
    ffi::ResultBuffer<ffi::F32> out_obs_buf,
    ffi::ResultBuffer<ffi::F32> out_win_vals_buf,
    ffi::ResultBuffer<ffi::PRED> out_win_valid_buf,
    ffi::ResultBuffer<ffi::S32> out_win_start_buf,
    ffi::ResultBuffer<ffi::PRED> out_done_buf,
    ffi::ResultBuffer<ffi::S32> out_steps_buf,
    ffi::ResultBuffer<ffi::F32> out_prog_max_buf,
    ffi::ResultBuffer<ffi::S32> out_prev_rl_buf,
    ffi::ResultBuffer<ffi::F32> out_ep_metrics,
    int32_t init_steps, int32_t num_steps, int32_t dynamics_mode, int32_t obs_mode, int32_t win_steps,
    float dt, float max_accel, float max_steering,
    int32_t normalize_actions, int32_t allow_injection, int32_t term_mask,
    int32_t past_steps, int32_t num_closest_obj, int32_t rg_top_k,
    int32_t num_closest_tl, int32_t num_target_pts, int32_t points_gap, float max_meters,
    int64_t obj_feat_packed, int32_t rg_feat_packed, int32_t tl_feat_packed, int32_t has_path_target,
    int32_t obj_feat_dim, int32_t rg_feat_dim, int32_t tl_feat_dim, int32_t obs_dim) {
  auto ld = log_x.dimensions();
  auto rgd = rg_x.dimensions();
  auto spd = sp_x.dimensions();
  auto tld = tl_state.dimensions();
  if (ld.size() != 3 || rgd.size() != 2 || spd.size() != 3 || tld.size() != 3) {
    return ffi::Error::InvalidArgument("vmax_ext_step_cuda: invalid tensor ranks");
  }
  const int32_t B = static_cast<int32_t>(ld[0]);
  const int32_t N = static_cast<int32_t>(ld[1]);
  const int32_t T = static_cast<int32_t>(ld[2]);
  const int32_t P = static_cast<int32_t>(rgd[1]);
  const int32_t M_paths = static_cast<int32_t>(spd[1]);
  const int32_t L_pts = static_cast<int32_t>(spd[2]);
  const int32_t C_ch = (L_pts + 31) >> 5;
  const int32_t N_tl = static_cast<int32_t>(tld[1]);
  ObsConfig cfg{past_steps, num_closest_obj, rg_top_k, num_closest_tl, num_target_pts,
                points_gap, max_meters, obj_feat_packed, rg_feat_packed, tl_feat_packed,
                has_path_target, obj_feat_dim, rg_feat_dim, tl_feat_dim, obs_dim};
  if (B < 0 || init_steps != 11 || (dynamics_mode != 0 && dynamics_mode != 1) ||
      obs_mode < 0 || obs_mode > 2 || N <= 0 || T < 12 || T > 128 || P <= 0 ||
      M_paths <= 0 || M_paths > 128 || L_pts <= 0 || N_tl <= 0 ||
      num_steps <= 0 || init_steps + num_steps > T || !isfinite(dt) || !(dt > 0.0f) ||
      rgd[0] != B || spd[0] != B || tld[0] != B || tld[2] != T) {
    return ffi::Error::InvalidArgument("vmax_ext_step_cuda: invalid tensor dims or attrs");
  }
  if (obs_mode == 1) {
    if (N > 256 || N_tl > 256 || !r15_validate_obs_config(cfg, N, P, L_pts, N_tl, init_steps)) {
      return ffi::Error::InvalidArgument("vmax_ext_step_cuda: invalid vec obs config");
    }
  } else if (obs_mode == 2) {
    if (win_steps < 1 || win_steps > T) {
      return ffi::Error::InvalidArgument("vmax_ext_step_cuda: invalid win_steps");
    }
  }
  const int32_t exp_act_dim = (dynamics_mode == 0) ? 2 : 5;
  const int32_t exp_obs_dim = (obs_mode == 1) ? obs_dim : 1;
  const int32_t exp_wn = (obs_mode == 2) ? N : 1;
  const int32_t exp_wh = (obs_mode == 2) ? win_steps : 1;
  const int32_t exp_wc = (obs_mode == 2) ? 7 : 1;
  if (!r15_dims_3d(in_sdc_buf, B, 6, T) || !r15_dims_3d(*out_sdc_buf, B, 6, T) ||
      !r15_dims_2d(in_obs_buf, B, exp_obs_dim) || !r15_dims_2d(*out_obs_buf, B, exp_obs_dim) ||
      !r15_dims_4d(in_win_vals_buf, B, exp_wc, exp_wn, exp_wh) ||
      !r15_dims_4d(*out_win_vals_buf, B, exp_wc, exp_wn, exp_wh) ||
      !r15_dims_3d(in_win_valid_buf, B, exp_wn, exp_wh) ||
      !r15_dims_3d(*out_win_valid_buf, B, exp_wn, exp_wh) ||
      !r15_dims_1d(in_win_start_buf, B) || !r15_dims_1d(*out_win_start_buf, B) ||
      !r15_dims_1d(in_done_buf, B) || !r15_dims_1d(*out_done_buf, B) ||
      !r15_dims_1d(in_steps_buf, B) || !r15_dims_1d(*out_steps_buf, B) ||
      !r15_dims_1d(in_prog_max_buf, B) || !r15_dims_1d(*out_prog_max_buf, B) ||
      !r15_dims_1d(in_prev_rl_buf, B) || !r15_dims_1d(*out_prev_rl_buf, B) ||
      !r15_dims_3d(in_ep_metrics, 14, B, num_steps) || !r15_dims_3d(*out_ep_metrics, 14, B, num_steps) ||
      !r15_dims_2d(actions, B, exp_act_dim) || step_s_buf.element_count() != 1 ||
      !r15_dims_3d(log_y, B, N, T) || !r15_dims_3d(log_z, B, N, T) ||
      !r15_dims_3d(log_vx, B, N, T) || !r15_dims_3d(log_vy, B, N, T) || !r15_dims_3d(log_yaw, B, N, T) ||
      !r15_dims_3d(log_l, B, N, T) || !r15_dims_3d(log_w, B, N, T) || !r15_dims_3d(log_v, B, N, T) ||
      !r15_dims_2d(is_sdc, B, N) || !r15_dims_2d(obj_types, B, N) ||
      !r15_dims_2d(rg_y, B, P) || !r15_dims_2d(rg_dx, B, P) || !r15_dims_2d(rg_dy, B, P) ||
      !r15_dims_2d(rg_ids, B, P) || !r15_dims_2d(rg_types, B, P) || !r15_dims_2d(rg_valid, B, P) ||
      !r15_dims_3d(sp_y, B, M_paths, L_pts) || !r15_dims_3d(sp_arc, B, M_paths, L_pts) ||
      !r15_dims_3d(sp_ids, B, M_paths, L_pts) || !r15_dims_3d(sp_valid, B, M_paths, L_pts) ||
      !r15_dims_2d(sp_on_route, B, M_paths) ||
      !r15_dims_3d(tl_x, B, N_tl, T) || !r15_dims_3d(tl_y, B, N_tl, T) ||
      !r15_dims_3d(tl_lane_ids, B, N_tl, T) || !r15_dims_3d(tl_valid, B, N_tl, T) ||
      !r15_dims_3d(g_xyzi, B, P, 4) || !r15_dims_3d(g_dir, B, P, 2) ||
      !r15_dims_3d(cell_offs, B, 3, kCellOffStride) || !r15_dims_2d(lc_qm, B, kNumGridCells) ||
      !r15_dims_3d(occ_bits, B, 3, 32) || !r15_dims_2d(grid_origin, B, 2) ||
      !r15_dims_2d(sdc_info, B, 4) || !r15_dims_1d(max_exp_spd, B) ||
      !r15_dims_2d(exp_cum, B, T) || !r15_dims_2d(sp_start_d, B, M_paths) ||
      !r15_dims_2d(sp_end_d, B, M_paths) || !r15_dims_2d(sp_last_valid, B, M_paths) ||
      !r15_dims_5d(sp_chunk_bbox, B, 2, M_paths, C_ch, 4)) {
    return ffi::Error::InvalidArgument("vmax_ext_step_cuda: buffer shape mismatch");
  }
  if (B == 0) return ffi::Error::Success();
  auto ensure_alias = [&](const void* src, void* dst, size_t nbytes) -> cudaError_t {
    if (src != dst) return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
    return cudaSuccess;
  };
  if (ensure_alias(in_sdc_buf.typed_data(), out_sdc_buf->typed_data(), in_sdc_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_prog_max_buf.typed_data(), out_prog_max_buf->typed_data(), in_prog_max_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_prev_rl_buf.typed_data(), out_prev_rl_buf->typed_data(), in_prev_rl_buf.size_bytes()) != cudaSuccess ||
      ensure_alias(in_ep_metrics.typed_data(), out_ep_metrics->typed_data(), in_ep_metrics.size_bytes()) != cudaSuccess) {
    return ffi::Error::Internal("vmax_ext_step_cuda: cudaMemcpyAsync failed");
  }
  vmax_ext_step_kernel<<<B, 256, 0, stream>>>(
      out_sdc_buf->typed_data(),
      in_obs_buf.typed_data(),
      in_win_vals_buf.typed_data(),
      reinterpret_cast<const uint8_t*>(in_win_valid_buf.typed_data()),
      in_win_start_buf.typed_data(),
      reinterpret_cast<const uint8_t*>(in_done_buf.typed_data()),
      in_steps_buf.typed_data(),
      out_obs_buf->typed_data(),
      out_win_vals_buf->typed_data(),
      reinterpret_cast<uint8_t*>(out_win_valid_buf->typed_data()),
      out_win_start_buf->typed_data(),
      reinterpret_cast<uint8_t*>(out_done_buf->typed_data()),
      out_steps_buf->typed_data(),
      nullptr,
      out_prog_max_buf->typed_data(), out_prev_rl_buf->typed_data(), out_ep_metrics->typed_data(),
      actions.typed_data(), step_s_buf.typed_data(), 0,
      log_x.typed_data(), log_y.typed_data(), log_z.typed_data(),
      log_vx.typed_data(), log_vy.typed_data(), log_yaw.typed_data(),
      log_l.typed_data(), log_w.typed_data(), reinterpret_cast<const uint8_t*>(log_v.typed_data()),
      reinterpret_cast<const uint8_t*>(is_sdc.typed_data()), obj_types.typed_data(),
      rg_x.typed_data(), rg_y.typed_data(), rg_dx.typed_data(), rg_dy.typed_data(),
      rg_ids.typed_data(), rg_types.typed_data(), reinterpret_cast<const uint8_t*>(rg_valid.typed_data()),
      sp_x.typed_data(), sp_y.typed_data(), sp_arc.typed_data(), sp_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(sp_valid.typed_data()),
      reinterpret_cast<const uint8_t*>(sp_on_route.typed_data()),
      tl_x.typed_data(), tl_y.typed_data(), tl_state.typed_data(), tl_lane_ids.typed_data(),
      reinterpret_cast<const uint8_t*>(tl_valid.typed_data()),
      g_xyzi.typed_data(), g_dir.typed_data(), cell_offs.typed_data(), lc_qm.typed_data(),
      occ_bits.typed_data(), grid_origin.typed_data(), sdc_info.typed_data(), max_exp_spd.typed_data(),
      exp_cum.typed_data(), sp_start_d.typed_data(), sp_end_d.typed_data(),
      sp_last_valid.typed_data(), sp_chunk_bbox.typed_data(),
      B, N, T, P, M_paths, L_pts, C_ch, N_tl, init_steps, num_steps, dynamics_mode, obs_mode, win_steps,
      dt, max_accel, max_steering, normalize_actions, allow_injection, term_mask, cfg);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(err));
  return ffi::Error::Success();
}

// ============================================================================
// 12. Direct C-ABI External Step Launcher (zero JAX dispatch / zero DLPack!)
//     Launches vmax_ext_step_kernel directly on PyTorch's active CUDA stream.
// ============================================================================

struct VmaxExtStepDirectArgs {
  void* stream_ptr;
  float* sdc_buf;
  const float* in_obs_buf;
  const float* in_win_vals_buf;
  const uint8_t* in_win_valid_buf;
  const int32_t* in_win_start_buf;
  const uint8_t* in_done_buf;
  const int32_t* in_steps_buf;
  float* out_obs_buf;
  float* out_win_vals_buf;
  uint8_t* out_win_valid_buf;
  int32_t* out_win_start_buf;
  uint8_t* out_done_buf;
  int32_t* out_steps_buf;
  int32_t* out_timestep_buf;
  float* prog_max_buf;
  int32_t* prev_rl_buf;
  float* ep_metrics;
  const float* actions;
  const float* log_x;
  const float* log_y;
  const float* log_z;
  const float* log_vx;
  const float* log_vy;
  const float* log_yaw;
  const float* log_l;
  const float* log_w;
  const uint8_t* log_v;
  const uint8_t* is_sdc;
  const int32_t* obj_types;
  const float* rg_x;
  const float* rg_y;
  const float* rg_dx;
  const float* rg_dy;
  const int32_t* rg_ids;
  const int32_t* rg_types;
  const uint8_t* rg_valid;
  const float* sp_x;
  const float* sp_y;
  const float* sp_arc;
  const int32_t* sp_ids;
  const uint8_t* sp_valid;
  const uint8_t* sp_on_route;
  const float* tl_x;
  const float* tl_y;
  const int32_t* tl_state;
  const int32_t* tl_lane_ids;
  const uint8_t* tl_valid;
  const float* g_xyzi;
  const float* g_dir;
  const int32_t* cell_offs;
  const uint8_t* lc_qm;
  const uint32_t* occ_bits;
  const float* grid_origin;
  const int32_t* sdc_info;
  const float* max_exp_spd;
  const float* exp_cum;
  const float* sp_start_d;
  const float* sp_end_d;
  const int32_t* sp_last_valid;
  const float* sp_chunk_bbox;
  int64_t obj_feat_packed;
  int32_t device_id;
  int32_t step_s_val;
  int32_t B;
  int32_t N;
  int32_t T;
  int32_t P;
  int32_t M_paths;
  int32_t L_pts;
  int32_t C_ch;
  int32_t N_tl;
  int32_t init_steps;
  int32_t num_steps;
  int32_t dynamics_mode;
  int32_t obs_mode;
  int32_t win_steps;
  float dt;
  float max_accel;
  float max_steering;
  int32_t normalize_actions;
  int32_t allow_injection;
  int32_t term_mask;
  int32_t past_steps;
  int32_t num_closest_obj;
  int32_t rg_top_k;
  int32_t num_closest_tl;
  int32_t num_target_pts;
  int32_t points_gap;
  float max_meters;
  int32_t rg_feat_packed;
  int32_t tl_feat_packed;
  int32_t has_path_target;
  int32_t obj_feat_dim;
  int32_t rg_feat_dim;
  int32_t tl_feat_dim;
  int32_t obs_dim;
};

int32_t VmaxDirectStreamSyncImpl(int32_t device_id, void* stream_ptr) {
  int prev_dev = -1;
  cudaError_t err = cudaGetDevice(&prev_dev);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  if (prev_dev != device_id) {
    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  err = cudaStreamSynchronize(st);
  if (prev_dev != device_id) (void)cudaSetDevice(prev_dev);
  return static_cast<int32_t>(err);
}

int32_t VmaxExtStepDirectImpl(const void* raw_args) {
  const auto* a = static_cast<const VmaxExtStepDirectArgs*>(raw_args);
  if (a == nullptr) return -1;
  ObsConfig cfg{a->past_steps, a->num_closest_obj, a->rg_top_k, a->num_closest_tl, a->num_target_pts,
                a->points_gap, a->max_meters, a->obj_feat_packed, a->rg_feat_packed, a->tl_feat_packed,
                a->has_path_target, a->obj_feat_dim, a->rg_feat_dim, a->tl_feat_dim, a->obs_dim};
  if (a->B < 0 || a->init_steps != 11 || (a->dynamics_mode != 0 && a->dynamics_mode != 1) ||
      a->obs_mode < 0 || a->obs_mode > 2 || a->N <= 0 || a->T < 12 || a->T > 128 || a->P <= 0 ||
      a->M_paths <= 0 || a->M_paths > 128 || a->L_pts <= 0 || a->N_tl <= 0 ||
      a->num_steps <= 0 || a->init_steps + a->num_steps > a->T || !isfinite(a->dt) || !(a->dt > 0.0f) ||
      a->C_ch != ((a->L_pts + 31) >> 5)) {
    return -1;
  }
  if (a->obs_mode == 1) {
    if (a->N > 256 || a->N_tl > 256 || !r15_validate_obs_config(cfg, a->N, a->P, a->L_pts, a->N_tl, a->init_steps)) {
      return -2;
    }
  } else if (a->obs_mode == 2) {
    if (a->win_steps < 1 || a->win_steps > a->T) return -3;
  }
  if (a->B == 0) return 0;
  if (a->sdc_buf == nullptr || a->in_obs_buf == nullptr || a->in_win_vals_buf == nullptr ||
      a->in_win_valid_buf == nullptr || a->in_win_start_buf == nullptr ||
      a->in_done_buf == nullptr || a->in_steps_buf == nullptr ||
      a->out_obs_buf == nullptr || a->out_win_vals_buf == nullptr ||
      a->out_win_valid_buf == nullptr || a->out_win_start_buf == nullptr ||
      a->out_done_buf == nullptr || a->out_steps_buf == nullptr || a->out_timestep_buf == nullptr ||
      a->prog_max_buf == nullptr || a->prev_rl_buf == nullptr || a->ep_metrics == nullptr ||
      a->actions == nullptr) {
    return -4;
  }
  int prev_dev = -1;
  cudaError_t err = cudaGetDevice(&prev_dev);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  if (prev_dev != a->device_id) {
    err = cudaSetDevice(a->device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(a->stream_ptr);
  vmax_ext_step_kernel<<<a->B, 256, 0, stream>>>(
      a->sdc_buf,
      a->in_obs_buf, a->in_win_vals_buf, a->in_win_valid_buf, a->in_win_start_buf,
      a->in_done_buf, a->in_steps_buf,
      a->out_obs_buf, a->out_win_vals_buf, a->out_win_valid_buf, a->out_win_start_buf,
      a->out_done_buf, a->out_steps_buf, a->out_timestep_buf,
      a->prog_max_buf, a->prev_rl_buf, a->ep_metrics,
      a->actions, nullptr, a->step_s_val,
      a->log_x, a->log_y, a->log_z, a->log_vx, a->log_vy, a->log_yaw, a->log_l, a->log_w, a->log_v,
      a->is_sdc, a->obj_types,
      a->rg_x, a->rg_y, a->rg_dx, a->rg_dy, a->rg_ids, a->rg_types, a->rg_valid,
      a->sp_x, a->sp_y, a->sp_arc, a->sp_ids, a->sp_valid, a->sp_on_route,
      a->tl_x, a->tl_y, a->tl_state, a->tl_lane_ids, a->tl_valid,
      a->g_xyzi, a->g_dir, a->cell_offs, a->lc_qm, a->occ_bits,
      a->grid_origin, a->sdc_info, a->max_exp_spd, a->exp_cum,
      a->sp_start_d, a->sp_end_d, a->sp_last_valid, a->sp_chunk_bbox,
      a->B, a->N, a->T, a->P, a->M_paths, a->L_pts, a->C_ch, a->N_tl,
      a->init_steps, a->num_steps, a->dynamics_mode, a->obs_mode, a->win_steps,
      a->dt, a->max_accel, a->max_steering,
      a->normalize_actions, a->allow_injection, a->term_mask, cfg);
  err = cudaGetLastError();
  if (prev_dev != a->device_id) (void)cudaSetDevice(prev_dev);
  return static_cast<int32_t>(err);
}
