#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <vector>

namespace {

template <typename scalar_t>
__device__ __forceinline__ scalar_t warp_reduce_sum(scalar_t v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

// ---------------------------------------------------------------------------
// 1. Forward: tensors[N, C, M] + out[N, D_spin]
//    4 warps per block; 1 warp per (n, c) pair.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void spin_couple_fwd_kernel(
    const scalar_t* __restrict__ density,     // [N, C, G * P]
    const scalar_t* __restrict__ phi,         // [N, P]
    const scalar_t* __restrict__ weights,     // [num_paths, C]
    const scalar_t* __restrict__ center_mix,  // [num_cw, C]
    const int32_t* __restrict__ out_ptr,      // [M + 1]
    const int32_t* __restrict__ out_geom,     // [K]
    const int32_t* __restrict__ out_spin,     // [K]
    const int32_t* __restrict__ out_path,     // [K]
    const int32_t* __restrict__ out_nbr,      // [K]
    const scalar_t* __restrict__ out_coup,    // [K]
    const int32_t* __restrict__ cout_ptr,     // [M + 1]
    const int32_t* __restrict__ cout_spin,    // [Kc]
    const int32_t* __restrict__ cout_cw,      // [Kc]
    const int32_t* __restrict__ sec_offset,   // [S]
    const int32_t* __restrict__ sec_width,    // [S]
    const int32_t* __restrict__ sec_col,      // [S]
    const int32_t* __restrict__ sec_scol,     // [S]
    const int32_t* __restrict__ local_spin,   // [L]
    scalar_t* __restrict__ tensors,           // [N, C, M]
    scalar_t* __restrict__ out,               // [N, D_spin]
    int64_t N, int C, int G, int P, int M, int S, int L, int D_spin,
    bool use_smem) {
  extern __shared__ unsigned char smem_raw[];
  scalar_t* smem_all = reinterpret_cast<scalar_t*>(smem_raw);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t nc = int64_t(blockIdx.x) * (blockDim.x >> 5) + warp_id;
  if (nc >= N * C) return;
  const int64_t n = nc / C;
  const int c = int(nc - n * C);
  const int GP = G * P;
  const scalar_t* dens_nc = density + nc * GP;
  const scalar_t* phi_n = phi + n * P;
  scalar_t* tens_nc = tensors + nc * M;
  scalar_t* smem_t = use_smem ? (smem_all + warp_id * M) : nullptr;

  for (int m = lane; m < M; m += 32) {
    scalar_t acc = scalar_t(0);
    const int t0 = out_ptr[m];
    const int t1 = out_ptr[m + 1];
    for (int t = t0; t < t1; ++t) {
      const int g = out_geom[t];
      const int sp = out_spin[t];
      const int pid = out_path[t];
      const scalar_t base = out_nbr[t]
                                ? dens_nc[g * P + sp]
                                : (dens_nc[g * P] * phi_n[sp]);
      acc += base * out_coup[t] * __ldg(&weights[pid * C + c]);
    }
    const int k0 = cout_ptr[m];
    const int k1 = cout_ptr[m + 1];
    for (int k = k0; k < k1; ++k) {
      acc += phi_n[cout_spin[k]] * __ldg(&center_mix[cout_cw[k] * C + c]);
    }
    tens_nc[m] = acc;
    if (use_smem) smem_t[m] = acc;
  }
  __syncwarp();

  const scalar_t* src_t = use_smem ? smem_t : tens_nc;
  scalar_t* out_n = out + n * D_spin;
  for (int s = lane; s < S; s += 32) {
    const int off = sec_offset[s];
    const int w = sec_width[s];
    const int col = sec_col[s];
    const int scol = sec_scol[s];
    scalar_t sq = scalar_t(0);
    for (int j = 0; j < w; ++j) {
      const scalar_t v = src_t[off + j];
      sq += v * v;
    }
    out_n[col + c] = sq / scalar_t(w);
    if (scol >= 0) {
      out_n[scol + c] = src_t[off];
    }
  }
  if (c == 0) {
    for (int l = lane; l < L; l += 32) {
      out_n[l] = phi_n[local_spin[l]];
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Shared helper: compute gt[N, C, M]
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void spin_couple_gt_kernel(
    const scalar_t* __restrict__ fp,
    const scalar_t* __restrict__ tensors,
    const scalar_t* __restrict__ grad_tensors,
    const int32_t* __restrict__ comp_width,
    const int32_t* __restrict__ comp_col,
    const int32_t* __restrict__ comp_scol,
    scalar_t* __restrict__ gt,
    int64_t N, int C, int M, int D_spin, bool has_gt_extra) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = N * C * M;
  if (idx >= total) return;
  const int m = int(idx % M);
  const int64_t nc = idx / M;
  const int c = int(nc % C);
  const int64_t n = nc / C;
  const scalar_t* fp_n = fp + n * D_spin;
  scalar_t val = tensors[idx] * (scalar_t(2.0) / scalar_t(comp_width[m])) *
                 fp_n[comp_col[m] + c];
  const int scol = comp_scol[m];
  if (scol >= 0) {
    val += fp_n[scol + c];
  }
  if (has_gt_extra) {
    val += grad_tensors[idx];
  }
  gt[idx] = val;
}

// ---------------------------------------------------------------------------
// 3. Shared helper: gt -> gd[N, C, G, P] (zero atomics, CSR by gp)
//    Grid = (n_tiles, C), Block = 128 (4 warps):
//    Caches weights[:, c] ONCE per block and gt/phi per warp in shared memory!
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void spin_couple_gd_warp_kernel(
    const scalar_t* __restrict__ gt,        // [N, C, M]
    const scalar_t* __restrict__ phi,       // [N, P]
    const scalar_t* __restrict__ weights,   // [num_paths, C]
    const int32_t* __restrict__ gp_ptr,     // [G * P + 1]
    const int32_t* __restrict__ gp_out,     // [K]
    const int32_t* __restrict__ gp_spin,    // [K]
    const int32_t* __restrict__ gp_path,    // [K]
    const int32_t* __restrict__ gp_nbr,     // [K]
    const scalar_t* __restrict__ gp_coup,   // [K]
    scalar_t* __restrict__ gd,              // [N, C, G * P]
    int64_t N, int C, int GP, int P, int M, int num_paths,
    bool use_gt_smem, bool use_w_smem, bool use_phi_smem) {
  extern __shared__ unsigned char smem_raw[];
  constexpr int kWarps = 4;
  scalar_t* ptr = reinterpret_cast<scalar_t*>(smem_raw);
  scalar_t* s_w = ptr;
  if (use_w_smem) ptr += num_paths;
  scalar_t* s_gt_all = ptr;
  if (use_gt_smem) ptr += kWarps * M;
  scalar_t* s_phi_all = ptr;

  const int c = int(blockIdx.y);
  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;

  if (use_w_smem) {
    for (int pid = int(threadIdx.x); pid < num_paths; pid += int(blockDim.x)) {
      s_w[pid] = weights[pid * C + c];
    }
    __syncthreads();
  }

  const int64_t stride_n = int64_t(gridDim.x) * kWarps;
  for (int64_t n = int64_t(blockIdx.x) * kWarps + warp_id; n < N; n += stride_n) {
    const int64_t nc = n * C + c;
    const scalar_t* gt_src = gt + nc * M;
    const scalar_t* phi_src = phi + n * P;
    const scalar_t* gt_use = gt_src;
    const scalar_t* phi_use = phi_src;
    if (use_gt_smem) {
      scalar_t* s_gt = s_gt_all + warp_id * M;
      for (int m = lane; m < M; m += 32) s_gt[m] = gt_src[m];
      gt_use = s_gt;
    }
    if (use_phi_smem) {
      scalar_t* s_phi = s_phi_all + warp_id * P;
      for (int p = lane; p < P; p += 32) s_phi[p] = phi_src[p];
      phi_use = s_phi;
    }
    if (use_gt_smem || use_phi_smem) __syncwarp();

    scalar_t* gd_nc = gd + nc * GP;
    for (int gp = lane; gp < GP; gp += 32) {
      scalar_t acc = scalar_t(0);
      const int t0 = __ldg(&gp_ptr[gp]);
      const int t1 = __ldg(&gp_ptr[gp + 1]);
      for (int t = t0; t < t1; ++t) {
        const int pid = __ldg(&gp_path[t]);
        const scalar_t wv = use_w_smem ? s_w[pid] : __ldg(&weights[pid * C + c]);
        const scalar_t term = gt_use[__ldg(&gp_out[t])] * __ldg(&gp_coup[t]) * wv;
        acc += __ldg(&gp_nbr[t]) ? term : (term * phi_use[__ldg(&gp_spin[t])]);
      }
      gd_nc[gp] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Shared helper: gp[N, P]
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void spin_couple_gp_kernel(
    const scalar_t* __restrict__ fp,
    const scalar_t* __restrict__ gt,
    const scalar_t* __restrict__ density,
    const scalar_t* __restrict__ weights,
    const scalar_t* __restrict__ center_mix,
    const int32_t* __restrict__ sp_ptr,
    const int32_t* __restrict__ sp_geom,
    const int32_t* __restrict__ sp_out,
    const int32_t* __restrict__ sp_path,
    const scalar_t* __restrict__ sp_coup,
    const int32_t* __restrict__ csp_ptr,
    const int32_t* __restrict__ csp_out,
    const int32_t* __restrict__ csp_cw,
    const int32_t* __restrict__ spin_local_idx,
    scalar_t* __restrict__ gp,
    int64_t N, int C, int G, int P, int M, int D_spin) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = N * P;
  if (idx >= total) return;
  const int p = int(idx % P);
  const int64_t n = idx / P;
  scalar_t acc = scalar_t(0);
  const int loc = spin_local_idx[p];
  if (loc >= 0) {
    acc += fp[n * D_spin + loc];
  }
  const int GP = G * P;
  const int t0 = sp_ptr[p];
  const int t1 = sp_ptr[p + 1];
  for (int t = t0; t < t1; ++t) {
    const int g = sp_geom[t];
    const int m = sp_out[t];
    const int pid = sp_path[t];
    const scalar_t cp = sp_coup[t];
    for (int c = 0; c < C; ++c) {
      const int64_t nc = n * C + c;
      acc += gt[nc * M + m] * cp * __ldg(&weights[pid * C + c]) * density[nc * GP + g * P];
    }
  }
  const int k0 = csp_ptr[p];
  const int k1 = csp_ptr[p + 1];
  for (int k = k0; k < k1; ++k) {
    const int m = csp_out[k];
    const int cw = csp_cw[k];
    for (int c = 0; c < C; ++c) {
      acc += gt[(n * C + c) * M + m] * __ldg(&center_mix[cw * C + c]);
    }
  }
  gp[idx] = acc;
}

// ---------------------------------------------------------------------------
// 5. SINGLE-PASS atom-tiled parameter reduction for fwd_bwd:
//    Grid = (n_tiles, C) where each block reads density[n, c] ONCE across ALL paths!
//    Eliminates 30x redundant HBM reads of density!
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 5. ATOMIC-FREE Forward-backward parameter gradients: grad_weights & grad_cmix
//    Grid = (n_tiles, C), Block = 128 (4 warps).
//    Each warp streams over atoms n; each lane owns disjoint pid = lane, lane+32, ...
//    and accumulates in registers (when num_paths <= 64) or per-warp smem —
//    ZERO shared-memory atomics (avoids Volta 64-bit smem CAS spin-loops!).
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ __launch_bounds__(128, 6) void spin_couple_fwd_bwd_params_kernel(
    const scalar_t* __restrict__ gt,        // [N, C, M]
    const scalar_t* __restrict__ density,   // [N, C, G * P]
    const scalar_t* __restrict__ phi,       // [N, P]
    const int32_t* __restrict__ path_ptr,   // [num_paths + 1]
    const int32_t* __restrict__ path_geom,  // [K]
    const int32_t* __restrict__ path_spin,  // [K]
    const int32_t* __restrict__ path_out,   // [K]
    const int32_t* __restrict__ path_nbr,   // [K]
    const scalar_t* __restrict__ path_coup, // [K]
    const int32_t* __restrict__ cw_ptr,     // [num_cw + 1]
    const int32_t* __restrict__ cw_spin,    // [Kc]
    const int32_t* __restrict__ cw_out,     // [Kc]
    scalar_t* __restrict__ grad_weights,    // [num_paths, C]
    scalar_t* __restrict__ grad_cmix,       // [num_cw, C]
    int64_t N, int C, int G, int P, int M, int num_paths, int num_cw,
    bool use_warp_cache) {
  extern __shared__ unsigned char smem_raw[];
  constexpr int kWarps = 4;
  const int GP = G * P;
  scalar_t* ptr = reinterpret_cast<scalar_t*>(smem_raw);
  scalar_t* s_gw = ptr;        ptr += kWarps * num_paths;
  scalar_t* s_gcm = ptr;       ptr += kWarps * num_cw;
  scalar_t* s_dens_all = ptr;  if (use_warp_cache) ptr += kWarps * GP;
  scalar_t* s_gt_all = ptr;    if (use_warp_cache) ptr += kWarps * M;
  scalar_t* s_phi_all = ptr;

  const int c = int(blockIdx.y);
  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int64_t stride_n = int64_t(gridDim.x) * kWarps;

  scalar_t* my_gw = s_gw + warp_id * num_paths;
  scalar_t* my_gcm = s_gcm + warp_id * num_cw;
  const bool reg_w = (num_paths <= 64);
  const bool reg_cm = (num_cw <= 32);

  scalar_t rw0 = scalar_t(0), rw1 = scalar_t(0), rcm = scalar_t(0);
  if (!reg_w) {
    for (int pid = lane; pid < num_paths; pid += 32) my_gw[pid] = scalar_t(0);
  }
  if (!reg_cm) {
    for (int cw = lane; cw < num_cw; cw += 32) my_gcm[cw] = scalar_t(0);
  }

  for (int64_t n = int64_t(blockIdx.x) * kWarps + warp_id; n < N; n += stride_n) {
    const int64_t nc = n * C + c;
    const scalar_t* gt_nc = gt + nc * M;
    const scalar_t* dens_nc = density + nc * GP;
    const scalar_t* phi_n = phi + n * P;

    if (use_warp_cache) {
      scalar_t* sd = s_dens_all + warp_id * GP;
      scalar_t* sg = s_gt_all + warp_id * M;
      scalar_t* sp = s_phi_all + warp_id * P;
      for (int i = lane; i < GP; i += 32) sd[i] = dens_nc[i];
      for (int i = lane; i < M; i += 32) sg[i] = gt_nc[i];
      for (int i = lane; i < P; i += 32) sp[i] = phi_n[i];
      __syncwarp();
      dens_nc = sd;
      gt_nc = sg;
      phi_n = sp;
    }

    if (reg_w) {
      if (lane < num_paths) {
        const int t0 = path_ptr[lane];
        const int t1 = path_ptr[lane + 1];
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = path_geom[t];
          const int sp = path_spin[t];
          const scalar_t base = path_nbr[t] ? dens_nc[g * P + sp]
                                            : (dens_nc[g * P] * phi_n[sp]);
          acc += gt_nc[path_out[t]] * path_coup[t] * base;
        }
        rw0 += acc;
      }
      const int p1 = lane + 32;
      if (p1 < num_paths) {
        const int t0 = path_ptr[p1];
        const int t1 = path_ptr[p1 + 1];
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = path_geom[t];
          const int sp = path_spin[t];
          const scalar_t base = path_nbr[t] ? dens_nc[g * P + sp]
                                            : (dens_nc[g * P] * phi_n[sp]);
          acc += gt_nc[path_out[t]] * path_coup[t] * base;
        }
        rw1 += acc;
      }
    } else {
      for (int pid = lane; pid < num_paths; pid += 32) {
        const int t0 = path_ptr[pid];
        const int t1 = path_ptr[pid + 1];
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = path_geom[t];
          const int sp = path_spin[t];
          const scalar_t base = path_nbr[t] ? dens_nc[g * P + sp]
                                            : (dens_nc[g * P] * phi_n[sp]);
          acc += gt_nc[path_out[t]] * path_coup[t] * base;
        }
        my_gw[pid] += acc;
      }
    }

    if (reg_cm) {
      if (lane < num_cw) {
        const int k0 = cw_ptr[lane];
        const int k1 = cw_ptr[lane + 1];
        scalar_t acc = scalar_t(0);
        for (int k = k0; k < k1; ++k) {
          acc += gt_nc[cw_out[k]] * phi_n[cw_spin[k]];
        }
        rcm += acc;
      }
    } else {
      for (int cw = lane; cw < num_cw; cw += 32) {
        const int k0 = cw_ptr[cw];
        const int k1 = cw_ptr[cw + 1];
        scalar_t acc = scalar_t(0);
        for (int k = k0; k < k1; ++k) {
          acc += gt_nc[cw_out[k]] * phi_n[cw_spin[k]];
        }
        my_gcm[cw] += acc;
      }
    }
  }

  if (reg_w) {
    if (lane < num_paths) my_gw[lane] = rw0;
    if (lane + 32 < num_paths) my_gw[lane + 32] = rw1;
  }
  if (reg_cm) {
    if (lane < num_cw) my_gcm[lane] = rcm;
  }
  __syncthreads();

  for (int pid = int(threadIdx.x); pid < num_paths; pid += int(blockDim.x)) {
    scalar_t sum = scalar_t(0);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_gw[w * num_paths + pid];
    if (sum != scalar_t(0)) atomicAdd(&grad_weights[pid * C + c], sum);
  }
  for (int cw = int(threadIdx.x); cw < num_cw; cw += int(blockDim.x)) {
    scalar_t sum = scalar_t(0);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_gcm[w * num_cw + cw];
    if (sum != scalar_t(0)) atomicAdd(&grad_cmix[cw * C + c], sum);
  }
}

// ---------------------------------------------------------------------------
// 6. ATOMIC-FREE FUSED Pullback backward main + weight/cmix reduction!
//    Grid = (n_tiles, C), Block = 128 (4 warps).
//    ZERO shared-memory atomics: each lane owns disjoint pid/cw and accumulates
//    in registers (num_paths <= 64) or per-warp smem while density/grad_gd stay
//    hot in L1 cache from Phase A!
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ __launch_bounds__(128, 6) void spin_couple_pull_bwd_fused_kernel(
    const scalar_t* __restrict__ grad_gd,     // [N, C, G * P]
    const scalar_t* __restrict__ grad_gp,     // [N, P]
    const scalar_t* __restrict__ fp,          // [N, D_spin]
    const scalar_t* __restrict__ density,     // [N, C, G * P]
    const scalar_t* __restrict__ tensors,     // [N, C, M]
    const scalar_t* __restrict__ phi,         // [N, P]
    const scalar_t* __restrict__ weights,     // [num_paths, C]
    const scalar_t* __restrict__ center_mix,  // [num_cw, C]
    const int32_t* __restrict__ out_ptr,      // [M + 1]
    const int32_t* __restrict__ out_geom,     // [K]
    const int32_t* __restrict__ out_spin,     // [K]
    const int32_t* __restrict__ out_path,     // [K]
    const int32_t* __restrict__ out_nbr,      // [K]
    const scalar_t* __restrict__ out_coup,    // [K]
    const int32_t* __restrict__ cout_ptr,     // [M + 1]
    const int32_t* __restrict__ cout_spin,    // [Kc]
    const int32_t* __restrict__ cout_cw,      // [Kc]
    const int32_t* __restrict__ path_ptr,     // [num_paths + 1]
    const int32_t* __restrict__ path_geom,    // [K]
    const int32_t* __restrict__ path_spin,    // [K]
    const int32_t* __restrict__ path_out,     // [K]
    const int32_t* __restrict__ path_nbr,     // [K]
    const scalar_t* __restrict__ path_coup,   // [K]
    const int32_t* __restrict__ cw_ptr,       // [num_cw + 1]
    const int32_t* __restrict__ cw_spin,      // [Kc]
    const int32_t* __restrict__ cw_out,       // [Kc]
    const int32_t* __restrict__ comp_width,   // [M]
    const int32_t* __restrict__ comp_col,     // [M]
    const int32_t* __restrict__ comp_scol,    // [M]
    const int32_t* __restrict__ sec_offset,   // [S]
    const int32_t* __restrict__ sec_width,    // [S]
    const int32_t* __restrict__ sec_col,      // [S]
    const int32_t* __restrict__ sec_scol,     // [S]
    const int32_t* __restrict__ local_spin,   // [L]
    const int32_t* __restrict__ gp_ptr,       // [G * P + 1]
    const int32_t* __restrict__ gp_out,       // [K]
    const int32_t* __restrict__ gp_spin,      // [K]
    const int32_t* __restrict__ gp_path,      // [K]
    const int32_t* __restrict__ gp_nbr,       // [K]
    const scalar_t* __restrict__ gp_coup,     // [K]
    scalar_t* __restrict__ gt_buf,            // [N, C, M] (nullptr if !write_gt)
    scalar_t* __restrict__ ggt_buf,           // [N, C, M] (only when !use_smem)
    scalar_t* __restrict__ grad_density,      // [N, C, G * P] (pre-zeroed)
    scalar_t* __restrict__ grad_tensors,      // [N, C, M]
    scalar_t* __restrict__ grad_fp,           // [N, D_spin]
    scalar_t* __restrict__ grad_weights,      // [num_paths, C]
    scalar_t* __restrict__ grad_cmix,         // [num_cw, C]
    int64_t N, int C, int G, int P, int M, int S, int L, int D_spin,
    int num_paths, int num_cw, bool use_smem, bool use_warp_cache, bool write_gt) {
  extern __shared__ unsigned char smem_raw[];
  constexpr int kWarps = 4;
  const int GP = G * P;
  scalar_t* ptr = reinterpret_cast<scalar_t*>(smem_raw);
  scalar_t* s_gw = ptr;          ptr += kWarps * num_paths;
  scalar_t* s_gcm = ptr;         ptr += kWarps * num_cw;
  scalar_t* s_w = ptr;           ptr += num_paths;
  scalar_t* s_cm = ptr;          ptr += num_cw;
  scalar_t* smem_ggt_all = ptr;  if (use_smem) ptr += kWarps * M;
  scalar_t* smem_gt_all = ptr;   if (use_smem) ptr += kWarps * M;
  scalar_t* s_ggd_all = ptr;     if (use_warp_cache) ptr += kWarps * GP;
  scalar_t* s_dens0_all = ptr;   if (use_warp_cache) ptr += kWarps * G;
  scalar_t* s_phi_all = ptr;     if (use_warp_cache) ptr += kWarps * P;
  scalar_t* s_ggp_all = ptr;

  const int c = int(blockIdx.y);
  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int64_t stride_n = int64_t(gridDim.x) * kWarps;

  for (int pid = int(threadIdx.x); pid < num_paths; pid += int(blockDim.x)) {
    s_w[pid] = weights[pid * C + c];
  }
  for (int cw = int(threadIdx.x); cw < num_cw; cw += int(blockDim.x)) {
    s_cm[cw] = center_mix[cw * C + c];
  }
  __syncthreads();

  scalar_t* my_gw = s_gw + warp_id * num_paths;
  scalar_t* my_gcm = s_gcm + warp_id * num_cw;
  const bool reg_w = (num_paths <= 64);
  const bool reg_cm = (num_cw <= 32);

  scalar_t rw0 = scalar_t(0), rw1 = scalar_t(0), rcm = scalar_t(0);
  if (!reg_w) {
    for (int pid = lane; pid < num_paths; pid += 32) my_gw[pid] = scalar_t(0);
  }
  if (!reg_cm) {
    for (int cw = lane; cw < num_cw; cw += 32) my_gcm[cw] = scalar_t(0);
  }

  for (int64_t n = int64_t(blockIdx.x) * kWarps + warp_id; n < N; n += stride_n) {
    const int64_t nc = n * C + c;
    const scalar_t* ggd_nc = grad_gd + nc * GP;
    const scalar_t* ggp_n = grad_gp + n * P;
    const scalar_t* dens_nc = density + nc * GP;
    const scalar_t* tens_nc = tensors + nc * M;
    const scalar_t* phi_n = phi + n * P;
    const scalar_t* fp_n = fp + n * D_spin;
    scalar_t* gt_nc = write_gt ? (gt_buf + nc * M) : nullptr;
    scalar_t* gtens_nc = grad_tensors + nc * M;
    scalar_t* smem_ggt = use_smem ? (smem_ggt_all + warp_id * M) : (ggt_buf + nc * M);
    scalar_t* smem_gt = use_smem ? (smem_gt_all + warp_id * M) : gt_nc;

    const scalar_t* dens0_ptr = nullptr;
    if (use_warp_cache) {
      scalar_t* s_ggd = s_ggd_all + warp_id * GP;
      scalar_t* s_dens0 = s_dens0_all + warp_id * G;
      scalar_t* s_phi = s_phi_all + warp_id * P;
      scalar_t* s_ggp = s_ggp_all + warp_id * P;
      for (int i = lane; i < GP; i += 32) s_ggd[i] = ggd_nc[i];
      for (int g = lane; g < G; g += 32) s_dens0[g] = dens_nc[g * P];
      for (int p = lane; p < P; p += 32) {
        s_phi[p] = phi_n[p];
        s_ggp[p] = ggp_n[p];
      }
      __syncwarp();
      ggd_nc = s_ggd;
      dens0_ptr = s_dens0;
      phi_n = s_phi;
      ggp_n = s_ggp;
    }

    // Phase A: compute gt, ggt, grad_tensors (ZERO atomics, smem-cached!)
    for (int m = lane; m < M; m += 32) {
      const scalar_t scale =
          (scalar_t(2.0) / scalar_t(__ldg(&comp_width[m]))) * fp_n[__ldg(&comp_col[m]) + c];
      scalar_t gt_val = tens_nc[m] * scale;
      const int scol = __ldg(&comp_scol[m]);
      if (scol >= 0) gt_val += fp_n[scol + c];
      if (write_gt) gt_nc[m] = gt_val;
      if (use_smem) smem_gt[m] = gt_val;

      scalar_t ggt = scalar_t(0);
      const int t0 = __ldg(&out_ptr[m]);
      const int t1 = __ldg(&out_ptr[m + 1]);
      for (int t = t0; t < t1; ++t) {
        const int g = __ldg(&out_geom[t]);
        const int sp = __ldg(&out_spin[t]);
        const int pid = __ldg(&out_path[t]);
        const scalar_t d0 = use_warp_cache ? dens0_ptr[g] : dens_nc[g * P];
        const scalar_t u = __ldg(&out_nbr[t])
                               ? ggd_nc[g * P + sp]
                               : (ggd_nc[g * P] * phi_n[sp] + ggp_n[sp] * d0);
        ggt += u * __ldg(&out_coup[t]) * s_w[pid];
      }
      const int k0 = __ldg(&cout_ptr[m]);
      const int k1 = __ldg(&cout_ptr[m + 1]);
      for (int k = k0; k < k1; ++k) {
        ggt += ggp_n[__ldg(&cout_spin[k])] * s_cm[__ldg(&cout_cw[k])];
      }
      gtens_nc[m] = ggt * scale;
      smem_ggt[m] = ggt;
    }
    __syncwarp();

    // Phase B: grad_fp from smem_ggt + FUSED grad_density[nc, g, 0]
    scalar_t* gfp_n = grad_fp + n * D_spin;
    for (int s = lane; s < S; s += 32) {
      const int off = __ldg(&sec_offset[s]);
      const int w = __ldg(&sec_width[s]);
      const int col = __ldg(&sec_col[s]);
      const int scol = __ldg(&sec_scol[s]);
      scalar_t dot = scalar_t(0);
      for (int j = 0; j < w; ++j) {
        dot += smem_ggt[off + j] * tens_nc[off + j];
      }
      gfp_n[col + c] = dot * (scalar_t(2.0) / scalar_t(w));
      if (scol >= 0) {
        gfp_n[scol + c] = smem_ggt[off];
      }
    }
    if (c == 0) {
      for (int l = lane; l < L; l += 32) {
        gfp_n[l] = ggp_n[__ldg(&local_spin[l])];
      }
    }
    for (int g = lane; g < G; g += 32) {
      const int gp0 = g * P;
      const int t0 = __ldg(&gp_ptr[gp0]);
      const int t1 = __ldg(&gp_ptr[gp0 + 1]);
      scalar_t acc = scalar_t(0);
      for (int t = t0; t < t1; ++t) {
        if (__ldg(&gp_nbr[t]) == 0) {
          acc += ggp_n[__ldg(&gp_spin[t])] * smem_gt[__ldg(&gp_out[t])] *
                 __ldg(&gp_coup[t]) * s_w[__ldg(&gp_path[t])];
        }
      }
      grad_density[nc * GP + gp0] = acc;
    }

    // Phase C: ATOMIC-FREE grad_weights & grad_cmix from hot smem!
    if (reg_w) {
      if (lane < num_paths) {
        const int t0 = __ldg(&path_ptr[lane]);
        const int t1 = __ldg(&path_ptr[lane + 1]);
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = __ldg(&path_geom[t]);
          const int sp = __ldg(&path_spin[t]);
          const scalar_t d0 = use_warp_cache ? dens0_ptr[g] : dens_nc[g * P];
          const scalar_t u = __ldg(&path_nbr[t])
                                 ? ggd_nc[g * P + sp]
                                 : (ggd_nc[g * P] * phi_n[sp] + ggp_n[sp] * d0);
          acc += u * __ldg(&path_coup[t]) * smem_gt[__ldg(&path_out[t])];
        }
        rw0 += acc;
      }
      const int p1 = lane + 32;
      if (p1 < num_paths) {
        const int t0 = __ldg(&path_ptr[p1]);
        const int t1 = __ldg(&path_ptr[p1 + 1]);
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = __ldg(&path_geom[t]);
          const int sp = __ldg(&path_spin[t]);
          const scalar_t d0 = use_warp_cache ? dens0_ptr[g] : dens_nc[g * P];
          const scalar_t u = __ldg(&path_nbr[t])
                                 ? ggd_nc[g * P + sp]
                                 : (ggd_nc[g * P] * phi_n[sp] + ggp_n[sp] * d0);
          acc += u * __ldg(&path_coup[t]) * smem_gt[__ldg(&path_out[t])];
        }
        rw1 += acc;
      }
    } else {
      for (int pid = lane; pid < num_paths; pid += 32) {
        const int t0 = __ldg(&path_ptr[pid]);
        const int t1 = __ldg(&path_ptr[pid + 1]);
        scalar_t acc = scalar_t(0);
        for (int t = t0; t < t1; ++t) {
          const int g = __ldg(&path_geom[t]);
          const int sp = __ldg(&path_spin[t]);
          const scalar_t d0 = use_warp_cache ? dens0_ptr[g] : dens_nc[g * P];
          const scalar_t u = __ldg(&path_nbr[t])
                                 ? ggd_nc[g * P + sp]
                                 : (ggd_nc[g * P] * phi_n[sp] + ggp_n[sp] * d0);
          acc += u * __ldg(&path_coup[t]) * smem_gt[__ldg(&path_out[t])];
        }
        my_gw[pid] += acc;
      }
    }

    if (reg_cm) {
      if (lane < num_cw) {
        const int k0 = __ldg(&cw_ptr[lane]);
        const int k1 = __ldg(&cw_ptr[lane + 1]);
        scalar_t acc = scalar_t(0);
        for (int k = k0; k < k1; ++k) {
          acc += ggp_n[__ldg(&cw_spin[k])] * smem_gt[__ldg(&cw_out[k])];
        }
        rcm += acc;
      }
    } else {
      for (int cw = lane; cw < num_cw; cw += 32) {
        const int k0 = __ldg(&cw_ptr[cw]);
        const int k1 = __ldg(&cw_ptr[cw + 1]);
        scalar_t acc = scalar_t(0);
        for (int k = k0; k < k1; ++k) {
          acc += ggp_n[__ldg(&cw_spin[k])] * smem_gt[__ldg(&cw_out[k])];
        }
        my_gcm[cw] += acc;
      }
    }
  }

  if (reg_w) {
    if (lane < num_paths) my_gw[lane] = rw0;
    if (lane + 32 < num_paths) my_gw[lane + 32] = rw1;
  }
  if (reg_cm) {
    if (lane < num_cw) my_gcm[lane] = rcm;
  }
  __syncthreads();

  for (int pid = int(threadIdx.x); pid < num_paths; pid += int(blockDim.x)) {
    scalar_t sum = scalar_t(0);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_gw[w * num_paths + pid];
    if (sum != scalar_t(0)) atomicAdd(&grad_weights[pid * C + c], sum);
  }
  for (int cw = int(threadIdx.x); cw < num_cw; cw += int(blockDim.x)) {
    scalar_t sum = scalar_t(0);
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += s_gcm[w * num_cw + cw];
    if (sum != scalar_t(0)) atomicAdd(&grad_cmix[cw * C + c], sum);
  }
}

// ---------------------------------------------------------------------------
// 7. Pullback backward: optional grad_phi
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void spin_couple_pull_bwd_phi_kernel(
    const scalar_t* __restrict__ grad_gd,
    const scalar_t* __restrict__ gt_buf,
    const scalar_t* __restrict__ weights,
    const int32_t* __restrict__ sp_ptr,
    const int32_t* __restrict__ sp_geom,
    const int32_t* __restrict__ sp_out,
    const int32_t* __restrict__ sp_path,
    const scalar_t* __restrict__ sp_coup,
    scalar_t* __restrict__ grad_phi,
    int64_t N, int C, int G, int P, int M) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * P) return;
  const int p = int(idx % P);
  const int64_t n = idx / P;
  const int GP = G * P;
  scalar_t acc = scalar_t(0);
  const int t0 = sp_ptr[p];
  const int t1 = sp_ptr[p + 1];
  for (int t = t0; t < t1; ++t) {
    const int g = sp_geom[t];
    const int m = sp_out[t];
    const int pid = sp_path[t];
    const scalar_t cp = sp_coup[t];
    for (int c = 0; c < C; ++c) {
      const int64_t nc = n * C + c;
      acc += grad_gd[nc * GP + g * P] * gt_buf[nc * M + m] * cp *
             __ldg(&weights[pid * C + c]);
    }
  }
  grad_phi[idx] = acc;
}

}  // namespace

std::vector<at::Tensor> spin_couple_fwd_cuda(
    at::Tensor density, at::Tensor phi, at::Tensor weights, at::Tensor center_mix,
    at::Tensor out_ptr, at::Tensor out_geom, at::Tensor out_spin, at::Tensor out_path,
    at::Tensor out_nbr, at::Tensor out_coup,
    at::Tensor cout_ptr, at::Tensor cout_spin, at::Tensor cout_cw,
    at::Tensor sec_offset, at::Tensor sec_width, at::Tensor sec_col, at::Tensor sec_scol,
    at::Tensor local_spin, int64_t M, int64_t D_spin) {
  const auto N = density.size(0);
  const auto C = density.size(1);
  const auto G = density.size(2);
  const auto P = density.size(3);
  const auto S = sec_offset.size(0);
  const auto L = local_spin.size(0);
  c10::cuda::CUDAGuard guard(density.device());
  auto tensors = at::empty({N, C, M}, density.options());
  auto out = at::empty({N, D_spin}, density.options());
  if (N > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int warps_per_block = 4;
    const int blocks = int((N * C + warps_per_block - 1) / warps_per_block);
    const bool use_smem = (M <= 256);
    AT_DISPATCH_FLOATING_TYPES(density.scalar_type(), "spin_couple_fwd", [&] {
      const size_t smem = use_smem ? size_t(warps_per_block * M) * sizeof(scalar_t) : 0;
      spin_couple_fwd_kernel<scalar_t><<<blocks, warps_per_block * 32, smem, stream>>>(
          density.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
          weights.data_ptr<scalar_t>(), center_mix.data_ptr<scalar_t>(),
          out_ptr.data_ptr<int32_t>(), out_geom.data_ptr<int32_t>(),
          out_spin.data_ptr<int32_t>(), out_path.data_ptr<int32_t>(),
          out_nbr.data_ptr<int32_t>(), out_coup.data_ptr<scalar_t>(),
          cout_ptr.data_ptr<int32_t>(), cout_spin.data_ptr<int32_t>(),
          cout_cw.data_ptr<int32_t>(),
          sec_offset.data_ptr<int32_t>(), sec_width.data_ptr<int32_t>(),
          sec_col.data_ptr<int32_t>(), sec_scol.data_ptr<int32_t>(),
          local_spin.data_ptr<int32_t>(),
          tensors.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
          N, int(C), int(G), int(P), int(M), int(S), int(L), int(D_spin),
          use_smem);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {out, tensors};
}

std::vector<at::Tensor> spin_couple_fwd_bwd_cuda(
    at::Tensor grad_out, at::Tensor grad_tensors, at::Tensor density,
    at::Tensor tensors, at::Tensor phi, at::Tensor weights, at::Tensor center_mix,
    at::Tensor path_ptr, at::Tensor path_geom, at::Tensor path_spin, at::Tensor path_out,
    at::Tensor path_nbr, at::Tensor path_coup,
    at::Tensor cw_ptr, at::Tensor cw_spin, at::Tensor cw_out,
    at::Tensor comp_width, at::Tensor comp_col, at::Tensor comp_scol,
    at::Tensor gp_ptr, at::Tensor gp_out, at::Tensor gp_spin, at::Tensor gp_path,
    at::Tensor gp_nbr, at::Tensor gp_coup,
    at::Tensor sp_ptr, at::Tensor sp_geom, at::Tensor sp_out, at::Tensor sp_path,
    at::Tensor sp_coup,
    at::Tensor csp_ptr, at::Tensor csp_out, at::Tensor csp_cw,
    at::Tensor spin_local_idx,
    bool compute_grad_phi) {
  const auto N = density.size(0);
  const auto C = density.size(1);
  const auto G = density.size(2);
  const auto P = density.size(3);
  const auto M = tensors.size(2);
  const auto D_spin = grad_out.size(1);
  const auto num_paths = weights.size(0);
  const auto num_cw = center_mix.size(0);
  c10::cuda::CUDAGuard guard(density.device());

  auto grad_density = at::empty_like(density);
  auto grad_phi = compute_grad_phi ? at::empty_like(phi) : at::empty({0}, phi.options());
  auto grad_weights = at::zeros_like(weights);
  auto grad_cmix = at::zeros_like(center_mix);
  if (N == 0) {
    return {grad_density, grad_phi, grad_weights, grad_cmix};
  }
  auto gt = at::empty_like(tensors);
  const bool has_gt_extra = grad_tensors.numel() > 0;
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(density.scalar_type(), "spin_couple_fwd_bwd", [&] {
    {
      const int64_t total = N * C * M;
      const int blocks = int((total + 255) / 256);
      spin_couple_gt_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
          grad_out.data_ptr<scalar_t>(), tensors.data_ptr<scalar_t>(),
          has_gt_extra ? grad_tensors.data_ptr<scalar_t>() : nullptr,
          comp_width.data_ptr<int32_t>(), comp_col.data_ptr<int32_t>(),
          comp_scol.data_ptr<int32_t>(), gt.data_ptr<scalar_t>(),
          N, int(C), int(M), int(D_spin), has_gt_extra);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    {
      constexpr int warps_per_block = 4;
      const int n_tiles = int(std::min<int64_t>(128, (N + warps_per_block - 1) / warps_per_block));
      const dim3 grid{static_cast<unsigned>(n_tiles), static_cast<unsigned>(C)};
      const bool use_w_smem = (size_t(num_paths) * sizeof(scalar_t) <= 8192);
      const size_t w_elems = use_w_smem ? size_t(num_paths) : 0;
      const bool use_gt_smem = (M <= 256) && ((w_elems + size_t(warps_per_block * M)) * sizeof(scalar_t) <= 32768);
      const size_t gt_elems = use_gt_smem ? size_t(warps_per_block * M) : 0;
      const bool use_phi_smem = (P <= 64) && ((w_elems + gt_elems + size_t(warps_per_block * P)) * sizeof(scalar_t) <= 32768);
      const size_t smem = (w_elems + gt_elems + (use_phi_smem ? size_t(warps_per_block * P) : 0)) * sizeof(scalar_t);
      spin_couple_gd_warp_kernel<scalar_t><<<grid, warps_per_block * 32, smem, stream>>>(
          gt.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
          weights.data_ptr<scalar_t>(),
          gp_ptr.data_ptr<int32_t>(), gp_out.data_ptr<int32_t>(),
          gp_spin.data_ptr<int32_t>(), gp_path.data_ptr<int32_t>(),
          gp_nbr.data_ptr<int32_t>(), gp_coup.data_ptr<scalar_t>(),
          grad_density.data_ptr<scalar_t>(), N, int(C), int(G * P), int(P), int(M),
          int(num_paths), use_gt_smem, use_w_smem, use_phi_smem);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (compute_grad_phi) {
      const int64_t total = N * P;
      const int blocks = int((total + 255) / 256);
      spin_couple_gp_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
          grad_out.data_ptr<scalar_t>(), gt.data_ptr<scalar_t>(),
          density.data_ptr<scalar_t>(), weights.data_ptr<scalar_t>(),
          center_mix.data_ptr<scalar_t>(),
          sp_ptr.data_ptr<int32_t>(), sp_geom.data_ptr<int32_t>(),
          sp_out.data_ptr<int32_t>(), sp_path.data_ptr<int32_t>(),
          sp_coup.data_ptr<scalar_t>(),
          csp_ptr.data_ptr<int32_t>(), csp_out.data_ptr<int32_t>(),
          csp_cw.data_ptr<int32_t>(), spin_local_idx.data_ptr<int32_t>(),
          grad_phi.data_ptr<scalar_t>(), N, int(C), int(G), int(P), int(M), int(D_spin));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (num_paths > 0 || num_cw > 0) {
      constexpr int warps_per_block = 4;
      const int n_tiles = int(std::min<int64_t>(128, (N + warps_per_block - 1) / warps_per_block));
      const dim3 grid{static_cast<unsigned>(n_tiles), static_cast<unsigned>(C)};
      const size_t base_elems = size_t(warps_per_block) * size_t(num_paths + num_cw);
      const size_t cache_elems = size_t(warps_per_block) * size_t(G * P + M + P);
      const bool use_warp_cache = ((base_elems + cache_elems) * sizeof(scalar_t) <= 32768);
      const size_t smem = (base_elems + (use_warp_cache ? cache_elems : 0)) * sizeof(scalar_t);
      spin_couple_fwd_bwd_params_kernel<scalar_t><<<grid, warps_per_block * 32, smem, stream>>>(
          gt.data_ptr<scalar_t>(), density.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
          path_ptr.data_ptr<int32_t>(), path_geom.data_ptr<int32_t>(),
          path_spin.data_ptr<int32_t>(), path_out.data_ptr<int32_t>(),
          path_nbr.data_ptr<int32_t>(), path_coup.data_ptr<scalar_t>(),
          cw_ptr.data_ptr<int32_t>(), cw_spin.data_ptr<int32_t>(),
          cw_out.data_ptr<int32_t>(),
          grad_weights.data_ptr<scalar_t>(), grad_cmix.data_ptr<scalar_t>(),
          N, int(C), int(G), int(P), int(M), int(num_paths), int(num_cw), use_warp_cache);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {grad_density, grad_phi, grad_weights, grad_cmix};
}

std::vector<at::Tensor> spin_couple_pull_fwd_cuda(
    at::Tensor fp, at::Tensor density, at::Tensor tensors, at::Tensor phi,
    at::Tensor weights, at::Tensor center_mix,
    at::Tensor comp_width, at::Tensor comp_col, at::Tensor comp_scol,
    at::Tensor gp_ptr, at::Tensor gp_out, at::Tensor gp_spin, at::Tensor gp_path,
    at::Tensor gp_nbr, at::Tensor gp_coup,
    at::Tensor sp_ptr, at::Tensor sp_geom, at::Tensor sp_out, at::Tensor sp_path,
    at::Tensor sp_coup,
    at::Tensor csp_ptr, at::Tensor csp_out, at::Tensor csp_cw,
    at::Tensor spin_local_idx) {
  const auto N = density.size(0);
  const auto C = density.size(1);
  const auto G = density.size(2);
  const auto P = density.size(3);
  const auto M = tensors.size(2);
  const auto D_spin = fp.size(1);
  c10::cuda::CUDAGuard guard(density.device());

  auto gd = at::empty_like(density);
  auto gp = at::empty_like(phi);
  if (N == 0) {
    return {gd, gp};
  }
  auto gt = at::empty_like(tensors);
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(density.scalar_type(), "spin_couple_pull_fwd", [&] {
    {
      const int64_t total = N * C * M;
      const int blocks = int((total + 255) / 256);
      spin_couple_gt_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
          fp.data_ptr<scalar_t>(), tensors.data_ptr<scalar_t>(), nullptr,
          comp_width.data_ptr<int32_t>(), comp_col.data_ptr<int32_t>(),
          comp_scol.data_ptr<int32_t>(), gt.data_ptr<scalar_t>(),
          N, int(C), int(M), int(D_spin), false);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    {
      constexpr int warps_per_block = 4;
      const auto num_paths = weights.size(0);
      const int n_tiles = int(std::min<int64_t>(128, (N + warps_per_block - 1) / warps_per_block));
      const dim3 grid{static_cast<unsigned>(n_tiles), static_cast<unsigned>(C)};
      const bool use_w_smem = (size_t(num_paths) * sizeof(scalar_t) <= 8192);
      const size_t w_elems = use_w_smem ? size_t(num_paths) : 0;
      const bool use_gt_smem = (M <= 256) && ((w_elems + size_t(warps_per_block * M)) * sizeof(scalar_t) <= 32768);
      const size_t gt_elems = use_gt_smem ? size_t(warps_per_block * M) : 0;
      const bool use_phi_smem = (P <= 64) && ((w_elems + gt_elems + size_t(warps_per_block * P)) * sizeof(scalar_t) <= 32768);
      const size_t smem = (w_elems + gt_elems + (use_phi_smem ? size_t(warps_per_block * P) : 0)) * sizeof(scalar_t);
      spin_couple_gd_warp_kernel<scalar_t><<<grid, warps_per_block * 32, smem, stream>>>(
          gt.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
          weights.data_ptr<scalar_t>(),
          gp_ptr.data_ptr<int32_t>(), gp_out.data_ptr<int32_t>(),
          gp_spin.data_ptr<int32_t>(), gp_path.data_ptr<int32_t>(),
          gp_nbr.data_ptr<int32_t>(), gp_coup.data_ptr<scalar_t>(),
          gd.data_ptr<scalar_t>(), N, int(C), int(G * P), int(P), int(M),
          int(num_paths), use_gt_smem, use_w_smem, use_phi_smem);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    {
      const int64_t total = N * P;
      const int blocks = int((total + 255) / 256);
      spin_couple_gp_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
          fp.data_ptr<scalar_t>(), gt.data_ptr<scalar_t>(),
          density.data_ptr<scalar_t>(), weights.data_ptr<scalar_t>(),
          center_mix.data_ptr<scalar_t>(),
          sp_ptr.data_ptr<int32_t>(), sp_geom.data_ptr<int32_t>(),
          sp_out.data_ptr<int32_t>(), sp_path.data_ptr<int32_t>(),
          sp_coup.data_ptr<scalar_t>(),
          csp_ptr.data_ptr<int32_t>(), csp_out.data_ptr<int32_t>(),
          csp_cw.data_ptr<int32_t>(), spin_local_idx.data_ptr<int32_t>(),
          gp.data_ptr<scalar_t>(), N, int(C), int(G), int(P), int(M), int(D_spin));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {gd, gp};
}

std::vector<at::Tensor> spin_couple_pull_bwd_cuda(
    at::Tensor grad_gd, at::Tensor grad_gp, at::Tensor fp, at::Tensor density,
    at::Tensor tensors, at::Tensor phi, at::Tensor weights, at::Tensor center_mix,
    at::Tensor out_ptr, at::Tensor out_geom, at::Tensor out_spin, at::Tensor out_path,
    at::Tensor out_nbr, at::Tensor out_coup,
    at::Tensor cout_ptr, at::Tensor cout_spin, at::Tensor cout_cw,
    at::Tensor path_ptr, at::Tensor path_geom, at::Tensor path_spin, at::Tensor path_out,
    at::Tensor path_nbr, at::Tensor path_coup,
    at::Tensor cw_ptr, at::Tensor cw_spin, at::Tensor cw_out,
    at::Tensor comp_width, at::Tensor comp_col, at::Tensor comp_scol,
    at::Tensor sec_offset, at::Tensor sec_width, at::Tensor sec_col, at::Tensor sec_scol,
    at::Tensor local_spin,
    at::Tensor gp_ptr, at::Tensor gp_out, at::Tensor gp_spin, at::Tensor gp_path,
    at::Tensor gp_nbr, at::Tensor gp_coup,
    at::Tensor sp_ptr, at::Tensor sp_geom, at::Tensor sp_out, at::Tensor sp_path,
    at::Tensor sp_coup,
    bool compute_grad_phi) {
  const auto N = density.size(0);
  const auto C = density.size(1);
  const auto G = density.size(2);
  const auto P = density.size(3);
  const auto M = tensors.size(2);
  const auto D_spin = fp.size(1);
  const auto S = sec_offset.size(0);
  const auto L = local_spin.size(0);
  const auto num_paths = weights.size(0);
  const auto num_cw = center_mix.size(0);
  c10::cuda::CUDAGuard guard(density.device());

  auto grad_fp = at::empty_like(fp);
  auto grad_density = at::zeros_like(density);
  auto grad_tensors = at::empty_like(tensors);
  auto grad_phi = compute_grad_phi ? at::empty_like(phi) : at::empty({0}, phi.options());
  auto grad_weights = at::zeros_like(weights);
  auto grad_cmix = at::zeros_like(center_mix);
  if (N == 0) {
    return {grad_fp, grad_density, grad_tensors, grad_phi, grad_weights, grad_cmix};
  }
  constexpr int kFusedWarps = 4;
  const size_t base_smem_elems = size_t(kFusedWarps + 1) * size_t(num_paths + num_cw);
  const bool use_smem = (M <= 256) && ((base_smem_elems + size_t(kFusedWarps) * 2 * size_t(M)) * 8 <= 44000);
  const bool write_gt = compute_grad_phi || !use_smem;
  auto gt_buf = write_gt ? at::empty_like(tensors) : at::empty({0}, tensors.options());
  auto ggt_buf = use_smem ? at::empty({0}, tensors.options()) : at::empty_like(tensors);
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(density.scalar_type(), "spin_couple_pull_bwd", [&] {
    {
      const int n_tiles = int(std::min<int64_t>(128, (N + kFusedWarps - 1) / kFusedWarps));
      const dim3 grid{static_cast<unsigned>(n_tiles), static_cast<unsigned>(C)};
      const size_t gt_elems = use_smem ? size_t(kFusedWarps) * 2 * size_t(M) : 0;
      const size_t cache_elems = size_t(kFusedWarps) * size_t(G * P + G + 2 * P);
      const bool use_warp_cache = ((base_smem_elems + gt_elems + cache_elems) * sizeof(scalar_t) <= 32768);
      const size_t smem = (base_smem_elems + gt_elems + (use_warp_cache ? cache_elems : 0)) *
                          sizeof(scalar_t);
      spin_couple_pull_bwd_fused_kernel<scalar_t><<<grid, kFusedWarps * 32, smem, stream>>>(
          grad_gd.data_ptr<scalar_t>(), grad_gp.data_ptr<scalar_t>(),
          fp.data_ptr<scalar_t>(), density.data_ptr<scalar_t>(),
          tensors.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
          weights.data_ptr<scalar_t>(), center_mix.data_ptr<scalar_t>(),
          out_ptr.data_ptr<int32_t>(), out_geom.data_ptr<int32_t>(),
          out_spin.data_ptr<int32_t>(), out_path.data_ptr<int32_t>(),
          out_nbr.data_ptr<int32_t>(), out_coup.data_ptr<scalar_t>(),
          cout_ptr.data_ptr<int32_t>(), cout_spin.data_ptr<int32_t>(),
          cout_cw.data_ptr<int32_t>(),
          path_ptr.data_ptr<int32_t>(), path_geom.data_ptr<int32_t>(),
          path_spin.data_ptr<int32_t>(), path_out.data_ptr<int32_t>(),
          path_nbr.data_ptr<int32_t>(), path_coup.data_ptr<scalar_t>(),
          cw_ptr.data_ptr<int32_t>(), cw_spin.data_ptr<int32_t>(),
          cw_out.data_ptr<int32_t>(),
          comp_width.data_ptr<int32_t>(), comp_col.data_ptr<int32_t>(),
          comp_scol.data_ptr<int32_t>(),
          sec_offset.data_ptr<int32_t>(), sec_width.data_ptr<int32_t>(),
          sec_col.data_ptr<int32_t>(), sec_scol.data_ptr<int32_t>(),
          local_spin.data_ptr<int32_t>(),
          gp_ptr.data_ptr<int32_t>(), gp_out.data_ptr<int32_t>(),
          gp_spin.data_ptr<int32_t>(), gp_path.data_ptr<int32_t>(),
          gp_nbr.data_ptr<int32_t>(), gp_coup.data_ptr<scalar_t>(),
          write_gt ? gt_buf.data_ptr<scalar_t>() : nullptr,
          use_smem ? nullptr : ggt_buf.data_ptr<scalar_t>(),
          grad_density.data_ptr<scalar_t>(),
          grad_tensors.data_ptr<scalar_t>(), grad_fp.data_ptr<scalar_t>(),
          grad_weights.data_ptr<scalar_t>(), grad_cmix.data_ptr<scalar_t>(),
          N, int(C), int(G), int(P), int(M), int(S), int(L), int(D_spin),
          int(num_paths), int(num_cw), use_smem, use_warp_cache, write_gt);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (compute_grad_phi) {
      const int64_t total = N * P;
      const int blocks = int((total + 255) / 256);
      spin_couple_pull_bwd_phi_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
          grad_gd.data_ptr<scalar_t>(), gt_buf.data_ptr<scalar_t>(),
          weights.data_ptr<scalar_t>(),
          sp_ptr.data_ptr<int32_t>(), sp_geom.data_ptr<int32_t>(),
          sp_out.data_ptr<int32_t>(), sp_path.data_ptr<int32_t>(),
          sp_coup.data_ptr<scalar_t>(),
          grad_phi.data_ptr<scalar_t>(), N, int(C), int(G), int(P), int(M));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {grad_fp, grad_density, grad_tensors, grad_phi, grad_weights, grad_cmix};
}
