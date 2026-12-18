#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

namespace {

constexpr int kCenterTile = 32;

// ---------------------------------------------------------------------------
// 1. Multi-channel block-tiled center_sum for L2/O2 (G=9, P=10, C <= 5):
//    Grid = (atoms,), Block = (32, C):
//    Loads y[16][9] and phi[16][10] ONCE into shared memory across ALL C channels!
//    5x less HBM bandwidth than launching (atoms, C) separate blocks!
// ---------------------------------------------------------------------------
template <typename scalar_t, int C_FIXED, bool Adjoint, bool Ordered>
__global__ void center_sum_l2o2_multi_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ r,
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ phi,
    const scalar_t* __restrict__ ar,
    const scalar_t* __restrict__ ay,
    const scalar_t* __restrict__ ap,
    scalar_t* __restrict__ out,
    int64_t atoms) {
  const int64_t atom = int64_t(blockIdx.x);
  if (atom >= atoms) return;

  const int lane = int(threadIdx.x);   // 0..31
  const int c = int(threadIdx.y);      // 0..C_FIXED-1
  const int tid = c * 32 + lane;
  const int nthreads = C_FIXED * 32;

  const int64_t begin = starts[atom];
  const int64_t end = starts[atom + 1];

  __shared__ scalar_t s_r[kCenterTile][C_FIXED];
  __shared__ scalar_t s_y[kCenterTile][9];
  __shared__ scalar_t s_phi[kCenterTile][10];
  __shared__ scalar_t s_ar[Adjoint ? kCenterTile : 1][Adjoint ? C_FIXED : 1];
  __shared__ scalar_t s_ay[Adjoint ? kCenterTile : 1][Adjoint ? 9 : 1];
  __shared__ scalar_t s_ap[Adjoint ? kCenterTile : 1][Adjoint ? 10 : 1];

  // 90 entries (g*10 + p) mapped across 32 lanes -> 3 registers per lane
  const int idx0 = lane;
  const int idx1 = lane + 32;
  const int idx2 = lane + 64;
  const int g0 = idx0 / 10, p0 = idx0 - g0 * 10;
  const int g1 = idx1 / 10, p1 = idx1 - g1 * 10;
  const int g2 = (idx2 < 90) ? (idx2 / 10) : 0;
  const int p2 = (idx2 < 90) ? (idx2 - g2 * 10) : 0;

  scalar_t acc0 = scalar_t(0);
  scalar_t acc1 = scalar_t(0);
  scalar_t acc2 = scalar_t(0);

  for (int64_t base = begin; base < end; base += kCenterTile) {
    const int count = int((base + kCenterTile <= end) ? kCenterTile : (end - base));
    // Cooperatively load tile into shared memory ONCE for all C channels
    for (int t = tid; t < count * 10; t += nthreads) {
      const int ti = t / 10;
      const int k = t - ti * 10;
      const int64_t e = Ordered ? (base + ti) : order[base + ti];
      const int64_t nb = pj[e];
      s_phi[ti][k] = phi[nb * 10 + k];
      if constexpr (Adjoint) s_ap[ti][k] = ap[nb * 10 + k];
      if (k < 9) {
        s_y[ti][k] = y[e * 9 + k];
        if constexpr (Adjoint) s_ay[ti][k] = ay[e * 9 + k];
      }
      if (k < C_FIXED) {
        s_r[ti][k] = r[e * C_FIXED + k];
        if constexpr (Adjoint) s_ar[ti][k] = ar[e * C_FIXED + k];
      }
    }
    __syncthreads();

    #pragma unroll 4
    for (int ti = 0; ti < count; ++ti) {
      const scalar_t rc = s_r[ti][c];
      if constexpr (!Adjoint) {
        acc0 += rc * s_y[ti][g0] * s_phi[ti][p0];
        acc1 += rc * s_y[ti][g1] * s_phi[ti][p1];
        if (idx2 < 90) acc2 += rc * s_y[ti][g2] * s_phi[ti][p2];
      } else {
        const scalar_t arc = s_ar[ti][c];
        const scalar_t y0 = s_y[ti][g0], p0_v = s_phi[ti][p0];
        acc0 += (arc * y0 + rc * s_ay[ti][g0]) * p0_v + (rc * y0) * s_ap[ti][p0];
        const scalar_t y1 = s_y[ti][g1], p1_v = s_phi[ti][p1];
        acc1 += (arc * y1 + rc * s_ay[ti][g1]) * p1_v + (rc * y1) * s_ap[ti][p1];
        if (idx2 < 90) {
          const scalar_t y2 = s_y[ti][g2], p2_v = s_phi[ti][p2];
          acc2 += (arc * y2 + rc * s_ay[ti][g2]) * p2_v + (rc * y2) * s_ap[ti][p2];
        }
      }
    }
    __syncthreads();
  }

  scalar_t* dst = out + (atom * C_FIXED + c) * 90;
  dst[idx0] = acc0;
  dst[idx1] = acc1;
  if (idx2 < 90) dst[idx2] = acc2;
}

// Generic center_sum for arbitrary (C, G, P)
template <typename scalar_t, bool Adjoint, bool Ordered>
__global__ void center_sum_generic_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ r,
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ phi,
    const scalar_t* __restrict__ ar,
    const scalar_t* __restrict__ ay,
    const scalar_t* __restrict__ ap,
    scalar_t* __restrict__ out,
    int64_t atoms, int C, int G, int P) {
  const int64_t atom = int64_t(blockIdx.x);
  const int c = int(blockIdx.y);
  if (atom >= atoms || c >= C) return;

  const int64_t begin = starts[atom];
  const int64_t end = starts[atom + 1];
  const int gp_total = G * P;
  scalar_t* dst = out + (atom * C + c) * gp_total;

  for (int gp = int(threadIdx.x); gp < gp_total; gp += int(blockDim.x)) {
    const int g = gp / P;
    const int p = gp - g * P;
    scalar_t acc = scalar_t(0);
    for (int64_t pos = begin; pos < end; ++pos) {
      const int64_t e = Ordered ? pos : order[pos];
      const int64_t nb = pj[e];
      const scalar_t rc = r[e * C + c];
      const scalar_t yg = y[e * G + g];
      const scalar_t sp = phi[nb * P + p];
      if constexpr (!Adjoint) {
        acc += rc * yg * sp;
      } else {
        acc += ar[e * C + c] * yg * sp +
               rc * (ay[e * G + g] * sp + yg * ap[nb * P + p]);
      }
    }
    dst[gp] = acc;
  }
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t warp_sum_32(scalar_t val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, off);
  }
  return val;
}

// ---------------------------------------------------------------------------
// 2. Center-grouped edge_pull for L2/O2 (G=9, P=10):
//    Grid = (atoms,), Block = 256 threads (8 warps, 1 WARP per edge!).
//    Loads gd[atom, 0..C-1, 0..89] ONCE into shared memory (~3.6 KB).
//    Within each warp, 30 active lanes = (g_sub = lane/10 in 0..2, p = lane%10 in 0..9)
//    process g = 3*k + g_sub (k = 0,1,2) in 3 zero-spill, bank-conflict-free steps!
// ---------------------------------------------------------------------------
template <typename scalar_t, int C_FIXED, int Mode, bool Ordered>
__global__ void edge_pull_center_l2o2_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ r,
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ phi,
    const scalar_t* __restrict__ gd,
    const scalar_t* __restrict__ ay,
    const scalar_t* __restrict__ ap,
    scalar_t* __restrict__ gr,
    scalar_t* __restrict__ gy,
    scalar_t* __restrict__ gp,
    int64_t atoms) {
  const int64_t atom = int64_t(blockIdx.x);
  if (atom >= atoms) return;

  const int64_t begin = starts[atom];
  const int64_t end = starts[atom + 1];
  if (begin >= end) return;

  __shared__ scalar_t s_gd[C_FIXED * 90];
  const scalar_t* gd_src = gd + atom * (C_FIXED * 90);
  for (int i = int(threadIdx.x); i < C_FIXED * 90; i += int(blockDim.x)) {
    s_gd[i] = gd_src[i];
  }
  __syncthreads();

  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int nwarps = int(blockDim.x) >> 5;
  const bool active = (lane < 30);
  const int grp = active ? (lane / 10) : 0;      // 0, 1, 2
  const int p = active ? (lane - grp * 10) : 0;  // 0..9

  if constexpr (Mode == 1 || Mode == 2) {
    // 10 lanes per edge -> 3 edges processed simultaneously per warp!
    // Zero div/mod in inner loop, 3.75x fewer warp shuffles, zero-spin skip!
    const int grp_base = grp * 10;
    for (int64_t pos_base = begin + int64_t(warp_id) * 3;
         pos_base < end; pos_base += int64_t(nwarps) * 3) {
      const int64_t pos = pos_base + grp;
      const bool edge_ok = active && (pos < end);
      const int64_t e = edge_ok ? (Ordered ? pos : order[pos]) : 0;
      const int64_t nb = edge_ok ? pj[e] : 0;

      const scalar_t sp = edge_ok ? phi[nb * 10 + p] : scalar_t(0);
      const scalar_t y_lane = (edge_ok && p < 9) ? y[e * 9 + p] : scalar_t(0);
      const scalar_t apv = (Mode == 2 && edge_ok) ? ap[nb * 10 + p] : scalar_t(0);
      const scalar_t ay_lane = (Mode == 2 && edge_ok && p < 9) ? ay[e * 9 + p] : scalar_t(0);

      scalar_t gr_acc[C_FIXED];
      #pragma unroll
      for (int c = 0; c < C_FIXED; ++c) gr_acc[c] = scalar_t(0);

      for (int g = 0; g < 9; ++g) {
        const scalar_t yg = __shfl_sync(0xffffffffu, y_lane, grp_base + g);
        scalar_t w;
        if constexpr (Mode == 1) {
          w = yg * sp;
        } else {
          const scalar_t ayg = __shfl_sync(0xffffffffu, ay_lane, grp_base + g);
          w = ayg * sp + yg * apv;
        }
        if (w != scalar_t(0)) {
          const int gp_off = g * 10 + p;
          #pragma unroll
          for (int c = 0; c < C_FIXED; ++c) {
            gr_acc[c] += s_gd[c * 90 + gp_off] * w;
          }
        }
      }

      #pragma unroll
      for (int c = 0; c < C_FIXED; ++c) {
        scalar_t v = gr_acc[c];
        const scalar_t t1 = __shfl_down_sync(0xffffffffu, v, 1);
        if (active && ((p & 1) == 0)) v += t1;
        const scalar_t t2 = __shfl_down_sync(0xffffffffu, v, 2);
        if (active && (p == 0 || p == 4)) v += t2;
        const scalar_t t4 = __shfl_down_sync(0xffffffffu, v, 4);
        if (active && p == 0) v += t4;
        const scalar_t t8 = __shfl_down_sync(0xffffffffu, v, 8);
        if (edge_ok && p == 0) gr[e * C_FIXED + c] = v + t8;
      }
    }
    return;
  }

  // Mode 0: 1 warp per edge (30 active lanes = (g_sub in 0..2, p in 0..9))
  const int g_sub = grp;
  for (int64_t pos = begin + warp_id; pos < end; pos += nwarps) {
    const int64_t e = Ordered ? pos : order[pos];
    const int64_t nb = pj[e];

    const scalar_t y_lane = (lane < 9) ? y[e * 9 + lane] : scalar_t(0);
    const scalar_t phi_lane = (lane < 10) ? phi[nb * 10 + lane] : scalar_t(0);
    const scalar_t sp = __shfl_sync(0xffffffffu, phi_lane, p);

    scalar_t gr_acc[C_FIXED];
    #pragma unroll
    for (int c = 0; c < C_FIXED; ++c) gr_acc[c] = scalar_t(0);

    const scalar_t r_lane = (lane < C_FIXED) ? r[e * C_FIXED + lane] : scalar_t(0);
    scalar_t rl[C_FIXED];
    #pragma unroll
    for (int c = 0; c < C_FIXED; ++c) {
      rl[c] = __shfl_sync(0xffffffffu, r_lane, c);
    }
    scalar_t gp_acc = scalar_t(0);
    scalar_t* gy_e = gy + e * 9;

    for (int k = 0; k < 3; ++k) {
      const int g = k * 3 + g_sub;
      const scalar_t yg = __shfl_sync(0xffffffffu, y_lane, g);
      const scalar_t yp = active ? (yg * sp) : scalar_t(0);
      const int gp_off = g * 10 + p;
      scalar_t dot_r = scalar_t(0);
      #pragma unroll
      for (int c = 0; c < C_FIXED; ++c) {
        const scalar_t gdv = active ? s_gd[c * 90 + gp_off] : scalar_t(0);
        dot_r += gdv * rl[c];
        gr_acc[c] += gdv * yp;
      }
      gp_acc += dot_r * yg;

      scalar_t gy_t = active ? (dot_r * sp) : scalar_t(0);
      const scalar_t t1 = __shfl_down_sync(0xffffffffu, gy_t, 1);
      if (active && ((p & 1) == 0)) gy_t += t1;
      const scalar_t t2 = __shfl_down_sync(0xffffffffu, gy_t, 2);
      if (active && (p == 0 || p == 4)) gy_t += t2;
      const scalar_t t4 = __shfl_down_sync(0xffffffffu, gy_t, 4);
      if (active && p == 0) gy_t += t4;
      const scalar_t t8 = __shfl_down_sync(0xffffffffu, gy_t, 8);
      if (active && p == 0) {
        gy_e[g] = gy_t + t8;
      }
    }

    scalar_t* gr_e = gr + e * C_FIXED;
    #pragma unroll
    for (int c = 0; c < C_FIXED; ++c) {
      const scalar_t sum = warp_sum_32(gr_acc[c]);
      if (lane == 0) gr_e[c] = sum;
    }

    const scalar_t gp1 = __shfl_down_sync(0xffffffffu, gp_acc, 10);
    const scalar_t gp2 = __shfl_down_sync(0xffffffffu, gp_acc, 20);
    if (lane < 10) {
      const scalar_t tot = gp_acc + gp1 + gp2;
      if (tot != scalar_t(0)) atomicAdd(gp + nb * 10 + lane, tot);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Edge-parallel kernel for arbitrary (C, G, P) outside L2/O2
// ---------------------------------------------------------------------------
template <typename scalar_t, int Mode>
__global__ void edge_pull_generic_kernel(
    const int64_t* __restrict__ pi,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ r,
    const scalar_t* __restrict__ y,
    const scalar_t* __restrict__ phi,
    const scalar_t* __restrict__ gd,
    const scalar_t* __restrict__ ay,
    const scalar_t* __restrict__ ap,
    scalar_t* __restrict__ gr,
    scalar_t* __restrict__ gy,
    scalar_t* __restrict__ gp,
    int64_t edges, int C, int G, int P) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= edges) return;

  const int64_t ci = pi[e];
  const int64_t cj = pj[e];
  const int gp_total = G * P;
  const scalar_t* gd_i = gd + ci * (int64_t(C) * gp_total);
  const scalar_t* y_e = y + e * G;
  const scalar_t* phi_j = phi + cj * P;
  const scalar_t* r_e = r + e * C;
  scalar_t* gr_e = gr + e * C;

  if constexpr (Mode == 1) {
    for (int c = 0; c < C; ++c) {
      const scalar_t* gd_ic = gd_i + c * gp_total;
      scalar_t acc = scalar_t(0);
      for (int g = 0; g < G; ++g) {
        const scalar_t yg = y_e[g];
        for (int p = 0; p < P; ++p) {
          const scalar_t sp = phi_j[p];
          if (sp != scalar_t(0)) acc += gd_ic[g * P + p] * yg * sp;
        }
      }
      gr_e[c] = acc;
    }
  } else if constexpr (Mode == 2) {
    const scalar_t* ay_e = ay + e * G;
    const scalar_t* ap_j = ap + cj * P;
    for (int c = 0; c < C; ++c) {
      const scalar_t* gd_ic = gd_i + c * gp_total;
      scalar_t acc = scalar_t(0);
      for (int g = 0; g < G; ++g) {
        const scalar_t yg = y_e[g];
        const scalar_t ayg = ay_e[g];
        for (int p = 0; p < P; ++p) {
          acc += gd_ic[g * P + p] * (ayg * phi_j[p] + yg * ap_j[p]);
        }
      }
      gr_e[c] = acc;
    }
  } else {
    scalar_t* gy_e = gy + e * G;
    scalar_t* gp_j = gp + cj * P;
    for (int c = 0; c < C; ++c) gr_e[c] = scalar_t(0);
    for (int g = 0; g < G; ++g) gy_e[g] = scalar_t(0);
    for (int p = 0; p < P; ++p) {
      const scalar_t sp = phi_j[p];
      scalar_t gp_acc = scalar_t(0);
      for (int g = 0; g < G; ++g) {
        const scalar_t yg = y_e[g];
        scalar_t dot_r = scalar_t(0);
        for (int c = 0; c < C; ++c) {
          const scalar_t gd_v = gd_i[c * gp_total + g * P + p];
          dot_r += gd_v * r_e[c];
          if (sp != scalar_t(0)) gr_e[c] += gd_v * yg * sp;
        }
        gy_e[g] += dot_r * sp;
        gp_acc += dot_r * yg;
      }
      if (gp_acc != scalar_t(0)) atomicAdd(gp_j + p, gp_acc);
    }
  }
}

template <typename scalar_t, bool Adjoint, bool Ordered>
void launch_center_l2o2(
    const int64_t* order, const int64_t* starts, const int64_t* pj,
    const scalar_t* r, const scalar_t* y, const scalar_t* phi,
    const scalar_t* ar, const scalar_t* ay, const scalar_t* ap,
    scalar_t* out, int64_t atoms, int C, cudaStream_t stream) {
#define LAUNCH_C(CF) \
  center_sum_l2o2_multi_kernel<scalar_t, CF, Adjoint, Ordered> \
      <<<static_cast<unsigned>(atoms), dim3(32, CF), 0, stream>>>( \
          order, starts, pj, r, y, phi, ar, ay, ap, out, atoms)
  switch (C) {
    case 1: LAUNCH_C(1); break;
    case 2: LAUNCH_C(2); break;
    case 3: LAUNCH_C(3); break;
    case 4: LAUNCH_C(4); break;
    case 5: LAUNCH_C(5); break;
    default: {
      const dim3 grid{static_cast<unsigned>(atoms), static_cast<unsigned>(C)};
      center_sum_generic_kernel<scalar_t, Adjoint, Ordered><<<grid, 128, 0, stream>>>(
          order, starts, pj, r, y, phi, ar, ay, ap, out, atoms, C, 9, 10);
      break;
    }
  }
#undef LAUNCH_C
}

template <typename scalar_t, int Mode, bool Ordered>
void launch_edge_center_l2o2(
    const int64_t* order, const int64_t* starts, const int64_t* pj,
    const scalar_t* r, const scalar_t* y, const scalar_t* phi,
    const scalar_t* gd, const scalar_t* ay, const scalar_t* ap,
    scalar_t* gr, scalar_t* gy, scalar_t* gp,
    int64_t atoms, int C, cudaStream_t stream) {
#define LAUNCH_EC(CF) \
  edge_pull_center_l2o2_kernel<scalar_t, CF, Mode, Ordered> \
      <<<static_cast<unsigned>(atoms), 256, 0, stream>>>( \
          order, starts, pj, r, y, phi, gd, ay, ap, gr, gy, gp, atoms)
  switch (C) {
    case 1: LAUNCH_EC(1); break;
    case 2: LAUNCH_EC(2); break;
    case 3: LAUNCH_EC(3); break;
    case 4: LAUNCH_EC(4); break;
    case 5: LAUNCH_EC(5); break;
    case 6: LAUNCH_EC(6); break;
    case 7: LAUNCH_EC(7); break;
    case 8: LAUNCH_EC(8); break;
    case 9: LAUNCH_EC(9); break;
    default: break;
  }
#undef LAUNCH_EC
}

}  // namespace

at::Tensor spin_density_center(
    at::Tensor order, at::Tensor starts, at::Tensor pj,
    at::Tensor r, at::Tensor y, at::Tensor phi,
    at::Tensor ar, at::Tensor ay, at::Tensor ap, bool adjoint) {
  TORCH_CHECK(r.is_cuda() && (r.scalar_type() == at::kFloat || r.scalar_type() == at::kDouble) &&
              r.is_contiguous() && r.dim() == 2,
              "spin_density_center requires contiguous CUDA float32/float64 r");
  const auto edges = r.size(0);
  const auto C = r.size(1);
  const auto G = y.size(1);
  const auto atoms = phi.size(0);
  const auto P = phi.size(1);
  const bool ordered = (order.numel() == 0);
  TORCH_CHECK(starts.is_cuda() && starts.is_contiguous() && starts.scalar_type() == at::kLong &&
              starts.sizes() == at::IntArrayRef({atoms + 1}) &&
              pj.is_cuda() && pj.is_contiguous() && pj.scalar_type() == at::kLong &&
              pj.sizes() == at::IntArrayRef({edges}) &&
              (ordered || (order.is_cuda() && order.is_contiguous() &&
                           order.scalar_type() == at::kLong &&
                           order.sizes() == at::IntArrayRef({edges}))),
              "invalid spin_density_center indices");
  TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.scalar_type() == r.scalar_type() &&
              y.sizes() == at::IntArrayRef({edges, G}) &&
              phi.is_cuda() && phi.is_contiguous() && phi.scalar_type() == r.scalar_type() &&
              phi.sizes() == at::IntArrayRef({atoms, P}),
              "invalid spin_density_center y/phi");
  if (adjoint) {
    TORCH_CHECK(ar.is_cuda() && ar.is_contiguous() && ar.scalar_type() == r.scalar_type() &&
                ar.sizes() == r.sizes() &&
                ay.is_cuda() && ay.is_contiguous() && ay.scalar_type() == r.scalar_type() &&
                ay.sizes() == y.sizes() &&
                ap.is_cuda() && ap.is_contiguous() && ap.scalar_type() == r.scalar_type() &&
                ap.sizes() == phi.sizes(),
                "invalid spin_density_center adjoint operands");
  }

  c10::cuda::CUDAGuard guard(r.device());
  auto out = at::empty({atoms, C, G, P}, r.options());
  if (atoms > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(r.scalar_type(), "spin_density_center", [&] {
      const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
      const auto* st_ptr = starts.data_ptr<int64_t>();
      const auto* pj_ptr = pj.data_ptr<int64_t>();
      const auto* r_ptr = r.data_ptr<scalar_t>();
      const auto* y_ptr = y.data_ptr<scalar_t>();
      const auto* phi_ptr = phi.data_ptr<scalar_t>();
      const auto* ar_ptr = adjoint ? ar.data_ptr<scalar_t>() : nullptr;
      const auto* ay_ptr = adjoint ? ay.data_ptr<scalar_t>() : nullptr;
      const auto* ap_ptr = adjoint ? ap.data_ptr<scalar_t>() : nullptr;
      auto* out_ptr = out.data_ptr<scalar_t>();

      if (G == 9 && P == 10) {
        if (!adjoint && ordered) {
          launch_center_l2o2<scalar_t, false, true>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), stream);
        } else if (!adjoint && !ordered) {
          launch_center_l2o2<scalar_t, false, false>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), stream);
        } else if (adjoint && ordered) {
          launch_center_l2o2<scalar_t, true, true>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), stream);
        } else {
          launch_center_l2o2<scalar_t, true, false>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), stream);
        }
      } else {
        const dim3 grid{static_cast<unsigned>(atoms), static_cast<unsigned>(C)};
        if (!adjoint && ordered) {
          center_sum_generic_kernel<scalar_t, false, true><<<grid, 128, 0, stream>>>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), int(G), int(P));
        } else if (!adjoint && !ordered) {
          center_sum_generic_kernel<scalar_t, false, false><<<grid, 128, 0, stream>>>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), int(G), int(P));
        } else if (adjoint && ordered) {
          center_sum_generic_kernel<scalar_t, true, true><<<grid, 128, 0, stream>>>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), int(G), int(P));
        } else {
          center_sum_generic_kernel<scalar_t, true, false><<<grid, 128, 0, stream>>>(
              ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, ar_ptr, ay_ptr, ap_ptr,
              out_ptr, atoms, int(C), int(G), int(P));
        }
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

std::vector<at::Tensor> spin_density_edge(
    at::Tensor order, at::Tensor starts, at::Tensor pi, at::Tensor pj,
    at::Tensor r, at::Tensor y, at::Tensor phi, at::Tensor gd,
    at::Tensor ay, at::Tensor ap, int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2, "invalid density pullback mode");
  const auto edges = r.size(0);
  const auto C = r.size(1);
  const auto G = y.size(1);
  const auto atoms = phi.size(0);
  const auto P = phi.size(1);
  const bool ordered = (order.numel() == 0);

  c10::cuda::CUDAGuard guard(r.device());
  auto gr = at::empty_like(r);
  auto gy = mode ? at::empty({0}, r.options()) : at::empty_like(y);
  auto gp = mode ? at::empty({0}, r.options()) : at::zeros_like(phi);
  if (edges == 0) return {gr, gy, gp};

  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(r.scalar_type(), "spin_density_edge", [&] {
    if (G == 9 && P == 10 && C >= 1 && C <= 9 && atoms > 0) {
      const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
      const auto* st_ptr = starts.data_ptr<int64_t>();
      const auto* pj_ptr = pj.data_ptr<int64_t>();
      const auto* r_ptr = r.data_ptr<scalar_t>();
      const auto* y_ptr = y.data_ptr<scalar_t>();
      const auto* phi_ptr = phi.data_ptr<scalar_t>();
      const auto* gd_ptr = gd.data_ptr<scalar_t>();
      const auto* ay_ptr = (mode == 2) ? ay.data_ptr<scalar_t>() : nullptr;
      const auto* ap_ptr = (mode == 2) ? ap.data_ptr<scalar_t>() : nullptr;
      auto* gr_ptr = gr.data_ptr<scalar_t>();
      auto* gy_ptr = (mode == 0) ? gy.data_ptr<scalar_t>() : nullptr;
      auto* gp_ptr = (mode == 0) ? gp.data_ptr<scalar_t>() : nullptr;
      if (mode == 0) {
        if (ordered) launch_edge_center_l2o2<scalar_t, 0, true>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
        else         launch_edge_center_l2o2<scalar_t, 0, false>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
      } else if (mode == 1) {
        if (ordered) launch_edge_center_l2o2<scalar_t, 1, true>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
        else         launch_edge_center_l2o2<scalar_t, 1, false>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
      } else {
        if (ordered) launch_edge_center_l2o2<scalar_t, 2, true>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
        else         launch_edge_center_l2o2<scalar_t, 2, false>(ord_ptr, st_ptr, pj_ptr, r_ptr, y_ptr, phi_ptr, gd_ptr, ay_ptr, ap_ptr, gr_ptr, gy_ptr, gp_ptr, atoms, int(C), stream);
      }
    } else {
      const int blocks = int((edges + 127) / 128);
      if (mode == 0) {
        edge_pull_generic_kernel<scalar_t, 0><<<blocks, 128, 0, stream>>>(
            pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(),
            r.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
            gd.data_ptr<scalar_t>(), nullptr, nullptr,
            gr.data_ptr<scalar_t>(), gy.data_ptr<scalar_t>(), gp.data_ptr<scalar_t>(),
            edges, int(C), int(G), int(P));
      } else if (mode == 1) {
        edge_pull_generic_kernel<scalar_t, 1><<<blocks, 128, 0, stream>>>(
            pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(),
            r.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
            gd.data_ptr<scalar_t>(), nullptr, nullptr,
            gr.data_ptr<scalar_t>(), nullptr, nullptr,
            edges, int(C), int(G), int(P));
      } else {
        edge_pull_generic_kernel<scalar_t, 2><<<blocks, 128, 0, stream>>>(
            pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(),
            r.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), phi.data_ptr<scalar_t>(),
            gd.data_ptr<scalar_t>(), ay.data_ptr<scalar_t>(), ap.data_ptr<scalar_t>(),
            gr.data_ptr<scalar_t>(), nullptr, nullptr,
            edges, int(C), int(G), int(P));
      }
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gr, gy, gp};
}
