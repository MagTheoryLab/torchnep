#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <vector>

std::vector<at::Tensor> center_map_cuda(at::Tensor keys, int64_t bins, bool ordered);

namespace {

template <typename scalar_t>
__device__ __forceinline__ scalar_t warp_sum(scalar_t val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffffu, val, offset);
  return val;
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t basis_deriv_lane(
    scalar_t basis_lane, const int32_t* map_idx, const scalar_t* map_fac,
    int axis_offset, int lane) {
  const int j0 = map_idx[axis_offset + lane];
  const int j1 = map_idx[axis_offset + 32 + lane];
  const scalar_t c0 = map_fac[axis_offset + lane];
  const scalar_t c1 = map_fac[axis_offset + 32 + lane];
  const scalar_t b0 = __shfl_sync(0xffffffffu, basis_lane, j0);
  const scalar_t b1 = __shfl_sync(0xffffffffu, basis_lane, j1);
  return c0 * b0 + c1 * b1;
}

// ---------------------------------------------------------------------------
// 1. Atomic-free angular moments s[N, R, num_lm] = sum_{e: pi[e]==i} gn[e, r] * blm[e, m]
//    and its exact backward d_gn[E, R] = sum_m ds[pi[e], r, m] * blm[e, m]
// ---------------------------------------------------------------------------
template <typename scalar_t, int R_FIXED, bool Ordered>
__global__ void angular_moments_fwd_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ gn,
    const scalar_t* __restrict__ blm,
    scalar_t* __restrict__ s_out,
    int64_t centers, int R, int num_lm) {
  const int64_t center = int64_t(blockIdx.x);
  const int m = int(threadIdx.x);
  if (center >= centers || m >= num_lm) return;

  const int64_t begin = starts[center];
  const int64_t end = starts[center + 1];

  if constexpr (R_FIXED > 0) {
    scalar_t acc[R_FIXED];
    #pragma unroll
    for (int r = 0; r < R_FIXED; ++r) acc[r] = scalar_t(0);
    for (int64_t pos = begin; pos < end; ++pos) {
      const int64_t e = Ordered ? pos : order[pos];
      const scalar_t bm = blm[e * num_lm + m];
      const scalar_t* ge = gn + e * R_FIXED;
      #pragma unroll
      for (int r = 0; r < R_FIXED; ++r) acc[r] += ge[r] * bm;
    }
    scalar_t* dst = s_out + center * (int64_t(R_FIXED) * num_lm);
    #pragma unroll
    for (int r = 0; r < R_FIXED; ++r) dst[r * num_lm + m] = acc[r];
  } else {
    for (int r = 0; r < R; ++r) {
      scalar_t acc = scalar_t(0);
      for (int64_t pos = begin; pos < end; ++pos) {
        const int64_t e = Ordered ? pos : order[pos];
        acc += gn[e * R + r] * blm[e * num_lm + m];
      }
      s_out[(center * R + r) * num_lm + m] = acc;
    }
  }
}

// Center-grouped backward of angular_moments: loads grad_s[center, R, num_lm] ONCE into smem!
template <typename scalar_t, bool Ordered>
__global__ void angular_moments_bwd_center_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ grad_s,
    const scalar_t* __restrict__ blm,
    scalar_t* __restrict__ grad_gn,
    int64_t centers, int R, int num_lm) {
  const int64_t center = int64_t(blockIdx.x);
  if (center >= centers) return;
  const int64_t begin = starts[center];
  const int64_t end = starts[center + 1];
  if (begin >= end) return;

  extern __shared__ unsigned char smem_raw[];
  scalar_t* s_gs = reinterpret_cast<scalar_t*>(smem_raw);
  const int rlm = R * num_lm;
  const scalar_t* gs_src = grad_s + center * rlm;
  for (int i = int(threadIdx.x); i < rlm; i += int(blockDim.x)) {
    s_gs[i] = gs_src[i];
  }
  __syncthreads();

  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int nwarps = int(blockDim.x) >> 5;
  for (int64_t pos = begin + warp_id; pos < end; pos += nwarps) {
    const int64_t e = Ordered ? pos : order[pos];
    const scalar_t bm = (lane < num_lm) ? blm[e * num_lm + lane] : scalar_t(0);
    for (int r = 0; r < R; ++r) {
      const scalar_t prod = (lane < num_lm) ? (s_gs[r * num_lm + lane] * bm) : scalar_t(0);
      const scalar_t sum = warp_sum(prod);
      if (lane == 0) grad_gn[e * R + r] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Center-grouped edge force: loads weights[center, R, num_lm] ONCE into smem!
//    40x fewer global reads of weights[i]!
// ---------------------------------------------------------------------------
template <typename scalar_t, bool Ordered>
__global__ void angular_edge_force_center_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ rij,
    const scalar_t* __restrict__ inv,
    const scalar_t* __restrict__ basis,
    const scalar_t* __restrict__ weights,
    const scalar_t* __restrict__ radial,
    const scalar_t* __restrict__ radial_prime,
    const int32_t* __restrict__ map_idx,
    const scalar_t* __restrict__ map_fac,
    scalar_t* __restrict__ out,
    int64_t centers, int R, int num_lm) {
  const int64_t center = int64_t(blockIdx.x);
  if (center >= centers) return;
  const int64_t begin = starts[center];
  const int64_t end = starts[center + 1];
  if (begin >= end) return;

  extern __shared__ unsigned char smem_raw[];
  scalar_t* s_w = reinterpret_cast<scalar_t*>(smem_raw);
  const int rlm = R * num_lm;
  const scalar_t* w_src = weights + center * rlm;
  for (int i = int(threadIdx.x); i < rlm; i += int(blockDim.x)) {
    s_w[i] = w_src[i];
  }
  __syncthreads();

  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int nwarps = int(blockDim.x) >> 5;

  for (int64_t pos = begin + warp_id; pos < end; pos += nwarps) {
    const int64_t e = Ordered ? pos : order[pos];
    const scalar_t b_lane = (lane < num_lm) ? basis[e * num_lm + lane]
                          : (lane == 24 ? scalar_t(1) : scalar_t(0));
    scalar_t w_gn = scalar_t(0);
    scalar_t w_gnp = scalar_t(0);
    if (lane < num_lm) {
      const scalar_t* re = radial + e * R;
      const scalar_t* rpe = radial_prime + e * R;
      for (int r = 0; r < R; ++r) {
        const scalar_t wr = s_w[r * num_lm + lane];
        w_gn += wr * re[r];
        w_gnp += wr * rpe[r];
      }
    }
    const scalar_t dbx = basis_deriv_lane(b_lane, map_idx, map_fac, 0, lane);
    const scalar_t dby = basis_deriv_lane(b_lane, map_idx, map_fac, 64, lane);
    const scalar_t dbz = basis_deriv_lane(b_lane, map_idx, map_fac, 128, lane);

    const scalar_t radial_scalar = warp_sum((lane < num_lm) ? (w_gnp * b_lane) : scalar_t(0));
    const scalar_t gx = warp_sum((lane < num_lm) ? (w_gn * dbx) : scalar_t(0));
    const scalar_t gy = warp_sum((lane < num_lm) ? (w_gn * dby) : scalar_t(0));
    const scalar_t gz = warp_sum((lane < num_lm) ? (w_gn * dbz) : scalar_t(0));

    if (lane == 0) {
      const double rx = double(rij[e * 3]);
      const double ry = double(rij[e * 3 + 1]);
      const double rz = double(rij[e * 3 + 2]);
      const double inv_e = double(inv[e]);
      const double hx = rx * inv_e;
      const double hy = ry * inv_e;
      const double hz = rz * inv_e;
      const double proj = double(gx) * hx + double(gy) * hy + double(gz) * hz;
      const double rs = double(radial_scalar);
      out[e * 3]     = scalar_t(rs * hx + (double(gx) - proj * hx) * inv_e);
      out[e * 3 + 1] = scalar_t(rs * hy + (double(gy) - proj * hy) * inv_e);
      out[e * 3 + 2] = scalar_t(rs * hz + (double(gz) - proj * hz) * inv_e);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. FUSED Center-grouped backward: computes dg, dgp, AND accumulates dw[center, R, num_lm]
//    IN ONE SINGLE KERNEL LAUNCH with ZERO intermediate tensors.
// ---------------------------------------------------------------------------
template <typename scalar_t, bool Ordered>
__global__ void angular_fused_backward_center_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ rij,
    const scalar_t* __restrict__ inv,
    const scalar_t* __restrict__ basis,
    const scalar_t* __restrict__ weights,
    const scalar_t* __restrict__ radial,
    const scalar_t* __restrict__ radial_prime,
    const scalar_t* __restrict__ pull,
    const int32_t* __restrict__ map_idx,
    const scalar_t* __restrict__ map_fac,
    scalar_t* __restrict__ dw,
    scalar_t* __restrict__ dg,
    scalar_t* __restrict__ dgp,
    int64_t centers, int R, int num_lm) {
  const int64_t center = int64_t(blockIdx.x);
  if (center >= centers) return;
  const int64_t begin = starts[center];
  const int64_t end = starts[center + 1];
  const int rlm = R * num_lm;
  if (begin >= end) {
    scalar_t* dw_c = dw + center * rlm;
    for (int i = int(threadIdx.x); i < rlm; i += int(blockDim.x)) dw_c[i] = scalar_t(0);
    return;
  }

  // Shared memory layout:
  //   s_w[R * num_lm]  (loaded ONCE!)
  //   s_dw[4][R * num_lm] (per-warp private dw accumulators -> ZERO atomicAdd!)
  // For R=5, num_lm=24, FP64: (1 + 4) * 120 * 8 = 4,800 bytes!
  extern __shared__ unsigned char smem_raw[];
  scalar_t* s_w = reinterpret_cast<scalar_t*>(smem_raw);
  scalar_t* s_dw_all = s_w + rlm;

  const scalar_t* w_src = weights + center * rlm;
  for (int i = int(threadIdx.x); i < rlm; i += int(blockDim.x)) {
    s_w[i] = w_src[i];
  }
  const int nwarps = int(blockDim.x) >> 5;
  for (int i = int(threadIdx.x); i < nwarps * rlm; i += int(blockDim.x)) {
    s_dw_all[i] = scalar_t(0);
  }
  __syncthreads();

  const int warp_id = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  scalar_t* my_dw = s_dw_all + warp_id * rlm;

  for (int64_t pos = begin + warp_id; pos < end; pos += nwarps) {
    const int64_t e = Ordered ? pos : order[pos];
    const double rx = double(rij[e * 3]);
    const double ry = double(rij[e * 3 + 1]);
    const double rz = double(rij[e * 3 + 2]);
    const double inv_e = double(inv[e]);
    const double hx = rx * inv_e;
    const double hy = ry * inv_e;
    const double hz = rz * inv_e;
    const double px = double(pull[e * 3]);
    const double py = double(pull[e * 3 + 1]);
    const double pz = double(pull[e * 3 + 2]);
    const double h_dot_p = hx * px + hy * py + hz * pz;
    const double tx = (px - h_dot_p * hx) * inv_e;
    const double ty = (py - h_dot_p * hy) * inv_e;
    const double tz = (pz - h_dot_p * hz) * inv_e;
    const double r_coeff = h_dot_p;

    const scalar_t b_lane = (lane < num_lm) ? basis[e * num_lm + lane]
                          : (lane == 24 ? scalar_t(1) : scalar_t(0));
    const scalar_t dbx = basis_deriv_lane(b_lane, map_idx, map_fac, 0, lane);
    const scalar_t dby = basis_deriv_lane(b_lane, map_idx, map_fac, 64, lane);
    const scalar_t dbz = basis_deriv_lane(b_lane, map_idx, map_fac, 128, lane);

    const scalar_t ap = (lane < num_lm)
        ? scalar_t(double(dbx) * tx + double(dby) * ty + double(dbz) * tz)
        : scalar_t(0);
    const scalar_t rp = (lane < num_lm) ? scalar_t(double(b_lane) * r_coeff) : scalar_t(0);

    const scalar_t* re = radial + e * R;
    const scalar_t* rpe = radial_prime + e * R;
    for (int r = 0; r < R; ++r) {
      const scalar_t w = (lane < num_lm) ? s_w[r * num_lm + lane] : scalar_t(0);
      const scalar_t g_sum = warp_sum(w * ap);
      const scalar_t gp_sum = warp_sum(w * rp);
      if (lane == 0) {
        dg[e * R + r] = g_sum;
        dgp[e * R + r] = gp_sum;
      }
      if (lane < num_lm) {
        my_dw[r * num_lm + lane] += ap * re[r] + rp * rpe[r];
      }
    }
  }
  __syncthreads();

  scalar_t* dw_c = dw + center * rlm;
  for (int i = int(threadIdx.x); i < rlm; i += int(blockDim.x)) {
    scalar_t sum = scalar_t(0);
    for (int w = 0; w < nwarps; ++w) sum += s_dw_all[w * rlm + i];
    dw_c[i] = sum;
  }
}

}  // namespace

at::Tensor angular_moments_fwd_cuda(
    at::Tensor pi, at::Tensor gn, at::Tensor blm, int64_t centers, bool ordered) {
  const auto edges = pi.size(0);
  const auto R = gn.size(1);
  const auto num_lm = blm.size(1);
  TORCH_CHECK(gn.is_cuda() && gn.is_contiguous() && blm.is_cuda() && blm.is_contiguous() &&
              gn.scalar_type() == blm.scalar_type() &&
              (gn.scalar_type() == at::kFloat || gn.scalar_type() == at::kDouble) &&
              num_lm > 0 && num_lm <= 32 && R > 0 &&
              gn.size(0) == edges && blm.size(0) == edges,
              "invalid angular_moments_fwd_cuda operands");
  c10::cuda::CUDAGuard guard(gn.device());
  auto s_out = at::zeros({centers, R, num_lm}, gn.options());
  if (centers > 0 && edges > 0) {
    auto cmap = center_map_cuda(pi, centers, ordered);
    const auto& order = cmap[0];
    const auto& starts = cmap[1];
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(gn.scalar_type(), "angular_moments_fwd", [&] {
      const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
      if (R == 5) {
        if (ordered) {
          angular_moments_fwd_kernel<scalar_t, 5, true><<<static_cast<unsigned>(centers), 32, 0, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), gn.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
              s_out.data_ptr<scalar_t>(), centers, 5, int(num_lm));
        } else {
          angular_moments_fwd_kernel<scalar_t, 5, false><<<static_cast<unsigned>(centers), 32, 0, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), gn.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
              s_out.data_ptr<scalar_t>(), centers, 5, int(num_lm));
        }
      } else {
        if (ordered) {
          angular_moments_fwd_kernel<scalar_t, 0, true><<<static_cast<unsigned>(centers), 32, 0, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), gn.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
              s_out.data_ptr<scalar_t>(), centers, int(R), int(num_lm));
        } else {
          angular_moments_fwd_kernel<scalar_t, 0, false><<<static_cast<unsigned>(centers), 32, 0, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), gn.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
              s_out.data_ptr<scalar_t>(), centers, int(R), int(num_lm));
        }
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return s_out;
}

at::Tensor angular_moments_bwd_cuda(
    at::Tensor pi, at::Tensor grad_s, at::Tensor blm, bool ordered) {
  const auto edges = pi.size(0);
  const auto centers = grad_s.size(0);
  const auto R = grad_s.size(1);
  const auto num_lm = grad_s.size(2);
  c10::cuda::CUDAGuard guard(grad_s.device());
  auto grad_gn = at::empty({edges, R}, grad_s.options());
  if (edges > 0 && centers > 0) {
    auto cmap = center_map_cuda(pi, centers, ordered);
    const auto& order = cmap[0];
    const auto& starts = cmap[1];
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(grad_s.scalar_type(), "angular_moments_bwd", [&] {
      const size_t smem = size_t(R * num_lm) * sizeof(scalar_t);
      const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
      if (ordered) {
        angular_moments_bwd_center_kernel<scalar_t, true><<<static_cast<unsigned>(centers), 128, smem, stream>>>(
            ord_ptr, starts.data_ptr<int64_t>(), grad_s.data_ptr<scalar_t>(),
            blm.data_ptr<scalar_t>(), grad_gn.data_ptr<scalar_t>(),
            centers, int(R), int(num_lm));
      } else {
        angular_moments_bwd_center_kernel<scalar_t, false><<<static_cast<unsigned>(centers), 128, smem, stream>>>(
            ord_ptr, starts.data_ptr<int64_t>(), grad_s.data_ptr<scalar_t>(),
            blm.data_ptr<scalar_t>(), grad_gn.data_ptr<scalar_t>(),
            centers, int(R), int(num_lm));
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return grad_gn;
}

at::Tensor angular_edge_force_cuda(
    at::Tensor pi, at::Tensor rij, at::Tensor inv, at::Tensor basis,
    at::Tensor weights, at::Tensor radial, at::Tensor radial_prime,
    at::Tensor map_idx, at::Tensor map_fac, bool ordered) {
  const auto edges = pi.size(0);
  const auto centers = weights.size(0);
  const auto R = weights.size(1);
  const auto num_lm = weights.size(2);
  TORCH_CHECK(rij.is_cuda() && rij.is_contiguous() &&
              (rij.scalar_type() == at::kFloat || rij.scalar_type() == at::kDouble) &&
              num_lm > 0 && num_lm <= 24 && R > 0 &&
              size_t(R * num_lm) * sizeof(double) <= 40960 &&
              map_idx.scalar_type() == at::kInt && map_idx.is_contiguous() &&
              map_fac.scalar_type() == rij.scalar_type() && map_fac.is_contiguous(),
              "invalid angular_edge_force_cuda operands");
  c10::cuda::CUDAGuard guard(rij.device());
  auto out = at::empty_like(rij);
  if (edges > 0 && centers > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto cmap = center_map_cuda(pi, centers, ordered);
    const auto& order = cmap[0];
    const auto& starts = cmap[1];
    AT_DISPATCH_FLOATING_TYPES(rij.scalar_type(), "angular_edge_force", [&] {
      const size_t smem = size_t(R * num_lm) * sizeof(scalar_t);
      const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
      if (ordered) {
        angular_edge_force_center_kernel<scalar_t, true><<<static_cast<unsigned>(centers), 128, smem, stream>>>(
            ord_ptr, starts.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
            inv.data_ptr<scalar_t>(), basis.data_ptr<scalar_t>(),
            weights.data_ptr<scalar_t>(), radial.data_ptr<scalar_t>(),
            radial_prime.data_ptr<scalar_t>(), map_idx.data_ptr<int32_t>(),
            map_fac.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            centers, int(R), int(num_lm));
      } else {
        angular_edge_force_center_kernel<scalar_t, false><<<static_cast<unsigned>(centers), 128, smem, stream>>>(
            ord_ptr, starts.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
            inv.data_ptr<scalar_t>(), basis.data_ptr<scalar_t>(),
            weights.data_ptr<scalar_t>(), radial.data_ptr<scalar_t>(),
            radial_prime.data_ptr<scalar_t>(), map_idx.data_ptr<int32_t>(),
            map_fac.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
            centers, int(R), int(num_lm));
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

std::vector<at::Tensor> angular_edge_backward_cuda(
    at::Tensor pi, at::Tensor rij, at::Tensor inv, at::Tensor basis,
    at::Tensor weights, at::Tensor radial, at::Tensor radial_prime,
    at::Tensor pull, at::Tensor map_idx, at::Tensor map_fac, bool ordered) {
  const auto edges = pi.size(0);
  const auto centers = weights.size(0);
  const auto R = weights.size(1);
  const auto num_lm = weights.size(2);
  constexpr int warps_per_block = 4;
  TORCH_CHECK(size_t(1 + warps_per_block) * size_t(R * num_lm) * sizeof(double) <= 40960,
              "angular_edge_backward_cuda shared memory limit exceeded");
  c10::cuda::CUDAGuard guard(rij.device());
  auto dw = at::zeros_like(weights);
  auto dg = at::empty_like(radial);
  auto dgp = at::empty_like(radial_prime);
  if (centers == 0 || edges == 0) {
    return {dw, dg, dgp};
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto cmap = center_map_cuda(pi, centers, ordered);
  const auto& order = cmap[0];
  const auto& starts = cmap[1];

  AT_DISPATCH_FLOATING_TYPES(rij.scalar_type(), "angular_edge_backward", [&] {
    const size_t smem = size_t(1 + warps_per_block) * size_t(R * num_lm) * sizeof(scalar_t);
    const auto* ord_ptr = ordered ? nullptr : order.data_ptr<int64_t>();
    if (ordered) {
      angular_fused_backward_center_kernel<scalar_t, true>
          <<<static_cast<unsigned>(centers), warps_per_block * 32, smem, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
              inv.data_ptr<scalar_t>(), basis.data_ptr<scalar_t>(),
              weights.data_ptr<scalar_t>(), radial.data_ptr<scalar_t>(),
              radial_prime.data_ptr<scalar_t>(), pull.data_ptr<scalar_t>(),
              map_idx.data_ptr<int32_t>(), map_fac.data_ptr<scalar_t>(),
              dw.data_ptr<scalar_t>(), dg.data_ptr<scalar_t>(), dgp.data_ptr<scalar_t>(),
              centers, int(R), int(num_lm));
    } else {
      angular_fused_backward_center_kernel<scalar_t, false>
          <<<static_cast<unsigned>(centers), warps_per_block * 32, smem, stream>>>(
              ord_ptr, starts.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
              inv.data_ptr<scalar_t>(), basis.data_ptr<scalar_t>(),
              weights.data_ptr<scalar_t>(), radial.data_ptr<scalar_t>(),
              radial_prime.data_ptr<scalar_t>(), pull.data_ptr<scalar_t>(),
              map_idx.data_ptr<int32_t>(), map_fac.data_ptr<scalar_t>(),
              dw.data_ptr<scalar_t>(), dg.data_ptr<scalar_t>(), dgp.data_ptr<scalar_t>(),
              centers, int(R), int(num_lm));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {dw, dg, dgp};
}
