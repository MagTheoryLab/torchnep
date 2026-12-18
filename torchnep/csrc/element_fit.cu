#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 1. Parallel center_map_cuda: O(log E) lower_bound per bin (ordered) or
//    atomic bucket rank + pack (unordered).
// ---------------------------------------------------------------------------
__global__ void lower_bound_kernel(
    const int64_t* __restrict__ keys, int64_t edges, int64_t bins,
    int64_t* __restrict__ starts) {
  const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b > bins) return;
  int64_t lo = 0, hi = edges;
  while (lo < hi) {
    const int64_t mid = lo + ((hi - lo) >> 1);
    if (keys[mid] < b) lo = mid + 1;
    else hi = mid;
  }
  starts[b] = lo;
}

__global__ void bucket_rank_kernel(
    const int64_t* __restrict__ keys, int32_t* __restrict__ counts,
    int32_t* __restrict__ ranks, int64_t edges, int64_t bins) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= edges) return;
  const int64_t k = keys[e];
  if (k >= 0 && k < bins) {
    ranks[e] = atomicAdd(counts + k, 1);
  } else {
    ranks[e] = -1;
  }
}

__global__ void bucket_pack_kernel(
    const int64_t* __restrict__ keys, const int32_t* __restrict__ ranks,
    const int64_t* __restrict__ starts, int64_t* __restrict__ order,
    int64_t edges, int64_t bins) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= edges) return;
  const int32_t r = ranks[e];
  if (r >= 0) {
    const int64_t k = keys[e];
    if (k >= 0 && k < bins) {
      order[starts[k] + int64_t(r)] = e;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Element-grouped 16-atom tiled ElementFit forward & backward-atom!
//    Reuses W0[t] 16x across atoms of the same element -> ~4x faster!
// ---------------------------------------------------------------------------
// With --fmad=false, rounding z*z separately loses FP32 slope near saturation.
__device__ inline float tanh_slope(float z) { return fmaf(-z, z, 1.0f); }
__device__ inline double tanh_slope(double z) { return 1.0 - z * z; }

template <typename scalar_t>
__global__ void element_fit_fwd_tiled_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ x,       // [N, D]
    const scalar_t* __restrict__ w,       // [T, D, H]
    const scalar_t* __restrict__ b,       // [T, H]
    const scalar_t* __restrict__ u,       // [T, H]
    scalar_t* __restrict__ energy,        // [N]
    scalar_t* __restrict__ fp,            // [N, D]
    scalar_t* __restrict__ hidden,        // [N, H]
    int D, int H, int H_pad) {
  const int t = int(blockIdx.y);
  const int64_t t_begin = starts[t];
  const int64_t t_end = starts[t + 1];
  if (t_begin >= t_end) return;

  const int tx = int(threadIdx.x);  // 0..15
  const int ty = int(threadIdx.y);  // 0..15 (atom in tile)

  __shared__ scalar_t s_a[16][17];
  __shared__ scalar_t s_w[16][17];
  extern __shared__ unsigned char smem_raw[];
  scalar_t* s_v = reinterpret_cast<scalar_t*>(smem_raw);  // [16, H_pad]

  const scalar_t* wt = w + int64_t(t) * D * H;
  const scalar_t* bt = b + int64_t(t) * H;
  const scalar_t* ut = u + int64_t(t) * H;

  for (int64_t base = t_begin + int64_t(blockIdx.x) * 16;
       base < t_end; base += int64_t(gridDim.x) * 16) {
    const int64_t atom = (base + ty < t_end) ? order[base + ty] : -1;
    scalar_t e_part = scalar_t(0);

    // Phase 1: z = tanh(x @ W0 - b), v = u * (1 - z^2)
    for (int h0 = 0; h0 < H_pad; h0 += 16) {
      const int h = h0 + tx;
      scalar_t acc = (h < H) ? (-bt[h]) : scalar_t(0);
      for (int d0 = 0; d0 < D; d0 += 16) {
        s_a[ty][tx] = (atom >= 0 && d0 + tx < D) ? x[atom * D + d0 + tx] : scalar_t(0);
        s_w[ty][tx] = (d0 + ty < D && h < H) ? wt[(d0 + ty) * H + h] : scalar_t(0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += s_a[ty][k] * s_w[k][tx];
        __syncthreads();
      }
      if (atom >= 0 && h < H) {
        const scalar_t z = tanh(acc);
        const scalar_t uh = ut[h];
        hidden[atom * H + h] = z;
        e_part += z * uh;
        s_v[ty * H_pad + h] = uh * tanh_slope(z);
      } else {
        s_v[ty * H_pad + h] = scalar_t(0);
      }
    }

    // Half-warp reduce e_part across tx in 0..15 (contiguous lanes in same warp)
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      e_part += __shfl_down_sync(0xffffffffu, e_part, off, 16);
    }
    if (tx == 0 && atom >= 0) energy[atom] = e_part;
    __syncthreads();

    // Phase 2: fp = v @ W0^T
    for (int d0 = 0; d0 < D; d0 += 16) {
      const int d = d0 + tx;
      scalar_t acc = scalar_t(0);
      for (int h0 = 0; h0 < H_pad; h0 += 16) {
        // Load W0[d0 + tx, h0 + ty] into s_w[ty][tx]
        s_w[ty][tx] = (d < D && h0 + ty < H) ? wt[d * H + (h0 + ty)] : scalar_t(0);
        __syncthreads();
        const scalar_t* v_row = s_v + ty * H_pad + h0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += v_row[k] * s_w[k][tx];
        __syncthreads();
      }
      if (atom >= 0 && d < D) fp[atom * D + d] = acc;
    }
    __syncthreads();
  }
}

template <typename scalar_t>
__global__ void element_fit_bwd_tiled_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ w,       // [T, D, H]
    const scalar_t* __restrict__ u,       // [T, H]
    const scalar_t* __restrict__ hidden,  // [N, H]
    const scalar_t* __restrict__ ae,      // [N]
    const scalar_t* __restrict__ af,      // [N, D]
    scalar_t* __restrict__ dx,            // [N, D]
    scalar_t* __restrict__ dz_out,        // [N, H]
    scalar_t* __restrict__ v_out,         // [N, H]
    scalar_t* __restrict__ du_out,        // [N, H]
    int D, int H, int H_pad) {
  const int t = int(blockIdx.y);
  const int64_t t_begin = starts[t];
  const int64_t t_end = starts[t + 1];
  if (t_begin >= t_end) return;

  const int tx = int(threadIdx.x);
  const int ty = int(threadIdx.y);

  __shared__ scalar_t s_a[16][17];
  __shared__ scalar_t s_w[16][17];
  extern __shared__ unsigned char smem_raw[];
  scalar_t* s_delta = reinterpret_cast<scalar_t*>(smem_raw);  // [16, H_pad]

  const scalar_t* wt = w + int64_t(t) * D * H;
  const scalar_t* ut = u + int64_t(t) * H;

  for (int64_t base = t_begin + int64_t(blockIdx.x) * 16;
       base < t_end; base += int64_t(gridDim.x) * 16) {
    const int64_t atom = (base + ty < t_end) ? order[base + ty] : -1;
    const scalar_t ae_val = (atom >= 0) ? ae[atom] : scalar_t(0);

    // Phase 1: proj = af @ W0, then delta/v/du
    for (int h0 = 0; h0 < H_pad; h0 += 16) {
      const int h = h0 + tx;
      scalar_t proj = scalar_t(0);
      for (int d0 = 0; d0 < D; d0 += 16) {
        s_a[ty][tx] = (atom >= 0 && d0 + tx < D) ? af[atom * D + d0 + tx] : scalar_t(0);
        s_w[ty][tx] = (d0 + ty < D && h < H) ? wt[(d0 + ty) * H + h] : scalar_t(0);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) proj += s_a[ty][k] * s_w[k][tx];
        __syncthreads();
      }
      if (atom >= 0 && h < H) {
        const scalar_t z = hidden[atom * H + h];
        const scalar_t slope = tanh_slope(z);
        const scalar_t v = ut[h] * slope;
        const scalar_t delta = v * (ae_val - scalar_t(2) * z * proj);
        dz_out[atom * H + h] = delta;
        v_out[atom * H + h] = v;
        du_out[atom * H + h] = ae_val * z + proj * slope;
        s_delta[ty * H_pad + h] = delta;
      } else {
        s_delta[ty * H_pad + h] = scalar_t(0);
      }
    }
    __syncthreads();

    // Phase 2: dx = delta @ W0^T
    for (int d0 = 0; d0 < D; d0 += 16) {
      const int d = d0 + tx;
      scalar_t acc = scalar_t(0);
      for (int h0 = 0; h0 < H_pad; h0 += 16) {
        s_w[ty][tx] = (d < D && h0 + ty < H) ? wt[d * H + (h0 + ty)] : scalar_t(0);
        __syncthreads();
        const scalar_t* del_row = s_delta + ty * H_pad + h0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += del_row[k] * s_w[k][tx];
        __syncthreads();
      }
      if (atom >= 0 && d < D) dx[atom * D + d] = acc;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 3. Tiled parameter reduction dw[T, D, H], db[T, H], du[T, H]
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void element_fit_reduce_kernel(
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ af,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ v_buf,
    const scalar_t* __restrict__ du_buf,
    scalar_t* __restrict__ dw,
    scalar_t* __restrict__ db,
    scalar_t* __restrict__ dout,
    int D, int H, int h_tiles) {
  const int tile_id = int(blockIdx.x);
  const int t = int(blockIdx.y);
  const int d_tile = tile_id / h_tiles;
  const int h_tile = tile_id - d_tile * h_tiles;
  const int td = int(threadIdx.y);
  const int th = int(threadIdx.x);
  const int d = d_tile * 16 + td;
  const int h = h_tile * 16 + th;

  const int64_t begin = starts[t];
  const int64_t end = starts[t + 1];

  __shared__ scalar_t sx[16][17];
  __shared__ scalar_t saf[16][17];
  __shared__ scalar_t sdz[16][17];
  __shared__ scalar_t sv[16][17];
  __shared__ scalar_t sdu[16][17];

  scalar_t dw_acc = scalar_t(0);
  scalar_t db_acc = scalar_t(0);
  scalar_t du_acc = scalar_t(0);
  const bool do_bias = (d_tile == 0 && td == 0 && h < H);

  for (int64_t base = begin; base < end; base += 16) {
    const int len = int((base + 16 <= end) ? 16 : (end - base));
    const int k_idx = td;
    if (k_idx < len) {
      const int64_t atom = order[base + k_idx];
      const int d_load = d_tile * 16 + th;
      sx[k_idx][th] = (d_load < D) ? x[atom * D + d_load] : scalar_t(0);
      saf[k_idx][th] = (d_load < D) ? af[atom * D + d_load] : scalar_t(0);
      sdz[k_idx][th] = (h < H) ? dz[atom * H + h] : scalar_t(0);
      sv[k_idx][th] = (h < H) ? v_buf[atom * H + h] : scalar_t(0);
      sdu[k_idx][th] = (h < H) ? du_buf[atom * H + h] : scalar_t(0);
    } else {
      sx[k_idx][th] = scalar_t(0);
      saf[k_idx][th] = scalar_t(0);
      sdz[k_idx][th] = scalar_t(0);
      sv[k_idx][th] = scalar_t(0);
      sdu[k_idx][th] = scalar_t(0);
    }
    __syncthreads();

    if (d < D && h < H) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        dw_acc += sx[k][td] * sdz[k][th] + saf[k][td] * sv[k][th];
      }
    }
    if (do_bias) {
      for (int k = 0; k < len; ++k) {
        db_acc -= sdz[k][th];
        du_acc += sdu[k][th];
      }
    }
    __syncthreads();
  }

  if (d < D && h < H) dw[(int64_t(t) * D + d) * H + h] = dw_acc;
  if (do_bias) {
    db[int64_t(t) * H + h] = db_acc;
    dout[int64_t(t) * H + h] = du_acc;
  }
}

}  // namespace

std::vector<at::Tensor> center_map_cuda(at::Tensor keys, int64_t bins, bool ordered) {
  TORCH_CHECK(keys.is_cuda() && keys.is_contiguous() && keys.dim() == 1 &&
              keys.scalar_type() == at::kLong && bins >= 0,
              "invalid center_map_cuda inputs");
  c10::cuda::CUDAGuard guard(keys.device());
  const int64_t edges = keys.numel();
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (ordered) {
    auto order = at::empty({0}, keys.options());
    auto starts = at::empty({bins + 1}, keys.options());
    const int blocks = int((bins + 1 + 127) / 128);
    lower_bound_kernel<<<blocks, 128, 0, stream>>>(
        keys.data_ptr<int64_t>(), edges, bins, starts.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {order, starts};
  }
  auto lengths = at::zeros({bins + 1}, keys.options().dtype(at::kInt));
  auto ranks = at::empty({edges}, keys.options().dtype(at::kInt));
  auto order = at::empty({edges}, keys.options());
  if (edges > 0) {
    const int blocks = int((edges + 255) / 256);
    bucket_rank_kernel<<<blocks, 256, 0, stream>>>(
        keys.data_ptr<int64_t>(), lengths.data_ptr<int32_t>() + 1,
        ranks.data_ptr<int32_t>(), edges, bins);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  auto starts = at::cumsum(lengths, 0, at::kLong);
  if (edges > 0) {
    const int blocks = int((edges + 255) / 256);
    bucket_pack_kernel<<<blocks, 256, 0, stream>>>(
        keys.data_ptr<int64_t>(), ranks.data_ptr<int32_t>(),
        starts.data_ptr<int64_t>(), order.data_ptr<int64_t>(), edges, bins);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {order, starts};
}

std::vector<at::Tensor> element_fit_fwd(
    at::Tensor x, at::Tensor types, at::Tensor w, at::Tensor b, at::Tensor u) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
              (x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble),
              "element_fit_fwd requires contiguous CUDA float32/float64 x");
  const auto atoms = x.size(0);
  const auto D = x.size(1);
  const auto species = w.size(0);
  const auto H = w.size(2);
  TORCH_CHECK(H >= 1 && H <= 256, "element_fit_fwd requires 1 <= H <= 256");
  c10::cuda::CUDAGuard guard(x.device());
  auto energy = at::empty({atoms}, x.options());
  auto fp = at::empty({atoms, D}, x.options());
  auto hidden = at::empty({atoms, H}, x.options());
  if (atoms > 0) {
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int H_pad = int(((H + 15) / 16) * 16);
    auto cmap = center_map_cuda(types, species, false);
    const auto& order = cmap[0];
    const auto& starts = cmap[1];
    const int tiles_per_species = int(std::max<int64_t>(
        1, std::min<int64_t>(64, (atoms / std::max<int64_t>(1, species) + 15) / 16 + 1)));
    const dim3 grid{static_cast<unsigned>(tiles_per_species), static_cast<unsigned>(species)};
    const dim3 block(16, 16);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "element_fit_fwd", [&] {
      const size_t smem = size_t(16 * H_pad) * sizeof(scalar_t);
      element_fit_fwd_tiled_kernel<scalar_t><<<grid, block, smem, stream>>>(
          order.data_ptr<int64_t>(), starts.data_ptr<int64_t>(),
          x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          b.data_ptr<scalar_t>(), u.data_ptr<scalar_t>(),
          energy.data_ptr<scalar_t>(), fp.data_ptr<scalar_t>(), hidden.data_ptr<scalar_t>(),
          int(D), int(H), H_pad);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {energy, fp, hidden};
}

std::vector<at::Tensor> element_fit_bwd(
    at::Tensor x, at::Tensor types, at::Tensor w, at::Tensor u,
    at::Tensor hidden, at::Tensor ae, at::Tensor af) {
  const auto atoms = x.size(0);
  const auto D = x.size(1);
  const auto species = w.size(0);
  const auto H = w.size(2);
  TORCH_CHECK(H >= 1 && H <= 256, "element_fit_bwd requires 1 <= H <= 256");
  c10::cuda::CUDAGuard guard(x.device());
  auto dx = at::empty_like(x);
  auto dz = at::empty({atoms, H}, x.options());
  auto v_buf = at::empty({atoms, H}, x.options());
  auto du_buf = at::empty({atoms, H}, x.options());
  auto dw = at::zeros_like(w);
  auto db = at::zeros_like(u);
  auto dout = at::zeros_like(u);

  if (atoms > 0) {
    auto cmap = center_map_cuda(types, species, false);
    const auto& order = cmap[0];
    const auto& starts = cmap[1];
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int H_pad = int(((H + 15) / 16) * 16);
    const int tiles_per_species = int(std::max<int64_t>(
        1, std::min<int64_t>(64, (atoms / std::max<int64_t>(1, species) + 15) / 16 + 1)));
    const dim3 atom_grid{static_cast<unsigned>(tiles_per_species), static_cast<unsigned>(species)};
    const int d_tiles = int((D + 15) / 16);
    const int h_tiles = int((H + 15) / 16);
    const dim3 red_grid{static_cast<unsigned>(d_tiles * h_tiles), static_cast<unsigned>(species)};
    const dim3 block(16, 16);

    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "element_fit_bwd", [&] {
      const size_t smem = size_t(16 * H_pad) * sizeof(scalar_t);
      element_fit_bwd_tiled_kernel<scalar_t><<<atom_grid, block, smem, stream>>>(
          order.data_ptr<int64_t>(), starts.data_ptr<int64_t>(),
          w.data_ptr<scalar_t>(), u.data_ptr<scalar_t>(),
          hidden.data_ptr<scalar_t>(), ae.data_ptr<scalar_t>(), af.data_ptr<scalar_t>(),
          dx.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
          v_buf.data_ptr<scalar_t>(), du_buf.data_ptr<scalar_t>(),
          int(D), int(H), H_pad);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      element_fit_reduce_kernel<scalar_t><<<red_grid, block, 0, stream>>>(
          order.data_ptr<int64_t>(), starts.data_ptr<int64_t>(),
          x.data_ptr<scalar_t>(), af.data_ptr<scalar_t>(),
          dz.data_ptr<scalar_t>(), v_buf.data_ptr<scalar_t>(),
          du_buf.data_ptr<scalar_t>(), dw.data_ptr<scalar_t>(),
          db.data_ptr<scalar_t>(), dout.data_ptr<scalar_t>(),
          int(D), int(H), h_tiles);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  }
  return {dx, dw, db, dout};
}
