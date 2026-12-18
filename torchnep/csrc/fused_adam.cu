#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cmath>

namespace {

__device__ __forceinline__ int find_param(const int64_t* __restrict__ offsets,
                                          int num_params, int64_t idx) {
  int lo = 0, hi = num_params;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (offsets[mid] <= idx) lo = mid;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, off);
  }
  return v;
}

template <typename scalar_t>
__global__ void zero_grads_kernel(const int64_t* __restrict__ grad_ptrs,
                                  const int64_t* __restrict__ offsets,
                                  int num_params, int64_t total_numel) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) return;
  const int p = find_param(offsets, num_params, idx);
  scalar_t* gptr = reinterpret_cast<scalar_t*>(grad_ptrs[p]);
  if (gptr != nullptr) {
    gptr[idx - offsets[p]] = scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void pack_grads_kernel(const int64_t* __restrict__ grad_ptrs,
                                  const int64_t* __restrict__ offsets,
                                  int num_params, int64_t total_numel,
                                  scalar_t* __restrict__ flat_grad) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) return;
  const int p = find_param(offsets, num_params, idx);
  const scalar_t* gptr = reinterpret_cast<const scalar_t*>(grad_ptrs[p]);
  flat_grad[idx] = (gptr != nullptr) ? gptr[idx - offsets[p]] : scalar_t(0);
}

template <typename scalar_t, bool FLAT_GRAD>
__global__ void grad_norm_partial_kernel(
    const int64_t* __restrict__ grad_ptrs,
    const int64_t* __restrict__ offsets,
    const scalar_t* __restrict__ flat_grad,
    int num_params, int64_t total_numel,
    double* __restrict__ partial) {
  __shared__ double warp_sums[8];
  double sum = 0.0;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_numel; idx += stride) {
    double g = 0.0;
    if constexpr (FLAT_GRAD) {
      g = double(flat_grad[idx]);
    } else {
      const int p = find_param(offsets, num_params, idx);
      const scalar_t* gptr = reinterpret_cast<const scalar_t*>(grad_ptrs[p]);
      if (gptr != nullptr) g = double(gptr[idx - offsets[p]]);
    }
    sum += g * g;
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  sum = warp_sum_d(sum);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  double total = (threadIdx.x < nwarps) ? warp_sums[lane] : 0.0;
  if (warp == 0) {
    total = warp_sum_d(total);
    if (lane == 0) partial[blockIdx.x] = total;
  }
}

template <typename scalar_t>
__global__ void grad_norm_finalize_kernel(
    const double* __restrict__ partial, int n_blocks,
    const double* __restrict__ lr_t,
    double beta1, double beta2, double eps, double weight_decay,
    double max_grad_norm, bool decoupled_wd,
    double* __restrict__ step_t,       // [1] float64 GPU step counter
    scalar_t* __restrict__ n_bad_t,    // [1]
    scalar_t* __restrict__ max_gn_t,   // [1]
    double* __restrict__ acc_t,        // [acc_len] or nullptr
    const double* __restrict__ metrics_t,  // [acc_len] or nullptr
    int acc_len,
    double* __restrict__ step_buf) {   // [7]: clip, step_size, bc2_sqrt, wd_mul, ok, gn, lr
  __shared__ double warp_sums[4];
  double sum = 0.0;
  for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
    sum += partial[i];
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  sum = warp_sum_d(sum);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  double sq = (threadIdx.x < nwarps) ? warp_sums[lane] : 0.0;
  if (warp == 0) {
    sq = warp_sum_d(sq);
    if (lane == 0) {
      const double gn = sqrt(sq);
      const bool ok = isfinite(gn);
      if (ok) {
        const double new_step = step_t[0] + 1.0;
        step_t[0] = new_step;
        const double lr = lr_t[0];
        double clip = 1.0;
        if (max_grad_norm > 0.0) {
          const double c = max_grad_norm / (gn + 1e-6);
          if (c < 1.0) clip = c;
        }
        const double bc1 = 1.0 - pow(beta1, new_step);
        const double bc2 = 1.0 - pow(beta2, new_step);
        step_buf[0] = clip;
        step_buf[1] = lr / bc1;
        step_buf[2] = sqrt(bc2);
        step_buf[3] = decoupled_wd ? (1.0 - lr * weight_decay) : weight_decay;
        step_buf[4] = 1.0;
        step_buf[5] = gn;
        step_buf[6] = lr;
        const scalar_t gn_s = scalar_t(gn);
        if (gn_s > max_gn_t[0]) max_gn_t[0] = gn_s;
      } else {
        step_buf[0] = 0.0;
        step_buf[1] = 0.0;
        step_buf[2] = 1.0;
        step_buf[3] = 1.0;
        step_buf[4] = 0.0;
        step_buf[5] = gn;
        step_buf[6] = 0.0;
        n_bad_t[0] = n_bad_t[0] + scalar_t(1);
      }
    }
  }
  __syncthreads();
  if (acc_len > 0 && acc_t != nullptr && metrics_t != nullptr &&
      step_buf[4] > 0.5) {
    for (int i = threadIdx.x; i < acc_len; i += blockDim.x) {
      acc_t[i] += metrics_t[i];
    }
  }
}

template <typename scalar_t, bool FLAT_GRAD>
__global__ void fused_amsgrad_update_kernel(
    const int64_t* __restrict__ param_ptrs,
    const int64_t* __restrict__ grad_ptrs,
    const int64_t* __restrict__ m_ptrs,
    const int64_t* __restrict__ v_ptrs,
    const int64_t* __restrict__ vmax_ptrs,
    const int64_t* __restrict__ offsets,
    const scalar_t* __restrict__ flat_grad,
    const double* __restrict__ step_buf,
    int num_params, int64_t total_numel,
    double beta1, double beta2, double eps, bool decoupled_wd,
    const double* __restrict__ extra_wd_flat, bool has_extra_wd,
    double weight_decay) {
  if (step_buf[4] < 0.5) return;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) return;

  const int p_idx = find_param(offsets, num_params, idx);
  const int64_t local = idx - offsets[p_idx];
  scalar_t g;
  if constexpr (FLAT_GRAD) {
    g = flat_grad[idx];
  } else {
    const scalar_t* gptr = reinterpret_cast<const scalar_t*>(grad_ptrs[p_idx]);
    if (gptr == nullptr) return;
    g = gptr[local];
  }

  scalar_t* pptr = reinterpret_cast<scalar_t*>(param_ptrs[p_idx]);
  scalar_t* mptr = reinterpret_cast<scalar_t*>(m_ptrs[p_idx]);
  scalar_t* vptr = reinterpret_cast<scalar_t*>(v_ptrs[p_idx]);
  scalar_t* vmptr = reinterpret_cast<scalar_t*>(vmax_ptrs[p_idx]);

  const scalar_t clip = scalar_t(step_buf[0]);
  const scalar_t step_size = scalar_t(step_buf[1]);
  const scalar_t bc2_sqrt = scalar_t(step_buf[2]);
  const scalar_t wd_arg = scalar_t(step_buf[3]);
  const scalar_t b1 = scalar_t(beta1);
  const scalar_t b2 = scalar_t(beta2);
  const scalar_t one_m_b1 = scalar_t(1.0 - beta1);
  const scalar_t one_m_b2 = scalar_t(1.0 - beta2);
  const scalar_t eps_s = scalar_t(eps);

  scalar_t p = pptr[local];
  g = g * clip;
  const double extra_wd = has_extra_wd ? extra_wd_flat[idx] : 0.0;
  if (decoupled_wd) {
    const scalar_t wd_mul = (extra_wd != 0.0)
                                ? scalar_t(1.0 - step_buf[6] * (weight_decay + extra_wd))
                                : wd_arg;
    p = p * wd_mul;
  } else {
    const scalar_t eff_wd = (extra_wd != 0.0)
                                ? scalar_t(weight_decay + extra_wd)
                                : wd_arg;
    if (eff_wd != scalar_t(0)) {
      g = g + eff_wd * p;
    }
  }
  const scalar_t m = b1 * mptr[local] + one_m_b1 * g;
  const scalar_t v = b2 * vptr[local] + one_m_b2 * g * g;
  const scalar_t vm_old = vmptr[local];
  const scalar_t vmax = (v > vm_old) ? v : vm_old;
  const scalar_t denom = sqrt(vmax) / bc2_sqrt + eps_s;
  p = p - step_size * (m / denom);

  pptr[local] = p;
  mptr[local] = m;
  vptr[local] = v;
  vmptr[local] = vmax;
}

}  // namespace

void fused_zero_grads_cuda(at::Tensor grad_ptrs, at::Tensor offsets,
                           int64_t total_numel, int64_t dtype_code) {
  if (total_numel <= 0) return;
  c10::cuda::CUDAGuard guard(grad_ptrs.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int num_params = int(grad_ptrs.numel());
  const int blocks = int((total_numel + 255) / 256);
  if (dtype_code == 0) {
    zero_grads_kernel<float><<<blocks, 256, 0, stream>>>(
        grad_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
        num_params, total_numel);
  } else {
    zero_grads_kernel<double><<<blocks, 256, 0, stream>>>(
        grad_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
        num_params, total_numel);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_pack_grads_cuda(at::Tensor grad_ptrs, at::Tensor offsets,
                           at::Tensor flat_grad) {
  const int64_t total_numel = flat_grad.numel();
  if (total_numel <= 0) return;
  c10::cuda::CUDAGuard guard(flat_grad.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int num_params = int(grad_ptrs.numel());
  const int blocks = int((total_numel + 255) / 256);
  AT_DISPATCH_FLOATING_TYPES(flat_grad.scalar_type(), "fused_pack_grads", [&] {
    pack_grads_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
        grad_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
        num_params, total_numel, flat_grad.data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_clip_amsgrad_step_cuda(
    at::Tensor param_ptrs, at::Tensor grad_ptrs, at::Tensor m_ptrs,
    at::Tensor v_ptrs, at::Tensor vmax_ptrs, at::Tensor offsets,
    at::Tensor flat_grad, bool use_flat_grad,
    at::Tensor partial_buf, at::Tensor step_buf,
    at::Tensor lr_t, at::Tensor step_t,
    at::Tensor n_bad_t, at::Tensor max_gn_t,
    at::Tensor acc_t, at::Tensor metrics_t,
    at::Tensor extra_wd_flat,
    int64_t total_numel, double beta1, double beta2, double eps,
    double weight_decay, double max_grad_norm, bool decoupled_wd) {
  if (total_numel <= 0) return;
  TORCH_CHECK(step_buf.numel() >= 7, "step_buf requires at least 7 entries");
  TORCH_CHECK(extra_wd_flat.scalar_type() == at::kDouble,
              "extra_wd_flat must be float64");
  TORCH_CHECK(extra_wd_flat.is_contiguous(),
              "extra_wd_flat must be contiguous");
  TORCH_CHECK(extra_wd_flat.numel() == 0 || extra_wd_flat.numel() == total_numel,
              "extra_wd_flat length mismatch");
  const bool has_extra_wd = (extra_wd_flat.numel() == total_numel);
  if (has_extra_wd) {
    TORCH_CHECK(extra_wd_flat.device() == param_ptrs.device(),
                "extra_wd_flat device mismatch");
  }
  const double* extra_wd_ptr =
      has_extra_wd ? extra_wd_flat.data_ptr<double>() : nullptr;
  c10::cuda::CUDAGuard guard(param_ptrs.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int num_params = int(param_ptrs.numel());
  const int n_red = int(std::min<int64_t>(
      partial_buf.numel(), (total_numel + 255) / 256));
  const int acc_len = (acc_t.numel() > 0 && metrics_t.numel() == acc_t.numel())
                          ? int(acc_t.numel())
                          : 0;

  AT_DISPATCH_FLOATING_TYPES(n_bad_t.scalar_type(), "fused_clip_amsgrad_step", [&] {
    if (use_flat_grad) {
      grad_norm_partial_kernel<scalar_t, true><<<n_red, 256, 0, stream>>>(
          nullptr, nullptr, flat_grad.data_ptr<scalar_t>(),
          num_params, total_numel, partial_buf.data_ptr<double>());
    } else {
      grad_norm_partial_kernel<scalar_t, false><<<n_red, 256, 0, stream>>>(
          grad_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), nullptr,
          num_params, total_numel, partial_buf.data_ptr<double>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    grad_norm_finalize_kernel<scalar_t><<<1, 128, 0, stream>>>(
        partial_buf.data_ptr<double>(), n_red,
        lr_t.data_ptr<double>(),
        beta1, beta2, eps, weight_decay, max_grad_norm, decoupled_wd,
        step_t.data_ptr<double>(),
        n_bad_t.data_ptr<scalar_t>(), max_gn_t.data_ptr<scalar_t>(),
        acc_len > 0 ? acc_t.data_ptr<double>() : nullptr,
        acc_len > 0 ? metrics_t.data_ptr<double>() : nullptr,
        acc_len, step_buf.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int blocks = int((total_numel + 255) / 256);
    if (use_flat_grad) {
      fused_amsgrad_update_kernel<scalar_t, true><<<blocks, 256, 0, stream>>>(
          param_ptrs.data_ptr<int64_t>(), nullptr,
          m_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          vmax_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
          flat_grad.data_ptr<scalar_t>(), step_buf.data_ptr<double>(),
          num_params, total_numel, beta1, beta2, eps, decoupled_wd,
          extra_wd_ptr, has_extra_wd, weight_decay);
    } else {
      fused_amsgrad_update_kernel<scalar_t, false><<<blocks, 256, 0, stream>>>(
          param_ptrs.data_ptr<int64_t>(), grad_ptrs.data_ptr<int64_t>(),
          m_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          vmax_ptrs.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
          nullptr, step_buf.data_ptr<double>(),
          num_params, total_numel, beta1, beta2, eps, decoupled_wd,
          extra_wd_ptr, has_extra_wd, weight_decay);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}
