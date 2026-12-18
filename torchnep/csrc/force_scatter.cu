#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

namespace {

template <typename scalar_t, bool ComputeVirial>
__global__ void force_virial_scatter_fwd_kernel(
    const int64_t* __restrict__ pi,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ rij,
    const scalar_t* __restrict__ g,
    scalar_t* __restrict__ forces,
    scalar_t* __restrict__ virial,
    int64_t edges) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool valid = (e < edges);
  const int64_t i_val = valid ? pi[e] : -1;
  const scalar_t gx = valid ? g[e * 3] : scalar_t(0);
  const scalar_t gy = valid ? g[e * 3 + 1] : scalar_t(0);
  const scalar_t gz = valid ? g[e * 3 + 2] : scalar_t(0);

  // Exact 8-lane warp combine on pi (cuts atomic traffic 8x when pi is sorted,
  // 100% exact for arbitrary pi order and partial tail warps).
  scalar_t igx = gx, igy = gy, igz = gz;
  bool emit_i = valid;
  const int lane = int(threadIdx.x) & 31;
  #pragma unroll
  for (int bit = 1; bit <= 4; bit <<= 1) {
    const int64_t peer_i = __shfl_xor_sync(0xffffffffu, i_val, bit);
    const int peer_emit = __shfl_xor_sync(0xffffffffu, int(emit_i), bit);
    const scalar_t px = __shfl_xor_sync(0xffffffffu, igx, bit);
    const scalar_t py = __shfl_xor_sync(0xffffffffu, igy, bit);
    const scalar_t pz = __shfl_xor_sync(0xffffffffu, igz, bit);
    if (emit_i && peer_emit && peer_i == i_val) {
      if ((lane & bit) == 0) {
        igx += px;
        igy += py;
        igz += pz;
      } else {
        emit_i = false;
      }
    }
  }

  if (emit_i) {
    scalar_t* fi = forces + i_val * 3;
    atomicAdd(fi, igx);
    atomicAdd(fi + 1, igy);
    atomicAdd(fi + 2, igz);
  }
  if (!valid) return;

  const int64_t j = pj[e];
  scalar_t* fj = forces + j * 3;
  atomicAdd(fj, -gx);
  atomicAdd(fj + 1, -gy);
  atomicAdd(fj + 2, -gz);

  if constexpr (ComputeVirial) {
    const scalar_t rx = -rij[e * 3];
    const scalar_t ry = -rij[e * 3 + 1];
    const scalar_t rz = -rij[e * 3 + 2];
    scalar_t* vj = virial + j * 9;
    atomicAdd(vj,     rx * gx);
    atomicAdd(vj + 1, rx * gy);
    atomicAdd(vj + 2, rx * gz);
    atomicAdd(vj + 3, ry * gx);
    atomicAdd(vj + 4, ry * gy);
    atomicAdd(vj + 5, ry * gz);
    atomicAdd(vj + 6, rz * gx);
    atomicAdd(vj + 7, rz * gy);
    atomicAdd(vj + 8, rz * gz);
  }
}

template <typename scalar_t, bool HasForces, bool HasVirial>
__global__ void force_virial_scatter_bwd_kernel(
    const int64_t* __restrict__ pi,
    const int64_t* __restrict__ pj,
    const scalar_t* __restrict__ rij,
    const scalar_t* __restrict__ grad_forces,
    const scalar_t* __restrict__ grad_virial,
    scalar_t* __restrict__ grad_g,
    int64_t edges) {
  const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= edges) return;

  const int64_t j = pj[e];
  scalar_t dx = scalar_t(0), dy = scalar_t(0), dz = scalar_t(0);

  if constexpr (HasForces) {
    const int64_t i = pi[e];
    const scalar_t* fi = grad_forces + i * 3;
    const scalar_t* fj = grad_forces + j * 3;
    dx = fi[0] - fj[0];
    dy = fi[1] - fj[1];
    dz = fi[2] - fj[2];
  }
  if constexpr (HasVirial) {
    const scalar_t rx = rij[e * 3];
    const scalar_t ry = rij[e * 3 + 1];
    const scalar_t rz = rij[e * 3 + 2];
    const scalar_t* vj = grad_virial + j * 9;
    dx -= rx * vj[0] + ry * vj[3] + rz * vj[6];
    dy -= rx * vj[1] + ry * vj[4] + rz * vj[7];
    dz -= rx * vj[2] + ry * vj[5] + rz * vj[8];
  }

  grad_g[e * 3] = dx;
  grad_g[e * 3 + 1] = dy;
  grad_g[e * 3 + 2] = dz;
}

}  // namespace

void force_virial_scatter_fwd_cuda(
    at::Tensor pi, at::Tensor pj, at::Tensor rij, at::Tensor g,
    at::Tensor forces, at::Tensor virial, bool compute_virial) {
  const auto edges = pi.size(0);
  if (edges == 0) return;
  TORCH_CHECK(g.is_cuda() && g.is_contiguous() && rij.is_cuda() && rij.is_contiguous() &&
              pi.is_cuda() && pi.is_contiguous() && pj.is_cuda() && pj.is_contiguous() &&
              forces.is_cuda() && forces.is_contiguous() &&
              (g.scalar_type() == at::kFloat || g.scalar_type() == at::kDouble),
              "invalid force_virial_scatter_fwd_cuda operands");
  c10::cuda::CUDAGuard guard(g.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = int((edges + 255) / 256);
  AT_DISPATCH_FLOATING_TYPES(g.scalar_type(), "force_virial_scatter_fwd", [&] {
    if (compute_virial) {
      force_virial_scatter_fwd_kernel<scalar_t, true><<<blocks, 256, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(),
          rij.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(),
          forces.data_ptr<scalar_t>(), virial.data_ptr<scalar_t>(), edges);
    } else {
      force_virial_scatter_fwd_kernel<scalar_t, false><<<blocks, 256, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(),
          rij.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(),
          forces.data_ptr<scalar_t>(), nullptr, edges);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor force_virial_scatter_bwd_cuda(
    at::Tensor pi, at::Tensor pj, at::Tensor rij,
    at::Tensor grad_forces, at::Tensor grad_virial,
    bool has_forces, bool has_virial) {
  const auto edges = pi.size(0);
  c10::cuda::CUDAGuard guard(rij.device());
  auto grad_g = at::empty({edges, 3}, rij.options());
  if (edges == 0) return grad_g;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int blocks = int((edges + 255) / 256);
  AT_DISPATCH_FLOATING_TYPES(rij.scalar_type(), "force_virial_scatter_bwd", [&] {
    const auto* gf = has_forces ? grad_forces.data_ptr<scalar_t>() : nullptr;
    const auto* gv = has_virial ? grad_virial.data_ptr<scalar_t>() : nullptr;
    if (has_forces && has_virial) {
      force_virial_scatter_bwd_kernel<scalar_t, true, true><<<blocks, 256, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
          gf, gv, grad_g.data_ptr<scalar_t>(), edges);
    } else if (has_forces) {
      force_virial_scatter_bwd_kernel<scalar_t, true, false><<<blocks, 256, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
          gf, gv, grad_g.data_ptr<scalar_t>(), edges);
    } else if (has_virial) {
      force_virial_scatter_bwd_kernel<scalar_t, false, true><<<blocks, 256, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(), rij.data_ptr<scalar_t>(),
          gf, gv, grad_g.data_ptr<scalar_t>(), edges);
    } else {
      grad_g.zero_();
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return grad_g;
}
