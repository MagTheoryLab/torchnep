#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int threads = 128;
constexpr int lanes_per_edge = 16;

__device__ __forceinline__ float sum_half_warp(float value, unsigned mask) {
  #pragma unroll
  for (int offset = 8; offset; offset >>= 1)
    value += __shfl_down_sync(mask, value, offset, lanes_per_edge);
  return value;
}

// Ten lanes own the ten spin components. Reduce within one edge while its
// three radial channels and nine harmonics are still in registers.
template<int mode>
__global__ void edge_pull(const int64_t* pi, const int64_t* pj, const float* radial,
                          const float* geom, const float* phi, const float* density_grad,
                          const float* geom_adjoint, const float* spin_adjoint,
                          float* gr, float* gy, float* gp, int edges, int atoms) {
  const int edge = blockIdx.x * (threads / lanes_per_edge) + threadIdx.x / lanes_per_edge;
  if (edge >= edges) return;
  const auto center = pi[edge], neighbor = pj[edge];
  CUDA_KERNEL_ASSERT(center >= 0 && center < atoms && neighbor >= 0 && neighbor < atoms);
  const int i = int(center), j = int(neighbor), p = threadIdx.x % lanes_per_edge;
  const unsigned mask = 0xffffu << (threadIdx.x & 16);
  const float spin = p < 10 ? phi[j * 10 + p] : 0.f;
  const float ds = mode == 2 && p < 10 ? spin_adjoint[j * 10 + p] : 0.f;
  float partial[3] = {}, spin_grad = 0.f, r[3];
  if constexpr (mode == 0) {
    #pragma unroll
    for (int c = 0; c < 3; ++c) r[c] = radial[edge * 3 + c];
  }
  #pragma unroll
  for (int g = 0; g < 9; ++g) {
    const float y = geom[edge * 9 + g];
    const float weight = mode == 2 ? geom_adjoint[edge * 9 + g] * spin + y * ds : y * spin;
    float combined = 0.f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float d = p < 10 ? density_grad[((i * 3 + c) * 9 + g) * 10 + p] : 0.f;
      partial[c] += d * weight;
      if constexpr (mode == 0) combined += r[c] * d;
    }
    if constexpr (mode == 0) {
      const float sum = sum_half_warp(combined * spin, mask);
      if (p == 0) gy[edge * 9 + g] = sum;
      spin_grad += combined * y;
    }
  }
  if constexpr (mode == 0) {
    if (p < 10) atomicAdd(gp + j * 10 + p, spin_grad);
  }
  #pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float sum = sum_half_warp(partial[c], mask);
    if (p == 0) gr[edge * 3 + c] = sum;
  }
}
}  // namespace

std::vector<at::Tensor> spin_density_edge(
    at::Tensor pi, at::Tensor pj, at::Tensor r, at::Tensor y, at::Tensor phi,
    at::Tensor gd, at::Tensor ay, at::Tensor ap, int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 2 && r.is_cuda() && r.dim() == 2 && r.size(1) == 3
              && phi.dim() == 2 && phi.size(1) == 10, "invalid spin density edge layout");
  const auto edges = r.size(0), atoms = phi.size(0);
  TORCH_CHECK(edges <= INT32_MAX / 10 && atoms <= INT32_MAX / 270
              && y.sizes() == at::IntArrayRef({edges, 9})
              && gd.sizes() == at::IntArrayRef({atoms, 3, 9, 10})
              && (mode != 2 || (ay.sizes() == y.sizes() && ap.sizes() == phi.sizes())),
              "invalid spin density edge operands");
  for (const auto& t : {pi, pj})
    TORCH_CHECK(t.device() == r.device() && t.scalar_type() == at::kLong &&
                t.is_contiguous() && t.dim() == 1 && t.numel() == edges, "invalid spin edge indices");
  for (const auto& t : {r, y, phi, gd, ay, ap})
    TORCH_CHECK(t.device() == r.device() && t.scalar_type() == at::kFloat &&
                t.is_contiguous(), "expected contiguous CUDA float32 factors");
  c10::cuda::CUDAGuard guard(r.device());
  auto gr = at::empty_like(r);
  auto gy = mode == 0 ? at::empty_like(y) : at::empty({0}, r.options());
  auto gp = mode == 0 ? at::zeros_like(phi) : at::empty({0}, r.options());
  if (edges) {
    const auto blocks = (edges + threads / lanes_per_edge - 1) / (threads / lanes_per_edge);
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto specialization) {
      edge_pull<decltype(specialization)::value><<<blocks, threads, 0, stream>>>(
          pi.data_ptr<int64_t>(), pj.data_ptr<int64_t>(), r.data_ptr<float>(), y.data_ptr<float>(),
          phi.data_ptr<float>(), gd.data_ptr<float>(), ay.data_ptr<float>(), ap.data_ptr<float>(),
          gr.data_ptr<float>(), gy.data_ptr<float>(), gp.data_ptr<float>(), int(edges), int(atoms));
    };
    if (mode == 0) launch(std::integral_constant<int, 0>{});
    else if (mode == 1) launch(std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 2>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {gr, gy, gp};
}
