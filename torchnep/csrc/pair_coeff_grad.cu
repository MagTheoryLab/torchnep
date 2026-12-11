#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>

namespace {
constexpr int tile = 256;
constexpr int basis_width = 9;
constexpr int max_pairs = 81;

// Pack one tile by the ordered type pair. A warp reduces one coefficient
// over just the edges of that pair, issuing one global atomic per tile.
template<int channels, bool joint, bool compact = (channels == 8)>
__global__ void reduce_pairs(const float* basis, const float* upstream, const float* basis2, const float* upstream2,
                             const int64_t* pair, int64_t edges, int pairs, float* output,
                             const float* magnetic = nullptr, const float* magnetic_slope = nullptr,
                             float* magnetic_output = nullptr) {
    __shared__ int counts[max_pairs], starts[max_pairs], active[max_pairs], num_active, order[tile];
    __shared__ float b[joint ? 2 : 1][basis_width][tile], g[joint ? 2 : 1][channels][tile];
    using Scan = cub::BlockScan<int, tile>;
    __shared__ typename Scan::TempStorage scan;

    const int tid = threadIdx.x;
    const int64_t first = int64_t(blockIdx.x) * tile;
    const int length = int(edges - first < tile ? edges - first : tile);
    if (tid < pairs) counts[tid] = 0;
    if (!tid) num_active = 0;
    __syncthreads();
    int type = 0, rank = 0;
    if (tid < length) {
        const auto key = pair[first + tid];
        CUDA_KERNEL_ASSERT(key >= 0 && key < pairs);
        type = int(key);
        rank = atomicAdd(counts + type, 1);
    }
    __syncthreads();
    const int count = tid < pairs ? counts[tid] : 0;
    int start;
    Scan(scan).ExclusiveSum(count, start);
    if (count) {
        starts[tid] = start;
        active[atomicAdd(&num_active, 1)] = tid;
    }
    __syncthreads();
    if (tid < length) order[tid] = starts[type] + rank;
    __syncthreads();
    if constexpr (compact) {
        // Reconstruct the basis in shared memory once for both coefficient tables.
        static_assert(joint);
        if (tid < length) {
            const float* f = basis + (first + tid) * 4;
            const int dest = order[tid];
            const float x = f[0], dx = f[1], cutoff = f[2], dc = f[3];
            float prev = 1, curr = x, prev_u = 0, curr_u = 1;
            b[0][0][dest] = cutoff;
            b[1][0][dest] = dc;
            #pragma unroll
            for (int k = 1; k < basis_width; ++k) {
                const float core = 0.5f * (curr + 1);
                b[0][k][dest] = core * cutoff;
                b[1][k][dest] = 0.5f * (k * curr_u) * dx * cutoff + core * dc;
                const float next = 2 * x * curr - prev, next_u = 2 * x * curr_u - prev_u;
                prev = curr;
                curr = next;
                prev_u = curr_u;
                curr_u = next_u;
            }
        }
        for (int i = tid; i < length * 5; i += tile) {
            const int c = i % 5, dest = order[i / 5];
            g[0][c][dest] = upstream[first * 5 + i];
            g[1][c][dest] = upstream2[first * 5 + i];
        }
        if constexpr (channels == 8) {
            for (int i = tid; i < length * 3; i += tile) {
                const int c = 5 + i % 3, dest = order[i / 3];
                g[0][c][dest] = magnetic[first * 3 + i];
                g[1][c][dest] = magnetic_slope[first * 3 + i];
            }
        }
    } else {
        for (int i = tid; i < length * basis_width; i += tile) {
            const int k = i % basis_width, dest = order[i / basis_width];
            b[0][k][dest] = basis[first * basis_width + i];
            if constexpr (joint) b[1][k][dest] = basis2[first * basis_width + i];
        }
        for (int i = tid; i < length * channels; i += tile) {
            const int c = i % channels, dest = order[i / channels];
            g[0][c][dest] = upstream[first * channels + i];
            if constexpr (joint) g[1][c][dest] = upstream2[first * channels + i];
        }
    }
    __syncthreads();
    const int lane = tid % 32;
    constexpr int width = basis_width * channels;
    for (int task = tid / 32; task < num_active * width; task += tile / 32) {
        const int key = active[task / width];
        const int coeff = task % width;
        const int begin = starts[key], end = begin + counts[key];
        float sum = 0.f;
        for (int i = begin + lane; i < end; i += 32) {
            const int k = coeff % basis_width, c = coeff / basis_width;
            float product = b[0][k][i] * g[0][c][i];
            if constexpr (joint) product += b[1][k][i] * g[1][c][i];
            sum += product;
        }
        for (int delta = 16; delta; delta /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) {
            if constexpr (channels == 8) {
                constexpr int structural_width = 5 * basis_width;
                if (coeff < structural_width) atomicAdd(output + key * structural_width + coeff, sum);
                else atomicAdd(magnetic_output + key * (3 * basis_width) + coeff - structural_width, sum);
            } else {
                atomicAdd(output + key * width + coeff, sum);
            }
        }
    }
}

template<bool joint>
at::Tensor coefficient_gradient(at::Tensor basis, at::Tensor upstream, at::Tensor pair, int64_t types,
                                at::Tensor basis2 = {}, at::Tensor upstream2 = {}) {
    TORCH_CHECK(types > 0 && types <= 9 && basis.is_cuda() && basis.dim() == 2 &&
                basis.size(1) == basis_width && basis.scalar_type() == at::kFloat &&
                basis.is_contiguous(), "unsupported ordered-pair contraction basis");
    const auto edges = basis.size(0);
    TORCH_CHECK(upstream.device() == basis.device() && upstream.scalar_type() == at::kFloat &&
                upstream.dim() == 2 && upstream.size(0) == edges && upstream.is_contiguous() &&
                (upstream.size(1) == 3 || upstream.size(1) == 5) && pair.device() == basis.device() &&
                pair.scalar_type() == at::kLong && pair.dim() == 1 && pair.numel() == edges &&
                pair.is_contiguous(), "invalid ordered-pair contraction gradient inputs");
    if constexpr (joint) {
        TORCH_CHECK(basis2.device() == basis.device() && basis2.sizes() == basis.sizes() &&
                    basis2.scalar_type() == at::kFloat && basis2.is_contiguous() &&
                    upstream2.device() == basis.device() && upstream2.sizes() == upstream.sizes() &&
                    upstream2.scalar_type() == at::kFloat && upstream2.is_contiguous(),
                    "invalid second pair contraction operands");
    }
    c10::cuda::CUDAGuard guard(basis.device());
    const auto channels = upstream.size(1);
    auto out = at::zeros({types, types, channels, int64_t(basis_width)}, basis.options());
    if (edges) {
        const auto blocks = (edges + tile - 1) / tile;
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto b2 = joint ? basis2.data_ptr<float>() : nullptr;
        const auto g2 = joint ? upstream2.data_ptr<float>() : nullptr;
        if (channels == 3)
            reduce_pairs<3, joint><<<blocks,tile,0,stream>>>(basis.data_ptr<float>(),upstream.data_ptr<float>(),
                b2,g2,pair.data_ptr<int64_t>(),edges,types*types,out.data_ptr<float>());
        else
            reduce_pairs<5, joint><<<blocks,tile,0,stream>>>(basis.data_ptr<float>(),upstream.data_ptr<float>(),
                b2,g2,pair.data_ptr<int64_t>(),edges,types*types,out.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

template<int channels>
std::vector<at::Tensor> compact_gradient(at::Tensor factors, at::Tensor pair, at::Tensor sv,
                                          at::Tensor sd, at::Tensor mv, at::Tensor md, int64_t types) {
    TORCH_CHECK(types > 0 && types <= 9 && factors.is_cuda() && factors.dim() == 2 &&
                factors.size(1) == 4 && factors.is_contiguous() && factors.scalar_type() == at::kFloat,
                "invalid shared radial factors");
    const auto edges = factors.size(0);
    TORCH_CHECK(edges <= INT32_MAX / 9 && pair.device() == factors.device() &&
                pair.scalar_type() == at::kLong && pair.dim() == 1 && pair.size(0) == edges &&
                pair.is_contiguous(), "invalid shared radial pairs");
    auto check = [&](const at::Tensor& t, int width) {
        TORCH_CHECK(t.device() == factors.device() && t.scalar_type() == at::kFloat && t.is_contiguous()
                    && t.sizes() == at::IntArrayRef({edges, width}), "invalid shared radial adjoint");
    };
    check(sv, 5);
    check(sd, 5);
    if constexpr (channels == 8) {
        check(mv, 3);
        check(md, 3);
    }
    c10::cuda::CUDAGuard guard(factors.device());
    auto structural = at::zeros({types, types, 5, basis_width}, factors.options());
    at::Tensor magnetic;
    if constexpr (channels == 8) magnetic = at::zeros({types, types, 3, basis_width}, factors.options());
    if (edges) {
        reduce_pairs<channels, true, true><<<(edges + tile - 1) / tile, tile, 0, at::cuda::getCurrentCUDAStream()>>>(
            factors.data_ptr<float>(), sv.data_ptr<float>(), nullptr, sd.data_ptr<float>(),
            pair.data_ptr<int64_t>(), edges, types * types, structural.data_ptr<float>(),
            channels == 8 ? mv.data_ptr<float>() : nullptr, channels == 8 ? md.data_ptr<float>() : nullptr,
            channels == 8 ? magnetic.data_ptr<float>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if constexpr (channels == 8) return {structural, magnetic};
    return {structural};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("pair_coeff_grad", [](at::Tensor b, at::Tensor g, at::Tensor pair, int64_t types) {
        return coefficient_gradient<false>(b, g, pair, types);
    });
    module.def("direct_radial_grad", &compact_gradient<8>);
    module.def("angular_radial_grad", [](at::Tensor factors, at::Tensor pair, at::Tensor v, at::Tensor d, int64_t types) {
        return compact_gradient<5>(factors, pair, v, d, {}, {}, types).front();
    });
    module.def("joint_coeff_grad", &coefficient_gradient<true>);
}
