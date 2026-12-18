#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kMaxCompactBasis = 13;  // supports basis_size up to 12 (width 13)
constexpr int kReduceBlock = 128;

constexpr double kPi = 3.141592653589793238462643383279502884;

// ---------------------------------------------------------------------------
// Fast math helpers: sincos and streaming Chebyshev recurrence (zero array spill)
// ---------------------------------------------------------------------------
template <typename scalar_t>
__device__ __forceinline__ void fast_sincos(scalar_t x, scalar_t* s, scalar_t* c);

template <>
__device__ __forceinline__ void fast_sincos<float>(float x, float* s, float* c) {
    sincosf(x, s, c);
}

template <>
__device__ __forceinline__ void fast_sincos<double>(double x, double* s, double* c) {
    sincos(x, s, c);
}

// Write Chebyshev fk[0..B-1] and fkp[0..B-1] directly to shared memory
// from compact 4-factor vector (x, fc, fcp, dxdr). Zero local array spills!
template <typename scalar_t, int FIXED_B>
__device__ __forceinline__ void write_chebyshev_to_smem(
    scalar_t x, scalar_t fc, scalar_t fcp, scalar_t dxdr,
    int basis_width, scalar_t* __restrict__ fk_row, scalar_t* __restrict__ fkp_row) {
    const int B = (FIXED_B > 0) ? FIXED_B : basis_width;
    const scalar_t half = scalar_t(0.5);
    const scalar_t half_dx_fc = half * dxdr * fc;
    fk_row[0] = fc;
    fkp_row[0] = fcp;
    if (B == 1) return;
    const scalar_t fn1 = half * (x + scalar_t(1));
    fk_row[1] = fn1 * fc;
    fkp_row[1] = half_dx_fc + fn1 * fcp;
    if (B == 2) return;

    scalar_t t_prev2 = scalar_t(1);
    scalar_t t_prev1 = x;
    scalar_t u_prev2 = scalar_t(1);
    scalar_t u_prev1 = scalar_t(2) * x;
    const scalar_t two_x = scalar_t(2) * x;

    if constexpr (FIXED_B > 2) {
        #pragma unroll
        for (int k = 2; k < FIXED_B; ++k) {
            const scalar_t t_next = two_x * t_prev1 - t_prev2;
            const scalar_t u_next = two_x * u_prev1 - u_prev2;
            const scalar_t fn = half * (t_next + scalar_t(1));
            fk_row[k] = fn * fc;
            fkp_row[k] = (scalar_t(k) * u_prev1) * half_dx_fc + fn * fcp;
            t_prev2 = t_prev1;
            t_prev1 = t_next;
            u_prev2 = u_prev1;
            u_prev1 = u_next;
        }
    } else {
        for (int k = 2; k < B; ++k) {
            const scalar_t t_next = two_x * t_prev1 - t_prev2;
            const scalar_t u_next = two_x * u_prev1 - u_prev2;
            const scalar_t fn = half * (t_next + scalar_t(1));
            fk_row[k] = fn * fc;
            fkp_row[k] = (scalar_t(k) * u_prev1) * half_dx_fc + fn * fcp;
            t_prev2 = t_prev1;
            t_prev1 = t_next;
            u_prev2 = u_prev1;
            u_prev1 = u_next;
        }
    }
}

template <typename scalar_t>
__device__ __forceinline__ void eval_structural_harmonics(
    scalar_t x, scalar_t y, scalar_t z, int l_max, scalar_t* __restrict__ out) {
    out[0] = z;
    out[1] = x;
    out[2] = y;
    if (l_max < 2) return;

    const scalar_t x2 = x * x, y2 = y * y, z2 = z * z;
    const scalar_t re2 = x2 - y2;
    const scalar_t im2 = scalar_t(2) * x * y;
    out[3] = scalar_t(3) * z2 - scalar_t(1);
    out[4] = z * x;
    out[5] = z * y;
    out[6] = re2;
    out[7] = im2;
    if (l_max < 3) return;

    const scalar_t z3 = z2 * z;
    const scalar_t re3 = x * re2 - y * im2;
    const scalar_t im3 = x * im2 + y * re2;
    const scalar_t z31 = scalar_t(5) * z2 - scalar_t(1);
    out[8]  = scalar_t(5) * z3 - scalar_t(3) * z;
    out[9]  = z31 * x;
    out[10] = z31 * y;
    out[11] = z * re2;
    out[12] = z * im2;
    out[13] = re3;
    out[14] = im3;
    if (l_max < 4) return;

    const scalar_t z4 = z2 * z2;
    const scalar_t re4 = x * re3 - y * im3;
    const scalar_t im4 = x * im3 + y * re3;
    const scalar_t z41 = scalar_t(7) * z3 - scalar_t(3) * z;
    const scalar_t z42 = scalar_t(7) * z2 - scalar_t(1);
    out[15] = scalar_t(35) * z4 - scalar_t(30) * z2 + scalar_t(3);
    out[16] = z41 * x;
    out[17] = z41 * y;
    out[18] = z42 * re2;
    out[19] = z42 * im2;
    out[20] = z * re3;
    out[21] = z * im3;
    out[22] = re4;
    out[23] = im4;
}

// ---------------------------------------------------------------------------
// 1. Streaming-Chebyshev Direct Radial / Angular Projection (ZERO local array spill)
// ---------------------------------------------------------------------------
template <typename scalar_t, bool Angular, int FIXED_CS, int FIXED_CM, int FIXED_B>
__global__ void direct_project_fast_kernel(
    const scalar_t* __restrict__ rij,
    const int64_t* __restrict__ pair,
    const scalar_t* __restrict__ c_struct,
    const scalar_t* __restrict__ c_spin,
    scalar_t* __restrict__ vs_out,
    scalar_t* __restrict__ ds_out,
    scalar_t* __restrict__ vm_out,   // Angular: inv
    scalar_t* __restrict__ dm_out,   // Angular: blm
    scalar_t* __restrict__ factors_out,
    int64_t edges, int64_t num_pairs, int cs, int cm, int basis_width, int l_max,
    scalar_t inv_rc) {
    const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= edges) return;

    const scalar_t rx = rij[e * 3];
    const scalar_t ry = rij[e * 3 + 1];
    const scalar_t rz = rij[e * 3 + 2];
    const scalar_t d2 = rx * rx + ry * ry + rz * rz;
    const scalar_t dist = sqrt(d2);
    const scalar_t d_inv = (dist > scalar_t(0)) ? (scalar_t(1) / dist) : scalar_t(0);

    if constexpr (Angular) {
        vm_out[e] = d_inv;
        const int num_lm = l_max * (l_max + 2);
        eval_structural_harmonics(rx * d_inv, ry * d_inv, rz * d_inv, l_max,
                                  dm_out + e * num_lm);
    }

    const scalar_t u = dist * inv_rc;
    const scalar_t x = scalar_t(2) * (u - scalar_t(1)) * (u - scalar_t(1)) - scalar_t(1);
    const scalar_t dxdr = scalar_t(4) * (u - scalar_t(1)) * inv_rc;
    scalar_t fc, fcp;
    if (u < scalar_t(1)) {
        scalar_t sn, co;
        fast_sincos(scalar_t(kPi) * u, &sn, &co);
        fc = scalar_t(0.5) * (scalar_t(1) + co);
        fcp = -scalar_t(0.5 * kPi) * inv_rc * sn;
    } else {
        fc = scalar_t(0);
        fcp = scalar_t(0);
    }

    factors_out[e * 4]     = x;
    factors_out[e * 4 + 1] = fc;
    factors_out[e * 4 + 2] = fcp;
    factors_out[e * 4 + 3] = dxdr;

    const int64_t p = pair[e];
    const int B = (FIXED_B > 0) ? FIXED_B : basis_width;
    const int CS = (FIXED_CS > 0) ? FIXED_CS : cs;
    const int CM = (FIXED_CM > 0) ? FIXED_CM : cm;

    if (p < 0 || p >= num_pairs) {
        for (int c = 0; c < CS; ++c) {
            vs_out[e * CS + c] = scalar_t(0);
            ds_out[e * CS + c] = scalar_t(0);
        }
        if constexpr (!Angular) {
            for (int c = 0; c < CM; ++c) {
                vm_out[e * CM + c] = scalar_t(0);
                dm_out[e * CM + c] = scalar_t(0);
            }
        }
        return;
    }

    const scalar_t* ws_p = c_struct + p * (int64_t(CS) * B);
    const scalar_t* wm_p = Angular ? nullptr : (c_spin + p * (int64_t(CM) * B));

    const scalar_t half = scalar_t(0.5);
    const scalar_t half_dx_fc = half * dxdr * fc;
    const scalar_t two_x = scalar_t(2) * x;

    if constexpr (FIXED_CS > 0 && (Angular || FIXED_CM > 0) && FIXED_B > 0) {
        scalar_t vs[FIXED_CS], ds[FIXED_CS];
        scalar_t vm[Angular ? 1 : FIXED_CM], dm[Angular ? 1 : FIXED_CM];

        // k = 0: fk = fc, fkp = fcp
        #pragma unroll
        for (int c = 0; c < FIXED_CS; ++c) {
            const scalar_t w = __ldg(&ws_p[c * FIXED_B]);
            vs[c] = w * fc;
            ds[c] = w * fcp;
        }
        if constexpr (!Angular) {
            #pragma unroll
            for (int c = 0; c < FIXED_CM; ++c) {
                const scalar_t w = __ldg(&wm_p[c * FIXED_B]);
                vm[c] = w * fc;
                dm[c] = w * fcp;
            }
        }

        if constexpr (FIXED_B >= 2) {
            const scalar_t fn1 = half * (x + scalar_t(1));
            const scalar_t fk1 = fn1 * fc;
            const scalar_t fkp1 = half_dx_fc + fn1 * fcp;
            #pragma unroll
            for (int c = 0; c < FIXED_CS; ++c) {
                const scalar_t w = __ldg(&ws_p[c * FIXED_B + 1]);
                vs[c] += w * fk1;
                ds[c] += w * fkp1;
            }
            if constexpr (!Angular) {
                #pragma unroll
                for (int c = 0; c < FIXED_CM; ++c) {
                    const scalar_t w = __ldg(&wm_p[c * FIXED_B + 1]);
                    vm[c] += w * fk1;
                    dm[c] += w * fkp1;
                }
            }
        }

        scalar_t t_prev2 = scalar_t(1);
        scalar_t t_prev1 = x;
        scalar_t u_prev2 = scalar_t(1);
        scalar_t u_prev1 = two_x;

        #pragma unroll
        for (int k = 2; k < FIXED_B; ++k) {
            const scalar_t t_next = two_x * t_prev1 - t_prev2;
            const scalar_t u_next = two_x * u_prev1 - u_prev2;
            const scalar_t fn = half * (t_next + scalar_t(1));
            const scalar_t fk = fn * fc;
            const scalar_t fkp = (scalar_t(k) * u_prev1) * half_dx_fc + fn * fcp;
            #pragma unroll
            for (int c = 0; c < FIXED_CS; ++c) {
                const scalar_t w = __ldg(&ws_p[c * FIXED_B + k]);
                vs[c] += w * fk;
                ds[c] += w * fkp;
            }
            if constexpr (!Angular) {
                #pragma unroll
                for (int c = 0; c < FIXED_CM; ++c) {
                    const scalar_t w = __ldg(&wm_p[c * FIXED_B + k]);
                    vm[c] += w * fk;
                    dm[c] += w * fkp;
                }
            }
            t_prev2 = t_prev1;
            t_prev1 = t_next;
            u_prev2 = u_prev1;
            u_prev1 = u_next;
        }

        #pragma unroll
        for (int c = 0; c < FIXED_CS; ++c) {
            vs_out[e * FIXED_CS + c] = vs[c];
            ds_out[e * FIXED_CS + c] = ds[c];
        }
        if constexpr (!Angular) {
            #pragma unroll
            for (int c = 0; c < FIXED_CM; ++c) {
                vm_out[e * FIXED_CM + c] = vm[c];
                dm_out[e * FIXED_CM + c] = dm[c];
            }
        }
    } else {
        // Generic fallback for arbitrary CS, CM, B <= 13
        scalar_t fk_arr[kMaxCompactBasis];
        scalar_t fkp_arr[kMaxCompactBasis];
        write_chebyshev_to_smem<scalar_t, 0>(x, fc, fcp, dxdr, B, fk_arr, fkp_arr);
        for (int c = 0; c < CS; ++c) {
            const scalar_t* wc = ws_p + c * B;
            scalar_t acc_v = scalar_t(0), acc_d = scalar_t(0);
            for (int k = 0; k < B; ++k) {
                const scalar_t w = __ldg(&wc[k]);
                acc_v += w * fk_arr[k];
                acc_d += w * fkp_arr[k];
            }
            vs_out[e * CS + c] = acc_v;
            ds_out[e * CS + c] = acc_d;
        }
        if constexpr (!Angular) {
            for (int c = 0; c < CM; ++c) {
                const scalar_t* wc = wm_p + c * B;
                scalar_t acc_v = scalar_t(0), acc_d = scalar_t(0);
                for (int k = 0; k < B; ++k) {
                    const scalar_t w = __ldg(&wc[k]);
                    acc_v += w * fk_arr[k];
                    acc_d += w * fkp_arr[k];
                }
                vm_out[e * CM + c] = acc_v;
                dm_out[e * CM + c] = acc_d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. General Paired & Single Radial Filter Forward
// ---------------------------------------------------------------------------
template <typename scalar_t, bool Paired>
__global__ void pair_filter_fwd_kernel(
    const scalar_t* __restrict__ basis,
    const scalar_t* __restrict__ slope,
    const int64_t* __restrict__ pair,
    const scalar_t* __restrict__ coeff,
    scalar_t* __restrict__ val_out,
    scalar_t* __restrict__ der_out,
    int64_t edges, int64_t num_pairs, int channels, int basis_width) {
    const int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= edges) return;
    const int64_t p = pair[e];
    if (p < 0 || p >= num_pairs) {
        for (int c = 0; c < channels; ++c) {
            val_out[e * channels + c] = scalar_t(0);
            if constexpr (Paired) der_out[e * channels + c] = scalar_t(0);
        }
        return;
    }
    const scalar_t* b_e = basis + e * basis_width;
    const scalar_t* s_e = Paired ? (slope + e * basis_width) : nullptr;
    const scalar_t* w_p = coeff + p * (int64_t(channels) * basis_width);
    for (int c = 0; c < channels; ++c) {
        const scalar_t* wc = w_p + c * basis_width;
        scalar_t av = scalar_t(0);
        scalar_t ad = scalar_t(0);
        for (int k = 0; k < basis_width; ++k) {
            const scalar_t w = __ldg(&wc[k]);
            av += w * b_e[k];
            if constexpr (Paired) ad += w * s_e[k];
        }
        val_out[e * channels + c] = av;
        if constexpr (Paired) der_out[e * channels + c] = ad;
    }
}

// ---------------------------------------------------------------------------
// 3. ZERO-BUCKET 100%-COALESCED Contiguous-Tile Sort-and-Reduce Kernel
//    Eliminates bucket histograms, cumsum, scatter, and random HBM gathers.
//    Supports arbitrary element count via uint64_t ((pair << shift) | ti).
// ---------------------------------------------------------------------------
template <typename scalar_t, bool Compact, bool Joint, int FIXED_B, int TILE>
__global__ void pair_contiguous_reduce_kernel(
    const int64_t* __restrict__ pair,
    const scalar_t* __restrict__ basis_or_factors,
    const scalar_t* __restrict__ basis2,
    const scalar_t* __restrict__ sv,
    const scalar_t* __restrict__ sd,
    const scalar_t* __restrict__ mv,
    const scalar_t* __restrict__ md,
    scalar_t* __restrict__ out_s,
    scalar_t* __restrict__ out_m,
    int64_t edges, int64_t num_pairs,
    int cs, int cm, int basis_width, int tiles_per_block) {
    static_assert(TILE == 64 || TILE == 32 || TILE == 16, "TILE must be 64, 32, or 16");
    constexpr int kTileShift = (TILE == 64) ? 6 : ((TILE == 32) ? 5 : 4);
    constexpr uint32_t kTileMask = uint32_t(TILE - 1);

    const int tid = int(threadIdx.x);
    const int B = (FIXED_B > 0) ? FIXED_B : basis_width;
    const int C_tot = cs + cm;
    const int out_idx = int(blockIdx.y) * kReduceBlock + tid;
    const bool active = (out_idx < C_tot * B);
    const int my_c = active ? (out_idx / B) : 0;
    const int my_b = active ? (out_idx - my_c * B) : 0;

    __shared__ uint64_t s_key[TILE];
    __shared__ int32_t s_run_start[TILE + 1];
    __shared__ int32_t s_num_runs;
    __shared__ uint32_t s_start_mask[2];
    __shared__ uint32_t s_valid_mask[2];

    extern __shared__ unsigned char smem_raw[];
    scalar_t* s_fk = reinterpret_cast<scalar_t*>(smem_raw);
    scalar_t* s_fkp = Joint ? (s_fk + TILE * B) : s_fk;
    scalar_t* s_v = Joint ? (s_fkp + TILE * B) : (s_fk + TILE * B);
    scalar_t* s_d = Joint ? (s_v + TILE * C_tot) : s_v;

    const int64_t first_tile = int64_t(blockIdx.x) * tiles_per_block;
    int64_t carry_pair = -1;
    scalar_t carry_acc = scalar_t(0);

    for (int t_step = 0; t_step < tiles_per_block; ++t_step) {
        const int64_t tile_base = (first_tile + t_step) * TILE;
        if (tile_base >= edges) break;
        const int64_t rem = edges - tile_base;
        const int len = (rem < TILE) ? int(rem) : TILE;

        // Phase 1: 100%-coalesced contiguous loads of pair, basis/factors, sv/sd/mv/md
        if (tid < TILE) {
            if (tid < len) {
                const int64_t p = pair[tile_base + tid];
                s_key[tid] = (p >= 0 && p < num_pairs)
                    ? ((uint64_t(p) << kTileShift) | uint64_t(tid))
                    : UINT64_MAX;
                if constexpr (Compact) {
                    const scalar_t* f = basis_or_factors + (tile_base + tid) * 4;
                    write_chebyshev_to_smem<scalar_t, FIXED_B>(
                        f[0], f[1], f[2], f[3], B,
                        s_fk + tid * B, s_fkp + tid * B);
                }
            } else {
                s_key[tid] = UINT64_MAX;
            }
        }
        if constexpr (!Compact) {
            const int n_bf = len * B;
            const int64_t bf_base = tile_base * B;
            for (int idx = tid; idx < n_bf; idx += kReduceBlock) {
                s_fk[idx] = basis_or_factors[bf_base + idx];
                if constexpr (Joint) {
                    s_fkp[idx] = basis2[bf_base + idx];
                }
            }
        }
        {
            const int n_s = len * cs;
            const int64_t s_base = tile_base * cs;
            for (int idx = tid; idx < n_s; idx += kReduceBlock) {
                const int ti = idx / cs;
                const int c = idx - ti * cs;
                s_v[ti * C_tot + c] = sv[s_base + idx];
                if constexpr (Joint) s_d[ti * C_tot + c] = sd[s_base + idx];
            }
        }
        if (cm > 0) {
            const int n_m = len * cm;
            const int64_t m_base = tile_base * cm;
            for (int idx = tid; idx < n_m; idx += kReduceBlock) {
                const int ti = idx / cm;
                const int mc = idx - ti * cm;
                s_v[ti * C_tot + cs + mc] = mv[m_base + idx];
                if constexpr (Joint) s_d[ti * C_tot + cs + mc] = md[m_base + idx];
            }
        }
        __syncthreads();

        // Phase 2: bitonic sort of TILE keys in smem (threads 0..TILE-1)
        for (int k = 2; k <= TILE; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < TILE) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint64_t a = s_key[tid];
                        const uint64_t b = s_key[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a > b) == asc) {
                            s_key[tid] = b;
                            s_key[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Compact run starts via warp-uniform ballot
        if constexpr (TILE == 64) {
            if (tid < 64) {
                const uint64_t kv = s_key[tid];
                const bool valid = (kv != UINT64_MAX);
                const bool is_start = valid && (tid == 0 || (kv >> kTileShift) != (s_key[tid - 1] >> kTileShift));
                const uint32_t sm = __ballot_sync(0xffffffffu, is_start);
                const uint32_t vm = __ballot_sync(0xffffffffu, valid);
                if ((tid & 31) == 0) {
                    s_start_mask[tid >> 5] = sm;
                    s_valid_mask[tid >> 5] = vm;
                }
            }
        } else {
            if (tid < 32) {
                const bool in_tile = (tid < TILE);
                const uint64_t kv = in_tile ? s_key[tid] : UINT64_MAX;
                const bool valid = in_tile && (kv != UINT64_MAX);
                const bool is_start = valid && (tid == 0 || (kv >> kTileShift) != (s_key[tid - 1] >> kTileShift));
                const uint32_t sm = __ballot_sync(0xffffffffu, is_start);
                const uint32_t vm = __ballot_sync(0xffffffffu, valid);
                if (tid == 0) {
                    s_start_mask[0] = sm;
                    s_start_mask[1] = 0u;
                    s_valid_mask[0] = vm;
                    s_valid_mask[1] = 0u;
                }
            }
        }
        __syncthreads();
        if (tid < TILE) {
            const uint32_t sm0 = s_start_mask[0];
            const uint32_t sm1 = s_start_mask[1];
            const int n0 = __popc(sm0);
            const int n1 = __popc(sm1);
            const int total_runs = n0 + n1;
            const int total_valid = __popc(s_valid_mask[0]) + __popc(s_valid_mask[1]);
            const bool is_start = (tid < 32) ? ((sm0 >> tid) & 1u)
                                             : ((sm1 >> (tid - 32)) & 1u);
            if (is_start) {
                const int r_idx = (tid < 32)
                    ? __popc(sm0 & ((1u << tid) - 1u))
                    : (n0 + __popc(sm1 & ((1u << (tid - 32)) - 1u)));
                s_run_start[r_idx] = tid;
            }
            if (tid == 0) {
                s_run_start[total_runs] = total_valid;
                s_num_runs = total_runs;
            }
        }
        __syncthreads();

        // Phase 3: zero-atomic outer product per run with last-pair carry
        if (active) {
            const int n_runs = s_num_runs;
            for (int r = 0; r < n_runs; ++r) {
                const int beg = s_run_start[r];
                const int end = s_run_start[r + 1];
                const int64_t p_id = int64_t(s_key[beg] >> kTileShift);
                scalar_t sum = scalar_t(0);
                for (int k = beg; k < end; ++k) {
                    const int ti = int(s_key[k] & kTileMask);
                    sum += s_v[ti * C_tot + my_c] * s_fk[ti * B + my_b];
                    if constexpr (Joint) {
                        sum += s_d[ti * C_tot + my_c] * s_fkp[ti * B + my_b];
                    }
                }
                if (p_id == carry_pair) {
                    carry_acc += sum;
                } else {
                    if (carry_pair >= 0) {
                        if (my_c < cs) {
                            atomicAdd(out_s + (carry_pair * cs + my_c) * B + my_b, carry_acc);
                        } else if (out_m != nullptr) {
                            atomicAdd(out_m + (carry_pair * cm + (my_c - cs)) * B + my_b, carry_acc);
                        }
                    }
                    carry_pair = p_id;
                    carry_acc = sum;
                }
            }
        }
        __syncthreads();
    }

    if (active && carry_pair >= 0) {
        if (my_c < cs) {
            atomicAdd(out_s + (carry_pair * cs + my_c) * B + my_b, carry_acc);
        } else if (out_m != nullptr) {
            atomicAdd(out_m + (carry_pair * cm + (my_c - cs)) * B + my_b, carry_acc);
        }
    }
}

template <typename scalar_t, bool Compact, bool Joint, int TILE>
void launch_contiguous_reduce_tile(
    const at::Tensor& pair,
    const scalar_t* basis_or_factors, const scalar_t* basis2,
    const scalar_t* sv, const scalar_t* sd,
    const scalar_t* mv, const scalar_t* md,
    scalar_t* out_s, scalar_t* out_m,
    int64_t edges, int64_t pairs, int cs, int cm, int basis_width, cudaStream_t stream) {
    const size_t dyn_smem = size_t(TILE) *
                            size_t((Joint ? 2 : 1) * (basis_width + cs + cm)) *
                            sizeof(scalar_t);
    const int64_t total_tiles = (edges + TILE - 1) / TILE;
    const int tiles_per_block = int(std::max<int64_t>(1, (total_tiles + 319) / 320));
    const int64_t num_blocks = (total_tiles + tiles_per_block - 1) / tiles_per_block;
    const int z_tiles = (int(cs + cm) * basis_width + kReduceBlock - 1) / kReduceBlock;
    const dim3 grid{static_cast<unsigned>(num_blocks), static_cast<unsigned>(z_tiles)};
    if (Compact && basis_width == 9) {
        pair_contiguous_reduce_kernel<scalar_t, Compact, Joint, 9, TILE>
            <<<grid, kReduceBlock, dyn_smem, stream>>>(
                pair.data_ptr<int64_t>(), basis_or_factors, basis2,
                sv, sd, mv, md, out_s, out_m,
                edges, pairs, cs, cm, 9, tiles_per_block);
    } else {
        pair_contiguous_reduce_kernel<scalar_t, Compact, Joint, 0, TILE>
            <<<grid, kReduceBlock, dyn_smem, stream>>>(
                pair.data_ptr<int64_t>(), basis_or_factors, basis2,
                sv, sd, mv, md, out_s, out_m,
                edges, pairs, cs, cm, basis_width, tiles_per_block);
    }
}

template <typename scalar_t, bool Compact, bool Joint>
void launch_contiguous_reduce(
    const at::Tensor& pair,
    const scalar_t* basis_or_factors, const scalar_t* basis2,
    const scalar_t* sv, const scalar_t* sd,
    const scalar_t* mv, const scalar_t* md,
    scalar_t* out_s, scalar_t* out_m,
    int64_t edges, int64_t pairs, int cs, int cm, int basis_width, cudaStream_t stream) {
    const size_t row_bytes = size_t((Joint ? 2 : 1) * (basis_width + cs + cm)) * sizeof(scalar_t);
    if (size_t(64) * row_bytes <= 44000) {
        launch_contiguous_reduce_tile<scalar_t, Compact, Joint, 64>(
            pair, basis_or_factors, basis2, sv, sd, mv, md, out_s, out_m,
            edges, pairs, cs, cm, basis_width, stream);
    } else if (size_t(32) * row_bytes <= 44000) {
        launch_contiguous_reduce_tile<scalar_t, Compact, Joint, 32>(
            pair, basis_or_factors, basis2, sv, sd, mv, md, out_s, out_m,
            edges, pairs, cs, cm, basis_width, stream);
    } else {
        TORCH_CHECK(size_t(16) * row_bytes <= 44000,
                    "pair_coeff_grad shared memory limit exceeded");
        launch_contiguous_reduce_tile<scalar_t, Compact, Joint, 16>(
            pair, basis_or_factors, basis2, sv, sd, mv, md, out_s, out_m,
            edges, pairs, cs, cm, basis_width, stream);
    }
}

// ---------------------------------------------------------------------------
// Python-callable C++ entry points
// ---------------------------------------------------------------------------
std::vector<at::Tensor> direct_radial_fwd(
    at::Tensor rij, at::Tensor pair, at::Tensor structural, at::Tensor magnetic,
    double cutoff) {
    TORCH_CHECK(rij.is_cuda() && rij.is_contiguous() && rij.dim() == 2 && rij.size(1) == 3,
                "rij must be contiguous CUDA [E,3]");
    TORCH_CHECK(rij.scalar_type() == at::kFloat || rij.scalar_type() == at::kDouble,
                "direct_radial_fwd requires float32 or float64");
    const auto edges = rij.size(0);
    TORCH_CHECK(pair.is_cuda() && pair.is_contiguous() && pair.scalar_type() == at::kLong &&
                pair.dim() == 1 && pair.size(0) == edges, "invalid pair indices");
    TORCH_CHECK(structural.is_cuda() && structural.is_contiguous() &&
                structural.scalar_type() == rij.scalar_type() && structural.dim() == 4 &&
                structural.size(0) == structural.size(1) && structural.size(0) > 0,
                "invalid structural coefficient table");
    const int64_t types = structural.size(0);
    const int64_t cs = structural.size(2);
    const int64_t basis_width = structural.size(3);
    TORCH_CHECK(magnetic.is_cuda() && magnetic.is_contiguous() &&
                magnetic.scalar_type() == rij.scalar_type() && magnetic.dim() == 4 &&
                magnetic.size(0) == types && magnetic.size(1) == types &&
                magnetic.size(3) == basis_width && magnetic.size(2) > 0,
                "invalid magnetic coefficient table");
    const int64_t cm = magnetic.size(2);
    TORCH_CHECK(basis_width >= 1 && basis_width <= kMaxCompactBasis && cutoff > 0.0,
                "basis_width must be in [1, 13] and cutoff > 0");

    c10::cuda::CUDAGuard guard(rij.device());
    auto opt = rij.options();
    auto vs = at::empty({edges, cs}, opt);
    auto ds = at::empty({edges, cs}, opt);
    auto vm = at::empty({edges, cm}, opt);
    auto dm = at::empty({edges, cm}, opt);
    auto factors = at::empty({edges, 4}, opt);
    if (edges > 0) {
        const int blocks = int((edges + 127) / 128);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(rij.scalar_type(), "direct_radial_fwd", [&] {
            if (basis_width == 9 && cs == 5 && cm == 5) {
                direct_project_fast_kernel<scalar_t, false, 5, 5, 9><<<blocks, 128, 0, stream>>>(
                    rij.data_ptr<scalar_t>(), pair.data_ptr<int64_t>(),
                    structural.data_ptr<scalar_t>(), magnetic.data_ptr<scalar_t>(),
                    vs.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
                    vm.data_ptr<scalar_t>(), dm.data_ptr<scalar_t>(),
                    factors.data_ptr<scalar_t>(), edges, types * types,
                    5, 5, 9, 0, scalar_t(1.0 / cutoff));
            } else if (basis_width == 9 && cs == 5 && cm == 3) {
                direct_project_fast_kernel<scalar_t, false, 5, 3, 9><<<blocks, 128, 0, stream>>>(
                    rij.data_ptr<scalar_t>(), pair.data_ptr<int64_t>(),
                    structural.data_ptr<scalar_t>(), magnetic.data_ptr<scalar_t>(),
                    vs.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
                    vm.data_ptr<scalar_t>(), dm.data_ptr<scalar_t>(),
                    factors.data_ptr<scalar_t>(), edges, types * types,
                    5, 3, 9, 0, scalar_t(1.0 / cutoff));
            } else {
                direct_project_fast_kernel<scalar_t, false, 0, 0, 0><<<blocks, 128, 0, stream>>>(
                    rij.data_ptr<scalar_t>(), pair.data_ptr<int64_t>(),
                    structural.data_ptr<scalar_t>(), magnetic.data_ptr<scalar_t>(),
                    vs.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
                    vm.data_ptr<scalar_t>(), dm.data_ptr<scalar_t>(),
                    factors.data_ptr<scalar_t>(), edges, types * types,
                    int(cs), int(cm), int(basis_width), 0, scalar_t(1.0 / cutoff));
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {vs, ds, vm, dm, factors};
}

std::vector<at::Tensor> direct_angular_fwd(
    at::Tensor rij, at::Tensor pair, at::Tensor coeff, double cutoff, int64_t l_max) {
    TORCH_CHECK(rij.is_cuda() && rij.is_contiguous() && rij.dim() == 2 && rij.size(1) == 3,
                "rij must be contiguous CUDA [E,3]");
    TORCH_CHECK(rij.scalar_type() == at::kFloat || rij.scalar_type() == at::kDouble,
                "direct_angular_fwd requires float32 or float64");
    const auto edges = rij.size(0);
    TORCH_CHECK(pair.is_cuda() && pair.is_contiguous() && pair.scalar_type() == at::kLong &&
                pair.dim() == 1 && pair.size(0) == edges, "invalid pair indices");
    TORCH_CHECK(coeff.is_cuda() && coeff.is_contiguous() &&
                coeff.scalar_type() == rij.scalar_type() && coeff.dim() == 4 &&
                coeff.size(0) == coeff.size(1) && coeff.size(0) > 0,
                "invalid angular coefficient table");
    const int64_t types = coeff.size(0);
    const int64_t ca = coeff.size(2);
    const int64_t basis_width = coeff.size(3);
    TORCH_CHECK(basis_width >= 1 && basis_width <= kMaxCompactBasis && cutoff > 0.0 &&
                l_max >= 1 && l_max <= 4,
                "invalid angular basis_width, cutoff or l_max");
    const int64_t num_lm = l_max * (l_max + 2);

    c10::cuda::CUDAGuard guard(rij.device());
    auto opt = rij.options();
    auto va = at::empty({edges, ca}, opt);
    auto sa = at::empty({edges, ca}, opt);
    auto inv = at::empty({edges}, opt);
    auto blm = at::empty({edges, num_lm}, opt);
    auto factors = at::empty({edges, 4}, opt);
    if (edges > 0) {
        const int blocks = int((edges + 127) / 128);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(rij.scalar_type(), "direct_angular_fwd", [&] {
            if (basis_width == 9 && ca == 5) {
                direct_project_fast_kernel<scalar_t, true, 5, 0, 9><<<blocks, 128, 0, stream>>>(
                    rij.data_ptr<scalar_t>(), pair.data_ptr<int64_t>(),
                    coeff.data_ptr<scalar_t>(), nullptr,
                    va.data_ptr<scalar_t>(), sa.data_ptr<scalar_t>(),
                    inv.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
                    factors.data_ptr<scalar_t>(), edges, types * types,
                    5, 0, 9, int(l_max), scalar_t(1.0 / cutoff));
            } else {
                direct_project_fast_kernel<scalar_t, true, 0, 0, 0><<<blocks, 128, 0, stream>>>(
                    rij.data_ptr<scalar_t>(), pair.data_ptr<int64_t>(),
                    coeff.data_ptr<scalar_t>(), nullptr,
                    va.data_ptr<scalar_t>(), sa.data_ptr<scalar_t>(),
                    inv.data_ptr<scalar_t>(), blm.data_ptr<scalar_t>(),
                    factors.data_ptr<scalar_t>(), edges, types * types,
                    int(ca), 0, int(basis_width), int(l_max), scalar_t(1.0 / cutoff));
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {va, sa, inv, blm, factors};
}

std::vector<at::Tensor> paired_filter_fwd(
    at::Tensor basis, at::Tensor slope, at::Tensor pair, at::Tensor coeff) {
    TORCH_CHECK(basis.is_cuda() && basis.is_contiguous() && basis.dim() == 2 &&
                slope.is_cuda() && slope.is_contiguous() && slope.sizes() == basis.sizes() &&
                slope.scalar_type() == basis.scalar_type() &&
                (basis.scalar_type() == at::kFloat || basis.scalar_type() == at::kDouble),
                "invalid paired filter basis/slope");
    const auto edges = basis.size(0);
    const auto basis_width = basis.size(1);
    TORCH_CHECK(pair.is_cuda() && pair.is_contiguous() && pair.scalar_type() == at::kLong &&
                pair.dim() == 1 && pair.size(0) == edges &&
                coeff.is_cuda() && coeff.is_contiguous() &&
                coeff.scalar_type() == basis.scalar_type() && coeff.dim() == 4 &&
                coeff.size(0) == coeff.size(1) && coeff.size(0) > 0 &&
                coeff.size(2) > 0 && coeff.size(3) == basis_width,
                "invalid paired filter pair/coeff");
    const int64_t types = coeff.size(0);
    const int64_t channels = coeff.size(2);
    c10::cuda::CUDAGuard guard(basis.device());
    auto val = at::empty({edges, channels}, basis.options());
    auto der = at::empty({edges, channels}, basis.options());
    if (edges > 0) {
        const int blocks = int((edges + 127) / 128);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(basis.scalar_type(), "paired_filter_fwd", [&] {
            pair_filter_fwd_kernel<scalar_t, true><<<blocks, 128, 0, stream>>>(
                basis.data_ptr<scalar_t>(), slope.data_ptr<scalar_t>(),
                pair.data_ptr<int64_t>(), coeff.data_ptr<scalar_t>(),
                val.data_ptr<scalar_t>(), der.data_ptr<scalar_t>(),
                edges, types * types, int(channels), int(basis_width));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {val, der};
}

at::Tensor pair_filter_fwd(at::Tensor basis, at::Tensor pair, at::Tensor coeff) {
    TORCH_CHECK(basis.is_cuda() && basis.is_contiguous() && basis.dim() == 2 &&
                (basis.scalar_type() == at::kFloat || basis.scalar_type() == at::kDouble),
                "invalid pair filter basis");
    const auto edges = basis.size(0);
    const auto basis_width = basis.size(1);
    TORCH_CHECK(pair.is_cuda() && pair.is_contiguous() && pair.scalar_type() == at::kLong &&
                pair.dim() == 1 && pair.size(0) == edges &&
                coeff.is_cuda() && coeff.is_contiguous() &&
                coeff.scalar_type() == basis.scalar_type() && coeff.dim() == 4 &&
                coeff.size(0) == coeff.size(1) && coeff.size(0) > 0 &&
                coeff.size(2) > 0 && coeff.size(3) == basis_width,
                "invalid pair filter pair/coeff");
    const int64_t types = coeff.size(0);
    const int64_t channels = coeff.size(2);
    c10::cuda::CUDAGuard guard(basis.device());
    auto val = at::empty({edges, channels}, basis.options());
    if (edges > 0) {
        const int blocks = int((edges + 127) / 128);
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(basis.scalar_type(), "pair_filter_fwd", [&] {
            pair_filter_fwd_kernel<scalar_t, false><<<blocks, 128, 0, stream>>>(
                basis.data_ptr<scalar_t>(), nullptr,
                pair.data_ptr<int64_t>(), coeff.data_ptr<scalar_t>(),
                val.data_ptr<scalar_t>(), nullptr,
                edges, types * types, int(channels), int(basis_width));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return val;
}

template <bool Joint>
at::Tensor coefficient_gradient(
    at::Tensor basis, at::Tensor upstream, at::Tensor pair, int64_t types,
    at::Tensor basis2 = {}, at::Tensor upstream2 = {}) {
    TORCH_CHECK(basis.is_cuda() && upstream.is_cuda() && pair.is_cuda() &&
                basis.device() == upstream.device() && basis.device() == pair.device(),
                "expected CUDA tensors on one device");
    TORCH_CHECK((basis.scalar_type() == at::kFloat || basis.scalar_type() == at::kDouble) &&
                upstream.scalar_type() == basis.scalar_type() && pair.scalar_type() == at::kLong,
                "pair_coeff_grad requires float32/float64 values and int64 pair indices");
    TORCH_CHECK(basis.is_contiguous() && upstream.is_contiguous() && pair.is_contiguous(),
                "expected contiguous inputs");
    const auto edges = basis.size(0);
    const auto basis_width = basis.size(1);
    const auto channels = upstream.size(1);
    TORCH_CHECK(basis.dim() == 2 && upstream.dim() == 2 && pair.dim() == 1 &&
                upstream.size(0) == edges && pair.size(0) == edges &&
                types > 0 && channels > 0 && basis_width > 0,
                "invalid pair_coeff_grad shapes");
    if constexpr (Joint) {
        TORCH_CHECK(basis2.device() == basis.device() && upstream2.device() == basis.device() &&
                    basis2.scalar_type() == basis.scalar_type() &&
                    upstream2.scalar_type() == basis.scalar_type() &&
                    basis2.is_contiguous() && upstream2.is_contiguous() &&
                    basis2.sizes() == basis.sizes() && upstream2.sizes() == upstream.sizes(),
                    "invalid joint radial gradient operands");
    }

    c10::cuda::CUDAGuard guard(basis.device());
    const int64_t pairs = types * types;
    auto out = at::zeros({types, types, channels, basis_width}, basis.options());
    if (edges > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(basis.scalar_type(), "pair_coeff_grad", [&] {
            launch_contiguous_reduce<scalar_t, false, Joint>(
                pair,
                basis.data_ptr<scalar_t>(),
                Joint ? basis2.data_ptr<scalar_t>() : nullptr,
                upstream.data_ptr<scalar_t>(),
                Joint ? upstream2.data_ptr<scalar_t>() : nullptr,
                nullptr, nullptr,
                out.data_ptr<scalar_t>(), nullptr,
                edges, pairs, int(channels), 0, int(basis_width), stream);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

std::vector<at::Tensor> compact_gradient(
    at::Tensor factors, at::Tensor pair, at::Tensor sv, at::Tensor sd,
    at::Tensor mv, at::Tensor md, int64_t types, int64_t basis_width, bool has_magnetic) {
    TORCH_CHECK(types > 0 && basis_width >= 1 && basis_width <= kMaxCompactBasis &&
                factors.is_cuda() && factors.dim() == 2 && factors.size(1) == 4 &&
                factors.is_contiguous() &&
                (factors.scalar_type() == at::kFloat || factors.scalar_type() == at::kDouble),
                "invalid shared radial factors");
    const auto edges = factors.size(0);
    TORCH_CHECK(pair.device() == factors.device() && pair.scalar_type() == at::kLong &&
                pair.dim() == 1 && pair.size(0) == edges && pair.is_contiguous(),
                "invalid shared radial pairs");
    TORCH_CHECK(sv.device() == factors.device() && sv.scalar_type() == factors.scalar_type() &&
                sv.is_contiguous() && sv.dim() == 2 && sv.size(0) == edges && sv.size(1) > 0 &&
                sd.device() == factors.device() && sd.scalar_type() == factors.scalar_type() &&
                sd.is_contiguous() && sd.sizes() == sv.sizes(),
                "invalid structural radial adjoint");
    const int64_t cs = sv.size(1);
    int64_t cm = 0;
    if (has_magnetic) {
        TORCH_CHECK(mv.device() == factors.device() && mv.scalar_type() == factors.scalar_type() &&
                    mv.is_contiguous() && mv.dim() == 2 && mv.size(0) == edges &&
                    md.device() == factors.device() && md.scalar_type() == factors.scalar_type() &&
                    md.is_contiguous() && md.sizes() == mv.sizes(),
                    "invalid magnetic radial adjoint");
        cm = mv.size(1);
    }

    c10::cuda::CUDAGuard guard(factors.device());
    const int64_t pairs = types * types;
    auto structural = at::zeros({types, types, cs, basis_width}, factors.options());
    at::Tensor magnetic;
    if (has_magnetic) {
        magnetic = at::zeros({types, types, cm, basis_width}, factors.options());
    }
    if (edges > 0) {
        const auto stream = at::cuda::getCurrentCUDAStream();
        AT_DISPATCH_FLOATING_TYPES(factors.scalar_type(), "compact_radial_grad", [&] {
            launch_contiguous_reduce<scalar_t, true, true>(
                pair,
                factors.data_ptr<scalar_t>(), nullptr,
                sv.data_ptr<scalar_t>(), sd.data_ptr<scalar_t>(),
                has_magnetic && cm > 0 ? mv.data_ptr<scalar_t>() : nullptr,
                has_magnetic && cm > 0 ? md.data_ptr<scalar_t>() : nullptr,
                structural.data_ptr<scalar_t>(),
                has_magnetic && cm > 0 ? magnetic.data_ptr<scalar_t>() : nullptr,
                edges, pairs, int(cs), int(cm), int(basis_width), stream);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (has_magnetic) return {structural, magnetic};
    return {structural};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("direct_radial_fwd", &direct_radial_fwd);
    m.def("direct_angular_fwd", &direct_angular_fwd);
    m.def("paired_filter_fwd", &paired_filter_fwd);
    m.def("pair_filter_fwd", &pair_filter_fwd);
    m.def("pair_coeff_grad", [](at::Tensor b, at::Tensor g, at::Tensor pair, int64_t types) {
        return coefficient_gradient<false>(b, g, pair, types);
    });
    m.def("joint_coeff_grad", &coefficient_gradient<true>);
    m.def("direct_radial_grad",
          [](at::Tensor factors, at::Tensor pair, at::Tensor sv, at::Tensor sd,
             at::Tensor mv, at::Tensor md, int64_t types, int64_t basis_width) {
              return compact_gradient(factors, pair, sv, sd, mv, md, types, basis_width, true);
          });
    m.def("angular_radial_grad",
          [](at::Tensor factors, at::Tensor pair, at::Tensor v, at::Tensor d,
             int64_t types, int64_t basis_width) {
              return compact_gradient(factors, pair, v, d, {}, {}, types, basis_width, false).front();
          });
}
