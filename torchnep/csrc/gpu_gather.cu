#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <vector>

namespace {

// Upper-bound binary search: find largest b in [0, B-1] such that off[b] <= idx.
__device__ __forceinline__ int find_frame(const int64_t* off, int B, int64_t idx) {
  int lo = 0, hi = B;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (off[mid] <= idx) lo = mid;
    else hi = mid;
  }
  return lo;
}

template <typename scalar_t>
__global__ void gather_struct_kernel(
    const int64_t* __restrict__ frame_ids,
    int B, int S_cap,
    const scalar_t* __restrict__ src_e, scalar_t* __restrict__ dst_e,
    const scalar_t* __restrict__ src_er, scalar_t* __restrict__ dst_er, bool has_er,
    const scalar_t* __restrict__ src_na, scalar_t* __restrict__ dst_na,
    const bool* __restrict__ src_em, bool* __restrict__ dst_em,
    const scalar_t* __restrict__ src_ew, scalar_t* __restrict__ dst_ew,
    const scalar_t* __restrict__ src_elw, scalar_t* __restrict__ dst_elw,
    const scalar_t* __restrict__ src_v, scalar_t* __restrict__ dst_v,
    const bool* __restrict__ src_vm, bool* __restrict__ dst_vm,
    const scalar_t* __restrict__ src_vol, scalar_t* __restrict__ dst_vol,
    const int64_t* __restrict__ src_rg, int64_t* __restrict__ dst_rg, bool has_spin) {
  const int b = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= S_cap) return;
  if (b < B) {
    const int64_t f = frame_ids[b];
    dst_e[b] = src_e[f];
    if (has_er) dst_er[b] = src_er[f];
    dst_na[b] = src_na[f];
    dst_em[b] = src_em[f];
    dst_ew[b] = src_ew[f];
    dst_elw[b] = src_elw[f];
    dst_vm[b] = src_vm[f];
    dst_vol[b] = src_vol[f];
    if (has_spin) dst_rg[b] = src_rg[f];
    #pragma unroll
    for (int k = 0; k < 9; ++k) dst_v[b * 9 + k] = src_v[f * 9 + k];
  } else {
    dst_e[b] = scalar_t(0);
    if (has_er) dst_er[b] = scalar_t(0);
    dst_na[b] = scalar_t(1);
    dst_em[b] = false;
    dst_ew[b] = scalar_t(0);
    dst_elw[b] = scalar_t(0);
    dst_vm[b] = false;
    dst_vol[b] = scalar_t(1);
    if (has_spin) dst_rg[b] = 0;
    #pragma unroll
    for (int k = 0; k < 9; ++k) dst_v[b * 9 + k] = scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void gather_atoms_kernel(
    const int64_t* __restrict__ frame_ids,
    const int64_t* __restrict__ atom_off,
    const int64_t* __restrict__ nat_cum,
    int B, int64_t N_real, int64_t A_cap, int S_cap,
    const int64_t* __restrict__ src_at, int64_t* __restrict__ dst_at,
    int64_t* __restrict__ dst_sidx,
    const scalar_t* __restrict__ src_f, scalar_t* __restrict__ dst_f,
    const bool* __restrict__ src_fflag, bool* __restrict__ dst_fmask,
    const scalar_t* __restrict__ src_sp, scalar_t* __restrict__ dst_sp,
    const scalar_t* __restrict__ src_mf, scalar_t* __restrict__ dst_mf,
    const bool* __restrict__ src_mflag, bool* __restrict__ dst_mmask,
    const scalar_t* __restrict__ src_tau, scalar_t* __restrict__ dst_tau,
    const bool* __restrict__ src_tflag, bool* __restrict__ dst_tmask,
    const scalar_t* __restrict__ src_tan, scalar_t* __restrict__ dst_tan,
    bool has_spin) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= A_cap) return;
  if (idx < N_real) {
    const int b = find_frame(atom_off, B, idx);
    const int64_t f = frame_ids[b];
    const int64_t src_i = nat_cum[f] + (idx - atom_off[b]);
    dst_at[idx] = src_at[src_i];
    dst_sidx[idx] = b;
    dst_fmask[idx] = src_fflag[f];
    #pragma unroll
    for (int k = 0; k < 3; ++k) dst_f[idx * 3 + k] = src_f[src_i * 3 + k];
    if (has_spin) {
      dst_mmask[idx] = src_mflag[f];
      dst_tmask[idx] = src_tflag[f];
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        dst_sp[idx * 3 + k]  = src_sp[src_i * 3 + k];
        dst_mf[idx * 3 + k]  = src_mf[src_i * 3 + k];
        dst_tau[idx * 3 + k] = src_tau[src_i * 3 + k];
        dst_tan[idx * 3 + k] = src_tan[src_i * 3 + k];
      }
    }
  } else {
    dst_at[idx] = 0;
    dst_sidx[idx] = S_cap - 1;
    dst_fmask[idx] = false;
    #pragma unroll
    for (int k = 0; k < 3; ++k) dst_f[idx * 3 + k] = scalar_t(0);
    if (has_spin) {
      dst_mmask[idx] = false;
      dst_tmask[idx] = false;
      #pragma unroll
      for (int k = 0; k < 3; ++k) {
        dst_sp[idx * 3 + k]  = scalar_t(0);
        dst_mf[idx * 3 + k]  = scalar_t(0);
        dst_tau[idx * 3 + k] = scalar_t(0);
        dst_tan[idx * 3 + k] = scalar_t(0);
      }
    }
  }
}

template <typename scalar_t>
__global__ void gather_edges_kernel(
    const int64_t* __restrict__ frame_ids,
    const int64_t* __restrict__ atom_off,
    const int64_t* __restrict__ edge_off,
    const int64_t* __restrict__ edge_cum,
    int B, int64_t N_real, int64_t A_cap, int64_t E_real, int64_t E_cap,
    scalar_t pad_radius,
    const int32_t* __restrict__ src_pi, const int32_t* __restrict__ src_pj,
    const scalar_t* __restrict__ src_rij,
    int64_t* __restrict__ dst_pi, int64_t* __restrict__ dst_pj,
    scalar_t* __restrict__ dst_rij) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_cap) return;
  if (idx < E_real) {
    const int b = find_frame(edge_off, B, idx);
    const int64_t f = frame_ids[b];
    const int64_t src_e = edge_cum[f] + (idx - edge_off[b]);
    const int64_t a_off = atom_off[b];
    dst_pi[idx] = int64_t(src_pi[src_e]) + a_off;
    dst_pj[idx] = int64_t(src_pj[src_e]) + a_off;
    dst_rij[idx * 3]     = src_rij[src_e * 3];
    dst_rij[idx * 3 + 1] = src_rij[src_e * 3 + 1];
    dst_rij[idx * 3 + 2] = src_rij[src_e * 3 + 2];
  } else {
    // Balanced, monotonically non-decreasing dummy self-edges across [N_real, A_cap).
    const int64_t t = idx - E_real;
    const int64_t n_tail = E_cap - E_real;
    const int64_t n_dummy = A_cap - N_real;
    int64_t dummy_atom = N_real;
    if (n_dummy > 1) {
      const int64_t repeats = n_tail / n_dummy;
      const int64_t extra = n_tail % n_dummy;
      const int64_t split = extra * (repeats + 1);
      const int64_t d = (t < split) ? (t / (repeats + 1)) : (extra + (t - split) / repeats);
      dummy_atom = N_real + d;
    }
    dst_pi[idx] = dummy_atom;
    dst_pj[idx] = dummy_atom;
    dst_rij[idx * 3]     = pad_radius;
    dst_rij[idx * 3 + 1] = scalar_t(0);
    dst_rij[idx * 3 + 2] = scalar_t(0);
  }
}

}  // namespace

void gpu_gather_batch(
    at::Tensor frame_ids, at::Tensor atom_off,
    at::Tensor rad_off, at::Tensor ang_off, at::Tensor spin_off,
    int64_t N_real, int64_t E_rad_real, int64_t E_ang_real, int64_t E_spin_real,
    double rc_rad, double rc_ang, double rc_spin,
    bool has_spin, bool shared_spin_edges, bool has_er,
    // Source dataset resident tensors
    at::Tensor nat_cum, at::Tensor nrad_cum, at::Tensor nang_cum, at::Tensor nspin_cum,
    at::Tensor src_e, at::Tensor src_er, at::Tensor src_na, at::Tensor src_em,
    at::Tensor src_ew, at::Tensor src_elw, at::Tensor src_v, at::Tensor src_vm,
    at::Tensor src_vol, at::Tensor src_rg,
    at::Tensor src_at, at::Tensor src_f, at::Tensor src_fflag,
    at::Tensor src_sp, at::Tensor src_mf, at::Tensor src_mflag,
    at::Tensor src_tau, at::Tensor src_tflag, at::Tensor src_tan,
    at::Tensor src_pi_r, at::Tensor src_pj_r, at::Tensor src_rij_r,
    at::Tensor src_pi_a, at::Tensor src_pj_a, at::Tensor src_rij_a,
    at::Tensor src_pi_s, at::Tensor src_pj_s, at::Tensor src_rij_s,
    // Destination batch buffers (exact or padded static buffers)
    at::Tensor dst_e, at::Tensor dst_er, at::Tensor dst_na, at::Tensor dst_em,
    at::Tensor dst_ew, at::Tensor dst_elw, at::Tensor dst_v, at::Tensor dst_vm,
    at::Tensor dst_vol, at::Tensor dst_rg,
    at::Tensor dst_at, at::Tensor dst_sidx, at::Tensor dst_f, at::Tensor dst_fmask,
    at::Tensor dst_sp, at::Tensor dst_mf, at::Tensor dst_mmask,
    at::Tensor dst_tau, at::Tensor dst_tmask, at::Tensor dst_tan,
    at::Tensor dst_pi_r, at::Tensor dst_pj_r, at::Tensor dst_rij_r,
    at::Tensor dst_pi_a, at::Tensor dst_pj_a, at::Tensor dst_rij_a,
    at::Tensor dst_pi_s, at::Tensor dst_pj_s, at::Tensor dst_rij_s) {
  c10::cuda::CUDAGuard guard(frame_ids.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int B = int(frame_ids.numel());
  const int S_cap = int(dst_e.size(0));
  const int64_t A_cap = dst_at.size(0);
  const int64_t E_rad_cap = dst_pi_r.size(0);
  const int64_t E_ang_cap = dst_pi_a.size(0);

  AT_DISPATCH_FLOATING_TYPES(dst_e.scalar_type(), "gpu_gather_batch", [&] {
    if (S_cap > 0) {
      const int sb = (S_cap + 127) / 128;
      gather_struct_kernel<scalar_t><<<sb, 128, 0, stream>>>(
          frame_ids.data_ptr<int64_t>(), B, S_cap,
          src_e.data_ptr<scalar_t>(), dst_e.data_ptr<scalar_t>(),
          has_er ? src_er.data_ptr<scalar_t>() : nullptr,
          has_er ? dst_er.data_ptr<scalar_t>() : nullptr, has_er,
          src_na.data_ptr<scalar_t>(), dst_na.data_ptr<scalar_t>(),
          src_em.data_ptr<bool>(), dst_em.data_ptr<bool>(),
          src_ew.data_ptr<scalar_t>(), dst_ew.data_ptr<scalar_t>(),
          src_elw.data_ptr<scalar_t>(), dst_elw.data_ptr<scalar_t>(),
          src_v.data_ptr<scalar_t>(), dst_v.data_ptr<scalar_t>(),
          src_vm.data_ptr<bool>(), dst_vm.data_ptr<bool>(),
          src_vol.data_ptr<scalar_t>(), dst_vol.data_ptr<scalar_t>(),
          has_spin ? src_rg.data_ptr<int64_t>() : nullptr,
          has_spin ? dst_rg.data_ptr<int64_t>() : nullptr, has_spin);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (A_cap > 0) {
      const int ab = int((A_cap + 255) / 256);
      gather_atoms_kernel<scalar_t><<<ab, 256, 0, stream>>>(
          frame_ids.data_ptr<int64_t>(), atom_off.data_ptr<int64_t>(),
          nat_cum.data_ptr<int64_t>(), B, N_real, A_cap, S_cap,
          src_at.data_ptr<int64_t>(), dst_at.data_ptr<int64_t>(),
          dst_sidx.data_ptr<int64_t>(),
          src_f.data_ptr<scalar_t>(), dst_f.data_ptr<scalar_t>(),
          src_fflag.data_ptr<bool>(), dst_fmask.data_ptr<bool>(),
          has_spin ? src_sp.data_ptr<scalar_t>() : nullptr,
          has_spin ? dst_sp.data_ptr<scalar_t>() : nullptr,
          has_spin ? src_mf.data_ptr<scalar_t>() : nullptr,
          has_spin ? dst_mf.data_ptr<scalar_t>() : nullptr,
          has_spin ? src_mflag.data_ptr<bool>() : nullptr,
          has_spin ? dst_mmask.data_ptr<bool>() : nullptr,
          has_spin ? src_tau.data_ptr<scalar_t>() : nullptr,
          has_spin ? dst_tau.data_ptr<scalar_t>() : nullptr,
          has_spin ? src_tflag.data_ptr<bool>() : nullptr,
          has_spin ? dst_tmask.data_ptr<bool>() : nullptr,
          has_spin ? src_tan.data_ptr<scalar_t>() : nullptr,
          has_spin ? dst_tan.data_ptr<scalar_t>() : nullptr,
          has_spin);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (E_rad_cap > 0) {
      const int eb = int((E_rad_cap + 255) / 256);
      gather_edges_kernel<scalar_t><<<eb, 256, 0, stream>>>(
          frame_ids.data_ptr<int64_t>(), atom_off.data_ptr<int64_t>(),
          rad_off.data_ptr<int64_t>(), nrad_cum.data_ptr<int64_t>(),
          B, N_real, A_cap, E_rad_real, E_rad_cap, scalar_t(rc_rad),
          src_pi_r.data_ptr<int32_t>(), src_pj_r.data_ptr<int32_t>(),
          src_rij_r.data_ptr<scalar_t>(),
          dst_pi_r.data_ptr<int64_t>(), dst_pj_r.data_ptr<int64_t>(),
          dst_rij_r.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (E_ang_cap > 0) {
      const int eb = int((E_ang_cap + 255) / 256);
      gather_edges_kernel<scalar_t><<<eb, 256, 0, stream>>>(
          frame_ids.data_ptr<int64_t>(), atom_off.data_ptr<int64_t>(),
          ang_off.data_ptr<int64_t>(), nang_cum.data_ptr<int64_t>(),
          B, N_real, A_cap, E_ang_real, E_ang_cap, scalar_t(rc_ang),
          src_pi_a.data_ptr<int32_t>(), src_pj_a.data_ptr<int32_t>(),
          src_rij_a.data_ptr<scalar_t>(),
          dst_pi_a.data_ptr<int64_t>(), dst_pj_a.data_ptr<int64_t>(),
          dst_rij_a.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (has_spin && !shared_spin_edges && dst_pi_s.numel() > 0) {
      const int64_t E_spin_cap = dst_pi_s.size(0);
      const int eb = int((E_spin_cap + 255) / 256);
      gather_edges_kernel<scalar_t><<<eb, 256, 0, stream>>>(
          frame_ids.data_ptr<int64_t>(), atom_off.data_ptr<int64_t>(),
          spin_off.data_ptr<int64_t>(), nspin_cum.data_ptr<int64_t>(),
          B, N_real, A_cap, E_spin_real, E_spin_cap, scalar_t(rc_spin),
          src_pi_s.data_ptr<int32_t>(), src_pj_s.data_ptr<int32_t>(),
          src_rij_s.data_ptr<scalar_t>(),
          dst_pi_s.data_ptr<int64_t>(), dst_pj_s.data_ptr<int64_t>(),
          dst_rij_s.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
}
