#include <torch/extension.h>

#include <vector>

std::vector<at::Tensor> center_map_cuda(at::Tensor keys, int64_t bins, bool ordered);
std::vector<at::Tensor> element_fit_fwd(
    at::Tensor x, at::Tensor types, at::Tensor w, at::Tensor b, at::Tensor u);
std::vector<at::Tensor> element_fit_bwd(
    at::Tensor x, at::Tensor types, at::Tensor w, at::Tensor u,
    at::Tensor hidden, at::Tensor ae, at::Tensor af);

at::Tensor angular_moments_fwd_cuda(
    at::Tensor pi, at::Tensor gn, at::Tensor blm, int64_t centers, bool ordered);
at::Tensor angular_moments_bwd_cuda(
    at::Tensor pi, at::Tensor grad_s, at::Tensor blm, bool ordered);
at::Tensor angular_edge_force_cuda(
    at::Tensor pi, at::Tensor rij, at::Tensor inv, at::Tensor basis,
    at::Tensor weights, at::Tensor radial, at::Tensor radial_prime,
    at::Tensor map_idx, at::Tensor map_fac, bool ordered);
std::vector<at::Tensor> angular_edge_backward_cuda(
    at::Tensor pi, at::Tensor rij, at::Tensor inv, at::Tensor basis,
    at::Tensor weights, at::Tensor radial, at::Tensor radial_prime,
    at::Tensor pull, at::Tensor map_idx, at::Tensor map_fac, bool ordered);

std::vector<at::Tensor> spin_couple_fwd_cuda(
    at::Tensor density, at::Tensor phi, at::Tensor weights, at::Tensor center_mix,
    at::Tensor out_ptr, at::Tensor out_geom, at::Tensor out_spin, at::Tensor out_path,
    at::Tensor out_nbr, at::Tensor out_coup,
    at::Tensor cout_ptr, at::Tensor cout_spin, at::Tensor cout_cw,
    at::Tensor sec_offset, at::Tensor sec_width, at::Tensor sec_col, at::Tensor sec_scol,
    at::Tensor local_spin, int64_t M, int64_t D_spin);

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
    bool compute_grad_phi);

std::vector<at::Tensor> spin_couple_pull_fwd_cuda(
    at::Tensor fp, at::Tensor density, at::Tensor tensors, at::Tensor phi,
    at::Tensor weights, at::Tensor center_mix,
    at::Tensor comp_width, at::Tensor comp_col, at::Tensor comp_scol,
    at::Tensor gp_ptr, at::Tensor gp_out, at::Tensor gp_spin, at::Tensor gp_path,
    at::Tensor gp_nbr, at::Tensor gp_coup,
    at::Tensor sp_ptr, at::Tensor sp_geom, at::Tensor sp_out, at::Tensor sp_path,
    at::Tensor sp_coup,
    at::Tensor csp_ptr, at::Tensor csp_out, at::Tensor csp_cw,
    at::Tensor spin_local_idx);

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
    bool compute_grad_phi);

void gpu_gather_batch(
    at::Tensor frame_ids, at::Tensor atom_off,
    at::Tensor rad_off, at::Tensor ang_off, at::Tensor spin_off,
    int64_t N_real, int64_t E_rad_real, int64_t E_ang_real, int64_t E_spin_real,
    double rc_rad, double rc_ang, double rc_spin,
    bool has_spin, bool shared_spin_edges, bool has_er,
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
    at::Tensor dst_e, at::Tensor dst_er, at::Tensor dst_na, at::Tensor dst_em,
    at::Tensor dst_ew, at::Tensor dst_elw, at::Tensor dst_v, at::Tensor dst_vm,
    at::Tensor dst_vol, at::Tensor dst_rg,
    at::Tensor dst_at, at::Tensor dst_sidx, at::Tensor dst_f, at::Tensor dst_fmask,
    at::Tensor dst_sp, at::Tensor dst_mf, at::Tensor dst_mmask,
    at::Tensor dst_tau, at::Tensor dst_tmask, at::Tensor dst_tan,
    at::Tensor dst_pi_r, at::Tensor dst_pj_r, at::Tensor dst_rij_r,
    at::Tensor dst_pi_a, at::Tensor dst_pj_a, at::Tensor dst_rij_a,
    at::Tensor dst_pi_s, at::Tensor dst_pj_s, at::Tensor dst_rij_s);

void fused_zero_grads_cuda(at::Tensor grad_ptrs, at::Tensor offsets,
                           int64_t total_numel, int64_t dtype_code);
void fused_pack_grads_cuda(at::Tensor grad_ptrs, at::Tensor offsets,
                           at::Tensor flat_grad);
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
    double weight_decay, double max_grad_norm, bool decoupled_wd);

void force_virial_scatter_fwd_cuda(
    at::Tensor pi, at::Tensor pj, at::Tensor rij, at::Tensor g,
    at::Tensor forces, at::Tensor virial, bool compute_virial);
at::Tensor force_virial_scatter_bwd_cuda(
    at::Tensor pi, at::Tensor pj, at::Tensor rij,
    at::Tensor grad_forces, at::Tensor grad_virial,
    bool has_forces, bool has_virial);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("center_map_cuda", &center_map_cuda);
  m.def("element_fit_fwd", &element_fit_fwd);
  m.def("element_fit_bwd", &element_fit_bwd);
  m.def("angular_moments_fwd_cuda", &angular_moments_fwd_cuda);
  m.def("angular_moments_bwd_cuda", &angular_moments_bwd_cuda);
  m.def("angular_edge_force_cuda", &angular_edge_force_cuda);
  m.def("angular_edge_backward_cuda", &angular_edge_backward_cuda);
  m.def("spin_couple_fwd", &spin_couple_fwd_cuda);
  m.def("spin_couple_fwd_bwd", &spin_couple_fwd_bwd_cuda);
  m.def("spin_couple_pull_fwd", &spin_couple_pull_fwd_cuda);
  m.def("spin_couple_pull_bwd", &spin_couple_pull_bwd_cuda);
  m.def("gpu_gather_batch", &gpu_gather_batch);
  m.def("fused_zero_grads", &fused_zero_grads_cuda);
  m.def("fused_pack_grads", &fused_pack_grads_cuda);
  m.def("fused_clip_amsgrad_step", &fused_clip_amsgrad_step_cuda);
  m.def("force_virial_scatter_fwd", &force_virial_scatter_fwd_cuda);
  m.def("force_virial_scatter_bwd", &force_virial_scatter_bwd_cuda);
}
