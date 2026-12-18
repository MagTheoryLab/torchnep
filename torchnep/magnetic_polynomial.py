"""GPUMD c516 spin_version 1 tensor descriptor, with PyTorch derivatives.

Layout and parameter order follow force/nep_spin/spin_layout.cuh at fd358023.
Geometry-only degree-zero paths are part of this descriptor, even at zero spin.
"""

import math
from typing import Tuple

import torch

from . import ops, spin_density, spin_ops
from .spin_tables import COUPLINGS, HARMONICS
from .cuda_harmonics import fused_harmonics, harmonic_basis_and_derivatives


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::spin_couple_fwd", mutates_args=(), device_types="cuda")
    def _couple_fwd_op(
        density: torch.Tensor, phi: torch.Tensor, weights: torch.Tensor, center_mix: torch.Tensor,
        out_ptr: torch.Tensor, out_geom: torch.Tensor, out_spin: torch.Tensor, out_path: torch.Tensor,
        out_nbr: torch.Tensor, out_coup: torch.Tensor,
        cout_ptr: torch.Tensor, cout_spin: torch.Tensor, cout_cw: torch.Tensor,
        sec_offset: torch.Tensor, sec_width: torch.Tensor, sec_col: torch.Tensor, sec_scol: torch.Tensor,
        local_spin: torch.Tensor, components: int, dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return tuple(spin_ops._extension().spin_couple_fwd(
            density.contiguous(), phi.contiguous(), weights.contiguous(), center_mix.contiguous(),
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup.to(density.dtype).contiguous(),
            cout_ptr, cout_spin, cout_cw,
            sec_offset, sec_width, sec_col, sec_scol, local_spin, components, dim,
        ))

    @_couple_fwd_op.register_fake
    def _couple_fwd_fake(
        density, phi, weights, center_mix,
        out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
        cout_ptr, cout_spin, cout_cw,
        sec_offset, sec_width, sec_col, sec_scol, local_spin, components, dim,
    ):
        n, c = density.shape[0], density.shape[1]
        return density.new_empty((n, dim)), density.new_empty((n, c, components))

    @torch.library.custom_op("torchnep::spin_couple_fwd_bwd", mutates_args=(), device_types="cuda")
    def _couple_fwd_bwd_op(
        grad_out: torch.Tensor, grad_tensors: torch.Tensor, density: torch.Tensor,
        tensors: torch.Tensor, phi: torch.Tensor, weights: torch.Tensor, center_mix: torch.Tensor,
        path_ptr: torch.Tensor, path_geom: torch.Tensor, path_spin: torch.Tensor, path_out: torch.Tensor,
        path_nbr: torch.Tensor, path_coup: torch.Tensor,
        cw_ptr: torch.Tensor, cw_spin: torch.Tensor, cw_out: torch.Tensor,
        comp_width: torch.Tensor, comp_col: torch.Tensor, comp_scol: torch.Tensor,
        gp_ptr: torch.Tensor, gp_out: torch.Tensor, gp_spin: torch.Tensor, gp_path: torch.Tensor,
        gp_nbr: torch.Tensor, gp_coup: torch.Tensor,
        sp_ptr: torch.Tensor, sp_geom: torch.Tensor, sp_out: torch.Tensor, sp_path: torch.Tensor,
        sp_coup: torch.Tensor,
        csp_ptr: torch.Tensor, csp_out: torch.Tensor, csp_cw: torch.Tensor,
        spin_local_idx: torch.Tensor,
        compute_grad_phi: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = density.dtype
        return tuple(spin_ops._extension().spin_couple_fwd_bwd(
            grad_out.contiguous(), grad_tensors.contiguous(), density.contiguous(),
            tensors.contiguous(), phi.contiguous(), weights.contiguous(), center_mix.contiguous(),
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup.to(dt).contiguous(),
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup.to(dt).contiguous(),
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup.to(dt).contiguous(),
            csp_ptr, csp_out, csp_cw, spin_local_idx, compute_grad_phi,
        ))

    @_couple_fwd_bwd_op.register_fake
    def _couple_fwd_bwd_fake(
        grad_out, grad_tensors, density, tensors, phi, weights, center_mix,
        path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
        cw_ptr, cw_spin, cw_out,
        comp_width, comp_col, comp_scol,
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        csp_ptr, csp_out, csp_cw, spin_local_idx, compute_grad_phi,
    ):
        gphi = phi.new_empty(phi.shape) if compute_grad_phi else phi.new_empty((0,))
        return (density.new_empty(density.shape), gphi,
                weights.new_empty(weights.shape), center_mix.new_empty(center_mix.shape))

    @torch.library.custom_op("torchnep::spin_couple_pull_fwd", mutates_args=(), device_types="cuda")
    def _couple_pull_fwd_op(
        fp: torch.Tensor, density: torch.Tensor, tensors: torch.Tensor, phi: torch.Tensor,
        weights: torch.Tensor, center_mix: torch.Tensor,
        comp_width: torch.Tensor, comp_col: torch.Tensor, comp_scol: torch.Tensor,
        gp_ptr: torch.Tensor, gp_out: torch.Tensor, gp_spin: torch.Tensor, gp_path: torch.Tensor,
        gp_nbr: torch.Tensor, gp_coup: torch.Tensor,
        sp_ptr: torch.Tensor, sp_geom: torch.Tensor, sp_out: torch.Tensor, sp_path: torch.Tensor,
        sp_coup: torch.Tensor,
        csp_ptr: torch.Tensor, csp_out: torch.Tensor, csp_cw: torch.Tensor,
        spin_local_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = density.dtype
        return tuple(spin_ops._extension().spin_couple_pull_fwd(
            fp.contiguous(), density.contiguous(), tensors.contiguous(), phi.contiguous(),
            weights.contiguous(), center_mix.contiguous(),
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup.to(dt).contiguous(),
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup.to(dt).contiguous(),
            csp_ptr, csp_out, csp_cw, spin_local_idx,
        ))

    @_couple_pull_fwd_op.register_fake
    def _couple_pull_fwd_fake(
        fp, density, tensors, phi, weights, center_mix,
        comp_width, comp_col, comp_scol,
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        csp_ptr, csp_out, csp_cw, spin_local_idx,
    ):
        return density.new_empty(density.shape), phi.new_empty(phi.shape)

    @torch.library.custom_op("torchnep::spin_couple_pull_bwd", mutates_args=(), device_types="cuda")
    def _couple_pull_bwd_op(
        grad_gd: torch.Tensor, grad_gp: torch.Tensor, fp: torch.Tensor, density: torch.Tensor,
        tensors: torch.Tensor, phi: torch.Tensor, weights: torch.Tensor, center_mix: torch.Tensor,
        out_ptr: torch.Tensor, out_geom: torch.Tensor, out_spin: torch.Tensor, out_path: torch.Tensor,
        out_nbr: torch.Tensor, out_coup: torch.Tensor,
        cout_ptr: torch.Tensor, cout_spin: torch.Tensor, cout_cw: torch.Tensor,
        path_ptr: torch.Tensor, path_geom: torch.Tensor, path_spin: torch.Tensor, path_out: torch.Tensor,
        path_nbr: torch.Tensor, path_coup: torch.Tensor,
        cw_ptr: torch.Tensor, cw_spin: torch.Tensor, cw_out: torch.Tensor,
        comp_width: torch.Tensor, comp_col: torch.Tensor, comp_scol: torch.Tensor,
        sec_offset: torch.Tensor, sec_width: torch.Tensor, sec_col: torch.Tensor, sec_scol: torch.Tensor,
        local_spin: torch.Tensor,
        gp_ptr: torch.Tensor, gp_out: torch.Tensor, gp_spin: torch.Tensor, gp_path: torch.Tensor,
        gp_nbr: torch.Tensor, gp_coup: torch.Tensor,
        sp_ptr: torch.Tensor, sp_geom: torch.Tensor, sp_out: torch.Tensor, sp_path: torch.Tensor,
        sp_coup: torch.Tensor,
        compute_grad_phi: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = density.dtype
        return tuple(spin_ops._extension().spin_couple_pull_bwd(
            grad_gd.contiguous(), grad_gp.contiguous(), fp.contiguous(), density.contiguous(),
            tensors.contiguous(), phi.contiguous(), weights.contiguous(), center_mix.contiguous(),
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup.to(dt).contiguous(),
            cout_ptr, cout_spin, cout_cw,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup.to(dt).contiguous(),
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            sec_offset, sec_width, sec_col, sec_scol, local_spin,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup.to(dt).contiguous(),
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup.to(dt).contiguous(),
            compute_grad_phi,
        ))

    @_couple_pull_bwd_op.register_fake
    def _couple_pull_bwd_fake(
        grad_gd, grad_gp, fp, density, tensors, phi, weights, center_mix,
        out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
        cout_ptr, cout_spin, cout_cw,
        path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
        cw_ptr, cw_spin, cw_out,
        comp_width, comp_col, comp_scol,
        sec_offset, sec_width, sec_col, sec_scol, local_spin,
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup, compute_grad_phi,
    ):
        gphi = phi.new_empty(phi.shape) if compute_grad_phi else phi.new_empty((0,))
        return (fp.new_empty(fp.shape), density.new_empty(density.shape),
                tensors.new_empty(tensors.shape), gphi,
                weights.new_empty(weights.shape), center_mix.new_empty(center_mix.shape))


class _SpinCoupleForward(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, density, phi, weights, center_mix,
        out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
        cout_ptr, cout_spin, cout_cw,
        path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
        cw_ptr, cw_spin, cw_out,
        sec_offset, sec_width, sec_col, sec_scol, local_spin,
        comp_width, comp_col, comp_scol,
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        csp_ptr, csp_out, csp_cw, spin_local_idx,
        components, dim,
    ):
        out, tensors = _couple_fwd_op(
            density, phi, weights, center_mix,
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
            cout_ptr, cout_spin, cout_cw,
            sec_offset, sec_width, sec_col, sec_scol, local_spin,
            components, dim,
        )
        ctx.save_for_backward(
            density, tensors, phi, weights, center_mix,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
            csp_ptr, csp_out, csp_cw, spin_local_idx,
        )
        ctx.dim = dim
        return out, tensors

    @staticmethod
    def backward(ctx, grad_out, grad_tensors):
        (
            density, tensors, phi, weights, center_mix,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
            csp_ptr, csp_out, csp_cw, spin_local_idx,
        ) = ctx.saved_tensors
        if grad_out is None:
            grad_out = density.new_zeros((density.shape[0], ctx.dim))
        gt_extra = density.new_empty((0,)) if grad_tensors is None else grad_tensors
        need_phi = ctx.needs_input_grad[1]
        gd, gphi, gw, gcm = _couple_fwd_bwd_op(
            grad_out, gt_extra, density, tensors, phi, weights, center_mix,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
            csp_ptr, csp_out, csp_cw, spin_local_idx, need_phi,
        )
        result = [None] * 47
        result[0] = gd if ctx.needs_input_grad[0] else None
        result[1] = gphi if need_phi else None
        result[2] = gw if ctx.needs_input_grad[2] else None
        result[3] = gcm if ctx.needs_input_grad[3] else None
        return tuple(result)


class _SpinCouplePullback(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, fp, density, tensors, phi, weights, center_mix,
        out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
        cout_ptr, cout_spin, cout_cw,
        path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
        cw_ptr, cw_spin, cw_out,
        comp_width, comp_col, comp_scol,
        sec_offset, sec_width, sec_col, sec_scol, local_spin,
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        csp_ptr, csp_out, csp_cw, spin_local_idx,
    ):
        gd, gp = _couple_pull_fwd_op(
            fp, density, tensors, phi, weights, center_mix,
            comp_width, comp_col, comp_scol,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
            csp_ptr, csp_out, csp_cw, spin_local_idx,
        )
        ctx.save_for_backward(
            fp, density, tensors, phi, weights, center_mix,
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
            cout_ptr, cout_spin, cout_cw,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            sec_offset, sec_width, sec_col, sec_scol, local_spin,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        )
        return gd, gp

    @staticmethod
    def backward(ctx, grad_gd, grad_gp):
        (
            fp, density, tensors, phi, weights, center_mix,
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
            cout_ptr, cout_spin, cout_cw,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            sec_offset, sec_width, sec_col, sec_scol, local_spin,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup,
        ) = ctx.saved_tensors
        if grad_gd is None:
            grad_gd = torch.zeros_like(density)
        if grad_gp is None:
            grad_gp = torch.zeros_like(phi)
        need_phi = ctx.needs_input_grad[3]
        gfp, gd, gtens, gphi, gw, gcm = _couple_pull_bwd_op(
            grad_gd, grad_gp, fp, density, tensors, phi, weights, center_mix,
            out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup,
            cout_ptr, cout_spin, cout_cw,
            path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup,
            cw_ptr, cw_spin, cw_out,
            comp_width, comp_col, comp_scol,
            sec_offset, sec_width, sec_col, sec_scol, local_spin,
            gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup,
            sp_ptr, sp_geom, sp_out, sp_path, sp_coup, need_phi,
        )
        result = [None] * 47
        result[0] = gfp if ctx.needs_input_grad[0] else None
        result[1] = gd if ctx.needs_input_grad[1] else None
        result[2] = gtens if ctx.needs_input_grad[2] else None
        result[3] = gphi if need_phi else None
        result[4] = gw if ctx.needs_input_grad[4] else None
        result[5] = gcm if ctx.needs_input_grad[5] else None
        return tuple(result)


class MagneticPolynomialDescriptor(torch.nn.Module):
    """Independent per-pair spin radial coefficients, coupling-path weights and on-site primitive mix."""

    def __init__(self, spin_n_max=2, spin_l_max=2, spin_order=2,
                 spin_soc=True, basis_size_radial=8, cutoff_radial=6.0,
                 num_types=1):
        super().__init__()
        if not 0 <= spin_n_max <= 8:
            raise ValueError("spin_n_max must be in [0, 8]")
        if not 0 <= spin_l_max <= 4:
            raise ValueError("spin_l_max must be in [0, 4]")
        if not 1 <= spin_order <= 4:
            raise ValueError("spin_order must be in [1, 4]")
        if spin_soc not in (0, 1):
            raise ValueError("spin_soc must be 0 or 1")
        self.spin_n_max = spin_n_max
        channels = spin_n_max + 1
        self.spin_l_max = spin_l_max
        self.spin_order = spin_order
        self.spin_soc = bool(spin_soc)
        self.basis_size_radial = basis_size_radial
        self.cutoff_radial = cutoff_radial
        self.primitives = []
        spin_components = 0
        for degree in range(spin_order + 1):
            for rank in range(degree % 2, min(degree, spin_l_max) + 1, 2):
                self.primitives.append((degree, rank, spin_components))
                spin_components += 2 * rank + 1

        # (rank, parity, time) for SOC; (geometry rank, spin rank) otherwise.
        if self.spin_soc:
            keys = sorted({(o, (-1)**g, (-1)**d)
                           for g in range(spin_l_max + 1)
                           for d, j, _ in self.primitives
                           for o in range(abs(g-j), min(g+j, spin_l_max) + 1)})
        else:
            keys = [(g, j) for g in range(spin_l_max + 1)
                    for j in range(min(spin_l_max, spin_order) + 1)]
        self.local_primitives = [offset for d, j, offset in self.primitives if d and j == 0]
        self.dim = len(self.local_primitives)
        self.sectors = []
        components = 0
        for key in keys:
            scalar = key == ((0, 1, 1) if self.spin_soc else (0, 0))
            scalar_column = self.dim if scalar else None
            self.dim += channels if scalar else 0
            width = 2*key[0]+1 if self.spin_soc else (2*key[0]+1)*(2*key[1]+1)
            self.sectors.append((key, components, width, self.dim, scalar_column))
            self.dim += channels
            components += width
        self.components = components
        self.spin_components = spin_components
        terms, centers = [], []
        path = 0
        path_records = []
        sector_paths = {key: [] for key, *_ in self.sectors}
        sector_centers = {key: [] for key, *_ in self.sectors}
        if self.spin_soc:
            sectors = {key: offset for key, offset, *_ in self.sectors}
            for g in range(spin_l_max + 1):
                for degree, j, offset in self.primitives:
                    for site in range(2 if degree else 1):
                        for o in range(abs(g-j), min(g+j, spin_l_max) + 1):
                            key = (o, (-1)**g, (-1)**degree)
                            target = sectors[key]
                            path_records.append((g, degree, j, o, key))
                            sector_paths[key].append((path, g, degree, j, o))
                            for l1, l2, lo, a, b, m, value in COUPLINGS:
                                if (l1, l2, lo) == (g, j, o):
                                    terms.append((g*g+a, offset+b, target+m, path, site, value))
                            path += 1
            for (j, parity, time), target, *_ in self.sectors:
                key = (j, parity, time)
                for p, (degree, rank, offset) in enumerate(self.primitives[1:]):
                    if rank == j and parity == 1 and time == (-1)**degree:
                        sector_centers[key].append((p, degree, rank))
                        centers.extend((offset+m, target+m, p) for m in range(2*j+1))
        else:
            for (g, j), target, *_ in self.sectors:
                for p, (degree, rank, offset) in enumerate(self.primitives):
                    if rank != j:
                        continue
                    for site in range(2 if degree else 1):
                        terms.extend((g*g+m, offset+a, target+m*(2*j+1)+a, path, site, 1.)
                                     for m in range(2*g+1) for a in range(2*j+1))
                        path += 1
                    if g == 0 and p > 0:
                        centers.extend((offset+a, target+a, p-1) for a in range(2*j+1))
        self.path_count = path
        if self.spin_soc:
            sector_has_pure_spin = {
                key: (
                    any(g == 0 and j == key[0] and key[0] > 0
                        for _, g, _, j, _ in sector_paths[key])
                    or any(rank == key[0] and key[0] > 0
                           for _, _, rank in sector_centers[key])
                )
                for key, *_ in self.sectors
            }
            explicit_soc = [g > 0 and j > 0 for g, _, j, _, _ in path_records]
            collision_soc = [
                g > 0 and j == 0 and o > 0 and (o % 2 == 0) and sector_has_pure_spin[key]
                for g, _, j, o, key in path_records
            ]
            pure_soc_cols = [False] * self.dim
            iso_norm_cols = []
            for key, _, _, col, scol in self.sectors:
                ps = sector_paths[key]
                cs = sector_centers[key]
                is_pure_soc = (
                    len(cs) == 0 and len(ps) > 0
                    and all(g > 0 and j > 0 for _, g, _, j, _ in ps)
                )
                if is_pure_soc:
                    for c in range(channels):
                        pure_soc_cols[col + c] = True
                        if scol is not None:
                            pure_soc_cols[scol + c] = True
                else:
                    iso_norm_cols.append([col + c for c in range(channels)])
        else:
            explicit_soc = [False] * path
            collision_soc = [False] * path
            pure_soc_cols = [False] * self.dim
            iso_norm_cols = []
        explicit_t = torch.tensor(explicit_soc, dtype=torch.bool)
        collision_t = torch.tensor(collision_soc, dtype=torch.bool)
        self.register_buffer("soc_explicit_path_mask", explicit_t, persistent=False)
        self.register_buffer("soc_collision_path_mask", collision_t, persistent=False)
        self.register_buffer("soc_path_mask", explicit_t | collision_t, persistent=False)
        self.register_buffer("pure_soc_col_mask", torch.tensor(pure_soc_cols, dtype=torch.bool), persistent=False)
        iso_norm_t = (torch.tensor(iso_norm_cols, dtype=torch.long)
                      if iso_norm_cols else torch.empty((0, channels), dtype=torch.long))
        self.register_buffer("iso_norm_col_indices", iso_norm_t, persistent=False)
        # These immutable tables move with the model but do not enter checkpoints.
        for i, name in enumerate(("geometry", "spin", "output", "path", "neighbor")):
            self.register_buffer(name, torch.tensor([t[i] for t in terms], dtype=torch.long), persistent=False)
        self.register_buffer("coupling", torch.tensor([t[5] for t in terms], dtype=torch.float64), persistent=False)
        for i, name in enumerate(("center_spin", "center_output", "center_weight")):
            self.register_buffer(name, torch.tensor([t[i] for t in centers], dtype=torch.long), persistent=False)
        self.register_buffer("local_spin", torch.tensor(self.local_primitives,dtype=torch.long),persistent=False)
        self.register_buffer("density_index", self.geometry*spin_components+self.spin,persistent=False)
        self.register_buffer("center_density_index", self.geometry*spin_components,persistent=False)
        self._register_csr_tables(terms, centers, (spin_l_max + 1) ** 2, spin_components,
                                  components, path, len(self.primitives) - 1)
        self.num_types = int(num_types)
        self.c_spin = torch.nn.Parameter(torch.zeros(
            self.num_types, self.num_types, channels, basis_size_radial + 1))
        self.weights = torch.nn.Parameter(torch.empty(path, channels))
        self.center_mix = torch.nn.Parameter(torch.empty(len(self.primitives)-1, channels))
        torch.nn.init.uniform_(self.weights, -1., 1.)
        torch.nn.init.uniform_(self.center_mix, -1., 1.)
        self.init_c_spin(scale=0.35)

    def _register_csr_tables(self, terms, centers, g_dim, p_dim, m_dim, num_paths, num_cw):
        """Pack immutable CSR coupling/sector tables (non-persistent) for fused CUDA ops."""
        def _reg_i32(name, vals):
            self.register_buffer(name, torch.tensor(vals, dtype=torch.int32), persistent=False)

        def _reg_f64(name, vals):
            self.register_buffer(name, torch.tensor(vals, dtype=torch.float64), persistent=False)

        # 1. Grouped by output m in [0, m_dim)
        by_out = [[] for _ in range(m_dim)]
        for t in terms:
            by_out[t[2]].append(t)
        out_ptr, out_geom, out_spin, out_path, out_nbr, out_coup = [0], [], [], [], [], []
        for bucket in by_out:
            for g, sp, _, pid, nbr, val in bucket:
                out_geom.append(g)
                out_spin.append(sp)
                out_path.append(pid)
                out_nbr.append(nbr)
                out_coup.append(val)
            out_ptr.append(len(out_geom))
        _reg_i32("_sc_out_ptr", out_ptr)
        _reg_i32("_sc_out_geom", out_geom)
        _reg_i32("_sc_out_spin", out_spin)
        _reg_i32("_sc_out_path", out_path)
        _reg_i32("_sc_out_nbr", out_nbr)
        _reg_f64("_sc_out_coup", out_coup)

        c_by_out = [[] for _ in range(m_dim)]
        for c in centers:
            c_by_out[c[1]].append(c)
        cout_ptr, cout_spin, cout_cw = [0], [], []
        for bucket in c_by_out:
            for sp, _, cw in bucket:
                cout_spin.append(sp)
                cout_cw.append(cw)
            cout_ptr.append(len(cout_spin))
        _reg_i32("_sc_cout_ptr", cout_ptr)
        _reg_i32("_sc_cout_spin", cout_spin)
        _reg_i32("_sc_cout_cw", cout_cw)

        # 2. Sector and per-component reverse maps
        sec_offset, sec_width, sec_col, sec_scol = [], [], [], []
        comp_width = [1] * m_dim
        comp_col = [0] * m_dim
        comp_scol = [-1] * m_dim
        for _, off, w, col, scol in self.sectors:
            sec_offset.append(off)
            sec_width.append(w)
            sec_col.append(col)
            sec_scol.append(-1 if scol is None else scol)
            for j in range(w):
                comp_width[off + j] = w
                comp_col[off + j] = col
            if scol is not None:
                comp_scol[off] = scol
        _reg_i32("_sc_sec_offset", sec_offset)
        _reg_i32("_sc_sec_width", sec_width)
        _reg_i32("_sc_sec_col", sec_col)
        _reg_i32("_sc_sec_scol", sec_scol)
        _reg_i32("_sc_comp_width", comp_width)
        _reg_i32("_sc_comp_col", comp_col)
        _reg_i32("_sc_comp_scol", comp_scol)
        _reg_i32("_sc_local_spin", self.local_primitives)
        spin_local_idx = [-1] * p_dim
        for l_idx, sp in enumerate(self.local_primitives):
            spin_local_idx[sp] = l_idx
        _reg_i32("_sc_spin_local_idx", spin_local_idx)

        # 3. Grouped by (g, p) in [0, g_dim * p_dim)
        gp_total = g_dim * p_dim
        by_gp = [[] for _ in range(gp_total)]
        for t in terms:
            g, sp, _, _, nbr, _ = t
            key = g * p_dim + (sp if nbr else 0)
            by_gp[key].append(t)
        gp_ptr, gp_out, gp_spin, gp_path, gp_nbr, gp_coup = [0], [], [], [], [], []
        for bucket in by_gp:
            for _, sp, m, pid, nbr, val in bucket:
                gp_out.append(m)
                gp_spin.append(sp)
                gp_path.append(pid)
                gp_nbr.append(nbr)
                gp_coup.append(val)
            gp_ptr.append(len(gp_out))
        _reg_i32("_sc_gp_ptr", gp_ptr)
        _reg_i32("_sc_gp_out", gp_out)
        _reg_i32("_sc_gp_spin", gp_spin)
        _reg_i32("_sc_gp_path", gp_path)
        _reg_i32("_sc_gp_nbr", gp_nbr)
        _reg_f64("_sc_gp_coup", gp_coup)

        # 4. Grouped by spin p in [0, p_dim) for neighbor==0 terms & center terms
        by_sp = [[] for _ in range(p_dim)]
        for t in terms:
            if t[4] == 0:
                by_sp[t[1]].append(t)
        sp_ptr, sp_geom, sp_out, sp_path, sp_coup = [0], [], [], [], []
        for bucket in by_sp:
            for g, _, m, pid, _, val in bucket:
                sp_geom.append(g)
                sp_out.append(m)
                sp_path.append(pid)
                sp_coup.append(val)
            sp_ptr.append(len(sp_geom))
        _reg_i32("_sc_sp_ptr", sp_ptr)
        _reg_i32("_sc_sp_geom", sp_geom)
        _reg_i32("_sc_sp_out", sp_out)
        _reg_i32("_sc_sp_path", sp_path)
        _reg_f64("_sc_sp_coup", sp_coup)

        c_by_sp = [[] for _ in range(p_dim)]
        for c in centers:
            c_by_sp[c[0]].append(c)
        csp_ptr, csp_out, csp_cw = [0], [], []
        for bucket in c_by_sp:
            for _, m, cw in bucket:
                csp_out.append(m)
                csp_cw.append(cw)
            csp_ptr.append(len(csp_out))
        _reg_i32("_sc_csp_ptr", csp_ptr)
        _reg_i32("_sc_csp_out", csp_out)
        _reg_i32("_sc_csp_cw", csp_cw)

        # 5. Grouped by path_id and center_weight_id
        by_path = [[] for _ in range(num_paths)]
        for t in terms:
            by_path[t[3]].append(t)
        path_ptr, path_geom, path_spin, path_out, path_nbr, path_coup = [0], [], [], [], [], []
        for bucket in by_path:
            for g, sp, m, _, nbr, val in bucket:
                path_geom.append(g)
                path_spin.append(sp)
                path_out.append(m)
                path_nbr.append(nbr)
                path_coup.append(val)
            path_ptr.append(len(path_geom))
        _reg_i32("_sc_path_ptr", path_ptr)
        _reg_i32("_sc_path_geom", path_geom)
        _reg_i32("_sc_path_spin", path_spin)
        _reg_i32("_sc_path_out", path_out)
        _reg_i32("_sc_path_nbr", path_nbr)
        _reg_f64("_sc_path_coup", path_coup)

        by_cw = [[] for _ in range(num_cw)]
        for c in centers:
            by_cw[c[2]].append(c)
        cw_ptr, cw_spin, cw_out = [0], [], []
        for bucket in by_cw:
            for sp, m, _ in bucket:
                cw_spin.append(sp)
                cw_out.append(m)
            cw_ptr.append(len(cw_spin))
        _reg_i32("_sc_cw_ptr", cw_ptr)
        _reg_i32("_sc_cw_spin", cw_spin)
        _reg_i32("_sc_cw_out", cw_out)

    def _use_fused_coupling(self, density, phi):
        return (density.is_cuda and torch.version.hip is None
                and hasattr(torch.library, "custom_op")
                and density.dtype in (torch.float32, torch.float64)
                and not phi.requires_grad
                and not torch.are_deterministic_algorithms_enabled()
                and spin_ops._extension() is not None)

    def init_c_spin(self, scale=0.35):
        """Initialize independent c_spin with DCT coefficient rows and small per-pair noise."""
        from .spin_schema import spin_radial_dct_basis
        with torch.no_grad():
            cs = self.c_spin
            _, _, channels, basis_count = cs.shape
            base = torch.from_numpy(
                spin_radial_dct_basis(channels, basis_count, scale=scale)
            ).to(dtype=torch.float64, device=cs.device)
            noise = (0.01 * float(scale)) * torch.randn(
                cs.shape, dtype=torch.float64, device=cs.device)
            cs.copy_((base.unsqueeze(0).unsqueeze(0) + noise).to(dtype=cs.dtype))

    @torch.no_grad()
    def apply_soc_init_scale(self, scale: float):
        """Down-scale SOC path coupling weights in place on fresh initialization."""
        scale = float(scale)
        if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
            raise ValueError("soc_init_scale must be finite and in (0, 1]")
        if not self.spin_soc or scale == 1.0 or not bool(self.soc_path_mask.any()):
            return
        factor = torch.where(self.soc_path_mask, scale, 1.0).to(self.weights)[:, None]
        self.weights.mul_(factor)

    def _harmonics(self, xyz):
        fused = fused_harmonics(xyz, self.spin_l_max)
        if fused is not None:
            return fused
        columns = [[] for _ in range((self.spin_l_max+1)**2)]
        for component, x, y, z, coefficient in HARMONICS:
            if component < len(columns):
                columns[component].append(coefficient * xyz[..., 0]**x * xyz[..., 1]**y * xyz[..., 2]**z)
        return torch.stack([sum(column) for column in columns], -1)

    def _primitives(self, spins):
        harmonics = self._harmonics(spins)
        s2 = spins.square().sum(-1, keepdim=True)
        return torch.cat([s2**((degree-rank)//2) * harmonics[..., rank*rank:(rank+1)**2]
                          for degree, rank, _ in self.primitives], -1)

    def forward(self, rij, pair_i, pair_j, spins, n_atoms, atom_types,
                spin_type_active=None):
        if n_atoms != spins.shape[0]:
            raise ValueError('n_atoms must match the number of spin rows')
        if spin_type_active is not None:
            spins = spins * spin_type_active[atom_types].to(spins).unsqueeze(-1)
        phi = self._primitives(spins)
        distance = torch.linalg.vector_norm(rij, dim=-1).clamp_min(1e-12)
        geometry = self._harmonics(rij / distance.unsqueeze(-1))
        basis = ops.chebyshev_basis(distance, self.cutoff_radial, self.basis_size_radial)
        return self._contract(basis, geometry, phi, pair_i, pair_j, atom_types)[0]

    def _contract(self, basis, geometry, phi, pair_i, pair_j, atom_types, radial=None, ordered=False):
        n_atoms = phi.shape[0]
        channels = self.spin_n_max + 1
        if radial is None:
            radial = ops._type_contraction_mulsum(
                basis, pair_i, pair_j, atom_types, self.c_spin)
        layout = None
        if spin_density.supported(radial, geometry, phi, pair_i, pair_j):
            layout = spin_density.center_map(pair_i, n_atoms, ordered)
            density = spin_density.Density.apply(pair_i, pair_j, *layout, radial, geometry, phi)
        else:
            edge = torch.einsum('ec,eg,ep->ecgp', radial, geometry, phi[pair_j])
            density = phi.new_zeros(n_atoms, channels,
                                     geometry.shape[-1], self.spin_components).index_add(0, pair_i, edge)
        # Raw-coordinate force training differentiates the coupling VJP again.
        if (not geometry.requires_grad and (basis is None or not basis.requires_grad)
                and self._use_fused_coupling(density, phi)):
            out, tensors = _SpinCoupleForward.apply(
                density, phi, self.weights, self.center_mix,
                self._sc_out_ptr, self._sc_out_geom, self._sc_out_spin, self._sc_out_path,
                self._sc_out_nbr, self._sc_out_coup,
                self._sc_cout_ptr, self._sc_cout_spin, self._sc_cout_cw,
                self._sc_path_ptr, self._sc_path_geom, self._sc_path_spin, self._sc_path_out,
                self._sc_path_nbr, self._sc_path_coup,
                self._sc_cw_ptr, self._sc_cw_spin, self._sc_cw_out,
                self._sc_sec_offset, self._sc_sec_width, self._sc_sec_col, self._sc_sec_scol,
                self._sc_local_spin,
                self._sc_comp_width, self._sc_comp_col, self._sc_comp_scol,
                self._sc_gp_ptr, self._sc_gp_out, self._sc_gp_spin, self._sc_gp_path,
                self._sc_gp_nbr, self._sc_gp_coup,
                self._sc_sp_ptr, self._sc_sp_geom, self._sc_sp_out, self._sc_sp_path,
                self._sc_sp_coup,
                self._sc_csp_ptr, self._sc_csp_out, self._sc_csp_cw, self._sc_spin_local_idx,
                self.components, self.dim,
            )
            return out, (density, tensors, radial, layout)
        neighbor = density[:, :, self.geometry, self.spin]
        center = density[:, :, self.geometry, 0] * phi[:, self.spin].unsqueeze(1)
        values = torch.where(self.neighbor.bool()[None, None, :], neighbor, center)
        values = values * self.coupling * self.weights[self.path].T.unsqueeze(0)
        tensors = phi.new_zeros(n_atoms, channels, self.components).index_add(2, self.output, values)
        local = phi[:, self.center_spin].unsqueeze(1) * self.center_mix[self.center_weight].T.unsqueeze(0)
        tensors = tensors.index_add(2, self.center_output, local)
        columns = [phi[:, index:index+1] for index in self.local_primitives]
        for _, offset, width, _, scalar_column in self.sectors:
            sector = tensors[:, :, offset:offset+width]
            if scalar_column is not None:
                columns.append(sector[:, :, 0])
            columns.append(sector.square().sum(-1) / width)
        return torch.cat(columns, -1), (density, tensors, radial, layout)

    @torch.no_grad()
    def prepare_basis(self, rij, spins, scale, active, *,
                      harmonics_fn=harmonic_basis_and_derivatives, radial_basis=None):
        """Cache input-only primitives/Jacobians; learned projections stay live."""
        effective = spins * active[:,None]
        harmonics, dh = harmonics_fn(effective,self.spin_l_max)
        s2 = effective.square().sum(-1,keepdim=True)
        values, derivatives = [], []
        for degree, rank, _ in self.primitives:
            power = (degree-rank)//2
            h = harmonics[:,rank*rank:(rank+1)**2]
            derivative = dh[:,rank*rank:(rank+1)**2,:] * (s2**power).unsqueeze(-1)
            if power:
                derivative = derivative + h.unsqueeze(-1) * (2*power*s2**(power-1)*effective).unsqueeze(1)
            values.append(s2**power*h)
            derivatives.append(derivative*active[:,None,None])
        phi = torch.cat(values,-1)
        dphi = torch.cat(derivatives,1)
        if radial_basis is None:
            scaled = rij*scale[:,None]
            norm = scaled.norm(dim=-1)
            distance = norm.clamp_min(1e-12)
            hat = scaled/distance[:,None]
            live_norm = (norm>=1e-12).to(rij.dtype)
            geometry, dy = harmonics_fn(hat, self.spin_l_max, projection=(scale/distance, live_norm))
            fk, fkp = ops.chebyshev_basis_and_deriv(distance,self.cutoff_radial,self.basis_size_radial)
            fkp = fkp*(scale*live_norm)[:,None]
        else:
            fk, fkp, inv = radial_basis
            hat = rij * inv[:, None]
            geometry, dy = harmonics_fn(hat, self.spin_l_max, projection=(inv, scale))
        return dict(phi=phi,dphi=dphi,geometry=geometry,dgeometry=dy,
                    fk=fk,fkp=fkp,hat=hat)

    def pullback(self, fp, basis, intermediates, pair_i, pair_j, atom_types, radial_prime=None):
        """Exact chain rule to pair coordinates and spins, differentiable in weights."""
        density, tensors, radial, layout = intermediates
        phi, geometry = basis['phi'], basis['geometry']
        n, c = phi.shape[0], self.spin_n_max + 1
        if self._use_fused_coupling(density, phi):
            gd, gp = _SpinCouplePullback.apply(
                fp, density, tensors, phi, self.weights, self.center_mix,
                self._sc_out_ptr, self._sc_out_geom, self._sc_out_spin, self._sc_out_path,
                self._sc_out_nbr, self._sc_out_coup,
                self._sc_cout_ptr, self._sc_cout_spin, self._sc_cout_cw,
                self._sc_path_ptr, self._sc_path_geom, self._sc_path_spin, self._sc_path_out,
                self._sc_path_nbr, self._sc_path_coup,
                self._sc_cw_ptr, self._sc_cw_spin, self._sc_cw_out,
                self._sc_comp_width, self._sc_comp_col, self._sc_comp_scol,
                self._sc_sec_offset, self._sc_sec_width, self._sc_sec_col, self._sc_sec_scol,
                self._sc_local_spin,
                self._sc_gp_ptr, self._sc_gp_out, self._sc_gp_spin, self._sc_gp_path,
                self._sc_gp_nbr, self._sc_gp_coup,
                self._sc_sp_ptr, self._sc_sp_geom, self._sc_sp_out, self._sc_sp_path,
                self._sc_sp_coup,
                self._sc_csp_ptr, self._sc_csp_out, self._sc_csp_cw, self._sc_spin_local_idx,
            )
            gd4 = gd
        else:
            gt = []
            for _, offset, width, column, scalar in self.sectors:
                grad = tensors[:,:,offset:offset+width] * (2./width) * fp[:,column:column+c,None]
                if scalar is not None:
                    direct = torch.cat((fp[:,scalar:scalar+c,None],grad.new_zeros(n,c,width-1)),-1)
                    grad = grad+direct
                gt.append(grad)
            gt = torch.cat(gt,-1)
            neighbor = self.neighbor.bool()[None,None,:]
            gv = gt[:,:,self.output]*self.coupling*self.weights[self.path].T.unsqueeze(0)
            gd = phi.new_zeros(n,c,geometry.shape[-1]*self.spin_components)
            gd = gd.index_add(2,self.density_index,gv*neighbor)
            gd = gd.index_add(2,self.center_density_index,gv*(~neighbor)*phi[:,self.spin].unsqueeze(1))
            gp = torch.zeros_like(phi).index_add(1,self.local_spin,fp[:,:len(self.local_primitives)])
            gp = gp.index_add(1,self.spin,(gv*(~neighbor)*density[:,:,self.geometry,0]).sum(1))
            gp = gp.index_add(1,self.center_spin,(gt[:,:,self.center_output]*self.center_mix[self.center_weight].T.unsqueeze(0)).sum(1))
            gd4 = gd.reshape(n, c, geometry.shape[-1], self.spin_components)
        if layout is not None:
            gr, gy, neighbor_grad = spin_density.Pullback.apply(pair_i, pair_j, *layout, radial,
                geometry, phi, gd4)
            gp = gp + neighbor_grad
        else:
            edge_pull = gd4[pair_i]
            neighbor_phi = phi[pair_j]
            if torch._dynamo.is_compiling():
                # Both coordinate projections use the same contraction over the
                # neighbor spin. Fuse the remaining small reductions with their
                # producers instead of transposing one edge matrix per GEMV.
                projected = (edge_pull * neighbor_phi[:, None, None, :]).sum(-1)
                gr = (projected * geometry[:, None, :]).sum(-1)
                gy = (projected * radial[:, :, None]).sum(1)
                gp_edge = (edge_pull * radial[:, :, None, None]
                           * geometry[:, None, :, None]).sum((1, 2))
            else:
                gr = torch.einsum('ecgp,eg,ep->ec', edge_pull, geometry, neighbor_phi)
                gy = torch.einsum('ecgp,ec,ep->eg', edge_pull, radial, neighbor_phi)
                gp_edge = torch.einsum('ecgp,ec,eg->ep', edge_pull, radial, geometry)
            gp = gp.index_add(0, pair_j, gp_edge)
        if radial_prime is None:
            radial_prime = ops._type_contraction_mulsum(
                basis['fkp'], pair_i, pair_j, atom_types, self.c_spin)
        dr = (gr*radial_prime).sum(-1,keepdim=True)*basis['hat']
        dr = dr + (gy.unsqueeze(-1)*basis['dgeometry']).sum(1)
        ds = (gp.unsqueeze(-1)*basis['dphi']).sum(1)
        return dr, ds
