"""Shared structural and magnetic radial projections on fixed training geometry."""
from typing import Tuple

import torch

from . import pair_contraction


@torch.library.custom_op("torchnep::direct_radial", mutates_args=(), device_types="cuda")
def project(rij: torch.Tensor, pair: torch.Tensor, structural: torch.Tensor, magnetic: torch.Tensor,
            cutoff: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .pair_filter_kernels import project_from_distance
    edges, types = pair.numel(), structural.shape[0]
    if (pair.shape != (edges,) or pair.dtype != torch.int64 or rij.shape != (edges, 3)
            or structural.shape != (types, types, 5, 9) or magnetic.shape != (types, types, 3, 9)
            or not 0 < types <= 9 or not cutoff > 0 or edges > (2**31 - 1) // 9
            or rij.requires_grad or pair.device != rij.device
            or any(t.dtype != torch.float32 or t.device != rij.device for t in (rij, structural, magnetic))):
        raise ValueError("invalid shared radial projection operands")
    result = _fake(rij, pair, structural, magnetic, cutoff)
    if edges:
        with torch.cuda.device(rij.device):
            project_from_distance[((edges + 31) // 32,)](
                rij.contiguous(), pair.contiguous(), structural.contiguous(), magnetic.contiguous(),
                *result, edges, types, cutoff, 32, enable_fp_fusion=False, debug=True)
    return result


@project.register_fake
def _fake(rij, pair, structural, magnetic, cutoff):
    return tuple(rij.new_empty((pair.shape[0], width)) for width in (5, 5, 3, 3, 4))


@torch.library.custom_op("torchnep::direct_radial_vjp", mutates_args=(), device_types="cuda")
def _gradient(factors: torch.Tensor, pair: torch.Tensor, sv: torch.Tensor, sd: torch.Tensor,
              mv: torch.Tensor, md: torch.Tensor, types: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return tuple(pair_contraction._extension().direct_radial_grad(
        *(t.contiguous() for t in (factors, pair, sv, sd, mv, md)), types))


@_gradient.register_fake
def _fake_gradient(factors, pair, sv, sd, mv, md, types):
    return tuple(factors.new_empty((types, types, width, 9)) for width in (5, 3))


def _setup(ctx, inputs, output):
    rij, pair, structural, _, cutoff = inputs
    ctx.save_for_backward(output[-1], pair, rij)
    ctx.mark_non_differentiable(output[-1])
    ctx.types = structural.shape[0]
    ctx.cutoff = cutoff


def _backward(ctx, sv, sd, mv, md, unused):
    factors, pair, rij = ctx.saved_tensors
    if torch.is_grad_enabled():
        from .ops import chebyshev_basis_and_deriv
        basis, slope = chebyshev_basis_and_deriv(torch.linalg.vector_norm(rij, dim=1), ctx.cutoff, 8)

        def reduce(value_grad, slope_grad):
            terms = value_grad[:, :, None] * basis[:, None, :] + slope_grad[:, :, None] * slope[:, None, :]
            return terms.new_zeros((ctx.types**2, *terms.shape[1:])).index_add(0, pair, terms).unflatten(
                0, (ctx.types, ctx.types))

        gs, gm = reduce(sv, sd), reduce(mv, md)
    else:
        gs, gm = _gradient(factors, pair, sv, sd, mv, md, ctx.types)
    return None, None, gs, gm, None


project.register_autograd(_backward, setup_context=_setup)

@torch.library.custom_op("torchnep::angular_projection_l4", mutates_args=(), device_types="cuda")
def project_angular(rij: torch.Tensor, pair: torch.Tensor, coeff: torch.Tensor, cutoff: float
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the five angular radial filters and emit their fixed L4 geometry."""
    from .pair_filter_kernels import project_from_distance
    edges, types = pair.numel(), coeff.shape[0]
    if (pair.dtype != torch.int64 or pair.shape != (edges,) or rij.shape != (edges, 3)
            or coeff.shape != (types, types, 5, 9) or not 0 < types <= 9 or not cutoff > 0
            or edges > (2**31 - 1) // 24 or rij.requires_grad or rij.dtype != torch.float32
            or coeff.dtype != rij.dtype or coeff.device != rij.device or pair.device != rij.device):
        raise ValueError("invalid angular projection operands")
    result = _angular_fake(rij, pair, coeff, cutoff)
    if edges:
        with torch.cuda.device(rij.device):
            weights = coeff.contiguous()
            project_from_distance[((edges + 15) // 16,)](
                rij.contiguous(), pair.contiguous(), weights, weights, *result, edges, types, cutoff,
                16, True, enable_fp_fusion=False, debug=True)
    return result


@project_angular.register_fake
def _angular_fake(rij, pair, coeff, cutoff):
    n = pair.shape[0]
    return (rij.new_empty((n, 5)), rij.new_empty((n, 5)), rij.new_empty((n,)),
            rij.new_empty((n, 24)), rij.new_empty((n, 4)))


@torch.library.custom_op("torchnep::angular_projection_l4_vjp", mutates_args=(), device_types="cuda")
def _angular_gradient(factors: torch.Tensor, pair: torch.Tensor, dv: torch.Tensor,
                      ds: torch.Tensor, types: int) -> torch.Tensor:
    return pair_contraction._extension().angular_radial_grad(
        factors.contiguous(), pair.contiguous(), dv.contiguous(), ds.contiguous(), types)


@_angular_gradient.register_fake
def _angular_gradient_fake(factors, pair, dv, ds, types):
    return factors.new_empty((types, types, 5, 9))


def _angular_setup(ctx, inputs, output):
    rij, pair, coeff, ctx.cutoff = inputs
    ctx.types = coeff.shape[0]
    ctx.save_for_backward(output[-1], pair, rij)
    ctx.mark_non_differentiable(*output[2:])


def _angular_backward(ctx, dv, ds, unused_inv, unused_harmonics, unused_factors):
    factors, pair, rij = ctx.saved_tensors
    if torch.is_grad_enabled():
        from .ops import chebyshev_basis_and_deriv
        basis, slope = chebyshev_basis_and_deriv(rij.norm(dim=1), ctx.cutoff, 8)
        terms = dv[:, :, None] * basis[:, None, :] + ds[:, :, None] * slope[:, None, :]
        grad = terms.new_zeros((ctx.types**2, 5, 9)).index_add(0, pair, terms).unflatten(0, (ctx.types, ctx.types))
    else:
        grad = _angular_gradient(factors, pair, dv, ds, ctx.types)
    return None, None, grad, None


project_angular.register_autograd(_angular_backward, setup_context=_angular_setup)
