"""Shared structural and magnetic radial projections on fixed training geometry."""
from typing import Tuple

import torch

from . import pair_contraction


@torch.library.custom_op("torchnep::direct_radial", mutates_args=(), device_types="cuda")
def project(rij: torch.Tensor, pair: torch.Tensor, structural: torch.Tensor, magnetic: torch.Tensor,
            cutoff: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edges, types = pair.numel(), structural.shape[0]
    if (pair.shape != (edges,) or pair.dtype != torch.int64 or rij.shape != (edges, 3)
            or structural.ndim != 4 or magnetic.ndim != 4
            or structural.shape[0] != structural.shape[1] or types < 1
            or magnetic.shape[:2] != (types, types)
            or structural.shape[2] < 1 or magnetic.shape[2] < 1
            or not 1 <= structural.shape[3] <= 13 or magnetic.shape[3] != structural.shape[3]
            or not cutoff > 0 or rij.requires_grad or pair.device != rij.device
            or rij.dtype not in (torch.float32, torch.float64)
            or any(t.dtype != rij.dtype or t.device != rij.device for t in (structural, magnetic))):
        raise ValueError("invalid shared radial projection operands")
    return tuple(pair_contraction._extension().direct_radial_fwd(
        rij.contiguous(), pair.contiguous(), structural.contiguous(), magnetic.contiguous(), float(cutoff)))


@project.register_fake
def _fake(rij, pair, structural, magnetic, cutoff):
    cs, cm = structural.shape[2], magnetic.shape[2]
    return tuple(rij.new_empty((pair.shape[0], width)) for width in (cs, cs, cm, cm, 4))


@torch.library.custom_op("torchnep::direct_radial_vjp", mutates_args=(), device_types="cuda")
def _gradient(factors: torch.Tensor, pair: torch.Tensor, sv: torch.Tensor, sd: torch.Tensor,
              mv: torch.Tensor, md: torch.Tensor, types: int, basis_width: int = 9
              ) -> Tuple[torch.Tensor, torch.Tensor]:
    return tuple(pair_contraction._extension().direct_radial_grad(
        *(t.contiguous() for t in (factors, pair, sv, sd, mv, md)), types, basis_width))


@_gradient.register_fake
def _fake_gradient(factors, pair, sv, sd, mv, md, types, basis_width=9):
    return (factors.new_empty((types, types, sv.shape[1], basis_width)),
            factors.new_empty((types, types, mv.shape[1], basis_width)))


def _setup(ctx, inputs, output):
    rij, pair, structural, _, cutoff = inputs
    ctx.save_for_backward(output[-1], pair, rij)
    ctx.mark_non_differentiable(output[-1])
    ctx.types = structural.shape[0]
    ctx.basis_width = structural.shape[3]
    ctx.cutoff = cutoff


def _backward(ctx, sv, sd, mv, md, unused):
    factors, pair, rij = ctx.saved_tensors
    if torch.is_grad_enabled():
        from .ops import chebyshev_basis_and_deriv
        basis, slope = chebyshev_basis_and_deriv(
            torch.linalg.vector_norm(rij, dim=1), ctx.cutoff, ctx.basis_width - 1)

        def reduce(value_grad, slope_grad):
            terms = value_grad[:, :, None] * basis[:, None, :] + slope_grad[:, :, None] * slope[:, None, :]
            return terms.new_zeros((ctx.types**2, *terms.shape[1:])).index_add(0, pair, terms).unflatten(
                0, (ctx.types, ctx.types))

        gs, gm = reduce(sv, sd), reduce(mv, md)
    else:
        gs, gm = _gradient(factors, pair, sv, sd, mv, md, ctx.types, ctx.basis_width)
    return None, None, gs, gm, None


project.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("torchnep::angular_projection_l4", mutates_args=(), device_types="cuda")
def project_angular(rij: torch.Tensor, pair: torch.Tensor, coeff: torch.Tensor, cutoff: float,
                    l_max: int = 4
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project angular radial filters and emit structural solid harmonics (L in 1..4)."""
    edges, types = pair.numel(), coeff.shape[0]
    if (pair.dtype != torch.int64 or pair.shape != (edges,) or rij.shape != (edges, 3)
            or coeff.ndim != 4 or coeff.shape[0] != coeff.shape[1] or types < 1
            or coeff.shape[2] < 1 or not 1 <= coeff.shape[3] <= 13
            or not 1 <= l_max <= 4 or not cutoff > 0
            or rij.requires_grad or rij.dtype not in (torch.float32, torch.float64)
            or coeff.dtype != rij.dtype or coeff.device != rij.device or pair.device != rij.device):
        raise ValueError("invalid angular projection operands")
    return tuple(pair_contraction._extension().direct_angular_fwd(
        rij.contiguous(), pair.contiguous(), coeff.contiguous(), float(cutoff), int(l_max)))


@project_angular.register_fake
def _angular_fake(rij, pair, coeff, cutoff, l_max=4):
    n = pair.shape[0]
    ca = coeff.shape[2]
    num_lm = l_max * (l_max + 2)
    return (rij.new_empty((n, ca)), rij.new_empty((n, ca)), rij.new_empty((n,)),
            rij.new_empty((n, num_lm)), rij.new_empty((n, 4)))


@torch.library.custom_op("torchnep::angular_projection_l4_vjp", mutates_args=(), device_types="cuda")
def _angular_gradient(factors: torch.Tensor, pair: torch.Tensor, dv: torch.Tensor,
                      ds: torch.Tensor, types: int, basis_width: int = 9) -> torch.Tensor:
    return pair_contraction._extension().angular_radial_grad(
        factors.contiguous(), pair.contiguous(), dv.contiguous(), ds.contiguous(), types, basis_width)


@_angular_gradient.register_fake
def _angular_gradient_fake(factors, pair, dv, ds, types, basis_width=9):
    return factors.new_empty((types, types, dv.shape[1], basis_width))


def _angular_setup(ctx, inputs, output):
    rij, pair, coeff, ctx.cutoff, _ = inputs
    ctx.types = coeff.shape[0]
    ctx.basis_width = coeff.shape[3]
    ctx.save_for_backward(output[-1], pair, rij)
    ctx.mark_non_differentiable(*output[2:])


def _angular_backward(ctx, dv, ds, unused_inv, unused_harmonics, unused_factors):
    factors, pair, rij = ctx.saved_tensors
    if torch.is_grad_enabled():
        from .ops import chebyshev_basis_and_deriv
        basis, slope = chebyshev_basis_and_deriv(rij.norm(dim=1), ctx.cutoff, ctx.basis_width - 1)
        terms = dv[:, :, None] * basis[:, None, :] + ds[:, :, None] * slope[:, None, :]
        grad = terms.new_zeros((ctx.types**2, dv.shape[1], ctx.basis_width)).index_add(
            0, pair, terms).unflatten(0, (ctx.types, ctx.types))
    else:
        grad = _angular_gradient(factors, pair, dv, ds, ctx.types, ctx.basis_width)
    return None, None, grad, None, None


project_angular.register_autograd(_angular_backward, setup_context=_angular_setup)
