"""Structural angular moments and edge forces (L in 1..4, arbitrary n_max) for FP32/FP64 CUDA."""
from functools import lru_cache
from typing import Tuple

import torch

from .constants import Z_COEFFICIENT
from . import spin_ops


def available() -> bool:
    return (torch.cuda.is_available() and torch.version.hip is None
            and hasattr(torch.library, "custom_op")
            and spin_ops._extension() is not None)


def supports_config(device, dtype, l_max, n_max, *, fixed_graph=False):
    num_lm = l_max * (l_max + 2) if 1 <= l_max <= 4 else 0
    return (device.type == "cuda" and torch.version.hip is None
            and hasattr(torch.library, "custom_op")
            and dtype in (torch.float32, torch.float64)
            and 1 <= l_max <= 4 and n_max >= 0
            and (n_max + 1) * num_lm <= 1024
            and not torch.are_deterministic_algorithms_enabled()
            and spin_ops._extension() is not None)


def supported(batch, l_max, n_max):
    rij = batch["rij_ang"]
    return supports_config(rij.device, rij.dtype, l_max, n_max,
                           fixed_graph=batch.get("_fixed_spin_graph", False))


def _lower_orders(order, m, imaginary, polynomial):
    """Expand the z polynomial in lower harmonics of the same parity."""
    if m < 0 or (imaginary and m == 0):
        return []
    terms = []
    for degree in range(order, m - 1, -2):
        basis = Z_COEFFICIENT[degree][m] if degree else [1.]
        power = degree - m
        factor = polynomial[power] / basis[power]
        if factor:
            # Lane 24 supplies the constant. L>0 starts at L^2 - 1.
            offset = 2 * m - 1 + int(imaginary) if m else 0
            lane = degree * degree - 1 + offset if degree else 24
            terms.append((lane, factor))
            for k in range(power + 1):
                polynomial[k] -= factor * basis[k]
    return terms


def _derivative_map():
    indices = torch.full((3, 2, 32), 24, dtype=torch.int32, device="cpu")
    factors = torch.zeros((3, 2, 32), dtype=torch.float64, device="cpu")
    channel = 0
    for order in range(1, 5):
        for m in range(order + 1):
            z = Z_COEFFICIENT[order][m]
            for imaginary in range(2 if m else 1):
                components = (
                    (m - 1, imaginary, [m * c for c in z]),
                    (m - 1, not imaginary, [(m if imaginary else -m) * c for c in z]),
                    (m, imaginary, [k * z[k] for k in range(1, len(z))]),
                )
                for axis, (lower_m, part, poly) in enumerate(components):
                    for i, (index, factor) in enumerate(_lower_orders(order - 1, lower_m, part, poly)):
                        indices[axis, i, channel] = index
                        factors[axis, i, channel] = factor
                channel += 1
    return indices, factors


@lru_cache(None)
def _device_map(device, dtype=torch.float32):
    indices, factors = _derivative_map()
    return indices.to(device).contiguous(), factors.to(device=device, dtype=dtype).contiguous()


def _check(pi, rij, inv, basis, weights, radial, radial_prime):
    edges = len(pi)
    if (pi.device != rij.device or pi.dtype != torch.int64 or pi.shape != (edges,)
            or not rij.is_cuda or rij.dtype not in (torch.float32, torch.float64)
            or rij.shape != (edges, 3)
            or weights.ndim != 3 or weights.shape[1] < 1
            or weights.shape[2] not in (3, 8, 15, 24)
            or weights.shape[1] * weights.shape[2] > 1024):
        raise ValueError("invalid angular force indices, coordinates or weights")
    r_ch, num_lm = weights.shape[1], weights.shape[2]
    for tensor, shape in ((inv, (edges,)), (basis, (edges, num_lm)), (weights, weights.shape),
                          (radial, (edges, r_ch)), (radial_prime, (edges, r_ch))):
        if tensor.device != rij.device or tensor.dtype != rij.dtype or tensor.shape != shape:
            raise ValueError("invalid angular force operand")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::angular_force_l4", mutates_args=(), device_types="cuda")
    def _edge_force(pi: torch.Tensor, rij: torch.Tensor, inv: torch.Tensor, basis: torch.Tensor,
                    weights: torch.Tensor, radial: torch.Tensor, radial_prime: torch.Tensor,
                    ordered: bool) -> torch.Tensor:
        _check(pi, rij, inv, basis, weights, radial, radial_prime)
        map_idx, map_fac = _device_map(rij.device, rij.dtype)
        return spin_ops._extension().angular_edge_force_cuda(
            pi.contiguous(), rij.contiguous(), inv.contiguous(), basis.contiguous(),
            weights.contiguous(), radial.contiguous(), radial_prime.contiguous(),
            map_idx, map_fac, ordered)

    def edge_force(pi, rij, inv, basis, weights, radial, radial_prime, ordered=False):
        return _edge_force(pi, rij, inv, basis, weights, radial, radial_prime, ordered)

    @_edge_force.register_fake
    def _edge_fake(pi, rij, inv, basis, weights, radial, radial_prime, ordered):
        return rij.new_empty(rij.shape)

    @torch.library.custom_op("torchnep::angular_force_l4_backward", mutates_args=(), device_types="cuda")
    def _backward(pi: torch.Tensor, rij: torch.Tensor, inv: torch.Tensor, basis: torch.Tensor,
                  weights: torch.Tensor, radial: torch.Tensor, radial_prime: torch.Tensor,
                  pull: torch.Tensor, ordered: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _check(pi, rij, inv, basis, weights, radial, radial_prime)
        if pull.device != rij.device or pull.dtype != rij.dtype or pull.shape != rij.shape:
            raise ValueError("invalid angular force adjoint")
        map_idx, map_fac = _device_map(rij.device, rij.dtype)
        return tuple(spin_ops._extension().angular_edge_backward_cuda(
            pi.contiguous(), rij.contiguous(), inv.contiguous(), basis.contiguous(),
            weights.contiguous(), radial.contiguous(), radial_prime.contiguous(),
            pull.contiguous(), map_idx, map_fac, ordered))

    @_backward.register_fake
    def _backward_fake(pi, rij, inv, basis, weights, radial, radial_prime, pull, ordered):
        return tuple(t.new_empty(t.shape) for t in (weights, radial, radial_prime))

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:-1])
        ctx.ordered = inputs[-1]

    def _weight_gradients(ctx, pull):
        return (None, None, None, None, *_backward(*ctx.saved_tensors, pull, ctx.ordered), None)

    _edge_force.register_autograd(_weight_gradients, setup_context=_setup)

    def angular_moments_supported(pi, gn, blm, centers):
        return (
            gn.is_cuda and blm.is_cuda and pi.is_cuda
            and torch.version.hip is None
            and gn.dtype == blm.dtype
            and gn.dtype in (torch.float32, torch.float64)
            and pi.dtype == torch.int64
            and not blm.requires_grad
            and 1 <= blm.shape[1] <= 32
            and gn.shape[1] >= 1
            and gn.shape[1] * blm.shape[1] <= 4096
            and centers > 0
            and not torch.are_deterministic_algorithms_enabled()
            and spin_ops._extension() is not None
        )

    @torch.library.custom_op("torchnep::angular_moments_fwd", mutates_args=(), device_types="cuda")
    def _angular_moments_fwd(pi: torch.Tensor, gn: torch.Tensor, blm: torch.Tensor,
                             centers: int, ordered: bool) -> torch.Tensor:
        return spin_ops._extension().angular_moments_fwd_cuda(
            pi.contiguous(), gn.contiguous(), blm.contiguous(), int(centers), bool(ordered)
        )

    @_angular_moments_fwd.register_fake
    def _angular_moments_fwd_fake(pi, gn, blm, centers, ordered):
        return gn.new_empty((centers, gn.shape[1], blm.shape[1]))

    @torch.library.custom_op("torchnep::angular_moments_bwd", mutates_args=(), device_types="cuda")
    def _angular_moments_bwd(pi: torch.Tensor, grad_s: torch.Tensor, blm: torch.Tensor,
                             ordered: bool) -> torch.Tensor:
        return spin_ops._extension().angular_moments_bwd_cuda(
            pi.contiguous(), grad_s.contiguous(), blm.contiguous(), bool(ordered)
        )

    @_angular_moments_bwd.register_fake
    def _angular_moments_bwd_fake(pi, grad_s, blm, ordered):
        return grad_s.new_empty((pi.shape[0], grad_s.shape[1]))

    def _angular_moments_setup(ctx, inputs, output):
        pi, gn, blm, centers, ordered = inputs
        ctx.save_for_backward(pi, blm)
        ctx.ordered = bool(ordered)

    def _angular_moments_backward(ctx, grad_s):
        pi, blm = ctx.saved_tensors
        if torch.is_grad_enabled():
            grad_gn = (grad_s[pi] * blm[:, None, :]).sum(-1)
        else:
            grad_gn = _angular_moments_bwd(pi, grad_s, blm, ctx.ordered)
        return None, grad_gn, None, None, None

    _angular_moments_fwd.register_autograd(_angular_moments_backward, setup_context=_angular_moments_setup)

    def angular_moments(pi, gn, blm, centers, ordered=False):
        return _angular_moments_fwd(pi, gn, blm, int(centers), bool(ordered))
else:
    def angular_moments_supported(pi, gn, blm, centers):
        return False
