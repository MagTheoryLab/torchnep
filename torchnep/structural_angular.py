"""Structural L=4 angular edge forces for fixed FP32 CUDA training batches."""
from functools import lru_cache
from importlib.util import find_spec
from typing import Tuple

import torch

from .constants import Z_COEFFICIENT


_HAS_TRITON = find_spec("triton") is not None


def supported(batch, l_max, n_max):
    rij = batch["rij_ang"]
    return (batch.get("_fixed_spin_graph", False) and l_max == n_max == 4
            and rij.is_cuda and rij.dtype == torch.float32 and torch.version.hip is None
            and _HAS_TRITON and hasattr(torch.library, "custom_op")
            and not torch.are_deterministic_algorithms_enabled()
            and rij.shape[0] <= (2**31 - 1) // 24 and batch["N"] <= (2**31 - 1) // 120)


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
            # Lane 24 supplies the constant. L>0 starts at L²-1.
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
                # Differentiate the real or imaginary part of Z(z) * (x + iy)^m.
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
def _device_map(device):
    indices, factors = _derivative_map()
    return indices.to(device), factors.to(device=device, dtype=torch.float32)


def _check(pi, rij, inv, basis, weights, radial, radial_prime):
    edges = len(pi)
    if (pi.device != rij.device or pi.dtype != torch.int64 or pi.shape != (edges,)
            or not rij.is_cuda or rij.dtype != torch.float32 or rij.shape != (edges, 3)
            or weights.ndim != 3 or weights.shape[1:] != (5, 24)
            or edges > (2**31 - 1) // 24 or len(weights) > (2**31 - 1) // 120):
        raise ValueError("invalid L4 angular force indices, coordinates or weights")
    for tensor, shape in ((inv, (edges,)), (basis, (edges, 24)), (weights, weights.shape),
                          (radial, (edges, 5)), (radial_prime, (edges, 5))):
        if tensor.device != rij.device or tensor.dtype != rij.dtype or tensor.shape != shape:
            raise ValueError("invalid L4 angular force operand")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::angular_force_l4", mutates_args=(), device_types="cuda")
    def _edge_force(pi: torch.Tensor, rij: torch.Tensor, inv: torch.Tensor, basis: torch.Tensor,
                   weights: torch.Tensor, radial: torch.Tensor, radial_prime: torch.Tensor, ordered: bool) -> torch.Tensor:
        from .structural_angular_kernels import edge_force as kernel
        _check(pi, rij, inv, basis, weights, radial, radial_prime)
        result = rij.new_empty(rij.shape)
        if len(pi):
            with torch.cuda.device(rij.device):
                kernel[((len(pi) + 7) // 8,)](
                    pi.contiguous(), rij.contiguous(), inv.contiguous(), basis.contiguous(), weights.contiguous(),
                    radial.contiguous(), radial_prime.contiguous(), *_device_map(rij.device), result, len(pi), 8,
                    num_warps=4, enable_fp_fusion=False)
        return result

    def edge_force(pi, rij, inv, basis, weights, radial, radial_prime, ordered=False):
        return _edge_force(pi, rij, inv, basis, weights, radial, radial_prime, ordered)

    @_edge_force.register_fake
    def _edge_fake(pi, rij, inv, basis, weights, radial, radial_prime, ordered):
        return rij.new_empty(rij.shape)

    @torch.library.custom_op("torchnep::angular_force_l4_backward", mutates_args=(), device_types="cuda")
    def _backward(pi: torch.Tensor, rij: torch.Tensor, inv: torch.Tensor, basis: torch.Tensor,
                  weights: torch.Tensor, radial: torch.Tensor, radial_prime: torch.Tensor,
                  pull: torch.Tensor, ordered: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .spin_density import center_map
        from .structural_angular_kernels import center_adjoint, edge_adjoint
        _check(pi, rij, inv, basis, weights, radial, radial_prime)
        if pull.device != rij.device or pull.dtype != rij.dtype or pull.shape != rij.shape:
            raise ValueError("invalid angular force adjoint")
        edges, centers = len(pi), len(weights)
        dw, dg, dgp = (t.new_empty(t.shape) for t in (weights, radial, radial_prime))
        with torch.cuda.device(rij.device):
            order, starts = center_map(pi, centers, ordered)
            angular_pull, radial_pull = (rij.new_empty((edges, 24)) for _ in range(2))
            if edges:
                edge_adjoint[((edges + 7) // 8,)](
                    pi.contiguous(), rij.contiguous(), inv.contiguous(), basis.contiguous(), weights.contiguous(),
                    pull.contiguous(), *_device_map(rij.device), angular_pull, radial_pull, dg, dgp, edges, 8,
                    num_warps=4, enable_fp_fusion=False)
            if centers:
                center_adjoint[(centers, 5)](order, starts, radial.contiguous(), radial_prime.contiguous(),
                                            angular_pull, radial_pull, dw, 16, ordered, num_warps=4, enable_fp_fusion=False)
        return dw, dg, dgp

    @_backward.register_fake
    def _backward_fake(pi, rij, inv, basis, weights, radial, radial_prime, pull, ordered):
        return tuple(t.new_empty(t.shape) for t in (weights, radial, radial_prime))

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:-1])
        ctx.ordered = inputs[-1]

    def _weight_gradients(ctx, pull):
        return (None, None, None, None, *_backward(*ctx.saved_tensors, pull, ctx.ordered), None)

    _edge_force.register_autograd(_weight_gradients, setup_context=_setup)
