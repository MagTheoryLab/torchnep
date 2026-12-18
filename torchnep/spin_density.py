"""Center and edge contractions on fixed spin bases. The center map is shared by both adjoints."""
from typing import Tuple

import torch

from . import cuda_harmonics, spin_ops


def available() -> bool:
    if (not torch.cuda.is_available() or torch.version.hip is not None
            or not hasattr(torch.library, "custom_op")):
        return False
    try:
        return cuda_harmonics._extension() is not None and spin_ops._extension() is not None
    except Exception:
        return False


def supported(r, y, phi, pair_i, pair_j):
    if (not r.is_cuda or torch.version.hip is not None
            or not hasattr(torch.library, "custom_op")
            or pair_i.dtype != torch.int64 or pair_j.dtype != torch.int64
            or r.dtype != y.dtype or r.dtype != phi.dtype
            or r.dtype not in (torch.float32, torch.float64)
            or y.requires_grad or phi.requires_grad
            or torch.are_deterministic_algorithms_enabled()):
        return False
    return (r.ndim == 2 and y.ndim == 2 and phi.ndim == 2
            and r.shape[1] >= 1 and y.shape[1] >= 1 and phi.shape[1] >= 1
            and available())


def _check_operands(r, floats, indices):
    if (not r.is_cuda or r.dtype not in (torch.float32, torch.float64)
            or any(t.device != r.device or t.dtype != r.dtype or t.shape != shape
                   for t, shape in floats)):
        raise ValueError("invalid density contraction operand")
    if any(t.device != r.device or t.dtype != torch.int64 or t.shape != (size,)
           for t, size in indices):
        raise ValueError("invalid density contraction indices")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::spin_center_map", mutates_args=(), device_types="cuda")
    def center_map(pair_i: torch.Tensor, atoms: int, ordered: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        if pair_i.ndim != 1 or pair_i.dtype != torch.int64 or atoms < 0:
            raise ValueError("invalid spin center indices")
        edges = pair_i.numel()
        if edges >= 2**31 or atoms >= 2**31:
            raise ValueError("spin center map exceeds 32-bit index range")
        return tuple(spin_ops._extension().center_map_cuda(pair_i.contiguous(), atoms, ordered))

    @center_map.register_fake
    def _center_map_fake(pair_i, atoms, ordered=False):
        return pair_i.new_empty((0 if ordered else pair_i.shape[0],)), pair_i.new_empty((atoms + 1,))

    @torch.library.custom_op("torchnep::spin_center_sum", mutates_args=(), device_types="cuda")
    def _center(order: torch.Tensor, starts: torch.Tensor, pj: torch.Tensor, r: torch.Tensor,
                y: torch.Tensor, phi: torch.Tensor, ar: torch.Tensor, ay: torch.Tensor,
                ap: torch.Tensor, adjoint: bool) -> torch.Tensor:
        e, n = r.size(0), phi.size(0)
        c, g, p = r.size(1), y.size(1), phi.size(1)
        floats = [(r, (e, c)), (y, (e, g)), (phi, (n, p))]
        if adjoint:
            floats += [(ar, (e, c)), (ay, (e, g)), (ap, (n, p))]
        _check_operands(r, floats, [(order, 0 if not order.numel() else e), (starts, n + 1), (pj, e)])
        return cuda_harmonics._extension().spin_density_center(
            order.contiguous(), starts.contiguous(), pj.contiguous(),
            r.contiguous(), y.contiguous(), phi.contiguous(),
            ar.contiguous(), ay.contiguous(), ap.contiguous(), adjoint)

    @_center.register_fake
    def _center_fake(order, starts, pj, r, y, phi, ar, ay, ap, adjoint):
        return r.new_empty((phi.shape[0], r.shape[1], y.shape[1], phi.shape[1]))

    @torch.library.custom_op("torchnep::spin_edge_sum", mutates_args=(), device_types="cuda")
    def _edge(order: torch.Tensor, starts: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor,
              r: torch.Tensor, y: torch.Tensor, phi: torch.Tensor,
              gd: torch.Tensor, ay: torch.Tensor, ap: torch.Tensor, mode: int
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e, n = r.size(0), phi.size(0)
        c, g, p = r.size(1), y.size(1), phi.size(1)
        if mode not in (0, 1, 2):
            raise ValueError("invalid density pullback mode")
        floats = [(r, (e, c)), (y, (e, g)), (phi, (n, p)), (gd, (n, c, g, p))]
        if mode == 2:
            floats += [(ay, (e, g)), (ap, (n, p))]
        _check_operands(r, floats, [
            (order, 0 if not order.numel() else e), (starts, n + 1), (pi, e), (pj, e)
        ])
        return tuple(cuda_harmonics._extension().spin_density_edge(
            order.contiguous(), starts.contiguous(), pi.contiguous(), pj.contiguous(),
            r.contiguous(), y.contiguous(), phi.contiguous(),
            gd.contiguous(), ay.contiguous(), ap.contiguous(), mode))

    @_edge.register_fake
    def _edge_fake(order, starts, pi, pj, r, y, phi, gd, ay, ap, mode):
        return (r.new_empty(r.shape), r.new_empty((0,) if mode else y.shape),
                r.new_empty((0,) if mode else phi.shape))


class Density(torch.autograd.Function):
    """Sum radial * geometry * spin per center. Only the radial coefficients are learned."""

    @staticmethod
    def forward(ctx, pi, pj, order, starts, radial, y, phi):
        ctx.save_for_backward(pi, pj, order, starts, radial, y, phi)
        return _center(order, starts, pj, radial, y, phi, radial, y, phi, False)

    @staticmethod
    def backward(ctx, gd):
        pi, pj, order, starts, radial, y, phi = ctx.saved_tensors
        if torch.is_grad_enabled():
            gr = torch.einsum("ecgp,eg,ep->ec", gd[pi], y, phi[pj])
        else:
            gr = _edge(order, starts, pi, pj, radial, y, phi, gd, y, phi, 1)[0]
        return None, None, None, None, gr, None, None


class Pullback(torch.autograd.Function):
    """Pull the density gradient back to the three factors and differentiate it for force training."""

    @staticmethod
    def forward(ctx, pi, pj, order, starts, radial, y, phi, gd):
        ctx.save_for_backward(pi, pj, order, starts, radial, y, phi, gd)
        return _edge(order, starts, pi, pj, radial, y, phi, gd, y, phi, 0)

    @staticmethod
    def backward(ctx, ar, ay, ap):
        pi, pj, order, starts, radial, y, phi, gd = ctx.saved_tensors
        if torch.is_grad_enabled():
            spin = phi[pj]
            w = ay[:, :, None]*spin[:, None, :] + y[:, :, None]*ap[pj, None, :]
            gr = (gd[pi] * w[:, None]).sum((2, 3))
            de = torch.einsum('ec,eg,ep->ecgp', ar, y, spin) + radial[:, :, None, None]*w[:, None]
            gg = torch.zeros_like(gd).index_add(0, pi, de)
        else:
            gr = _edge(order, starts, pi, pj, radial, y, phi, gd, ay, ap, 2)[0]
            gg = _center(order, starts, pj, radial, y, phi, ar, ay, ap, True)
        return None, None, None, None, gr, None, None, gg
