"""Center and edge contractions on fixed spin bases. The center map is shared by both adjoints."""
from importlib.util import find_spec
from typing import Tuple

import torch


_HAS_TRITON = find_spec("triton") is not None


def supported(r, y, phi, pair_i, pair_j):
    return (torch._dynamo.is_compiling() and r.is_cuda and torch.version.hip is None
            and _HAS_TRITON and hasattr(torch.library, "custom_op")
            and pair_i.dtype == pair_j.dtype == torch.int64
            and r.dtype == y.dtype == phi.dtype == torch.float32
            and r.shape[1] == 3 and y.shape[1] == 9 and phi.shape[1] == 10
            and phi.shape[0] <= (2**31 - 1) // 270 and r.shape[0] <= (2**31 - 1) // 10
            and not y.requires_grad and not phi.requires_grad
            and not torch.are_deterministic_algorithms_enabled())


def _check_operands(r, floats, indices):
    if not r.is_cuda or any(t.device != r.device or t.dtype != torch.float32 or t.shape != shape
                           for t, shape in floats):
        raise ValueError("invalid density contraction operand")
    if any(t.device != r.device or t.dtype != torch.int64 or t.shape != (size,)
           for t, size in indices):
        raise ValueError("invalid density contraction indices")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::spin_center_map", mutates_args=(), device_types="cuda")
    def center_map(pair_i: torch.Tensor, atoms: int, ordered: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        from .spin_density_kernels import _rank, _pack
        if pair_i.ndim != 1 or pair_i.dtype != torch.int64 or atoms < 0:
            raise ValueError("invalid spin center indices")
        edges = pair_i.numel()
        if edges >= 2**31 or atoms >= 2**31:
            raise ValueError("spin center map exceeds 32-bit index range")
        key = pair_i.contiguous()
        with torch.cuda.device(key.device):
            if ordered:
                # An empty permutation designates contiguous rows in the original edge array.
                rows = torch.arange(atoms + 1, device=key.device)
                return key.new_empty((0,)), torch.searchsorted(key, rows)
            lengths = key.new_zeros(atoms + 1, dtype=torch.int32)
            ranks = torch.empty_like(key, dtype=torch.int32)
            order = torch.empty_like(key)
            grid = ((edges + 255) // 256,)
            if edges:
                _rank[grid](key, lengths[1:], ranks, edges, atoms, 256)
            starts = lengths.cumsum(0, dtype=torch.int64)
            if edges:
                _pack[grid](key, ranks, starts, order, edges, atoms, 256)
        return order, starts

    @center_map.register_fake
    def _center_map_fake(pair_i, atoms, ordered=False):
        return pair_i.new_empty((0 if ordered else pair_i.shape[0],)), pair_i.new_empty((atoms + 1,))

    @torch.library.custom_op("torchnep::spin_center_sum", mutates_args=(), device_types="cuda")
    def _center(order: torch.Tensor, starts: torch.Tensor, pj: torch.Tensor, r: torch.Tensor,
                y: torch.Tensor, phi: torch.Tensor, ar: torch.Tensor, ay: torch.Tensor,
                ap: torch.Tensor, adjoint: bool) -> torch.Tensor:
        from .spin_density_kernels import center_sum
        e, n = r.size(0), phi.size(0)
        floats = [(r, (e, 3)), (y, (e, 9)), (phi, (n, 10))]
        if adjoint:
            floats += [(ar, (e, 3)), (ay, (e, 9)), (ap, (n, 10))]
        _check_operands(r, floats, [(order, 0 if not order.numel() else e), (starts, n + 1), (pj, e)])
        out = r.new_empty((phi.shape[0], 3, 9, 10))
        if phi.shape[0]:
            with torch.cuda.device(r.device):
                center_sum[(phi.shape[0], 9)](order.contiguous(), starts.contiguous(), pj.contiguous(),
                    r.contiguous(), y.contiguous(), phi.contiguous(), ar.contiguous(), ay.contiguous(),
                    ap.contiguous(), out, e, n, adjoint, 16, 32, not order.numel(), enable_fp_fusion=False)
        return out

    @_center.register_fake
    def _center_fake(order, starts, pj, r, y, phi, ar, ay, ap, adjoint):
        return r.new_empty((phi.shape[0], 3, 9, 10))

    @torch.library.custom_op("torchnep::spin_edge_sum", mutates_args=(), device_types="cuda")
    def _edge(pi: torch.Tensor, pj: torch.Tensor, r: torch.Tensor, y: torch.Tensor, phi: torch.Tensor,
              gd: torch.Tensor, ay: torch.Tensor, ap: torch.Tensor, mode: int
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .spin_density_kernels import edge_sum
        e, n = r.size(0), phi.size(0)
        # Modes return all three projections, radial only, or the force-loss radial adjoint.
        if mode not in (0, 1, 2):
            raise ValueError("invalid density pullback mode")
        floats = [(r, (e, 3)), (y, (e, 9)), (phi, (n, 10)), (gd, (n, 3, 9, 10))]
        if mode == 2:
            floats += [(ay, (e, 9)), (ap, (n, 10))]
        _check_operands(r, floats, [(pi, e), (pj, e)])
        from . import cuda_harmonics
        if cuda_harmonics._EXTENSION is not None and e <= (2**31 - 1) // 10 and n <= (2**31 - 1) // 270:
            return tuple(cuda_harmonics._EXTENSION.spin_density_edge(
                pi.contiguous(), pj.contiguous(), r.contiguous(), y.contiguous(), phi.contiguous(),
                gd.contiguous(), ay.contiguous(), ap.contiguous(), mode))
        gr = r.new_empty(r.shape)
        gy = r.new_empty((0,) if mode else y.shape)
        gp = r.new_empty((0,)) if mode else torch.zeros_like(phi, memory_format=torch.contiguous_format)
        if r.shape[0]:
            with torch.cuda.device(r.device):
                edge_sum[((r.shape[0] + 1) // 2,)](pi.contiguous(), pj.contiguous(), r.contiguous(), y.contiguous(),
                    phi.contiguous(), gd.contiguous(), ay.contiguous(), ap.contiguous(), gr, gy, gp, e, n,
                    mode != 0, mode == 2, 2, num_warps=2, enable_fp_fusion=False)
        return gr, gy, gp

    @_edge.register_fake
    def _edge_fake(pi, pj, r, y, phi, gd, ay, ap, mode):
        return (r.new_empty(r.shape), r.new_empty((0,) if mode else y.shape),
                r.new_empty((0,) if mode else phi.shape))


class Density(torch.autograd.Function):
    """Sum radial * geometry * spin per center. Only the radial coefficients are learned."""

    @staticmethod
    def forward(ctx, pi, pj, order, starts, radial, y, phi):
        ctx.save_for_backward(pi, pj, radial, y, phi)
        return _center(order, starts, pj, radial, y, phi, radial, y, phi, False)

    @staticmethod
    def backward(ctx, gd):
        pi, pj, radial, y, phi = ctx.saved_tensors
        if torch.is_grad_enabled():
            gr = torch.einsum("ecgp,eg,ep->ec", gd[pi], y, phi[pj])
        else:
            gr = _edge(pi, pj, radial, y, phi, gd, y, phi, 1)[0]
        return None, None, None, None, gr, None, None


class Pullback(torch.autograd.Function):
    """Pull the density gradient back to the three factors and differentiate it for force training."""

    @staticmethod
    def forward(ctx, pi, pj, order, starts, radial, y, phi, gd):
        ctx.save_for_backward(pi, pj, order, starts, radial, y, phi, gd)
        return _edge(pi, pj, radial, y, phi, gd, y, phi, 0)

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
            gr = _edge(pi, pj, radial, y, phi, gd, ay, ap, 2)[0]
            gg = _center(order, starts, pj, radial, y, phi, ar, ay, ap, True)
        return None, None, None, None, gr, None, None, gg
