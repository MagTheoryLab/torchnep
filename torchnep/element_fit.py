"""Compute one element-conditioned energy and its input gradient per atom."""
from typing import Tuple

import torch

from . import spin_ops


def available() -> bool:
    return (torch.cuda.is_available() and torch.version.hip is None
            and hasattr(torch.library, "custom_op")
            and spin_ops._extension() is not None)


def supported(x, types, w):
    return (x.is_cuda and torch.version.hip is None
            and hasattr(torch.library, "custom_op")
            and x.dtype == w.dtype and x.dtype in (torch.float32, torch.float64)
            and types.dtype == torch.int64 and x.ndim == 2 and w.ndim == 3
            and x.shape[0] > 0 and x.shape[1] > 0
            and w.shape[0] > 0 and 1 <= w.shape[2] <= 256
            and w.shape[1] == x.shape[1]
            and not torch.are_deterministic_algorithms_enabled()
            and spin_ops._extension() is not None)


def _validate(x, types, w, vectors):
    n, d = x.shape[0], x.shape[1]
    species, h = w.shape[0], w.shape[2]
    if (x.ndim != 2 or n <= 0 or d <= 0
            or w.ndim != 3 or species <= 0 or not 1 <= h <= 256 or w.shape[1] != d
            or types.shape != (n,) or types.dtype != torch.int64 or types.device != x.device
            or x.dtype not in (torch.float32, torch.float64)
            or any(t.device != x.device or t.dtype != x.dtype or t.shape != shape
                   for t, shape in ((x, (n, d)), (w, w.shape), *vectors))):
        raise ValueError("invalid element-conditioned fitting operands")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::element_fit", mutates_args=(), device_types="cuda")
    def _forward(x: torch.Tensor, types: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                 u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        species, _, h = w.shape
        _validate(x, types, w, ((b, (species, h)), (u, (species, h))))
        return tuple(spin_ops._extension().element_fit_fwd(
            x.contiguous(), types.contiguous(), w.contiguous(),
            b.contiguous(), u.contiguous()))

    @_forward.register_fake
    def _fake_forward(x, types, w, b, u):
        return x.new_empty(x.shape[0]), x.new_empty(x.shape), x.new_empty((x.shape[0], w.shape[2]))

    @torch.library.custom_op("torchnep::element_fit_vjp", mutates_args=(), device_types="cuda")
    def _vjp(x: torch.Tensor, types: torch.Tensor, w: torch.Tensor, u: torch.Tensor,
             z: torch.Tensor, ae: torch.Tensor, af: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n, d = x.shape
        species, _, h = w.shape
        _validate(x, types, w, ((u, (species, h)), (z, (n, h)), (ae, (n,)), (af, (n, d))))
        return tuple(spin_ops._extension().element_fit_bwd(
            x.contiguous(), types.contiguous(), w.contiguous(), u.contiguous(),
            z.contiguous(), ae.contiguous(), af.contiguous()))

    @_vjp.register_fake
    def _fake_vjp(x, types, w, u, z, ae, af):
        return x.new_empty(x.shape), w.new_empty(w.shape), u.new_empty(u.shape), u.new_empty(u.shape)


class ElementFit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, types, w, b, u):
        energy, derivative, hidden = _forward(x, types, w, b, u)
        ctx.save_for_backward(x, types, w, b, u, hidden)
        return energy, derivative

    @staticmethod
    def backward(ctx, energy_grad, derivative_grad):
        x, types, w, b, u, hidden = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Recompute the hidden activation with autograd for higher-order derivatives.
            weight = w[types]
            hidden = torch.tanh((x.unsqueeze(-1) * weight).sum(1) - b[types])
            slope = 1 - hidden.square()
            projected = (derivative_grad.unsqueeze(-1) * weight).sum(1)
            v = u[types] * slope
            delta = v * (energy_grad[:, None] - 2 * hidden * projected)
            dx = (weight * delta.unsqueeze(1)).sum(-1)
            dw = torch.zeros_like(w).index_add(0, types, x.unsqueeze(-1) * delta.unsqueeze(1)
                                               + derivative_grad.unsqueeze(-1) * v.unsqueeze(1))
            db = torch.zeros_like(b).index_add(0, types, -delta)
            du = torch.zeros_like(u).index_add(0, types, energy_grad[:, None] * hidden + projected * slope)
        else:
            dx, dw, db, du = _vjp(x, types, w, u, hidden, energy_grad, derivative_grad)
        return dx, None, dw, db, du
