"""Compute one element-conditioned energy and its input gradient per atom."""
from importlib.util import find_spec
from typing import Tuple

import torch

_HAS_TRITON = find_spec("triton") is not None


def supported(x, types, w):
    return (torch._dynamo.is_compiling() and _HAS_TRITON and hasattr(torch.library, "custom_op")
            and x.is_cuda and torch.version.hip is None and x.dtype == w.dtype == torch.float32
            and types.dtype == torch.int64 and 0 < x.shape[0] <= (2**31 - 1) // 64
            and x.shape[1] == 64 and 0 < w.shape[0] <= 9 and w.shape[1:] == (64, 30)
            and not torch.are_deterministic_algorithms_enabled())


def _validate(x, types, w, vectors):
    n = x.shape[0]
    if (x.ndim != 2 or x.shape[1] != 64 or not 0 < n <= (2**31 - 1) // 64
            or w.ndim != 3 or w.shape[1:] != (64, 30) or not 0 < w.shape[0] <= 9
            or types.shape != (n,) or types.dtype != torch.int64 or types.device != x.device
            or any(t.device != x.device or t.dtype != torch.float32 or t.shape != shape
                   for t, shape in ((x, (n, 64)), (w, w.shape), *vectors))):
        raise ValueError("invalid element-conditioned fitting operands")


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::element_fit", mutates_args=(), device_types="cuda")
    def _forward(x: torch.Tensor, types: torch.Tensor, w: torch.Tensor, b: torch.Tensor,
                 u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .element_fit_kernels import atomic_fit
        n, species = x.shape[0], w.shape[0]
        _validate(x, types, w, ((b, (species, 30)), (u, (species, 30))))
        e, f, z = x.new_empty(n), x.new_empty((n, 64)), x.new_empty((n, 30))
        with torch.cuda.device(x.device):
            atomic_fit[(n,)](x.contiguous(), types.contiguous(), w.contiguous(), b.contiguous(),
                             u.contiguous(), e, f, z, e, f, f, z, z, z, species, False,
                             num_warps=4, enable_fp_fusion=False, debug=True)
        return e, f, z

    @_forward.register_fake
    def _fake_forward(x, types, w, b, u):
        return x.new_empty(x.shape[0]), x.new_empty(x.shape), x.new_empty((x.shape[0], 30))

    @torch.library.custom_op("torchnep::element_fit_vjp", mutates_args=(), device_types="cuda")
    def _vjp(x: torch.Tensor, types: torch.Tensor, w: torch.Tensor, u: torch.Tensor,
             z: torch.Tensor, ae: torch.Tensor, af: torch.Tensor
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from .element_fit_kernels import atomic_fit, reduce_parameters
        from .spin_density import center_map
        n, species = x.shape[0], w.shape[0]
        _validate(x, types, w, ((u, (species, 30)), (z, (n, 30)), (ae, (n,)), (af, (n, 64))))
        x, types, af = x.contiguous(), types.contiguous(), af.contiguous()
        dx = x.new_empty(x.shape)
        dz, v, du = (x.new_empty((n, 30)) for _ in range(3))
        dw, db, dout = x.new_empty(w.shape), x.new_empty(u.shape), x.new_empty(u.shape)
        with torch.cuda.device(x.device):
            order, starts = center_map(types, species)
            atomic_fit[(n,)](x, types, w.contiguous(), u, u.contiguous(), ae, af, z.contiguous(),
                             ae.contiguous(), af, dx, dz, v, du, species, True,
                             num_warps=4, enable_fp_fusion=False, debug=True)
            reduce_parameters[(32, species)](order, starts, x, af, dz, v, du, dw, db, dout,
                                             16, 4, 16, num_warps=4, enable_fp_fusion=False)
        return dx, dw, db, dout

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
