"""Ordered-pair radial contraction on training batches with detached geometry."""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Tuple

import torch

from . import cuda_harmonics


_HAS_TRITON = find_spec("triton") is not None


def supported(basis, coeff, *, paired=False):
    # Keep the tensor-only path free of a new CUDA toolchain requirement.
    return (torch._dynamo.is_compiling() and (not paired or _HAS_TRITON)
            and basis.is_cuda and torch.version.hip is None
            and cuda_harmonics._EXTENSION is not None and hasattr(torch.library, "custom_op")
            and basis.dtype == coeff.dtype == torch.float32 and not basis.requires_grad
            and coeff.shape[0] <= 9 and coeff.shape[2] in (3, 5) and coeff.shape[3] == 9
            and not torch.are_deterministic_algorithms_enabled())


def supports_shared_radial(model):
    radial, angular, spin = model.c_param_2, model.c_param_3, model.spin_descriptor.c_spin
    return (radial.is_cuda and torch.version.hip is None and _HAS_TRITON
            and hasattr(torch.library, "custom_op") and cuda_harmonics._EXTENSION is not None
            and radial.dtype == angular.dtype == spin.dtype == torch.float32
            and radial.shape[0] <= 9 and radial.shape[2:] == (5, 9) and spin.shape[2:] == (3, 9)
            and angular.shape[2] in (3, 5) and angular.shape[3] == 9 and model.l_max_3b > 0
            and not model.spin_has_typewise_cutoff and model.spin_descriptor.cutoff_radial == model.rc_radial
            and not torch.are_deterministic_algorithms_enabled())


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load
    source = (Path(__file__).with_name("csrc") / "pair_coeff_grad.cu").resolve()
    return load(name="torchnep_pair_coeff_v4", sources=[str(source)],
                extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"], verbose=False)


if hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("torchnep::pair_coeff_grad", mutates_args=(), device_types="cuda")
    def _coeff_grad(basis: torch.Tensor, upstream: torch.Tensor, pair: torch.Tensor,
                    types: int) -> torch.Tensor:
        return _extension().pair_coeff_grad(basis.contiguous(), upstream.contiguous(),
                                            pair.contiguous(), types)

    @_coeff_grad.register_fake
    def _fake_coeff_grad(basis, upstream, pair, types):
        return basis.new_empty((types, types, upstream.shape[1], basis.shape[1]))

    @torch.library.custom_op("torchnep::joint_coeff_grad", mutates_args=(), device_types="cuda")
    def _joint_coeff_grad(basis: torch.Tensor, grad: torch.Tensor, basis2: torch.Tensor,
                          grad2: torch.Tensor, pair: torch.Tensor, types: int) -> torch.Tensor:
        return _extension().joint_coeff_grad(basis.contiguous(), grad.contiguous(), pair.contiguous(),
                                             types, basis2.contiguous(), grad2.contiguous())

    @_joint_coeff_grad.register_fake
    def _fake_joint_grad(basis, grad, basis2, grad2, pair, types):
        return basis.new_empty((types, types, grad.shape[1], basis.shape[1]))

    @torch.library.custom_op("torchnep::paired_radial_filter", mutates_args=(), device_types="cuda")
    def paired_filter(basis: torch.Tensor, slope: torch.Tensor, pair: torch.Tensor,
                      coeff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        from .pair_filter_kernels import project_pair
        if (basis.ndim != 2 or basis.shape[1] != 9 or slope.shape != basis.shape
                or coeff.ndim != 4 or coeff.shape[0] != coeff.shape[1] or not 1 <= coeff.shape[0] <= 9
                or coeff.shape[2] not in (3, 5) or coeff.shape[3] != 9 or not basis.is_cuda
                or any(t.dtype != torch.float32 or t.device != basis.device for t in (basis, slope, coeff))
                or pair.shape != (len(basis),) or pair.dtype != torch.int64 or pair.device != basis.device
                or len(pair) > (2**31 - 1) // 9):
            raise ValueError("unsupported paired radial filter operands")
        edges, channels = len(pair), coeff.shape[2]
        value, derivative = (basis.new_empty((edges, channels)) for _ in range(2))
        if edges:
            with torch.cuda.device(basis.device):
                project_pair[((edges + 15) // 16,)](
                    basis.contiguous(), slope.contiguous(), pair.contiguous(), coeff.contiguous(),
                    value, derivative, edges, coeff.shape[0], channels, 4 if channels == 3 else 8, 16,
                    num_warps=4, enable_fp_fusion=False, debug=True)
        return value, derivative

    @paired_filter.register_fake
    def _fake_filter(basis, slope, pair, coeff):
        return tuple(basis.new_empty((pair.shape[0], coeff.shape[2])) for _ in range(2))

    def _setup_filter(ctx, inputs, output):
        basis, slope, pair, coeff = inputs
        ctx.save_for_backward(basis, slope, pair)
        ctx.types = coeff.shape[0]

    def _backward_filter(ctx, value_grad, derivative_grad):
        basis, slope, pair = ctx.saved_tensors
        if torch.is_grad_enabled():
            products = (value_grad[:, :, None] * basis[:, None, :]
                        + derivative_grad[:, :, None] * slope[:, None, :])
            flat = products.new_zeros((ctx.types ** 2, *products.shape[1:]))
            grad = flat.index_add(0, pair, products).unflatten(0, (ctx.types, ctx.types))
        else:
            grad = _joint_coeff_grad(basis, value_grad, slope, derivative_grad, pair, ctx.types)
        return None, None, None, grad

    paired_filter.register_autograd(_backward_filter, setup_context=_setup_filter)


class PairContraction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, pair, coeff):
        ctx.save_for_backward(basis, pair)
        ctx.types = coeff.shape[0]
        table = coeff.flatten(0, 1)[pair]
        return (basis[:, None, :] * table).sum(-1)

    @staticmethod
    def backward(ctx, upstream):
        basis, pair = ctx.saved_tensors
        if torch.is_grad_enabled():
            contribution = upstream[:, :, None] * basis[:, None, :]
            grad = contribution.new_zeros((ctx.types**2, *contribution.shape[1:]))
            grad = grad.index_add(0, pair, contribution).unflatten(0, (ctx.types, ctx.types))
        else:
            grad = _coeff_grad(basis, upstream, pair, ctx.types)
        return None, None, grad
