"""Ordered-pair radial contraction on training batches with detached geometry."""

from functools import lru_cache
import os
from pathlib import Path
from typing import Tuple

import torch


_EXT_AVAILABLE = None


def _has_native() -> bool:
    global _EXT_AVAILABLE
    if _EXT_AVAILABLE is not None:
        return _EXT_AVAILABLE
    if os.environ.get("TORCHNEP_NATIVE_PAIR_CONTRACTION", "1") == "0":
        _EXT_AVAILABLE = False
        return False
    if not torch.cuda.is_available() or torch.version.hip is not None:
        _EXT_AVAILABLE = False
        return False
    try:
        _extension()
        _EXT_AVAILABLE = True
    except Exception:
        _EXT_AVAILABLE = False
    return _EXT_AVAILABLE


def supported(basis, coeff, *, paired=False):
    # General native CUDA forward + coalesced tile backward for arbitrary type count,
    # channel count, basis width, and float32/float64 precision.
    return (basis.is_cuda and torch.version.hip is None
            and hasattr(torch.library, "custom_op") and _has_native()
            and basis.dtype == coeff.dtype and basis.dtype in (torch.float32, torch.float64)
            and not basis.requires_grad and coeff.ndim == 4
            and coeff.shape[0] == coeff.shape[1] and coeff.shape[0] >= 1
            and coeff.shape[2] >= 1 and coeff.shape[3] >= 1
            and basis.ndim == 2 and basis.shape[1] == coeff.shape[3]
            and 16 * (2 if paired else 1) * (basis.shape[1] + coeff.shape[2]) * basis.element_size() <= 44000
            and not torch.are_deterministic_algorithms_enabled())


def supports_shared_radial(model):
    radial, angular, spin = model.c_param_2, model.c_param_3, model.spin_descriptor.c_spin
    return (radial.is_cuda and torch.version.hip is None
            and hasattr(torch.library, "custom_op") and _has_native()
            and radial.dtype == angular.dtype == spin.dtype
            and radial.dtype in (torch.float32, torch.float64)
            and radial.shape[0] >= 1 and radial.shape[0] == radial.shape[1]
            and radial.shape[2] >= 1 and spin.shape[2] >= 1 and angular.shape[2] >= 1
            and 1 <= radial.shape[3] <= 13 and spin.shape[3] == radial.shape[3]
            and 1 <= angular.shape[3] <= 13 and 1 <= model.l_max_3b <= 4
            and not model.spin_has_typewise_cutoff
            and model.spin_descriptor.cutoff_radial == model.rc_radial
            and not torch.are_deterministic_algorithms_enabled())


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load
    source = (Path(__file__).with_name("csrc") / "pair_coeff_grad.cu").resolve()
    return load(name="torchnep_pair_coeff", sources=[str(source)],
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

    @torch.library.custom_op("torchnep::pair_radial_filter", mutates_args=(), device_types="cuda")
    def pair_filter(basis: torch.Tensor, pair: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
        if (basis.ndim != 2 or coeff.ndim != 4 or coeff.shape[0] != coeff.shape[1]
                or coeff.shape[0] < 1 or coeff.shape[2] < 1 or basis.shape[1] != coeff.shape[3]
                or not basis.is_cuda or basis.dtype not in (torch.float32, torch.float64)
                or coeff.dtype != basis.dtype or coeff.device != basis.device
                or pair.shape != (len(basis),) or pair.dtype != torch.int64
                or pair.device != basis.device):
            raise ValueError("unsupported pair radial filter operands")
        return _extension().pair_filter_fwd(basis.contiguous(), pair.contiguous(), coeff.contiguous())

    @pair_filter.register_fake
    def _fake_pair_filter(basis, pair, coeff):
        return basis.new_empty((pair.shape[0], coeff.shape[2]))

    def _setup_pair_filter(ctx, inputs, output):
        basis, pair, coeff = inputs
        ctx.save_for_backward(basis, pair)
        ctx.types = coeff.shape[0]

    def _backward_pair_filter(ctx, upstream):
        basis, pair = ctx.saved_tensors
        if torch.is_grad_enabled():
            contribution = upstream[:, :, None] * basis[:, None, :]
            flat = contribution.new_zeros((ctx.types ** 2, *contribution.shape[1:]))
            grad = flat.index_add(0, pair, contribution).unflatten(0, (ctx.types, ctx.types))
        else:
            grad = _coeff_grad(basis, upstream, pair, ctx.types)
        return None, None, grad

    pair_filter.register_autograd(_backward_pair_filter, setup_context=_setup_pair_filter)

    @torch.library.custom_op("torchnep::paired_radial_filter", mutates_args=(), device_types="cuda")
    def paired_filter(basis: torch.Tensor, slope: torch.Tensor, pair: torch.Tensor,
                      coeff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if (basis.ndim != 2 or slope.shape != basis.shape
                or coeff.ndim != 4 or coeff.shape[0] != coeff.shape[1] or coeff.shape[0] < 1
                or coeff.shape[2] < 1 or basis.shape[1] != coeff.shape[3] or not basis.is_cuda
                or basis.dtype not in (torch.float32, torch.float64)
                or any(t.dtype != basis.dtype or t.device != basis.device for t in (slope, coeff))
                or pair.shape != (len(basis),) or pair.dtype != torch.int64 or pair.device != basis.device):
            raise ValueError("unsupported paired radial filter operands")
        return tuple(_extension().paired_filter_fwd(
            basis.contiguous(), slope.contiguous(), pair.contiguous(), coeff.contiguous()))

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
        if basis.is_cuda and _has_native():
            return _extension().pair_filter_fwd(
                basis.contiguous(), pair.contiguous(), coeff.contiguous())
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
