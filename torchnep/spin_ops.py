"""Unified native CUDA ops for multi-element FP32/FP64 NEP and nep_spin training."""

from __future__ import annotations

import os
from pathlib import Path
import threading

import torch


_EXTENSION = None
_EXTENSION_FAILED = False
_LOCK = threading.Lock()


def available() -> bool:
    """Return True if the unified CUDA ops extension can be loaded on this machine."""
    if os.environ.get("TORCHNEP_NATIVE_SPIN_OPS", "1") == "0":
        return False
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    return _extension() is not None


def _extension():
    global _EXTENSION, _EXTENSION_FAILED
    if _EXTENSION is not None:
        return _EXTENSION
    if _EXTENSION_FAILED:
        return None
    if os.environ.get("TORCHNEP_NATIVE_SPIN_OPS", "1") == "0":
        return None
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    with _LOCK:
        if _EXTENSION is None and not _EXTENSION_FAILED:
            try:
                from torch.utils.cpp_extension import load
                csrc = Path(__file__).with_name("csrc").resolve()
                sources = [
                    str(csrc / name)
                    for name in (
                        "spin_ops.cpp",
                        "element_fit.cu",
                        "structural_angular.cu",
                        "spin_coupling.cu",
                        "gpu_gather.cu",
                        "fused_adam.cu",
                        "force_scatter.cu",
                    )
                ]
                _EXTENSION = load(
                    name="torchnep_spin_ops",
                    sources=sources,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
                    verbose=False,
                )
            except Exception:
                _EXTENSION_FAILED = True
                return None
    return _EXTENSION


def accumulate_autograd_into_flat_grad(
    loss: torch.Tensor,
    params,
    flat_grad: torch.Tensor,
    param_slices=None,
) -> None:
    """Compute ``d(loss)/d(params)`` via ``autograd.grad`` and add in-place into ``flat_grad``.

    Never touches ``p.grad`` so CUDA-graph-bound gradient storage addresses and
    values remain intact.
    """
    if flat_grad.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "accumulate_autograd_into_flat_grad must run outside CUDA graph capture"
        )
    param_list = list(params)
    if param_slices is None:
        offset = 0
        slices = []
        for p in param_list:
            n = p.numel()
            slices.append((offset, offset + n))
            offset += n
        param_slices = tuple(slices)
    if len(param_slices) != len(param_list):
        raise ValueError("param_slices length must match params length")
    total_numel = param_slices[-1][1] if param_slices else 0
    if flat_grad.ndim != 1 or flat_grad.numel() != total_numel:
        raise ValueError(
            f"flat_grad shape mismatch: expected ({total_numel},), got {tuple(flat_grad.shape)}"
        )
    if not param_list:
        return
    grads = torch.autograd.grad(loss, param_list, allow_unused=True)
    with torch.no_grad():
        for (start, end), g in zip(param_slices, grads):
            if g is not None:
                flat_grad[start:end].add_(g.reshape(-1).to(dtype=flat_grad.dtype))


class FusedClipAMSGrad:
    """Single-launch CUDA FP32/FP64 clip + AMSGrad Adam/AdamW over PyTorch optimizer state.

    Keeps the wrapped ``torch.optim.Adam`` / ``torch.optim.AdamW`` state_dict 100%
    compatible with standard PyTorch checkpoints while eliminating per-tensor
    Python loops and host synchronization in both float32 and float64.
    """

    @classmethod
    def maybe_create(cls, optimizer, max_grad_norm: float, *, extra_wd_map=None):
        if os.environ.get("TORCHNEP_FUSED_OPT", "1") == "0":
            return None
        if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            return None
        if len(optimizer.param_groups) != 1:
            return None
        pg = optimizer.param_groups[0]
        if not pg.get("amsgrad", False):
            return None
        params = [p for p in pg["params"] if p.requires_grad]
        if not params:
            return None
        dev = params[0].device
        dtype = params[0].dtype
        if dev.type != "cuda" or dtype not in (torch.float32, torch.float64):
            return None
        if any(p.device != dev or p.dtype != dtype or not p.is_contiguous() for p in params):
            return None
        if _extension() is None:
            return None
        return cls(optimizer, params, float(max_grad_norm), extra_wd_map=extra_wd_map)

    def __init__(self, optimizer, params, max_grad_norm: float, *, extra_wd_map=None):
        self.optimizer = optimizer
        self.params = list(params)
        self.device = params[0].device
        self.dtype = params[0].dtype
        self.dtype_code = 0 if self.dtype == torch.float32 else 1
        self.decoupled_wd = isinstance(optimizer, torch.optim.AdamW)
        self.max_grad_norm = float(max_grad_norm)

        offsets = [0]
        for p in self.params:
            offsets.append(offsets[-1] + p.numel())
        self.total_numel = offsets[-1]
        self.param_slices = tuple(
            (offsets[i], offsets[i + 1]) for i in range(len(self.params))
        )
        self.offsets = torch.tensor(offsets, dtype=torch.int64, device=self.device)
        self.partial_buf = torch.empty(128, dtype=torch.float64, device=self.device)
        self.step_buf = torch.empty(7, dtype=torch.float64, device=self.device)
        self.lr_t = torch.empty(1, dtype=torch.float64, device=self.device)
        self.step_t = torch.zeros(1, dtype=torch.float64, device=self.device)
        self.flat_grad = torch.empty(self.total_numel, dtype=self.dtype, device=self.device)
        self._empty_f64 = torch.empty(0, dtype=torch.float64, device=self.device)
        if extra_wd_map:
            by_id = {id(p): t for p, t in extra_wd_map.items()}
            parts = [
                by_id[id(p)].to(device=self.device, dtype=torch.float64).reshape(-1)
                if id(p) in by_id
                else torch.zeros(p.numel(), dtype=torch.float64, device=self.device)
                for p in self.params
            ]
            flat = torch.cat(parts).contiguous()
            self.extra_wd_flat = flat if bool((flat != 0).any()) else self._empty_f64
        else:
            self.extra_wd_flat = self._empty_f64
        self._ptr_cache_key = None
        self.param_ptrs = None
        self.grad_ptrs = None
        self.m_ptrs = None
        self.v_ptrs = None
        self.vmax_ptrs = None
        self._grad_ptr_key = None

    def _ensure_state(self):
        state = self.optimizer.state
        step_val = None
        for p in self.params:
            st = state.get(p)
            if not st:
                st = state[p]
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
                st["max_exp_avg_sq"] = torch.zeros_like(p)
            if step_val is None:
                step_val = float(st["step"].item())
        self.step_t.fill_(0.0 if step_val is None else step_val)

    def ensure_grads_allocated(self):
        for p in self.params:
            if p.grad is None or not p.grad.is_contiguous():
                p.grad = torch.zeros_like(p)
        self._refresh_grad_ptrs()

    def _refresh_state_ptrs(self):
        state = self.optimizer.state
        p_ptrs = [p.data_ptr() for p in self.params]
        m_ptrs = [state[p]["exp_avg"].data_ptr() for p in self.params]
        v_ptrs = [state[p]["exp_avg_sq"].data_ptr() for p in self.params]
        vm_ptrs = [state[p]["max_exp_avg_sq"].data_ptr() for p in self.params]
        key = (tuple(p_ptrs), tuple(m_ptrs), tuple(v_ptrs), tuple(vm_ptrs))
        if key != self._ptr_cache_key:
            self.param_ptrs = torch.tensor(p_ptrs, dtype=torch.int64, device=self.device)
            self.m_ptrs = torch.tensor(m_ptrs, dtype=torch.int64, device=self.device)
            self.v_ptrs = torch.tensor(v_ptrs, dtype=torch.int64, device=self.device)
            self.vmax_ptrs = torch.tensor(vm_ptrs, dtype=torch.int64, device=self.device)
            self._ptr_cache_key = key

    def _refresh_grad_ptrs(self):
        g_ptrs = [
            0 if p.grad is None else p.grad.data_ptr()
            for p in self.params
        ]
        key = tuple(g_ptrs)
        if key != self._grad_ptr_key:
            self.grad_ptrs = torch.tensor(g_ptrs, dtype=torch.int64, device=self.device)
            self._grad_ptr_key = key

    def prepare_epoch(self, *, allocate_grads: bool = False):
        self._ensure_state()
        self._refresh_state_ptrs()
        pg = self.optimizer.param_groups[0]
        self.lr_t.fill_(float(pg["lr"]))
        if allocate_grads:
            self.ensure_grads_allocated()

    def zero_grads(self):
        self._refresh_grad_ptrs()
        _extension().fused_zero_grads(
            self.grad_ptrs, self.offsets, self.total_numel, self.dtype_code
        )

    def write_loss_grads(self, loss: torch.Tensor) -> None:
        """Overwrite the captured step's flat buffer without accumulating into .grad."""
        grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        with torch.no_grad():
            torch.cat([g.reshape(-1) if g is not None else p.new_zeros(p.numel())
                       for p, g in zip(self.params, grads)], out=self.flat_grad)

    def pack_grads(self):
        self._refresh_grad_ptrs()
        _extension().fused_pack_grads(
            self.grad_ptrs, self.offsets, self.flat_grad
        )

    def add_loss_grads_to_flat(self, loss: torch.Tensor) -> None:
        """Accumulate ``d(loss)/d(self.params)`` in-place into ``self.flat_grad``."""
        accumulate_autograd_into_flat_grad(
            loss, self.params, self.flat_grad, param_slices=self.param_slices
        )

    def step(self, n_bad_t: torch.Tensor, max_gn_t: torch.Tensor, *,
             use_flat_grad: bool = False,
             acc_t: torch.Tensor | None = None,
             metrics_t: torch.Tensor | None = None):
        pg = self.optimizer.param_groups[0]
        beta1, beta2 = pg["betas"]
        eps = float(pg["eps"])
        wd = float(pg["weight_decay"])
        if not use_flat_grad:
            for p in self.params:
                if p.grad is not None and not p.grad.is_contiguous():
                    p.grad = p.grad.contiguous()
            self._refresh_grad_ptrs()
        _extension().fused_clip_amsgrad_step(
            self.param_ptrs,
            self.grad_ptrs if self.grad_ptrs is not None else self.param_ptrs,
            self.m_ptrs,
            self.v_ptrs,
            self.vmax_ptrs,
            self.offsets,
            self.flat_grad,
            bool(use_flat_grad),
            self.partial_buf,
            self.step_buf,
            self.lr_t,
            self.step_t,
            n_bad_t,
            max_gn_t,
            self._empty_f64 if acc_t is None else acc_t,
            self._empty_f64 if metrics_t is None else metrics_t,
            self.extra_wd_flat,
            self.total_numel,
            float(beta1),
            float(beta2),
            eps,
            wd,
            self.max_grad_norm,
            self.decoupled_wd,
        )

    def sync_step_to_state(self):
        """Copy GPU step counter back into PyTorch optimizer.state[p]['step']."""
        val = float(self.step_t.item())
        state = self.optimizer.state
        for p in self.params:
            st = state.get(p)
            if st and "step" in st:
                st["step"].fill_(val)
        if val > 0:
            self.optimizer._step_count = int(val)
            self.optimizer._opt_called = True


def force_virial_scatter_supported(g: torch.Tensor, rij: torch.Tensor) -> bool:
    return (
        g.is_cuda and rij.is_cuda
        and torch.version.hip is None
        and hasattr(torch.library, "custom_op")
        and g.dtype == rij.dtype
        and g.dtype in (torch.float32, torch.float64)
        and not rij.requires_grad
        and not torch.are_deterministic_algorithms_enabled()
        and _extension() is not None
    )


if hasattr(torch.library, "custom_op"):
    from typing import Tuple

    @torch.library.custom_op("torchnep::force_virial_scatter_fwd", mutates_args=(), device_types="cuda")
    def _fv_scatter_fwd(
        pi_rad: torch.Tensor, pj_rad: torch.Tensor, rij_rad: torch.Tensor, g_rad: torch.Tensor,
        pi_ang: torch.Tensor, pj_ang: torch.Tensor, rij_ang: torch.Tensor, g_ang: torch.Tensor,
        n_atoms: int, compute_virial: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        forces = g_rad.new_zeros((n_atoms, 3))
        virial = g_rad.new_zeros((n_atoms, 9)) if compute_virial else g_rad.new_empty((0, 9))
        ext = _extension()
        if pi_rad.numel() > 0:
            ext.force_virial_scatter_fwd(
                pi_rad.contiguous(), pj_rad.contiguous(),
                rij_rad.contiguous(), g_rad.contiguous(),
                forces, virial, compute_virial)
        if pi_ang.numel() > 0:
            ext.force_virial_scatter_fwd(
                pi_ang.contiguous(), pj_ang.contiguous(),
                rij_ang.contiguous(), g_ang.contiguous(),
                forces, virial, compute_virial)
        return forces, virial

    @_fv_scatter_fwd.register_fake
    def _fv_scatter_fwd_fake(
        pi_rad, pj_rad, rij_rad, g_rad,
        pi_ang, pj_ang, rij_ang, g_ang,
        n_atoms, compute_virial,
    ):
        v_shape = (n_atoms, 9) if compute_virial else (0, 9)
        return g_rad.new_empty((n_atoms, 3)), g_rad.new_empty(v_shape)

    @torch.library.custom_op("torchnep::force_virial_scatter_bwd", mutates_args=(), device_types="cuda")
    def _fv_scatter_bwd(
        pi: torch.Tensor, pj: torch.Tensor, rij: torch.Tensor,
        grad_forces: torch.Tensor, grad_virial: torch.Tensor,
        has_forces: bool, has_virial: bool,
    ) -> torch.Tensor:
        return _extension().force_virial_scatter_bwd(
            pi.contiguous(), pj.contiguous(), rij.contiguous(),
            grad_forces.contiguous() if has_forces else rij.new_empty((0, 3)),
            grad_virial.contiguous() if has_virial else rij.new_empty((0, 9)),
            has_forces, has_virial,
        )

    @_fv_scatter_bwd.register_fake
    def _fv_scatter_bwd_fake(pi, pj, rij, grad_forces, grad_virial, has_forces, has_virial):
        return rij.new_empty((pi.shape[0], 3))

    def _fv_scatter_setup(ctx, inputs, output):
        pi_rad, pj_rad, rij_rad, g_rad, pi_ang, pj_ang, rij_ang, g_ang, n_atoms, compute_virial = inputs
        ctx.save_for_backward(pi_rad, pj_rad, rij_rad, pi_ang, pj_ang, rij_ang)
        ctx.compute_virial = bool(compute_virial)
        ctx.has_rad = pi_rad.numel() > 0
        ctx.has_ang = pi_ang.numel() > 0

    def _fv_scatter_backward(ctx, grad_forces, grad_virial):
        pi_rad, pj_rad, rij_rad, pi_ang, pj_ang, rij_ang = ctx.saved_tensors
        has_f = grad_forces is not None
        has_v = ctx.compute_virial and grad_virial is not None and grad_virial.numel() > 0

        def _bwd_one(pi, pj, rij):
            if pi.numel() == 0:
                return rij.new_zeros((0, 3))
            if torch.is_grad_enabled():
                out = rij.new_zeros((pi.shape[0], 3))
                if has_f:
                    out = out + grad_forces[pi] - grad_forces[pj]
                if has_v:
                    gv = grad_virial[pj].view(-1, 3, 3)
                    out = out - (rij.unsqueeze(-1) * gv).sum(1)
                return out
            gf_t = grad_forces if has_f else rij.new_empty((0, 3))
            gv_t = grad_virial if has_v else rij.new_empty((0, 9))
            return _fv_scatter_bwd(pi, pj, rij, gf_t, gv_t, has_f, has_v)

        dg_rad = _bwd_one(pi_rad, pj_rad, rij_rad) if ctx.needs_input_grad[3] else None
        dg_ang = _bwd_one(pi_ang, pj_ang, rij_ang) if ctx.needs_input_grad[7] else None
        return None, None, None, dg_rad, None, None, None, dg_ang, None, None

    _fv_scatter_fwd.register_autograd(_fv_scatter_backward, setup_context=_fv_scatter_setup)

    def force_virial_scatter(
        pi_rad, pj_rad, rij_rad, g_rad,
        pi_ang, pj_ang, rij_ang, g_ang,
        n_atoms: int, compute_virial: bool,
    ):
        forces, virial = _fv_scatter_fwd(
            pi_rad, pj_rad, rij_rad, g_rad,
            pi_ang, pj_ang, rij_ang, g_ang,
            int(n_atoms), bool(compute_virial),
        )
        return forces, (virial if compute_virial else None)
